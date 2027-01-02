//! Native forward execution for the ModelOpt Qwen4 35B-A3B checkpoint.
//! The caller owns a single thread and serializes all access to the default
//! CUDA stream. Small per-request state snapshots share append-only KV rows.
use crate::{
    nvfp4::{self, Expert, Matrix, Shape},
    resident::DeviceBuf,
};
use std::ffi::c_void;
use std::ptr::null_mut;

pub const VOCAB: usize = 248320;
pub const MAX_ROWS: usize = 4096;
pub const MAX_SLOTS: usize = 4;
const H: usize = 2048;
const S: usize = 8192;
type Ptr = *mut c_void;
type Result<T> = std::result::Result<T, String>;

#[repr(C)]
struct Batch {
    states: [Ptr; 4],
    caches: [Ptr; 4],
    starts: [i32; 4],
    count: i32,
    width: i32,
    context: i32,
}
unsafe extern "C" {
    fn cublasCreate_v2(handle: *mut Ptr) -> i32;
    fn cublasDestroy_v2(handle: Ptr) -> i32;
    fn cudaMemcpy(dst: Ptr, src: Ptr, n: usize, kind: i32) -> i32;
    fn cudaMemset(dst: Ptr, value: i32, n: usize) -> i32;
    fn oq_work_size() -> usize;
    fn oq_state_size() -> usize;
    fn oq_begin(work: Ptr, ids: *const u32, table: Ptr, n: i32) -> i32;
    fn oq_mix(work: Ptr, handle: Ptr, w: *const Ptr, n: i32, width: i32) -> i32;
    fn oq_lexical(work: Ptr, handle: Ptr, w: *const Ptr, b: *const Batch) -> i32;
    fn oq_delta(work: Ptr, handle: Ptr, w: *const Ptr, b: *const Batch, layer: i32) -> i32;
    fn oq_attention(work: Ptr, handle: Ptr, w: *const Ptr, b: *const Batch, layer: i32) -> i32;
    fn oq_moe(work: Ptr, handle: Ptr, w: *const Ptr, n: i32) -> i32;
    fn oq_head(work: Ptr, handle: Ptr, head: Ptr, n: i32, dst: *mut f32) -> i32;
}

fn check(name: &str, rc: i32) -> Result<()> {
    if rc != 0 {
        Err(format!("{name}: CUDA status {rc}"))
    } else {
        Ok(())
    }
}
fn alloc(n: usize) -> Result<DeviceBuf> {
    DeviceBuf::alloc(n).map_err(|e| e.to_string())
}
fn copy(dst: &DeviceBuf, src: &DeviceBuf) -> Result<()> {
    if dst.bytes() != src.bytes() {
        return Err("incompatible state".into());
    }
    // SAFETY: disjoint, equally sized device allocations on the same GPU.
    check("state copy", unsafe {
        cudaMemcpy(dst.as_ptr(), src.as_ptr(), src.bytes(), 3)
    })
}
fn clear(b: &DeviceBuf) -> Result<()> {
    // SAFETY: the single GPU owner has exclusive use of this allocation.
    check("reset", unsafe { cudaMemset(b.as_ptr(), 0, b.bytes()) })
}

pub trait Tensors {
    fn tensor(&self, name: &str, dtype: &str, shape: &[usize]) -> Result<&[u8]>;
}

struct Upload<'a> {
    tensors: &'a dyn Tensors,
    keep: Vec<DeviceBuf>,
}
impl Upload<'_> {
    fn keep(&mut self, buf: DeviceBuf) -> Ptr {
        let p = buf.as_ptr();
        self.keep.push(buf);
        p
    }
    fn upload(&mut self, bytes: &[u8]) -> Result<Ptr> {
        Ok(self.keep(DeviceBuf::upload_bytes(bytes).map_err(|e| e.to_string())?))
    }
    fn data(&self, name: &str, ty: &str, shape: &[usize]) -> Result<&[u8]> {
        let bytes = self.tensors.tensor(name, ty, shape)?;
        let size = match ty {
            "F32" => 4,
            "I64" => 8,
            "BF16" => 2,
            _ => 1,
        };
        if bytes.len() != shape.iter().product::<usize>() * size {
            return Err(format!("invalid size for {name}"));
        }
        Ok(bytes)
    }
    fn weight(&mut self, name: &str, ty: &str, shape: &[usize]) -> Result<Ptr> {
        let buf =
            DeviceBuf::upload_bytes(self.data(name, ty, shape)?).map_err(|e| e.to_string())?;
        Ok(self.keep(buf))
    }
    fn bf(&mut self, p: &str, key: &str, dims: &[usize]) -> Result<Ptr> {
        self.weight(&format!("{p}{key}.weight"), "BF16", dims)
    }
    fn mixer(&mut self, p: &str, inject: bool) -> Result<[Ptr; 4]> {
        Ok([
            self.bf(p, "hc_norm", &[S])?,
            self.bf(p, "input_mix_weight_down", &[256, S])?,
            self.bf(p, "input_mix_weight_up", &[S, 256])?,
            if inject {
                self.bf(p, "block_inject_weight", &[4, S])?
            } else {
                null_mut()
            },
        ])
    }
    fn experts(&mut self, p: &str) -> Result<Ptr> {
        let shape = Shape::new(H, 512).map_err(|e| e.to_string())?;
        let mut bytes = Vec::with_capacity(256 * 3 * (shape.weight_bytes() + shape.scale_bytes()));
        let mut scales = Vec::new();
        for i in 0..256 {
            for (mat, r, k) in [("gate", 512, H), ("up", 512, H), ("down", H, 512)] {
                let base = format!("{p}experts.{i}.{mat}_proj.");
                bytes.extend_from_slice(self.data(&format!("{base}weight"), "U8", &[r, k / 2])?);
                bytes.extend_from_slice(self.data(
                    &format!("{base}weight_scale"),
                    "F8_E4M3",
                    &[r, k / 16],
                )?);
                let raw = self.data(&format!("{base}weight_scale_2"), "F32", &[])?;
                scales.push(f32::from_le_bytes(
                    raw.try_into().map_err(|_| "expected scalar")?,
                ));
            }
        }
        let base = self.upload(&bytes)?.cast::<u8>();
        let matrix = |i: usize| {
            let w = base.wrapping_add(i * (shape.weight_bytes() + shape.scale_bytes()));
            Matrix::new(
                shape,
                w,
                shape.weight_bytes(),
                w.wrapping_add(shape.weight_bytes()),
                shape.scale_bytes(),
                scales[i],
            )
            .map_err(|e| e.to_string())
        };
        let mut experts = Vec::with_capacity(256);
        for i in 0..256 {
            experts.push(Expert {
                gate: matrix(i * 3)?,
                up: matrix(i * 3 + 1)?,
                down: matrix(i * 3 + 2)?,
            });
        }
        Ok(self.keep(nvfp4::upload_experts(&experts).map_err(|e| e.to_string())?))
    }
    fn layer(&mut self, i: usize) -> Result<Layer> {
        let base = format!("model.language_model.layers.{i}.");
        let a = self.mixer(&format!("{base}attn_hyper_connection."), true)?;
        let b = self.mixer(&format!("{base}mlp_hyper_connection."), true)?;
        let p = &format!("{base}mlp.");
        let mlp = [
            self.bf(p, "gate", &[256, H])?,
            self.bf(p, "shared_expert_gate", &[1, H])?,
            self.bf(p, "shared_expert.gate_proj", &[512, H])?,
            self.bf(p, "shared_expert.up_proj", &[512, H])?,
            self.bf(p, "shared_expert.down_proj", &[H, 512])?,
            self.experts(p)?,
        ];
        let attn = if i % 4 == 3 {
            let p = &format!("{base}self_attn.");
            [
                self.bf(p, "q_proj", &[S, H])?,
                self.bf(p, "k_proj", &[512, H])?,
                self.bf(p, "v_proj", &[512, H])?,
                self.bf(p, "indexer.index_qk_proj", &[640, H])?,
                self.bf(p, "q_norm", &[256])?,
                self.bf(p, "k_norm", &[256])?,
                self.bf(p, "indexer.q_layernorm", &[128])?,
                self.bf(p, "indexer.k_layernorm", &[128])?,
                self.bf(p, "o_proj", &[H, 4096])?,
            ]
        } else {
            let p = &format!("{base}linear_attn.");
            [
                self.bf(p, "in_proj_qkv", &[S, H])?,
                self.bf(p, "in_proj_z", &[4096, H])?,
                self.bf(p, "in_proj_a", &[32, H])?,
                self.bf(p, "in_proj_b", &[32, H])?,
                self.weight(&format!("{p}A_log"), "BF16", &[32])?,
                self.weight(&format!("{p}dt_bias"), "BF16", &[32])?,
                self.bf(p, "conv1d", &[S, 1, 4])?,
                self.bf(p, "norm", &[128])?,
                self.bf(p, "out_proj", &[H, 4096])?,
            ]
        };
        Ok(Layer { a, b, attn, mlp })
    }
    fn lexical(&mut self) -> Result<[Ptr; 11]> {
        let p = "model.language_model.layers.1.ple.";
        let e = &format!("{p}ple_embedding.");
        let sizes = format!("{e}ngram_heads_vocab_sizes");
        let offsets = format!("{e}ngram_heads_offsets");
        // Upload the exact bounds we validated, even for changing tensor sources.
        let sizes = self.data(&sizes, "I64", &[16])?.to_vec();
        let offsets = self.data(&offsets, "I64", &[16])?.to_vec();
        for (size, offset) in sizes
            .as_chunks::<8>()
            .0
            .iter()
            .zip(offsets.as_chunks::<8>().0)
        {
            let size = i64::from_le_bytes(*size);
            let offset = i64::from_le_bytes(*offset);
            if size < 1 || offset < 0 || size > 128 * 1250028 || offset > 128 * 1250028 - size {
                return Err("invalid lexical row range".into());
            }
        }
        let mut pointers = Vec::new();
        for i in 0..128 {
            let name = format!("{e}ngram_embedding.shard_{i}.weight");
            let ptr = self.weight(&name, "F8_E4M3", &[1250028, 128])?;
            pointers.extend_from_slice(&ptr.addr().to_ne_bytes());
        }
        Ok([
            self.weight(&format!("{e}layer_multipliers"), "I64", &[3])?,
            self.upload(&sizes)?,
            self.upload(&offsets)?,
            self.upload(&pointers)?,
            self.weight(&format!("{e}ngram_embedding.weight_scale"), "F32", &[1])?,
            self.bf(p, "key_proj", &[S, H])?,
            self.bf(p, "value_proj", &[H, H])?,
            self.bf(p, "norm_key", &[S])?,
            self.bf(p, "norm_query", &[S])?,
            self.bf(p, "norm_conv", &[S])?,
            self.bf(p, "conv1d", &[S, 1, 4])?,
        ])
    }
}

struct Layer {
    a: [Ptr; 4],
    b: [Ptr; 4],
    attn: [Ptr; 9],
    mlp: [Ptr; 6],
}
struct Session {
    kv: DeviceBuf,
    state: DeviceBuf,
    saved: [DeviceBuf; 2],
    pos: usize,
    marks: [Option<usize>; 2],
}
pub struct Model {
    _weights: Vec<DeviceBuf>,
    layers: Vec<Layer>,
    embed: Ptr,
    head: Ptr,
    lexical: [Ptr; 11],
    final_mix: [Ptr; 4],
    work: DeviceBuf,
    handle: Ptr,
    context: usize,
    sessions: Vec<Session>,
}
impl Drop for Model {
    fn drop(&mut self) {
        // SAFETY: initialized once by load, never shared across threads.
        unsafe {
            cublasDestroy_v2(self.handle);
        }
    }
}
impl Model {
    pub fn load(source: &dyn Tensors, context: usize, slots: usize) -> Result<Self> {
        if !(2..=131072).contains(&context) || !(1..=4).contains(&slots) {
            return Err("unsupported Qwen4 context or slot count".into());
        }
        let context = context.next_multiple_of(4);
        let mut u = Upload {
            tensors: source,
            keep: Vec::new(),
        };
        let embed = u.bf("model.language_model.", "embed_tokens", &[VOCAB, H])?;
        let head = u.bf("", "lm_head", &[VOCAB, H])?;
        let final_mix = u.mixer("model.language_model.hyper_connection_mixer.", false)?;
        let lexical = u.lexical()?;
        let mut layers = Vec::new();
        for i in 0..40 {
            layers.push(u.layer(i)?);
            if i % 4 == 3 {
                eprintln!("Qwen4: loaded {}/40 layers", i + 1);
            }
        }
        // SAFETY: no arguments or side effects, sizes come from the compiled CUDA ABI.
        let (scratch, sz) = unsafe { (oq_work_size(), oq_state_size()) };
        let work = alloc(scratch)?;
        let mut sessions = Vec::new();
        for _ in 0..slots {
            let s = Session {
                kv: alloc(10 * context * 1184 * 2)?,
                state: alloc(sz)?,
                saved: [alloc(sz)?, alloc(sz)?],
                pos: 0,
                marks: [None; 2],
            };
            clear(&s.state)?;
            clear(&s.kv)?;
            sessions.push(s);
        }
        let mut handle = null_mut();
        // SAFETY: handle is a writable pointer and this thread owns the device.
        check("cuBLAS", unsafe { cublasCreate_v2(&mut handle) })?;
        Ok(Self {
            _weights: u.keep,
            layers,
            embed,
            head,
            lexical,
            final_mix,
            work,
            handle,
            context,
            sessions,
        })
    }
    pub fn reset(&mut self, slot: usize, wipe: bool) -> Result<()> {
        let s = self.sessions.get_mut(slot).ok_or("invalid slot")?;
        s.marks = [None; 2];
        s.pos = 0;
        clear(&s.state)?;
        if wipe {
            clear(&s.kv)?;
            for b in &s.saved {
                clear(b)?;
            }
        }
        Ok(())
    }
    pub fn checkpoint(&mut self, slot: usize, bank: usize) -> Result<()> {
        let s = self.sessions.get_mut(slot).ok_or("invalid slot")?;
        copy(s.saved.get(bank).ok_or("invalid cache bank")?, &s.state)?;
        s.marks[bank] = Some(s.pos);
        Ok(())
    }
    pub fn restore(&mut self, slot: usize, bank: usize) -> Result<usize> {
        let s = self.sessions.get_mut(slot).ok_or("invalid slot")?;
        let end = s
            .marks
            .get(bank)
            .copied()
            .flatten()
            .ok_or("missing cache checkpoint")?;
        copy(&s.state, &s.saved[bank])?;
        s.pos = end;
        for mark in &mut s.marks {
            if mark.is_some_and(|p| p > end) {
                *mark = None;
            }
        }
        Ok(end)
    }
    /// Input is sequence-major. Every row has the same number of new tokens.
    pub fn step(&mut self, slots: &[usize], ids: &[u32], logits: bool) -> Result<Vec<f32>> {
        let count = slots.len();
        if count == 0
            || count > MAX_SLOTS
            || ids.is_empty()
            || ids.len() > MAX_ROWS
            || !ids.len().is_multiple_of(count)
            || ids.iter().any(|&id| id as usize >= VOCAB)
        {
            return Err("invalid input batch".into());
        }
        let width = ids.len() / count;
        let mut batch = Batch {
            states: [null_mut(); 4],
            caches: [null_mut(); 4],
            starts: [0; 4],
            count: count as i32,
            width: width as i32,
            context: self.context as i32,
        };
        for (i, &id) in slots.iter().enumerate() {
            let slot = self.sessions.get(id).ok_or("invalid slot")?;
            if slots[..i].contains(&id) || slot.pos + width > self.context {
                return Err("duplicate slot or context exceeded".into());
            }
            batch.states[i] = slot.state.as_ptr();
            batch.caches[i] = slot.kv.as_ptr();
            batch.starts[i] = slot.pos as i32;
        }
        let a = self.work.as_ptr();
        let h = self.handle;
        let n = ids.len() as i32;
        let mut result = vec![0.; if logits { count * VOCAB } else { 0 }];
        // SAFETY: all weights were validated at upload. Model owns all device
        // allocations for the entire forward pass. The validated batch uniquely
        // selects at most four slots, 4096 rows and in-bounds append positions.
        unsafe {
            check("embed", oq_begin(a, ids.as_ptr(), self.embed, n))?;
            for (i, l) in self.layers.iter().enumerate() {
                if i == 1 {
                    check("lexical", oq_lexical(a, h, self.lexical.as_ptr(), &batch))?;
                }
                check("attention mixer", oq_mix(a, h, l.a.as_ptr(), n, 0))?;
                if i % 4 == 3 {
                    check(
                        "QSA",
                        oq_attention(a, h, l.attn.as_ptr(), &batch, (i / 4) as i32),
                    )?;
                } else {
                    check(
                        "GDN",
                        oq_delta(a, h, l.attn.as_ptr(), &batch, (i - i / 4) as i32),
                    )?;
                }
                check("MLP mixer", oq_mix(a, h, l.b.as_ptr(), n, 0))?;
                check("experts", oq_moe(a, h, l.mlp.as_ptr(), n))?;
            }
            if logits {
                check(
                    "final mixer",
                    oq_mix(a, h, self.final_mix.as_ptr(), count as i32, width as i32),
                )?;
                check(
                    "head",
                    oq_head(a, h, self.head, count as i32, result.as_mut_ptr()),
                )?;
            }
        }
        for &id in slots {
            self.sessions[id].pos += width;
        }
        Ok(result)
    }
}
