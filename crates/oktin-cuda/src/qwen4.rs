//! Native forward execution for the ModelOpt Qwen4 35B-A3B checkpoint.
//! The caller owns a single thread and serializes all access to a dedicated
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
    positions: Ptr,
}
unsafe extern "C" {
    fn cublasCreate_v2(handle: *mut Ptr) -> i32;
    fn cublasDestroy_v2(handle: Ptr) -> i32;
    fn cublasSetStream_v2(handle: Ptr, stream: Ptr) -> i32;
    fn cudaMemcpyAsync(dst: Ptr, src: Ptr, n: usize, kind: i32, stream: Ptr) -> i32;
    fn cudaMemsetAsync(dst: Ptr, value: i32, n: usize, stream: Ptr) -> i32;
    fn oq_work_size() -> usize;
    fn oq_state_size() -> usize;
    fn oq_set_stream(stream: Ptr);
    fn oq_stage(work: Ptr, ids: *const u32, n: i32) -> i32;
    fn oq_embed(work: Ptr, table: Ptr, n: i32) -> i32;
    fn oq_mix(work: Ptr, handle: Ptr, w: *const Ptr, n: i32, width: i32) -> i32;
    fn oq_lexical(work: Ptr, handle: Ptr, w: *const Ptr, b: *const Batch) -> i32;
    fn oq_delta(work: Ptr, handle: Ptr, w: *const Ptr, b: *const Batch, layer: i32) -> i32;
    fn oq_attention(work: Ptr, handle: Ptr, w: *const Ptr, b: *const Batch, layer: i32) -> i32;
    fn oq_moe(work: Ptr, handle: Ptr, w: *const Ptr, n: i32) -> i32;
    fn oq_pack_head(screen: Ptr, head: Ptr) -> i32;
    fn oq_screen_size() -> usize;
    fn oq_greedy_head(a: Ptr, screen: Ptr, head: Ptr, n: i32) -> i32;
    fn oq_logits(work: Ptr, head: Ptr, n: i32) -> i32;
    fn oq_argmax(work: Ptr, n: i32, dst: *mut u32) -> i32;
    fn oq_download(work: Ptr, n: i32, dst: *mut f32) -> i32;
    fn oktin_cuda_stream_create_detached(stream: *mut Ptr) -> i32;
    fn oktin_cuda_stream_destroy(stream: Ptr) -> i32;
    fn oktin_cuda_stream_sync(stream: Ptr) -> i32;
    fn oktin_cuda_graph_begin_capture(stream: Ptr) -> i32;
    fn oktin_cuda_graph_abort_capture(stream: Ptr) -> i32;
    fn oktin_cuda_graph_end_and_instantiate(stream: Ptr, graph: *mut Ptr, exec: *mut Ptr) -> i32;
    fn oktin_cuda_graph_launch(exec: Ptr, stream: Ptr) -> i32;
    fn oktin_cuda_graph_destroy(graph: Ptr, exec: Ptr) -> i32;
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
fn copy(dst: &DeviceBuf, src: &DeviceBuf, stream: Ptr) -> Result<()> {
    if dst.bytes() != src.bytes() {
        return Err("incompatible state".into());
    }
    // SAFETY: disjoint, equally sized device allocations on the same GPU.
    check("state copy", unsafe {
        cudaMemcpyAsync(dst.as_ptr(), src.as_ptr(), src.bytes(), 3, stream)
    })
}
fn clear(b: &DeviceBuf, stream: Ptr) -> Result<()> {
    // SAFETY: the single GPU owner has exclusive use of this allocation.
    check("reset", unsafe {
        cudaMemsetAsync(b.as_ptr(), 0, b.bytes(), stream)
    })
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
        let mut activation = [0f32; 2];
        for i in 0..256 {
            for (mat, r, k) in [("gate", 512, H), ("up", 512, H), ("down", H, 512)] {
                let base = format!("{p}experts.{i}.{mat}_proj.");
                bytes.extend_from_slice(self.data(&format!("{base}weight"), "U8", &[r, k / 2])?);
                bytes.extend_from_slice(self.data(
                    &format!("{base}weight_scale"),
                    "F8_E4M3",
                    &[r, k / 16],
                )?);
                let input = self.data(&format!("{base}input_scale"), "F32", &[])?;
                let range = f32::from_le_bytes(input.try_into().map_err(|_| "expected scalar")?);
                if !range.is_finite() || range <= 0. {
                    return Err(format!("invalid activation range for {base}"));
                }
                let bucket = usize::from(mat == "down");
                activation[bucket] = activation[bucket].max(range);
                let raw = self.data(&format!("{base}weight_scale_2"), "F32", &[])?;
                scales.push(f32::from_le_bytes(
                    raw.try_into().map_err(|_| "expected scalar")?,
                ));
            }
        }
        let base = self.upload(&bytes)?.cast::<u8>();
        let matrix = |i: usize| {
            let w = base.wrapping_add(i * (shape.weight_bytes() + shape.scale_bytes()));
            let mut matrix = Matrix::new(
                shape,
                w,
                shape.weight_bytes(),
                w.wrapping_add(shape.weight_bytes()),
                shape.scale_bytes(),
                scales[i],
            )
            .map_err(|e| e.to_string())?;
            matrix.input_scale = activation[usize::from(i % 3 == 2)];
            Ok::<_, String>(matrix)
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
struct DecodeGraph {
    slots: Vec<usize>,
    logits: bool,
    graph: Ptr,
    exec: Ptr,
}
pub struct Model {
    _weights: Vec<DeviceBuf>,
    layers: Vec<Layer>,
    embed: Ptr,
    head: Ptr,
    screen: Ptr,
    lexical: [Ptr; 11],
    final_mix: [Ptr; 4],
    work: DeviceBuf,
    handle: Ptr,
    stream: Ptr,
    positions: DeviceBuf,
    graph_enabled: bool,
    graphs: Vec<DecodeGraph>,
    graph_disabled: Vec<(Vec<usize>, bool)>,
    warmed: [[bool; 2]; MAX_SLOTS],
    context: usize,
    sessions: Vec<Session>,
}
impl Drop for Model {
    fn drop(&mut self) {
        // SAFETY: initialized once by load, never shared across threads.
        unsafe {
            oktin_cuda_stream_sync(self.stream);
            for graph in self.graphs.drain(..) {
                oktin_cuda_graph_destroy(graph.graph, graph.exec);
            }
            cublasDestroy_v2(self.handle);
            oktin_cuda_stream_destroy(self.stream);
        }
    }
}
impl Model {
    pub fn load(source: &dyn Tensors, context: usize, slots: usize) -> Result<Self> {
        if !(2..=133120).contains(&context) || !(1..=4).contains(&slots) {
            return Err("unsupported Qwen4 context or slot count".into());
        }
        let context = context.next_multiple_of(4);
        let mut u = Upload {
            tensors: source,
            keep: Vec::new(),
        };
        let embed = u.bf("model.language_model.", "embed_tokens", &[VOCAB, H])?;
        let head = u.bf("", "lm_head", &[VOCAB, H])?;
        // SAFETY: this is the exact workspace size of the linked CUDA ABI.
        let screen = u.keep(alloc(unsafe { oq_screen_size() })?);
        // SAFETY: head has VOCAB x H entries, both buffers live through load.
        check("pack vocabulary", unsafe { oq_pack_head(screen, head) })?;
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
        let positions = alloc(MAX_SLOTS * std::mem::size_of::<i32>())?;
        let mut sessions = Vec::new();
        for _ in 0..slots {
            let s = Session {
                kv: alloc(10 * context * 1184 * 2)?,
                state: alloc(sz)?,
                saved: [alloc(sz)?, alloc(sz)?],
                pos: 0,
                marks: [None; 2],
            };
            sessions.push(s);
        }
        let mut handle = null_mut();
        // SAFETY: handle is a writable pointer and this thread owns the device.
        check("cuBLAS", unsafe { cublasCreate_v2(&mut handle) })?;
        let mut stream = null_mut();
        // All Qwen kernels, cuBLAS and transfers must use the same captureable stream.
        // SAFETY: these handles are owned by this model and destroyed on failure/drop.
        unsafe {
            if let Err(e) = check("stream", oktin_cuda_stream_create_detached(&mut stream)) {
                cublasDestroy_v2(handle);
                return Err(e);
            }
            if let Err(e) = check("cuBLAS stream", cublasSetStream_v2(handle, stream)) {
                oktin_cuda_stream_destroy(stream);
                cublasDestroy_v2(handle);
                return Err(e);
            }
        }
        let mut model = Self {
            _weights: u.keep,
            layers,
            embed,
            head,
            screen,
            lexical,
            final_mix,
            work,
            handle,
            stream,
            positions,
            graph_enabled: std::env::var_os("OKTIN_NO_CUDA_GRAPH").is_none(),
            graphs: Vec::new(),
            graph_disabled: Vec::new(),
            warmed: [[false; 2]; MAX_SLOTS],
            context,
            sessions,
        };
        for i in 0..slots {
            model.reset(i, true)?;
        }
        Ok(model)
    }
    pub fn reset(&mut self, slot: usize, wipe: bool) -> Result<()> {
        let s = self.sessions.get_mut(slot).ok_or("invalid slot")?;
        s.marks = [None; 2];
        s.pos = 0;
        clear(&s.state, self.stream)?;
        if wipe {
            clear(&s.kv, self.stream)?;
            for b in &s.saved {
                clear(b, self.stream)?;
            }
        }
        Ok(())
    }
    pub fn checkpoint(&mut self, slot: usize, bank: usize) -> Result<()> {
        let s = self.sessions.get_mut(slot).ok_or("invalid slot")?;
        copy(
            s.saved.get(bank).ok_or("invalid cache bank")?,
            &s.state,
            self.stream,
        )?;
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
        copy(&s.state, &s.saved[bank], self.stream)?;
        s.pos = end;
        for mark in &mut s.marks {
            if mark.is_some_and(|p| p > end) {
                *mark = None;
            }
        }
        Ok(end)
    }
    fn forward(&self, batch: &Batch, logits: bool) -> Result<()> {
        let a = self.work.as_ptr();
        let h = self.handle;
        let n = batch.count * batch.width;
        // SAFETY: all weights and session pointers are owned by this model. The
        // caller validates the batch and holds its buffers through stream sync.
        unsafe {
            check("embed", oq_embed(a, self.embed, n))?;
            for (i, l) in self.layers.iter().enumerate() {
                if i == 1 {
                    check("lexical", oq_lexical(a, h, self.lexical.as_ptr(), batch))?;
                }
                check("attention mixer", oq_mix(a, h, l.a.as_ptr(), n, 0))?;
                if i % 4 == 3 {
                    check(
                        "QSA",
                        oq_attention(a, h, l.attn.as_ptr(), batch, (i / 4) as i32),
                    )?;
                } else {
                    check(
                        "GDN",
                        oq_delta(a, h, l.attn.as_ptr(), batch, (i - i / 4) as i32),
                    )?;
                }
                check("MLP mixer", oq_mix(a, h, l.b.as_ptr(), n, 0))?;
                check("experts", oq_moe(a, h, l.mlp.as_ptr(), n))?;
            }
            if logits {
                check(
                    "final mixer",
                    oq_mix(a, h, self.final_mix.as_ptr(), batch.count, batch.width),
                )?;
            }
        }
        Ok(())
    }

    fn capture_graph(&self, batch: &Batch, logits: bool) -> Result<(Ptr, Ptr)> {
        // Capture records launches only. State changes occur on the subsequent launch.
        unsafe {
            if let Err(e) = check("begin capture", oktin_cuda_graph_begin_capture(self.stream)) {
                oktin_cuda_graph_abort_capture(self.stream);
                return Err(e);
            }
            if let Err(e) = self.forward(batch, logits) {
                oktin_cuda_graph_abort_capture(self.stream);
                return Err(e);
            }
            let (mut graph, mut exec) = (null_mut(), null_mut());
            if let Err(e) = check(
                "instantiate graph",
                oktin_cuda_graph_end_and_instantiate(self.stream, &mut graph, &mut exec),
            ) {
                oktin_cuda_graph_abort_capture(self.stream);
                return Err(e);
            }
            Ok((graph, exec))
        }
    }

    /// Input is sequence-major. Every row has the same number of new tokens.
    pub fn step(&mut self, slots: &[usize], ids: &[u32], logits: bool) -> Result<Vec<f32>> {
        self.run(slots, ids, logits, None)
    }
    pub fn greedy(&mut self, slots: &[usize], ids: &[u32]) -> Result<Vec<u32>> {
        let mut tokens = [0; MAX_SLOTS];
        self.run(slots, ids, true, Some(&mut tokens))?;
        let tokens = &tokens[..slots.len()];
        if tokens.iter().any(|&id| id as usize >= VOCAB) {
            return Err("nonfinite model output".into());
        }
        Ok(tokens.to_vec())
    }
    fn run(
        &mut self,
        slots: &[usize],
        ids: &[u32],
        logits: bool,
        greedy: Option<&mut [u32; MAX_SLOTS]>,
    ) -> Result<Vec<f32>> {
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
            positions: null_mut(),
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
        let n = ids.len() as i32;
        let graph_eligible =
            self.graph_enabled && width == 1 && batch.starts[..count].iter().all(|&p| p < 2048);
        let mut result = vec![
            0.;
            if logits && greedy.is_none() {
                count * VOCAB
            } else {
                0
            }
        ];
        let mut eager = false;
        // Every input pointer stays live until the unconditional stream synchronization below.
        let dispatched = (|| -> Result<()> {
            unsafe {
                oq_set_stream(self.stream);
                check("stage tokens", oq_stage(a, ids.as_ptr(), n))?;
                let mut exec = null_mut();
                if graph_eligible {
                    check(
                        "stage positions",
                        cudaMemcpyAsync(
                            self.positions.as_ptr(),
                            batch.starts.as_ptr() as Ptr,
                            count * std::mem::size_of::<i32>(),
                            1,
                            self.stream,
                        ),
                    )?;
                    if let Some(graph) = self
                        .graphs
                        .iter()
                        .find(|g| g.slots.as_slice() == slots && g.logits == logits)
                    {
                        exec = graph.exec;
                    } else if self.warmed[count - 1][logits as usize]
                        && !self
                            .graph_disabled
                            .iter()
                            .any(|(s, l)| s.as_slice() == slots && *l == logits)
                    {
                        batch.positions = self.positions.as_ptr();
                        match self.capture_graph(&batch, logits) {
                            Ok((graph, captured)) => {
                                // Graphs contain thousands of nodes. Bound their memory use
                                // when schedulers vary the order of active slots.
                                if self.graphs.len() == 8 {
                                    let old = self.graphs.remove(0);
                                    oktin_cuda_graph_destroy(old.graph, old.exec);
                                }
                                self.graphs.push(DecodeGraph {
                                    slots: slots.to_vec(),
                                    logits,
                                    graph,
                                    exec: captured,
                                });
                                exec = captured;
                            }
                            Err(e) => {
                                eprintln!(
                                    "Qwen4: CUDA graph unavailable for this batch ({e}); using eager execution"
                                );
                                self.graph_disabled.push((slots.to_vec(), logits));
                            }
                        }
                    }
                }
                if exec.is_null() {
                    batch.positions = null_mut();
                    eager = true;
                    self.forward(&batch, logits)?;
                } else {
                    check("graph launch", oktin_cuda_graph_launch(exec, self.stream))?;
                }
                if let Some(tokens) = greedy {
                    check(
                        "greedy head",
                        oq_greedy_head(a, self.screen, self.head, count as i32),
                    )?;
                    check(
                        "greedy selection",
                        oq_argmax(a, count as i32, tokens.as_mut_ptr()),
                    )?;
                } else if logits {
                    check("head", oq_logits(a, self.head, count as i32))?;
                    check(
                        "download logits",
                        oq_download(a, count as i32, result.as_mut_ptr()),
                    )?;
                }
            }
            Ok(())
        })();
        // Also synchronize on error: async transfers borrow input/output buffers, and a
        // partially submitted decode must not outlive this call.
        let synchronized = check("Qwen4 stream", unsafe {
            oktin_cuda_stream_sync(self.stream)
        });
        dispatched?;
        synchronized?;
        if eager && width == 1 {
            self.warmed[count - 1][logits as usize] = true;
        }
        for &id in slots {
            self.sessions[id].pos += width;
        }
        Ok(result)
    }
}
