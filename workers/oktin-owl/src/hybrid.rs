//! Single-sequence Qwen3.5-9B decoder. A snapshot can include a short,
//! exactly matched text fragment after the last image embedding.
mod cache;
mod graph;
mod verify;
use super::Tower;
use base64::{Engine, engine::general_purpose::STANDARD};
use oktin_owl::{FrameCache, VisionSpec, prompt, qwen35};
use serde_json::{Value, json};
use std::{path::Path, time::Instant};
use tokenizers::Tokenizer;
use verify::{OutputMode, Verifier};

use oktin_cuda::resident::{DeviceBuf as Buf, DeviceWeight, GpuQ4Quantizer};
use oktin_loader::{AdviceHint, ModelFormatLoader, SafeTensorsLoader, TensorDtype};
use oktin_owl::{
    Result,
    qwen35::{CHUNK, CONTEXT, FF, HIDDEN as H, LAYERS, VOCAB},
};
use std::{cell::RefCell, ffi::c_void, ptr};

const KV: usize = 1024;
const HEADS: usize = 32;
const QKV: usize = 8192;
const MAX_PREFIX: usize = super::MAX_IMAGE_TOKENS + 256;

#[derive(Clone, Copy, Default)]
#[repr(C)]
struct Span {
    pos: i32,
    count: i32,
    first: i32,
    height: i32,
    width: i32,
}
type Raw = *mut c_void;
type F = *mut f32;
unsafe extern "C" {
    fn owl35_loop_supported() -> i32;
    fn owl35_head(weight: Raw, x: F, work: Raw, token: Raw, stream: Raw) -> i32;
    fn owl35_embed(table: Raw, ids: Raw, image: F, x: F, s: Span, stream: Raw) -> i32;
    fn owl35_norm(x: F, residual: F, weight: Raw, out: F, n: i32, stream: Raw) -> i32;
    fn owl35_short_q4(
        weight: Raw,
        scales: Raw,
        x: F,
        out: F,
        m: i32,
        n: i32,
        k: i32,
        stream: Raw,
    ) -> i32;
    fn owl35_attention(
        q: F,
        k: F,
        v: F,
        qn: Raw,
        kn: Raw,
        kc: Raw,
        vc: Raw,
        out: F,
        s: Span,
        live: Raw,
        capacity: i32,
        stream: Raw,
    ) -> i32;
    fn owl35_gdn(
        qkv: F,
        z: F,
        a: F,
        b: F,
        conv: Raw,
        log_a: Raw,
        bias: Raw,
        norm: Raw,
        history: F,
        state: F,
        out: F,
        prepared: F,
        s: Span,
        stream: Raw,
    ) -> i32;
    fn oktin_cuda_memcpy_h2d(dst: Raw, src: *const c_void, bytes: usize) -> i32;
    fn oktin_cuda_memcpy_d2h(dst: Raw, src: *const c_void, bytes: usize) -> i32;
    fn owl35_argmax(scores: *const f32, n: i32, work: Raw, out: Raw, stream: Raw) -> i32;
    fn cudaMemsetAsync(dst: Raw, value: i32, bytes: usize, stream: Raw) -> i32;
    fn owl35_copy(dst: Raw, src: *const c_void, bytes: usize) -> i32;
    fn oktin_swiglu_silu_mul(gate: *const f32, up: *const f32, out: F, n: i32) -> i32;
}

fn check(rc: i32) -> Result<()> {
    if rc != 0 {
        return Err(format!("Qwen3.5 CUDA error {rc}").into());
    }
    Ok(())
}

struct Weights<'a> {
    loader: &'a SafeTensorsLoader,
    quant: GpuQ4Quantizer,
}

impl<'a> Weights<'a> {
    fn read(&self, key: &str, shape: &[usize]) -> Result<&'a [u8]> {
        let entry = self
            .loader
            .tensor_entries()
            .iter()
            .find(|t| t.name == key)
            .ok_or_else(|| format!("missing {key}"))?;
        let data = self.loader.weights_slice(key)?;
        if entry.dtype != TensorDtype::BF16
            || entry.shape != shape
            || data.len() != 2 * shape.iter().product::<usize>()
        {
            return Err(format!("expected BF16 {key} {shape:?}").into());
        }
        Ok(data)
    }
    fn bf(&self, key: &str, shape: &[usize]) -> Result<Buf> {
        let buf = Buf::upload_bytes(self.read(key, shape)?)?;
        let _ = self.loader.advise_tensor(key, AdviceHint::DontNeed);
        Ok(buf)
    }
    fn linear(&mut self, key: &str, n: usize, k: usize) -> Result<Linear> {
        let weight = if n == HEADS || n == VOCAB {
            DeviceWeight::Bf16(self.bf(key, &[n, k])?)
        } else {
            let bytes = self.read(key, &[n, k])?;
            let weight = self
                .quant
                .quantize_bf16_to_device_weight(bytes, n, k, None)?;
            let _ = self.loader.advise_tensor(key, AdviceHint::DontNeed);
            weight
        };
        Ok(Linear { weight, n, k })
    }
}

struct Linear {
    weight: DeviceWeight,
    n: usize,
    k: usize,
}
#[derive(Clone, Copy)]
struct Batch {
    active: usize,
    projection: usize,
    stream: Raw,
    short_q4: bool,
    verify: bool,
}
impl Linear {
    fn run(&self, x: &Buf, out: &Buf, batch: Batch) -> Result<()> {
        let Batch {
            active,
            projection,
            stream,
            short_q4,
            verify,
        } = batch;
        if verify {
            return self.verify_rows(x, out, active, stream);
        }
        let rows = if projection > active && matches!(self.weight, DeviceWeight::Q4 { .. }) {
            active.max(64)
        } else {
            projection
        };
        assert!(active <= rows);
        assert!(rows * self.k * 4 <= x.bytes() && rows * self.n * 4 <= out.bytes());
        // SAFETY: the input/output buffers are distinct CUDA allocations. Matrix shape
        // was checked on upload, K is divisible by 64 and W4A16 is checked at load.
        unsafe {
            if short_q4
                && active < 64
                && rows > 1
                && let DeviceWeight::Q4 { data, scales } = &self.weight
            {
                if rows < 64 {
                    return check(owl35_short_q4(
                        data.as_ptr(),
                        scales.as_ptr(),
                        x.as_f32_ptr(),
                        out.as_f32_ptr(),
                        active as i32,
                        self.n as i32,
                        self.k as i32,
                        stream,
                    ));
                }
                // A fragment of a large prefill must retain BF16 Tensor Core
                // arithmetic. Its existing kernel already masks rows past M.
                use oktin_cuda::mini_blas::{Q4W4a16PrefillArgs, q4_w4a16_prefill_device};
                return check(q4_w4a16_prefill_device(Q4W4a16PrefillArgs {
                    d_weight_q4: data.as_ptr().cast(),
                    d_scales_bf16: scales.as_ptr(),
                    d_x: x.as_f32_ptr(),
                    d_out: out.as_f32_ptr(),
                    m: active,
                    n: self.n,
                    k: self.k,
                    stream,
                }));
            }
            // Padding belongs to scratch only. Keep the same GEMM backend as
            // the unsplit batch without reading uninitialized input rows.
            if rows > active {
                check(cudaMemsetAsync(
                    x.as_ptr().byte_add(active * self.k * 4),
                    0,
                    (rows - active) * self.k * 4,
                    stream,
                ))?;
            }
            let (n, k) = (self.n as i32, self.k as i32);
            check(if rows == 1 {
                self.weight.gemv(x.as_f32_ptr(), out.as_f32_ptr(), n, k)
            } else {
                self.weight.gemm_batch_w4a16_on_stream(
                    x.as_f32_ptr(),
                    out.as_f32_ptr(),
                    rows as i32,
                    n,
                    k,
                    stream,
                )
            })
        }
    }
}

enum Mixer {
    Gdn {
        qkv: Linear,
        z: Linear,
        a: Linear,
        b: Linear,
        conv: Buf,
        log_a: Buf,
        bias: Buf,
        norm: Buf,
        history: Buf,
        state: Buf,
    },
    Attention {
        q: Linear,
        k: Linear,
        v: Linear,
        qn: Buf,
        kn: Buf,
        kc: Buf,
        vc: Buf,
    },
}
struct Layer {
    input: Buf,
    mixer: Mixer,
    output: Linear,
    post: Buf,
    gate: Linear,
    up: Linear,
    down: Linear,
}

impl Layer {
    fn load(w: &mut Weights<'_>, i: usize) -> Result<Self> {
        let prefix = format!("model.layers.{i}");
        let key = |s: &str| format!("{prefix}.{s}.weight");
        let (mixer, projection) = if i % 4 == 3 {
            (
                Mixer::Attention {
                    q: w.linear(&key("self_attn.q_proj"), 2 * H, H)?,
                    k: w.linear(&key("self_attn.k_proj"), KV, H)?,
                    v: w.linear(&key("self_attn.v_proj"), KV, H)?,
                    qn: w.bf(&key("self_attn.q_norm"), &[256])?,
                    kn: w.bf(&key("self_attn.k_norm"), &[256])?,
                    kc: Buf::alloc(CONTEXT * KV * 2)?,
                    vc: Buf::alloc(CONTEXT * KV * 2)?,
                },
                "self_attn.o_proj",
            )
        } else {
            (
                Mixer::Gdn {
                    qkv: w.linear(&key("linear_attn.in_proj_qkv"), QKV, H)?,
                    z: w.linear(&key("linear_attn.in_proj_z"), H, H)?,
                    a: w.linear(&key("linear_attn.in_proj_a"), HEADS, H)?,
                    b: w.linear(&key("linear_attn.in_proj_b"), HEADS, H)?,
                    conv: w.bf(&key("linear_attn.conv1d"), &[QKV, 1, 4])?,
                    log_a: w.bf(&format!("{prefix}.linear_attn.A_log"), &[HEADS])?,
                    bias: w.bf(&format!("{prefix}.linear_attn.dt_bias"), &[HEADS])?,
                    norm: w.bf(&key("linear_attn.norm"), &[128])?,
                    history: Buf::alloc(3 * QKV * 4)?,
                    state: Buf::alloc(HEADS * 128 * 128 * 4)?,
                },
                "linear_attn.out_proj",
            )
        };
        Ok(Self {
            input: w.bf(&key("input_layernorm"), &[H])?,
            mixer,
            output: w.linear(&key(projection), H, H)?,
            post: w.bf(&key("post_attention_layernorm"), &[H])?,
            gate: w.linear(&key("mlp.gate_proj"), FF, H)?,
            up: w.linear(&key("mlp.up_proj"), FF, H)?,
            down: w.linear(&key("mlp.down_proj"), H, FF)?,
        })
    }
}

// Reuse the two FFN-sized buffers for Q/gate and K or QKV and Z.
struct Scratch {
    ids: Buf,
    position: Buf,
    x: Buf,
    norm: Buf,
    residual: Buf,
    left: Buf,
    right: Buf,
    value: Buf,
    beta: Buf,
    mixed: Buf,
    logits: Buf,
    winners: Buf,
    token: Buf,
}
impl Scratch {
    fn new() -> Result<Self> {
        let rows = |width| Buf::alloc(CHUNK * width * 4);
        Ok(Self {
            ids: rows(1)?,
            position: Buf::alloc(size_of::<Span>())?,
            x: rows(H)?,
            norm: rows(FF)?,
            residual: rows(H)?,
            left: rows(FF)?,
            right: rows(FF)?,
            value: rows(KV)?,
            beta: rows(HEADS)?,
            mixed: rows(H)?,
            logits: Buf::alloc(VOCAB * 4)?,
            winners: Buf::alloc(256 * size_of::<u64>())?,
            token: Buf::alloc(size_of::<u32>())?,
        })
    }
}
#[repr(C)]
#[derive(Default)]
struct Generated {
    limit: u32,
    count: u32,
    ids: [u32; 32],
}

struct PointLoop {
    more: Buf,
    output: Buf,
}

impl PointLoop {
    fn new(tok: &Tokenizer) -> Result<Self> {
        let mut more = vec![0u8; VOCAB];
        // A conservative allow-list for continuing on device. It never
        // restricts argmax. All other tokens return to the existing parser.
        for (piece, id) in tok.get_vocab(false) {
            if (id as usize) < VOCAB
                && !piece.is_empty()
                && piece.chars().all(|c| "0123456789[, -ĠĊĉ".contains(c))
            {
                more[id as usize] = 1;
            }
        }
        Ok(Self {
            more: Buf::upload_bytes(&more)?,
            output: Buf::alloc(size_of::<Generated>())?,
        })
    }
}

pub struct Hybrid {
    // Drop graphs before the weights, live state and scratch that they reference.
    graphs: Option<RefCell<graph::Graphs>>,
    point_loop: Option<PointLoop>,
    fused_head: bool,
    short_q4: bool,
    embedding: Buf,
    layers: Vec<Layer>,
    norm: Buf,
    head: Linear,
    scratch: Scratch,
    span: Span,
}

impl Hybrid {
    pub fn load(loader: &SafeTensorsLoader, tok: &Tokenizer) -> Result<Self> {
        if !oktin_cuda::mini_blas::q4_w4a16_is_available() {
            return Err("Qwen3.5 requires CUDA W4A16 kernels (Ampere or newer)".into());
        }
        let mut w = Weights {
            loader,
            quant: GpuQ4Quantizer::new(),
        };
        let embedding = w.bf("model.embed_tokens.weight", &[VOCAB, H])?;
        let head = w.linear("lm_head.weight", VOCAB, H)?;
        let norm = w.bf("model.norm.weight", &[H])?;
        let layers = (0..LAYERS)
            .map(|i| Layer::load(&mut w, i))
            .collect::<Result<Vec<_>>>()?;
        drop(w);
        let graphs =
            (std::env::var("OKTIN_VL_DECODER_GRAPHS").as_deref() != Ok("0")).then(RefCell::default);
        let point_loop = if graphs.is_some()
            && std::env::var("OKTIN_VL_POINT_LOOP").as_deref() != Ok("0")
            && unsafe { owl35_loop_supported() } != 0
        {
            Some(PointLoop::new(tok)?)
        } else {
            None
        };
        Ok(Self {
            graphs,
            point_loop,
            fused_head: std::env::var("OKTIN_VL_FUSED_HEAD").as_deref() != Ok("0"),
            short_q4: std::env::var("OKTIN_VL_SHORT_Q4").as_deref() != Ok("0"),
            embedding,
            layers,
            norm,
            head,
            scratch: Scratch::new()?,
            span: Span::default(),
        })
    }

    fn consume(&mut self, ids: &[u32], plane: F) -> Result<()> {
        if ids.is_empty() {
            return Err("empty prefill".into());
        }
        let mut rest = ids;
        while !rest.is_empty() {
            let (rows, projection) = qwen35::prefill_rows(self.span.pos as usize, rest.len());
            self.forward(
                &rest[..rows],
                plane,
                projection,
                plane.is_null() && rows == rest.len(),
            )?;
            rest = &rest[rows..];
        }
        Ok(())
    }

    pub fn decode(&mut self, token: u32) -> Result<u32> {
        self.forward(&[token], ptr::null_mut(), 1, true)?;
        self.next()
    }

    fn decode_point(&mut self, token: u32, remaining: usize) -> Result<Generated> {
        let p = self.point_loop.as_ref().ok_or("point loop disabled")?;
        let graphs = self.graphs.as_ref().ok_or("graphs disabled")?;
        let t = &self.scratch;
        let mut generated = Generated::default();
        let steps = remaining.min(generated.ids.len());
        let pos = self.span.pos as usize;
        if steps == 0 || pos == 0 || pos + steps > CONTEXT || token as usize >= VOCAB {
            return Err("invalid point loop".into());
        }
        // Reserve attention capacity through the last possible iteration.
        let key = qwen35::GraphKey::for_chunk(pos + steps - 1, 1, 1, false, true)
            .ok_or("invalid graph position")?;
        let s = Span {
            count: 1,
            ..self.span
        };
        generated.limit = steps as u32;
        // SAFETY: all allocations are stable across replays. The WHILE body
        // updates the next id and position, and writes at most 32 entries.
        unsafe {
            check(oktin_cuda_memcpy_h2d(
                t.ids.as_ptr(),
                ptr::from_ref(&token).cast(),
                size_of::<u32>(),
            ))?;
            check(oktin_cuda_memcpy_h2d(
                t.position.as_ptr(),
                ptr::from_ref(&s).cast(),
                size_of::<Span>(),
            ))?;
            check(oktin_cuda_memcpy_h2d(
                p.output.as_ptr(),
                ptr::from_ref(&generated).cast(),
                size_of::<Generated>(),
            ))?;
        }
        graphs.borrow_mut().run(key, Some((t, p)), |stream| {
            self.enqueue(
                s,
                ptr::null_mut(),
                1,
                OutputMode::Last,
                stream,
                key.capacity,
            )
        })?;
        unsafe {
            check(oktin_cuda_memcpy_d2h(
                ptr::from_mut(&mut generated).cast(),
                p.output.as_ptr(),
                size_of::<Generated>(),
            ))?;
        }
        if !(1..=steps).contains(&(generated.count as usize))
            || generated.ids[..generated.count as usize]
                .iter()
                .any(|&v| v as usize >= VOCAB)
        {
            return Err("invalid point loop output".into());
        }
        self.span.pos += generated.count as i32;
        Ok(generated)
    }

    fn forward(&mut self, ids: &[u32], image: F, projection: usize, emit: bool) -> Result<()> {
        let n = ids.len();
        if n == 0
            || !(n..=CHUNK).contains(&projection)
            || self.span.pos as usize + n > CONTEXT
            || ids.iter().any(|&id| id as usize >= VOCAB)
        {
            return Err("invalid Qwen3.5 input".into());
        }
        let s = Span {
            count: n as i32,
            ..self.span
        };
        if image.is_null() && s.pos < s.first + s.height * s.width {
            return Err("missing image plane".into());
        }
        // Host transfers remain outside capture. Replays always read the new
        // tokens and RoPE coordinates, even after a different prefix is restored.
        unsafe {
            check(oktin_cuda_memcpy_h2d(
                self.scratch.ids.as_ptr(),
                ids.as_ptr().cast(),
                std::mem::size_of_val(ids),
            ))?;
        }
        let key =
            qwen35::GraphKey::for_chunk(s.pos as usize, n, projection, !image.is_null(), emit);
        let mode = if emit {
            OutputMode::Last
        } else {
            OutputMode::None
        };
        if let (Some(graphs), Some(key)) = (&self.graphs, key) {
            unsafe {
                check(oktin_cuda_memcpy_h2d(
                    self.scratch.position.as_ptr(),
                    ptr::from_ref(&s).cast(),
                    size_of::<Span>(),
                ))?;
            }
            graphs.borrow_mut().run(key, None, |stream| {
                self.enqueue(s, image, projection, mode, stream, key.capacity)
            })?;
        } else {
            self.enqueue(s, image, projection, mode, ptr::null_mut(), 0)?;
        }
        self.span.pos += s.count;
        Ok(())
    }

    fn enqueue(
        &self,
        s: Span,
        image: F,
        projection: usize,
        mode: OutputMode<'_>,
        stream: Raw,
        capacity: usize,
    ) -> Result<()> {
        let n = s.count as usize;
        let batch = Batch {
            active: n,
            projection,
            stream,
            short_q4: self.short_q4,
            verify: matches!(mode, OutputMode::All(_)),
        };
        let t = &self.scratch;
        let x = t.x.as_f32_ptr();
        let norm = t.norm.as_f32_ptr();
        let mixed = t.mixed.as_f32_ptr();
        let left = t.left.as_f32_ptr();
        let right = t.right.as_f32_ptr();
        let residual = t.residual.as_f32_ptr();
        // SAFETY: the span and token indices are bounded above. Scratch, weights,
        // recurrent state and KV are allocated for the checked 9B dimensions.
        // Recording uses the same stream for native kernels and resident projections.
        unsafe {
            check(owl35_embed(
                self.embedding.as_ptr(),
                t.ids.as_ptr(),
                image,
                x,
                s,
                stream,
            ))?;
            let mut skip = ptr::null_mut();
            for layer in &self.layers {
                check(owl35_norm(
                    x,
                    skip,
                    layer.input.as_ptr(),
                    norm,
                    s.count,
                    stream,
                ))?;
                match &layer.mixer {
                    Mixer::Gdn {
                        qkv,
                        z,
                        a,
                        b,
                        conv,
                        log_a,
                        bias,
                        norm,
                        history,
                        state,
                    } => {
                        qkv.run(&t.norm, &t.left, batch)?;
                        z.run(&t.norm, &t.right, batch)?;
                        a.run(&t.norm, &t.value, batch)?;
                        b.run(&t.norm, &t.beta, batch)?;
                        check(owl35_gdn(
                            left,
                            right,
                            t.value.as_f32_ptr(),
                            t.beta.as_f32_ptr(),
                            conv.as_ptr(),
                            log_a.as_ptr(),
                            bias.as_ptr(),
                            norm.as_ptr(),
                            history.as_f32_ptr(),
                            state.as_f32_ptr(),
                            mixed,
                            // All input projections have consumed norm. The
                            // FF-wide scratch can now hold QKV rows.
                            t.norm.as_f32_ptr(),
                            s,
                            stream,
                        ))?;
                    }
                    Mixer::Attention {
                        q,
                        k,
                        v,
                        qn,
                        kn,
                        kc,
                        vc,
                    } => {
                        q.run(&t.norm, &t.left, batch)?;
                        k.run(&t.norm, &t.right, batch)?;
                        v.run(&t.norm, &t.value, batch)?;
                        check(owl35_attention(
                            left,
                            right,
                            t.value.as_f32_ptr(),
                            qn.as_ptr(),
                            kn.as_ptr(),
                            kc.as_ptr(),
                            vc.as_ptr(),
                            mixed,
                            s,
                            if capacity == 0 {
                                ptr::null_mut()
                            } else {
                                t.position.as_ptr()
                            },
                            capacity as i32,
                            stream,
                        ))?;
                    }
                }
                layer.output.run(&t.mixed, &t.residual, batch)?;
                check(owl35_norm(
                    x,
                    residual,
                    layer.post.as_ptr(),
                    norm,
                    s.count,
                    stream,
                ))?;
                layer.gate.run(&t.norm, &t.left, batch)?;
                layer.up.run(&t.norm, &t.right, batch)?;
                check(oktin_swiglu_silu_mul(left, right, norm, (n * FF) as i32))?;
                layer.down.run(&t.norm, &t.residual, batch)?;
                skip = residual;
            }
            match mode {
                OutputMode::None => return Ok(()),
                OutputMode::All(verifier) => {
                    check(owl35_norm(
                        x,
                        residual,
                        self.norm.as_ptr(),
                        norm,
                        s.count,
                        stream,
                    ))?;
                    return verifier.score(&self.head, &t.norm, n, stream);
                }
                OutputMode::Last => {}
            }
            let last = (n - 1) * H;
            check(owl35_norm(
                x.add(last),
                residual.add(last),
                self.norm.as_ptr(),
                norm,
                1,
                stream,
            ))?;
            if self.fused_head
                && let DeviceWeight::Bf16(weight) = &self.head.weight
            {
                return check(owl35_head(
                    weight.as_ptr(),
                    norm,
                    t.winners.as_ptr(),
                    t.token.as_ptr(),
                    stream,
                ));
            }
            self.head.run(
                &t.norm,
                &t.logits,
                Batch {
                    active: 1,
                    projection: 1,
                    ..batch
                },
            )?;
            check(owl35_argmax(
                t.logits.as_f32_ptr(),
                VOCAB as i32,
                t.winners.as_ptr(),
                t.token.as_ptr(),
                stream,
            ))?;
        }
        Ok(())
    }

    fn stats(&self) -> (usize, usize) {
        self.graphs.as_ref().map_or((0, 0), |g| {
            let g = g.borrow();
            (g.captures, g.replays)
        })
    }

    fn next(&self) -> Result<u32> {
        let t = &self.scratch;
        let mut token = 0u32;
        // SAFETY: all launches (direct or replayed) and this copy use stream 0.
        unsafe {
            check(oktin_cuda_memcpy_d2h(
                ptr::from_mut(&mut token).cast(),
                t.token.as_ptr(),
                size_of::<u32>(),
            ))?;
        }
        if token as usize >= VOCAB {
            return Err("non-finite Qwen3.5 logit".into());
        }
        Ok(token)
    }
}

pub struct Worker {
    pub model_id: String,
    tok: Tokenizer,
    tower: Tower,
    // Drop speculative graphs before the model buffers they reference.
    verifier: Option<Verifier>,
    drafter: Option<oktin_owl::speculate::Drafter>,
    decoder: Hybrid,
    cache: cache::PrefixCache,
}
impl Worker {
    pub fn load(path: &Path, tok: Tokenizer, config: &Value, spec: VisionSpec) -> Result<Self> {
        qwen35::validate(config, &spec)?;
        for (special, id) in [
            ("<|image_pad|>", qwen35::IMAGE),
            ("<|vision_start|>", 248053),
            ("<|vision_end|>", 248054),
            ("<|im_start|>", 248045),
            ("<|im_end|>", 248046),
            ("<|endoftext|>", 248044),
        ] {
            if tok.token_to_id(special) != Some(id) {
                return Err(format!("invalid token {special}").into());
            }
        }
        let loader = SafeTensorsLoader::open_qwen3_5_vl(path)?;
        let tower = Tower::load(&loader, spec)?;
        let decoder = Hybrid::load(&loader, &tok)?;
        let drafter = if std::env::var("OKTIN_VL_POINT_SPEC").as_deref() == Ok("1") {
            oktin_owl::speculate::Drafter::from_tokenizer(&tok)
        } else {
            None
        };
        let model_id = std::env::var("OKTIN_MODEL_ID").unwrap_or_else(|_| "qwen3.5-9b".into());
        eprintln!("Loaded {model_id} with native Qwen3.5-9B hybrid decoder");
        Ok(Self {
            model_id,
            tok,
            tower,
            verifier: None,
            drafter,
            decoder,
            cache: cache::PrefixCache::default(),
        })
    }

    pub fn complete(&mut self, req: &Value) -> Result<Value> {
        let result = self.infer(req);
        if result.is_err() {
            self.cache.clear();
        }
        result
    }

    fn infer(&mut self, req: &Value) -> Result<Value> {
        let start = Instant::now();
        let stats = self.decoder.stats();
        let (before, after, raw) = prompt(req)?;
        let grammar = req["grammar"].as_str().or_else(|| {
            after
                .contains("Output only JSON {\"point_2d\"")
                .then_some("point_2d")
        });
        let point = grammar.is_some_and(|g| g.contains("point_2d"));
        let limit = req["max_tokens"].as_u64().unwrap_or(512).clamp(1, 4096) as usize;
        let mut ids = self.tok.encode(before, false)?.get_ids().to_vec();
        let tail = self.tok.encode(qwen35::prompt_tail(&after, point), false)?;
        let mut replay = None;
        let mut vision_ms = 0.;
        let mut cache_n = 0;
        let enabled = raw.is_some()
            && req["cache_prompt"] != false
            && std::env::var("OKTIN_VL_FRAME_CACHE").as_deref() != Ok("0");
        if enabled {
            // Runner::handle already includes the Edge tenant in the user key.
            self.cache.select_scope(
                req["user"].as_str().unwrap_or_default(),
                req["session_id"].as_str().unwrap_or_default(),
            );
        } else {
            self.cache.clear();
        }
        self.decoder.span = Span::default();
        let mut extension = 0;
        if let Some(raw) = raw {
            let image = STANDARD.decode(raw)?;
            let (_, (h, w)) = Tower::layout(&image, true)?;
            let first = ids.len();
            if first + h * w + tail.len() + limit > CONTEXT {
                return Err("context limit exceeded".into());
            }
            self.decoder.span.first = first as i32;
            self.decoder.span.height = h as i32;
            self.decoder.span.width = w as i32;
            ids.extend(std::iter::repeat_n(qwen35::IMAGE, h * w));
            extension = qwen35::prefix_extension(ids.len(), tail.len(), point);
            ids.extend_from_slice(&tail.get_ids()[..extension]);
            // Include the complete token sequence and the actual image boundary
            // in the key. Image pad IDs alone cannot delimit untrusted input.
            if let Some((slot, _)) = self.cache.lookup(&image, &ids, first) {
                self.cache.restore(slot, &mut self.decoder, ids.len())?;
                cache_n = ids.len();
            } else {
                let time = Instant::now();
                let (_, _, hit) = self.tower.encode(&image, true)?;
                replay = Some(hit);
                vision_ms = time.elapsed().as_secs_f64() * 1000.;
                if self.tower.planes.bytes() < h * w * H * size_of::<f32>() {
                    return Err("invalid image plane".into());
                }
                self.decoder.consume(&ids, self.tower.planes.as_f32_ptr())?;
                if enabled {
                    self.cache.save(image, &ids, (h, w), &self.decoder)?;
                }
            }
        } else if ids.len() + tail.len() + limit > CONTEXT {
            return Err("context limit exceeded".into());
        }
        let suffix = &tail.get_ids()[extension..];
        let count = ids.len() + suffix.len();
        self.decoder.consume(suffix, ptr::null_mut())?;
        let mut next = self.decoder.next()?;
        let prefill_ms = start.elapsed().as_secs_f64() * 1000. - vision_ms;
        let decode = Instant::now();
        let mut answer = Vec::new();
        let mut pending = std::collections::VecDeque::new();
        let mut point_launches = 0usize;
        let draft = if oktin_owl::speculate::enabled(self.drafter.is_some(), point, req) {
            self.drafter
        } else {
            None
        };
        let mut stats_spec = verify::Stats::default();
        let mut finish = "stop";
        let text = loop {
            if qwen35::END.contains(&next) {
                break qwen35::check(grammar, self.tok.decode(&answer, true)?)?;
            }
            answer.push(next);
            if grammar.is_some()
                && let Ok(s) = qwen35::check(grammar, self.tok.decode(&answer, true)?)
            {
                break s;
            }
            if answer.len() >= limit {
                finish = "length";
                break qwen35::check(grammar, self.tok.decode(&answer, true)?)?;
            }
            if point && (self.decoder.point_loop.is_some() || draft.is_some()) {
                if pending.is_empty() {
                    let remaining = limit - answer.len();
                    let proposal = draft
                        .as_ref()
                        .map_or(&[][..], |d| d.propose(&answer, remaining));
                    if !proposal.is_empty() {
                        if self.verifier.is_none() {
                            self.verifier = Some(Verifier::new(&self.decoder)?);
                        }
                        let verifier = self.verifier.as_mut().ok_or("missing point verifier")?;
                        let verified =
                            verifier.run(&mut self.decoder, next, proposal, &mut stats_spec)?;
                        pending.extend(verified);
                    } else if self.decoder.point_loop.is_some() {
                        let stride = draft
                            .as_ref()
                            .map_or(remaining, |d| d.stride(&answer, remaining));
                        let generated = self.decoder.decode_point(next, stride)?;
                        point_launches += 1;
                        pending.extend(generated.ids[..generated.count as usize].iter().copied());
                    } else {
                        pending.push_back(self.decoder.decode(next)?);
                    }
                }
                next = pending.pop_front().ok_or("missing point token")?;
            } else {
                next = self.decoder.decode(next)?;
            }
        };
        let (captures, replays) = self.decoder.stats();
        if draft.is_some() && std::env::var("OKTIN_VL_SPEC_STATS").as_deref() == Ok("1") {
            eprintln!(
                "spec blocks={} proposed={} accepted={} rollbacks={}",
                stats_spec.blocks, stats_spec.proposed, stats_spec.accepted, stats_spec.rollbacks
            );
        }
        let mut reply = json!({
            "id":"chatcmpl-owl","object":"chat.completion","model":self.model_id,
            "choices":[{"index":0,"message":{"role":"assistant","content":text},"finish_reason":finish}],
            "usage":{"prompt_tokens":count,"completion_tokens":answer.len(),"total_tokens":count+answer.len()},
            "timings":{"predicted_ms":decode.elapsed().as_secs_f64()*1000.,"prefill_ms":prefill_ms,
                       "decoder_captures":captures-stats.0,"decoder_replays":replays-stats.1,
                       "short_q4":self.decoder.short_q4,"point_launches":point_launches,"fused_head":self.decoder.fused_head,
                       "vision_ms":vision_ms,"graph_replay":replay,"vision_cached":cache_n>0,"cache_n":cache_n}
        });
        if draft.is_some() {
            reply["timings"]["speculative"] = json!({
                "blocks":stats_spec.blocks,"proposed":stats_spec.proposed,
                "accepted":stats_spec.accepted,"rollbacks":stats_spec.rollbacks
            });
        }
        Ok(reply)
    }
}
