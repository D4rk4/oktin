//! Single-sequence Qwen3.5-9B decoder. All tensor dimensions are checked before
//! GPU upload. No prefix reuse: each request begins at position zero, resetting
//! both the recurrent state and convolution history in the first chunk.
use super::Tower;
use base64::{Engine, engine::general_purpose::STANDARD};
use oktin_owl::{VisionSpec, prompt, qwen35};
use serde_json::{Value, json};
use std::{path::Path, time::Instant};
use tokenizers::Tokenizer;

use oktin_cuda::resident::{DeviceBuf as Buf, DeviceWeight, GpuQ4Quantizer};
use oktin_loader::{AdviceHint, ModelFormatLoader, SafeTensorsLoader, TensorDtype};
use oktin_owl::{
    Result,
    qwen35::{CONTEXT, FF, HIDDEN as H, LAYERS, VOCAB},
};
use std::{ffi::c_void, ptr};

const CHUNK: usize = 512;
const KV: usize = 1024;
const HEADS: usize = 32;
const QKV: usize = 8192;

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
    fn owl35_embed(table: Raw, ids: Raw, image: F, x: F, s: Span) -> i32;
    fn owl35_norm(x: F, residual: F, weight: Raw, out: F, n: i32) -> i32;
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
        s: Span,
    ) -> i32;
    fn oktin_cuda_memcpy_h2d(dst: Raw, src: *const c_void, bytes: usize) -> i32;
    fn oktin_cuda_memcpy_d2h(dst: Raw, src: *const c_void, bytes: usize) -> i32;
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
impl Linear {
    fn run(&self, x: &Buf, out: &Buf, rows: usize) -> Result<()> {
        assert!(rows * self.k * 4 <= x.bytes() && rows * self.n * 4 <= out.bytes());
        // SAFETY: the input/output buffers are distinct CUDA allocations. Matrix shape
        // was checked on upload, K is divisible by 64 and W4A16 is checked at load.
        unsafe {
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
                    ptr::null_mut(),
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
    x: Buf,
    norm: Buf,
    residual: Buf,
    left: Buf,
    right: Buf,
    value: Buf,
    beta: Buf,
    mixed: Buf,
    logits: Buf,
}
impl Scratch {
    fn new() -> Result<Self> {
        let rows = |width| Buf::alloc(CHUNK * width * 4);
        Ok(Self {
            ids: rows(1)?,
            x: rows(H)?,
            norm: rows(FF)?,
            residual: rows(H)?,
            left: rows(FF)?,
            right: rows(FF)?,
            value: rows(KV)?,
            beta: rows(HEADS)?,
            mixed: rows(H)?,
            logits: Buf::alloc(VOCAB * 4)?,
        })
    }
}
pub struct Hybrid {
    embedding: Buf,
    layers: Vec<Layer>,
    norm: Buf,
    head: Linear,
    scratch: Scratch,
    span: Span,
    host_logits: Vec<f32>,
}

impl Hybrid {
    pub fn load(loader: &SafeTensorsLoader) -> Result<Self> {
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
        Ok(Self {
            embedding,
            layers,
            norm,
            head,
            scratch: Scratch::new()?,
            span: Span::default(),
            host_logits: vec![0.; VOCAB],
        })
    }

    pub fn prefill(
        &mut self,
        ids: &[u32],
        image: Option<(usize, usize, usize, &Buf)>,
    ) -> Result<u32> {
        if ids.is_empty() || ids.len() > CONTEXT {
            return Err("invalid context length".into());
        }
        self.span = Span::default();
        let plane = if let Some((first, h, w, buf)) = image {
            if h == 0
                || w == 0
                || h > CONTEXT
                || w > CONTEXT
                || first > ids.len()
                || h * w > ids.len() - first
                || buf.bytes() < h * w * H * 4
            {
                return Err("invalid image span".into());
            }
            self.span.first = first as i32;
            self.span.height = h as i32;
            self.span.width = w as i32;
            buf.as_f32_ptr()
        } else {
            ptr::null_mut()
        };
        for chunk in ids.chunks(CHUNK) {
            self.forward(chunk, plane)?;
        }
        self.next()
    }

    pub fn decode(&mut self, token: u32) -> Result<u32> {
        self.forward(&[token], ptr::null_mut())?;
        self.next()
    }

    fn forward(&mut self, ids: &[u32], image: F) -> Result<()> {
        let n = ids.len();
        if n == 0
            || n > CHUNK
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
        let t = &self.scratch;
        let x = t.x.as_f32_ptr();
        let norm = t.norm.as_f32_ptr();
        let mixed = t.mixed.as_f32_ptr();
        let left = t.left.as_f32_ptr();
        let right = t.right.as_f32_ptr();
        let residual = t.residual.as_f32_ptr();
        // SAFETY: the span and token indices are bounded above. Scratch, weights,
        // recurrent state and KV are allocated for the checked 9B dimensions.
        // This worker runs one sequence, with all decoder operations on stream 0.
        unsafe {
            check(oktin_cuda_memcpy_h2d(
                t.ids.as_ptr(),
                ids.as_ptr().cast(),
                std::mem::size_of_val(ids),
            ))?;
            check(owl35_embed(
                self.embedding.as_ptr(),
                t.ids.as_ptr(),
                image,
                x,
                s,
            ))?;
            let mut skip = ptr::null_mut();
            for layer in &self.layers {
                check(owl35_norm(x, skip, layer.input.as_ptr(), norm, s.count))?;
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
                        qkv.run(&t.norm, &t.left, n)?;
                        z.run(&t.norm, &t.right, n)?;
                        a.run(&t.norm, &t.value, n)?;
                        b.run(&t.norm, &t.beta, n)?;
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
                            s,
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
                        q.run(&t.norm, &t.left, n)?;
                        k.run(&t.norm, &t.right, n)?;
                        v.run(&t.norm, &t.value, n)?;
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
                        ))?;
                    }
                }
                layer.output.run(&t.mixed, &t.residual, n)?;
                check(owl35_norm(x, residual, layer.post.as_ptr(), norm, s.count))?;
                layer.gate.run(&t.norm, &t.left, n)?;
                layer.up.run(&t.norm, &t.right, n)?;
                check(oktin_swiglu_silu_mul(left, right, norm, (n * FF) as i32))?;
                layer.down.run(&t.norm, &t.residual, n)?;
                skip = residual;
            }
            let last = (n - 1) * H;
            check(owl35_norm(
                x.add(last),
                residual.add(last),
                self.norm.as_ptr(),
                norm,
                1,
            ))?;
        }
        self.span.pos += s.count;
        Ok(())
    }

    fn next(&mut self) -> Result<u32> {
        let t = &self.scratch;
        self.head.run(&t.norm, &t.logits, 1)?;
        // SAFETY: both arrays have VOCAB f32 elements, synchronous download.
        unsafe {
            check(oktin_cuda_memcpy_d2h(
                self.host_logits.as_mut_ptr().cast(),
                t.logits.as_ptr(),
                VOCAB * 4,
            ))?;
        }
        let mut best = f32::NEG_INFINITY;
        let mut index = 0;
        for (i, &value) in self.host_logits.iter().enumerate() {
            if !value.is_finite() {
                return Err("non-finite Qwen3.5 logit".into());
            }
            if value > best {
                index = i;
                best = value;
            }
        }
        Ok(index as u32)
    }
}

pub struct Worker {
    pub model_id: String,
    tok: Tokenizer,
    tower: Tower,
    decoder: Hybrid,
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
        let decoder = Hybrid::load(&loader)?;
        let model_id = std::env::var("OKTIN_MODEL_ID").unwrap_or_else(|_| "qwen3.5-9b".into());
        eprintln!("Loaded {model_id} with native Qwen3.5-9B hybrid decoder");
        Ok(Self {
            model_id,
            tok,
            tower,
            decoder,
        })
    }

    pub fn complete(&mut self, req: &Value) -> Result<Value> {
        let start = Instant::now();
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
        let image = if let Some(raw) = raw {
            let time = Instant::now();
            let (h, w, hit) = self.tower.encode(&STANDARD.decode(raw)?, true)?;
            replay = Some(hit);
            vision_ms = time.elapsed().as_secs_f64() * 1000.;
            let first = ids.len();
            ids.extend(std::iter::repeat_n(qwen35::IMAGE, h * w));
            Some((first, h, w, &self.tower.planes))
        } else {
            None
        };
        ids.extend_from_slice(tail.get_ids());
        if ids.len() + limit > CONTEXT {
            return Err("context limit exceeded".into());
        }
        let mut next = self.decoder.prefill(&ids, image)?;
        let prefill_ms = start.elapsed().as_secs_f64() * 1000. - vision_ms;
        let decode = Instant::now();
        let mut answer = Vec::new();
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
            next = self.decoder.decode(next)?;
        };
        Ok(json!({
            "id":"chatcmpl-owl","object":"chat.completion","model":self.model_id,
            "choices":[{"index":0,"message":{"role":"assistant","content":text},"finish_reason":finish}],
            "usage":{"prompt_tokens":ids.len(),"completion_tokens":answer.len(),"total_tokens":ids.len()+answer.len()},
            "timings":{"predicted_ms":decode.elapsed().as_secs_f64()*1000.,"prefill_ms":prefill_ms,
                       "vision_ms":vision_ms,"graph_replay":replay,"vision_cached":false,"cache_n":0}
        }))
    }
}
