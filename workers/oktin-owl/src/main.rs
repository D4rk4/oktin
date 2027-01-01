mod hybrid;
use base64::{Engine, engine::general_purpose::STANDARD};
use oktin_cuda::resident::{DeviceBuf, ResidentCudaEngine, SamplingConfig};
use oktin_ipc::{
    Method, Request,
    worker::{self, Reply},
};
use oktin_loader::{AdviceHint, ModelFormatLoader, SafeTensorsLoader, TensorDtype};
use oktin_owl::{FrameCache, Result, VisionSpec, grid, prompt};
use serde_json::{Value, json};
use std::{ffi::c_void, io::Cursor, path::Path, time::Instant};
use tokenizers::Tokenizer;

const MODEL: &str = "gui-owl-1.5-8b";

#[repr(C)]
struct VisionConfig {
    width: i32,
    ff: i32,
    depth: i32,
    projection: i32,
    taps: [i32; 3],
    flash_from: i32,
}
const MAX_IMAGE_TOKENS: usize = 2304;
unsafe extern "C" {
    fn owl_create(
        session: *mut *mut c_void,
        weights: *const *mut c_void,
        cfg: *const VisionConfig,
        planes: *mut f32,
    ) -> i32;
    fn owl_destroy(session: *mut c_void);
    fn owl_render(
        session: *mut c_void,
        rgb: *const u8,
        w: i32,
        h: i32,
        gh: i32,
        gw: i32,
        hit: *mut i32,
    ) -> i32;
}
struct Tower {
    session: std::ptr::NonNull<c_void>,
    // Captured graphs refer to these allocations until owl_destroy.
    _weights: Vec<DeviceBuf>,
    planes: DeviceBuf,
}
impl Drop for Tower {
    fn drop(&mut self) {
        // SAFETY: this is the unique owner and all device buffers still live.
        unsafe { owl_destroy(self.session.as_ptr()) }
    }
}
impl Tower {
    fn load(loader: &SafeTensorsLoader, spec: VisionSpec) -> Result<Self> {
        let mut weights = Vec::new();
        for (suffix, shape) in spec.weights() {
            let key = format!("model.visual.{suffix}");
            let entry = loader
                .tensor_entries()
                .iter()
                .find(|e| e.name == key)
                .ok_or_else(|| format!("missing {key}"))?;
            if entry.dtype != TensorDtype::BF16 || entry.shape != shape {
                return Err(format!("invalid {key}: {:?} {:?}", entry.shape, entry.dtype).into());
            }
            weights.push(DeviceBuf::upload_bytes(loader.weights_slice(&key)?)?);
            let _ = loader.advise_tensor(&key, AdviceHint::DontNeed);
        }
        let flash_from =
            std::env::var("OKTIN_VL_FLASH_FROM").map_or(Ok(0), |s| s.parse::<usize>())?;
        if flash_from > spec.depth {
            return Err("invalid flash layer".into());
        }
        let cfg = VisionConfig {
            width: spec.width as i32,
            ff: spec.ff as i32,
            depth: spec.depth as i32,
            projection: spec.projection as i32,
            taps: spec.taps.map_or([-1; 3], |taps| taps.map(|i| i as i32)),
            flash_from: flash_from as i32,
        };
        eprintln!(
            "Vision tower D{}, depth {}, fused from layer {}",
            spec.head_dim(),
            spec.depth,
            flash_from
        );
        let planes = DeviceBuf::alloc(
            MAX_IMAGE_TOKENS * spec.projection * spec.planes() * size_of::<f32>(),
        )?;
        let pointers: Vec<_> = weights.iter().map(DeviceBuf::as_ptr).collect();
        let mut raw = std::ptr::null_mut();
        // SAFETY: all checkpoint tensor shapes were validated above. The
        // session copies the pointer table and owns its stream and workspace.
        let rc = unsafe { owl_create(&mut raw, pointers.as_ptr(), &cfg, planes.as_f32_ptr()) };
        if rc != 0 {
            return Err(format!("vision setup CUDA error {rc}").into());
        }
        let session = std::ptr::NonNull::new(raw).ok_or("missing CUDA session")?;
        Ok(Self {
            session,
            _weights: weights,
            planes,
        })
    }
    fn layout(bytes: &[u8], hybrid: bool) -> Result<((u32, u32), (usize, usize))> {
        let reader = image::ImageReader::new(Cursor::new(bytes)).with_guessed_format()?;
        let (width, height) = reader.into_dimensions()?;
        let (h, w) = if hybrid {
            oktin_owl::qwen35::grid(width, height)?
        } else {
            grid(width, height)?
        };
        if h * w > MAX_IMAGE_TOKENS {
            return Err("image grid exceeds workspace".into());
        }
        Ok(((width, height), (h, w)))
    }
    fn encode(&mut self, bytes: &[u8], hybrid: bool) -> Result<(usize, usize, bool)> {
        let ((width, height), (h, w)) = Self::layout(bytes, hybrid)?;
        let rgb = image::load_from_memory(bytes)?.into_rgb8();
        if rgb.dimensions() != (width, height) {
            return Err("unexpected decoded dimensions".into());
        }
        let mut hit = 0;
        // SAFETY: packed RGB8 has width*height*3 bytes. The session synchronizes
        // before returning and never captures the host buffer in a CUDA graph.
        let rc = unsafe {
            owl_render(
                self.session.as_ptr(),
                rgb.as_raw().as_ptr(),
                width as i32,
                height as i32,
                h as i32,
                w as i32,
                &mut hit,
            )
        };
        if rc != 0 {
            return Err(format!("vision CUDA error {rc}").into());
        }
        Ok((h, w, hit != 0))
    }
}
struct Owl {
    model_id: String,
    tok: Tokenizer,
    pieces: Vec<(u32, String)>,
    point_prefix: Vec<u32>,
    tower: Tower,
    decoder: ResidentCudaEngine,
    frames: FrameCache,
    active: Option<usize>,
    cache_enabled: bool,
    graph_hit: Option<bool>,
}
enum Runner {
    Dense(Box<Owl>),
    Hybrid(Box<hybrid::Worker>),
}
impl Runner {
    fn load(root: &Path) -> Result<Self> {
        let tok = Tokenizer::from_file(root.join("tokenizer.json"))?;
        let config: Value = serde_json::from_slice(&std::fs::read(root.join("config.json"))?)?;
        let is_hybrid = config["model_type"] == "qwen3_5";
        let spec = VisionSpec::parse_for(&config["vision_config"], is_hybrid)?;
        let index = root.join("model.safetensors.index.json");
        let path = if index.is_file() {
            index
        } else {
            root.join("model.safetensors")
        };
        if is_hybrid {
            return Ok(Self::Hybrid(Box::new(hybrid::Worker::load(
                &path, tok, &config, spec,
            )?)));
        }
        let loader = SafeTensorsLoader::open_qwen3_vl(&path)?;
        let meta = loader.metadata();
        let rope = &config["text_config"]["rope_scaling"];
        if meta.hidden_size as usize != spec.projection
            || meta.head_dim != Some(128)
            || rope["mrope_interleaved"] != true
            || rope["mrope_section"] != json!([24, 20, 20])
            || tok.token_to_id("<|image_pad|>") != Some(151655)
            || tok.token_to_id("<|im_end|>") != Some(151645)
            || meta.vocab_size <= 151655
        {
            return Err("unsupported Qwen3-VL decoder layout or token IDs".into());
        }
        let revision = std::env::var("OKTIN_OWL_REVISION").ok();
        let cache = oktin_owl::cache_tag(revision.as_deref())?;
        let tower = Tower::load(&loader, spec)?;
        let mut decoder = oktin_daemon::cuda_loader::load_resident_cuda_with_options(
            &loader,
            16384,
            true,
            None,
            oktin_protocol::KvMode::Bf16,
            cache.as_deref(),
        )?;
        if std::env::var("OKTIN_VL_FUSED_FFN").as_deref() != Ok("0") {
            eprintln!(
                "Visual prefill fused FFN: {}",
                decoder.prepare_visual_ffn()?
            );
        }
        decoder.set_sampling(SamplingConfig {
            repeat_penalty: 1.,
            ..Default::default()
        });
        // The Qwen byte-level vocabulary represents spaces as Ġ. Limit the
        // fallback search to tokens from the point grammar's alphabet.
        let mut pieces: Vec<_> = tok
            .get_vocab(false)
            .into_iter()
            .filter(|(s, _)| {
                s.chars()
                    .all(|c| "0123456789point_2dnull{}[],:\"ĠĊĉ ".contains(c))
            })
            .filter_map(|(_, id)| tok.decode(&[id], true).ok().map(|text| (id, text)))
            .collect();
        pieces.sort_unstable_by_key(|(id, _)| *id);
        let mut point_prefix = tok
            .encode(oktin_owl::POINT_START, false)?
            .get_ids()
            .to_vec();
        if std::env::var("OKTIN_VL_POINT_PREFIX").as_deref() == Ok("0")
            || tok.decode(&point_prefix, true)? != oktin_owl::POINT_START
        {
            point_prefix.clear();
        }
        Ok(Self::Dense(Box::new(Owl {
            point_prefix,
            model_id: std::env::var("OKTIN_MODEL_ID").unwrap_or_else(|_| MODEL.into()),
            pieces,
            tok,
            tower,
            decoder,
            frames: FrameCache::default(),
            active: None,
            cache_enabled: false,
            graph_hit: None,
        })))
    }
}
impl Owl {
    fn prefill_image(
        &mut self,
        before: String,
        after: &str,
        raw: &str,
        limit: usize,
        seed: &[u32],
    ) -> Result<(u32, usize, usize, bool, f64)> {
        let visual = Instant::now();
        let image = STANDARD.decode(raw)?;
        let mut ids = self.tok.encode(before, false)?.get_ids().to_vec();
        let first = ids.len();
        let tail = self.tok.encode(after, false)?;
        let cached = self.frames.lookup(&image, &ids);
        let (h, w) = if let Some((_, dims)) = cached {
            dims
        } else {
            let (h, w, hit) = self.tower.encode(&image, false)?;
            self.graph_hit = Some(hit);
            (h, w)
        };
        let vision_ms = visual.elapsed().as_secs_f64() * 1000.;
        let prefix = first + h * w;
        let count = prefix + tail.len();
        let max = self.decoder.cfg.max_seq;
        if count + limit > max {
            return Err("context limit exceeded".into());
        }
        let retain = self.cache_enabled && FrameCache::fits(max, count + limit, prefix);
        let previous = self.active.take();
        if let Some((slot, _)) = cached
            && previous != Some(slot)
        {
            self.decoder
                .copy_bf16_kv(FrameCache::offset(max, slot), 0, prefix)?;
        }
        // A long request may first restore its prefix, then consume the tail.
        if !retain {
            self.frames.clear()
        }
        ids.extend(std::iter::repeat_n(151655, h * w));
        ids.extend_from_slice(tail.get_ids());
        ids.extend_from_slice(seed);
        let reuse = cached.is_some();
        let next = self
            .decoder
            .prefill_qwen3_vl(&ids, first, h, w, &self.tower.planes, reuse)?;
        if retain {
            let slot = if let Some((slot, _)) = cached {
                slot
            } else {
                let slot = self.frames.insert(image, &ids[..first], (h, w));
                self.decoder
                    .copy_bf16_kv(0, FrameCache::offset(max, slot), prefix)?;
                slot
            };
            self.active = Some(slot);
        }
        Ok((
            next,
            count,
            if reuse { prefix } else { 0 },
            reuse,
            vision_ms,
        ))
    }
    fn invalidate(&mut self) {
        self.active = None;
        self.frames.clear();
        self.decoder.clear_kv();
    }
    fn complete(&mut self, req: &Value) -> Result<Value> {
        self.graph_hit = None;
        self.cache_enabled = req["cache_prompt"] != false
            && std::env::var("OKTIN_VL_FRAME_CACHE").as_deref() != Ok("0");
        if !self.cache_enabled || self.decoder.k_caches.len() != self.decoder.layers.len() {
            self.invalidate()
        }
        self.frames.select_scope(
            req["user"].as_str().unwrap_or_default(),
            req["session_id"].as_str().unwrap_or_default(),
        );
        let (before, after, raw) = prompt(req)?;
        let start = Instant::now();
        let limit = req["max_tokens"].as_u64().unwrap_or(512).clamp(1, 4096) as usize;

        let stats = self.decoder.visual_graph_stats();
        let mut forced = 0;
        let (answer, prompt_tokens, completion_tokens, cache_n, cached, end, ms, vision_ms) =
            if let Some(raw) = raw {
                let grammar = req["grammar"].as_str().or_else(|| {
                    after
                        .contains("Output only JSON {\"point_2d\"")
                        .then_some("point_2d")
                });
                let seed = oktin_owl::point_seed(grammar, limit, &self.point_prefix).to_vec();
                forced = seed.len();
                let (next, count, cache_n, cached, vision_ms) =
                    self.prefill_image(before, &after, raw, limit, &seed)?;
                let (text, generated, end, ms) =
                    self.decode_image(grammar, seed, limit, next, count)?;
                (text, count, generated, cache_n, cached, end, ms, vision_ms)
            } else {
                self.invalidate();
                let tokens = self.tok.encode(after, false)?;
                if tokens.len() + limit > self.decoder.cfg.max_seq {
                    return Err("context limit exceeded".into());
                }
                let mut decode = None;
                let mut answer = Vec::new();
                self.decoder
                    .generate_stream(tokens.get_ids(), limit, Some(151645), |id| {
                        decode.get_or_insert_with(Instant::now);
                        if id == 151643 {
                            return false;
                        }
                        answer.push(id);
                        true
                    })?;
                let end = if answer.len() == limit {
                    "length"
                } else {
                    "stop"
                };
                (
                    self.tok.decode(&answer, true)?,
                    tokens.len(),
                    answer.len(),
                    0,
                    false,
                    end,
                    decode.map_or(0., |t| t.elapsed().as_secs_f64() * 1000.),
                    0.,
                )
            };
        let (captures, replays) = self.decoder.visual_graph_stats();
        let prefill_ms = start.elapsed().as_secs_f64() * 1000. - ms - vision_ms;
        Ok(json!({
            "id":"chatcmpl-owl","object":"chat.completion","model":self.model_id,
            "choices":[{"index":0,"message":{"role":"assistant","content":answer},"finish_reason":end}],
            "usage":{"prompt_tokens":prompt_tokens,"completion_tokens":completion_tokens,"total_tokens":prompt_tokens+completion_tokens},
            "timings":{"prefill_captures":captures-stats.0,"prefill_replays":replays-stats.1,"seed_tokens":forced,"predicted_ms":ms,"prefill_ms":prefill_ms,"vision_ms":vision_ms,"graph_replay":self.graph_hit,"vision_cached":cached,"cache_n":cache_n}
        }))
    }
    fn decode_image(
        &mut self,
        grammar: Option<&str>,
        mut answer: Vec<u32>,
        limit: usize,
        mut next: u32,
        count: usize,
    ) -> Result<(String, usize, &'static str, f64)> {
        let decode = Instant::now();
        let mut checked = None;
        let point = grammar.is_some_and(|g| g.contains("point_2d"));
        while answer.len() < limit {
            if point {
                let prefix = self.tok.decode(&answer, true)?;
                let candidate = self.tok.decode(&[next], true)?;
                if candidate.is_empty()
                    || oktin_owl::point_status(&format!("{prefix}{candidate}"))
                        == oktin_owl::PointStatus::Invalid
                {
                    next = oktin_owl::best_point_token(
                        &prefix,
                        &self.pieces,
                        &self.decoder.last_logits()?,
                    )
                    .ok_or("no legal point continuation")?;
                }
            }
            if [151643, 151645].contains(&next) {
                break;
            }
            answer.push(next);
            if grammar.is_some() {
                let partial = self.tok.decode(&answer, true)?;
                if let Ok(s) = oktin_owl::checked_text(grammar, partial) {
                    checked = Some(s);
                    break;
                }
            }
            if answer.len() < limit {
                next = self.decoder.forward_token(next, count + answer.len() - 1)?;
            }
        }
        let end = if checked.is_none() && answer.len() == limit {
            "length"
        } else {
            "stop"
        };
        let text = match checked {
            Some(s) => s,
            None => oktin_owl::checked_text(grammar, self.tok.decode(&answer, true)?)?,
        };
        let ms = decode.elapsed().as_secs_f64() * 1000.;
        Ok((text, answer.len(), end, ms))
    }
}
impl Runner {
    fn handle(&mut self, r: Request) -> Result<Value> {
        match r.method {
            Method::Ping => Ok(json!({"status":"ok","engine":"oktin-owl","service":"oktin-edge"})),
            Method::ModelsList => {
                let id = match self {
                    Self::Dense(w) => &w.model_id,
                    Self::Hybrid(w) => &w.model_id,
                };
                Ok(json!({"object":"list","data":[{"id":id,"object":"model"}]}))
            }
            Method::InferStream => {
                let mut req: Value =
                    serde_json::from_str(r.prompt.as_deref().ok_or("missing input")?)?;
                if !req.is_object() || req["stream"] == true {
                    return Err("non-streaming chat object required".into());
                }
                // Scope visual KV reuse to the authenticated tenant as well as the caller.
                req["user"] =
                    Value::String(serde_json::to_string(&(r.system, req["user"].as_str()))?);
                match self {
                    Self::Dense(w) => {
                        let result = w.complete(&req);
                        if result.is_err() {
                            w.invalidate()
                        }
                        result
                    }
                    Self::Hybrid(w) => w.complete(&req),
                }
            }
            _ => Err("unsupported method".into()),
        }
    }
}

fn main() -> Result<()> {
    let dir = std::env::var_os("OKTIN_MODEL_DIR").unwrap_or_else(|| "/models".into());
    let mut owl = Runner::load(Path::new(&dir))?;
    worker::serve(|req| {
        if !matches!(
            req.method,
            Method::Ping | Method::ModelsList | Method::InferStream
        ) {
            return Reply::unsupported();
        }
        match owl.handle(req) {
            Ok(v) => Reply::json(200, v.to_string()).usage(
                v["usage"]["prompt_tokens"].as_u64().unwrap_or(0),
                v["timings"]["cache_n"].as_u64().unwrap_or(0),
                v["usage"]["completion_tokens"].as_u64().unwrap_or(0),
            ),
            Err(_) => Reply::json(
                400,
                r#"{"error":{"message":"invalid request or inference failed"}}"#,
            ),
        }
    })?;
    Ok(())
}
