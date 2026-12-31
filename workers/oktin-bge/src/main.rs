mod gpu;
use base64::{Engine, engine::general_purpose::STANDARD};
use oktin_bge::{
    H, Kind, Result, inputs::Inputs, nonempty, normalize, rank_response, score, texts,
};
use oktin_ipc::{
    Method, Request,
    worker::{self, Reply},
};
use serde_json::{Value, json};
use std::path::Path;
struct Service {
    kind: Kind,
    inputs: Inputs,
    gpu: gpu::Encoder,
}
struct Output {
    body: Vec<u8>,
    tokens: usize,
}
fn out(data: Value, tokens: usize) -> Result<Output> {
    Ok(Output {
        body: serde_json::to_vec(&data)?,
        tokens,
    })
}
fn dimensions(req: &Value) -> Result<usize> {
    if req["dimensions"].is_null() {
        return Ok(H);
    }
    let n = req["dimensions"].as_u64().ok_or("invalid dimensions")? as usize;
    if !(1..=H).contains(&n) {
        return Err("invalid dimensions".into());
    }
    Ok(n)
}
fn vectors(data: &mut [f32], dim: usize, unit: bool) -> Result<Vec<&[f32]>> {
    data.as_chunks_mut::<H>()
        .0
        .iter_mut()
        .map(|row| {
            let v = &mut row[..dim];
            if unit {
                normalize(v)?
            }
            Ok(&*v)
        })
        .collect()
}
fn flag(req: &Value, name: &str, default: bool) -> Result<bool> {
    match req.get(name) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Bool(v)) => Ok(*v),
        _ => Err("expected boolean option".into()),
    }
}
fn encoded(v: &[f32], base64: bool) -> Value {
    if base64 {
        let bytes: Vec<_> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        Value::String(STANDARD.encode(bytes))
    } else {
        json!(v)
    }
}
impl Service {
    fn load(root: &Path) -> Result<Self> {
        let cfg: Value = serde_json::from_slice(&std::fs::read(root.join("config.json"))?)?;
        let kind = Kind::from_config(&cfg)?;
        let inputs = Inputs::load(root, kind)?;
        let gpu = gpu::Encoder::load(root, kind)?;
        let mut service = Self { kind, inputs, gpu };
        let warmup = if kind == Kind::Embed {
            json!({"input":["first text","second text"]})
        } else {
            json!({"query":"green","texts":["green","blue"]})
        };
        let path = if kind == Kind::Embed {
            "embed"
        } else {
            "rerank"
        };
        service.route(path, &warmup)?;
        Ok(service)
    }
    fn embed(&mut self, operation: &str, req: &Value) -> Result<Output> {
        let openai = operation == "embed";
        let all = operation == "embed.all";
        let input = if openai {
            &req["input"]
        } else {
            &req["inputs"]
        };
        let tokens = self.inputs.embeddings(input)?;
        let count = tokens.iter().map(Vec::len).sum();
        let dim = dimensions(req)?;
        let unit = flag(req, "normalize", !all)?;
        let b64 = match req["encoding_format"].as_str().unwrap_or("float") {
            "float" => false,
            "base64" => true,
            _ => return Err("unsupported encoding".into()),
        };
        let mut data = self.gpu.run(&tokens, all)?;
        let rows = vectors(&mut data, dim, unit)?;
        if all {
            let mut start = 0;
            let mut groups = Vec::new();
            for seq in &tokens {
                groups.push(&rows[start..start + seq.len()]);
                start += seq.len();
            }
            return Ok(Output {
                body: serde_json::to_vec(&groups)?,
                tokens: count,
            });
        }
        if !openai {
            return Ok(Output {
                body: serde_json::to_vec(&rows)?,
                tokens: count,
            });
        }
        let list: Vec<_> = rows
            .iter()
            .enumerate()
            .map(|(i, row)| json!({"object":"embedding","index":i,"embedding":encoded(row,b64)}))
            .collect();
        out(
            json!({"object":"list","model":self.kind.model(),"data":list,"usage":{"prompt_tokens":count,"total_tokens":count}}),
            count,
        )
    }
    fn similarity(&mut self, req: &Value) -> Result<Output> {
        let source = req["inputs"]["source_sentence"]
            .as_str()
            .ok_or("source_sentence required")?;
        let docs = texts(&req["inputs"]["sentences"], self.kind.limit())?;
        let query = self.inputs.encode(source, None)?;
        let mut q = self.gpu.run(std::slice::from_ref(&query), false)?;
        normalize(&mut q)?;
        let ids: Vec<_> = docs
            .iter()
            .map(|d| self.inputs.encode(d, None))
            .collect::<Result<_>>()?;
        let mut data = self.gpu.run(&ids, false)?;
        let rows = vectors(&mut data, H, true)?;
        let vals: Vec<f32> = rows
            .iter()
            .map(|row| row.iter().zip(&q).map(|(x, y)| x * y).sum())
            .collect();
        out(
            json!(vals),
            query.len() + ids.iter().map(Vec::len).sum::<usize>(),
        )
    }
    fn rank(&mut self, operation: &str, req: &Value) -> Result<Output> {
        let q = nonempty(req["query"].as_str().ok_or("query required")?)?;
        let wrapped = operation == "rerank.documents" || req.get("texts").is_none();
        let docs = texts(
            if wrapped {
                &req["documents"]
            } else {
                &req["texts"]
            },
            self.kind.limit(),
        )?;
        let ids: Vec<_> = docs
            .iter()
            .map(|s| self.inputs.encode(q, Some(s)))
            .collect::<Result<_>>()?;
        let v = self.gpu.run(&ids, false)?;
        let mut result = rank_response(
            &docs,
            &v,
            flag(req, "raw_scores", false)?,
            flag(req, "return_text", false)?,
            wrapped,
        )?;
        if wrapped
            && let Some(n) = req["top_n"].as_u64()
            && let Some(list) = result["results"].as_array_mut()
        {
            list.truncate(n as usize)
        }
        out(result, ids.iter().map(Vec::len).sum())
    }
    fn predict(&mut self, req: &Value) -> Result<Output> {
        let inputs = &req["inputs"];
        let batch = inputs
            .as_array()
            .is_some_and(|x| x.first().is_some_and(Value::is_array));
        let enc = |item: &Value| -> Result<Vec<u32>> {
            let parts = texts(item, 2)?;
            self.inputs.encode(parts[0], parts.get(1).copied())
        };
        let seqs = if batch {
            let rows = inputs.as_array().ok_or("pairs required")?;
            if rows.len() > self.kind.limit() {
                return Err("too many pairs".into());
            }
            rows.iter().map(enc).collect::<Result<Vec<_>>>()?
        } else {
            vec![enc(inputs)?]
        };
        let raw = flag(req, "raw_scores", false)?;
        let rows = self
            .gpu
            .run(&seqs, false)?
            .into_iter()
            .map(|v| json!([{"label":"LABEL_0","score":score(v,raw)}]))
            .collect::<Vec<_>>();
        out(
            if batch {
                Value::Array(rows)
            } else {
                rows[0].clone()
            },
            seqs.iter().map(Vec::len).sum(),
        )
    }
    fn route(&mut self, operation: &str, req: &Value) -> Result<Output> {
        self.inputs.configure(if operation == "similarity" {
            &req["parameters"]
        } else {
            req
        })?;
        match (self.kind, operation) {
            (_, "tokenize") => out(self.inputs.tokenize(req)?, 0),
            (_, "detokenize") => out(self.inputs.decode(req)?, 0),
            (Kind::Embed, "embed.dense" | "embed" | "embed.all") => self.embed(operation, req),
            (Kind::Embed, "similarity") => self.similarity(req),
            (Kind::Rank, "rerank" | "rerank.documents") => self.rank(operation, req),
            (Kind::Rank, "predict") => self.predict(req),
            _ => Err("unsupported task".into()),
        }
    }
    fn info(&self) -> Value {
        let model_type = match self.kind {
            Kind::Embed => json!({"embedding":{"pooling":"cls"}}),
            Kind::Rank => json!({"reranker":{"id2label":{"0":"LABEL_0"},"label2id":{"LABEL_0":0}}}),
        };
        json!({"engine":"oktin-bge","version":env!("CARGO_PKG_VERSION"),"model_id":self.kind.model(),
    "model_type":model_type,"model_dtype":"float16","served_model_name":self.kind.model(),
    "max_input_length":self.kind.length(),"max_batch_tokens":self.kind.length(),
    "max_client_batch_size":self.kind.limit(),"auto_truncate":true})
    }
    fn handle(&mut self, req: Request) -> Reply {
        match req.method {
            Method::Ping => {
                return Reply::json(
                    200,
                    r#"{"status":"ok","service":"oktin-edge","engine":"oktin-bge"}"#,
                );
            }
            Method::ModelsList => {
                return Reply::json(
                    200,
                    json!({"object":"list","data":[{"object":"model","id":self.kind.model()}]})
                        .to_string(),
                );
            }
            _ if req.method.as_str() == "info" => return Reply::json(200, self.info().to_string()),
            Method::Point | Method::InferStream => return Reply::unsupported(),
            _ => {}
        }
        let Ok(body) = serde_json::from_str::<Value>(req.prompt.as_deref().unwrap_or_default())
        else {
            return Reply::json(400, r#"{"error":"invalid JSON","error_type":"Request"}"#);
        };
        match self.route(req.method.as_str(), &body) {
            Ok(row) => Reply::json(200, row.body).usage(row.tokens as u64, 0, 0),
            Err(e) => {
                let reason = e.to_string();
                let (status, error) = if reason.starts_with("CUDA")
                    || reason.contains("non-finite")
                    || reason == "invalid embedding norm"
                {
                    (503, "inference unavailable")
                } else if reason == "unsupported task" {
                    (424, "unsupported task for this model")
                } else {
                    (400, "invalid input, truncation or batch size")
                };
                Reply::json(
                    status,
                    json!({"error":error,"error_type":"Request"}).to_string(),
                )
            }
        }
    }
}

fn main() -> Result<()> {
    let mut service = Service::load(Path::new("/models"))?;
    worker::serve(|req| service.handle(req))?;
    Ok(())
}
