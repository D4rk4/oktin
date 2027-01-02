//! Read-only ModelOpt shards for Qwen4 35B-A3B. The mixed FP8, U8, I64 and
//! BF16 layout cannot be represented as a single standard dense tensor type.
use crate::json_min::{JsonValue, parse_json};
use memmap2::{Mmap, MmapOptions};
use std::collections::{BTreeSet, HashMap};
use std::fs::{self, File};
use std::path::Path;

pub fn matches(path: &Path) -> bool {
    fs::read_to_string(path.join("config.json"))
        .ok()
        .and_then(|s| parse_json(&s).ok())
        .is_some_and(|j| {
            j.as_object()
                .and_then(|v| v.get("model_type"))
                .and_then(JsonValue::as_str)
                == Some("qwen4_moe")
        })
}

fn validate(cfg: &JsonValue) -> Result<(), String> {
    let c = cfg
        .as_object()
        .and_then(|v| v.get("text_config"))
        .and_then(JsonValue::as_object)
        .ok_or("missing Qwen4 text_config")?;
    for (name, value) in [
        ("hidden_size", 2048),
        ("num_hidden_layers", 40),
        ("num_attention_heads", 16),
        ("num_key_value_heads", 2),
        ("head_dim", 256),
        ("linear_num_key_heads", 16),
        ("linear_num_value_heads", 32),
        ("linear_key_head_dim", 128),
        ("linear_value_head_dim", 128),
        ("indexer_compress_ratio", 4),
        ("indexer_head_dim", 128),
        ("indexer_n_heads", 4),
        ("indexer_budget", 2048),
        ("num_experts", 256),
        ("num_experts_per_tok", 8),
        ("moe_intermediate_size", 512),
        ("hc_count", 4),
        ("hc_lowrank", 256),
        ("ngram_size", 3),
        ("heads_per_ngram", 8),
        ("split_ngram_parts", 128),
        ("vocab_size", 248320),
    ] {
        if c.get(name).and_then(JsonValue::as_f64) != Some(value as f64) {
            return Err(format!("unsupported Qwen4 {name}"));
        }
    }
    let kinds = c
        .get("layer_types")
        .and_then(JsonValue::as_array)
        .ok_or("missing layer_types")?;
    if kinds.len() != 40
        || kinds.iter().enumerate().any(|(i, k)| {
            k.as_str()
                != Some(if i % 4 == 3 {
                    "full_attention"
                } else {
                    "linear_attention"
                })
        })
        || c.get("ple_layer_ids").and_then(JsonValue::as_array) != Some(&[JsonValue::Number(2.)])
        || c.get("rope_parameters")
            .and_then(JsonValue::as_object)
            .and_then(|r| r.get("rope_theta"))
            .and_then(JsonValue::as_f64)
            != Some(1e7)
        || c.get("rms_norm_eps").and_then(JsonValue::as_f64) != Some(1e-6)
        || c.get("output_gate_type").and_then(JsonValue::as_str) != Some("sigmoid")
    {
        return Err("unsupported Qwen4 layer or rotary layout".into());
    }
    Ok(())
}

struct Span {
    file: usize,
    start: usize,
    end: usize,
    kind: String,
    dims: Vec<usize>,
}
pub struct Checkpoint {
    files: Vec<Mmap>,
    tensors: HashMap<String, Span>,
}
fn integer(v: &JsonValue) -> Result<usize, String> {
    v.as_f64()
        .filter(|n| n.is_finite() && *n >= 0. && n.fract() == 0. && *n < usize::MAX as f64)
        .map(|x| x as usize)
        .ok_or_else(|| "invalid SafeTensors integer".into())
}
impl Checkpoint {
    pub fn open(path: &Path) -> Result<Self, String> {
        let read = |name: &str| {
            parse_json(&fs::read_to_string(path.join(name)).map_err(|e| format!("{name}: {e}"))?)
        };
        validate(&read("config.json")?)?;
        let index = read("model.safetensors.index.json")?;
        let map = index
            .as_object()
            .and_then(|v| v.get("weight_map"))
            .and_then(JsonValue::as_object)
            .ok_or("missing weight_map")?;
        let files = map
            .values()
            .map(|v| v.as_str().ok_or("invalid shard name"))
            .collect::<Result<BTreeSet<_>, _>>()?;
        if files.is_empty() || files.len() > 512 {
            return Err("invalid shard count".into());
        }
        let mut result = Self {
            files: Vec::new(),
            tensors: HashMap::new(),
        };
        for name in files {
            if !name.ends_with(".safetensors") || name.contains(['/', '\\', ':']) {
                return Err("invalid shard path".into());
            }
            let file = File::open(path.join(name)).map_err(|e| format!("{name}: {e}"))?;
            // SAFETY: as for the standard loader, the user supplies an immutable checkpoint.
            // Maps are read-only and dropped after the synchronous device uploads.
            let bytes = unsafe { MmapOptions::new().map(&file) }.map_err(|e| e.to_string())?;
            let n =
                u64::from_le_bytes(bytes.get(..8).ok_or("truncated shard")?.try_into().unwrap());
            if n > 100_000_000 {
                return Err("SafeTensors header too large".into());
            }
            let base = 8 + n as usize;
            let header = parse_json(
                std::str::from_utf8(bytes.get(8..base).ok_or("incomplete header")?)
                    .map_err(|e| e.to_string())?,
            )?;
            for (key, t) in header.as_object().ok_or("invalid header")? {
                if key == "__metadata__" {
                    continue;
                }
                if map.get(key).and_then(JsonValue::as_str) != Some(name) {
                    return Err(format!("wrong shard for {key}"));
                }
                let t = t.as_object().ok_or("invalid tensor")?;
                let [lo, hi] = t
                    .get("data_offsets")
                    .and_then(JsonValue::as_array)
                    .ok_or("missing offsets")?
                else {
                    return Err("invalid offset pair".into());
                };
                let start = integer(lo)?.checked_add(base).ok_or("offset overflow")?;
                let end = integer(hi)?.checked_add(base).ok_or("offset overflow")?;
                if start > end || end > bytes.len() {
                    return Err(format!("invalid range for {key}"));
                }
                let kind = t
                    .get("dtype")
                    .and_then(JsonValue::as_str)
                    .ok_or("missing dtype")?
                    .to_owned();
                let dims = t
                    .get("shape")
                    .and_then(JsonValue::as_array)
                    .ok_or("missing shape")?
                    .iter()
                    .map(integer)
                    .collect::<Result<_, _>>()?;
                result.tensors.insert(
                    key.clone(),
                    Span {
                        file: result.files.len(),
                        start,
                        end,
                        kind,
                        dims,
                    },
                );
            }
            result.files.push(bytes);
        }
        Ok(result)
    }
    pub fn tensor(&self, name: &str, dtype: &str, shape: &[usize]) -> Result<&[u8], String> {
        let span = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor {name}"))?;
        if span.kind != dtype || span.dims != shape {
            return Err(format!(
                "{name}: expected {shape:?} {dtype}, got {:?} {}",
                span.dims, span.kind
            ));
        }
        Ok(&self.files[span.file][span.start..span.end])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_invalid_tensor_indices() {
        for n in [-1., 0.5, f64::INFINITY, f64::NAN, usize::MAX as f64] {
            assert!(integer(&JsonValue::Number(n)).is_err());
        }
        assert_eq!(integer(&JsonValue::Number(0.)).unwrap(), 0);
    }
    #[test]
    fn rejects_other_geometries_before_mapping_weights() {
        let config = parse_json(r#"{"text_config":{"hidden_size":4096}}"#).unwrap();
        assert_eq!(
            validate(&config).unwrap_err(),
            "unsupported Qwen4 hidden_size"
        );
    }
}
