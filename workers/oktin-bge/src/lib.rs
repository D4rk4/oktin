//! Dense XLM-RoBERTa contracts shared by both CUDA services.
use serde_json::{Value, json};
use std::ops::Range;
pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
pub const H: usize = 1024;
pub const VOCAB: usize = 250002;
pub const DEPTH: usize = 24;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Embed,
    Rank,
}
impl Kind {
    pub fn from_config(c: &Value) -> Result<Self> {
        if c["model_type"] != "xlm-roberta"
            || c["hidden_act"] != "gelu"
            || c["layer_norm_eps"] != 1e-5
        {
            return Err("unsupported XLM-R configuration".into());
        }
        for (k, v) in [
            ("hidden_size", H),
            ("num_hidden_layers", DEPTH),
            ("num_attention_heads", 16),
            ("intermediate_size", 4 * H),
            ("pad_token_id", 1),
            ("max_position_embeddings", 8194),
            ("type_vocab_size", 1),
            ("vocab_size", VOCAB),
        ] {
            if c[k] != v {
                return Err(format!("invalid {k}").into());
            }
        }
        match c["architectures"][0].as_str() {
            Some("XLMRobertaModel") => Ok(Self::Embed),
            Some("XLMRobertaForSequenceClassification") => Ok(Self::Rank),
            _ => Err("expected a dense XLM-R encoder or sequence classifier".into()),
        }
    }
    pub fn model(self) -> &'static str {
        match self {
            Self::Embed => "BAAI/bge-m3",
            Self::Rank => "BAAI/bge-reranker-v2-m3",
        }
    }
    pub fn length(self) -> usize {
        match self {
            Self::Embed => 8192,
            Self::Rank => 1024,
        }
    }
    pub fn limit(self) -> usize {
        match self {
            Self::Embed => 4,
            Self::Rank => 32,
        }
    }
    /// Stable order for the CUDA pointer table. The unused pooler is not loaded.
    pub fn weights(self) -> Vec<(String, Vec<usize>)> {
        let base = if self == Self::Rank { "roberta." } else { "" };
        let mut v = vec![];
        for (key, n) in [("word", VOCAB), ("position", 8194), ("token_type", 1)] {
            v.push((
                format!("{base}embeddings.{key}_embeddings.weight"),
                vec![n, H],
            ));
        }
        let mut add = |name: String, out: usize, input: usize| {
            let shape = if input == 0 {
                vec![out]
            } else {
                vec![out, input]
            };
            v.push((format!("{name}.weight"), shape));
            v.push((format!("{name}.bias"), vec![out]));
        };
        add(format!("{base}embeddings.LayerNorm"), H, 0);
        for i in 0..DEPTH {
            for (key, out, input) in [
                ("attention.self.query", H, H),
                ("attention.self.key", H, H),
                ("attention.self.value", H, H),
                ("attention.output.dense", H, H),
                ("attention.output.LayerNorm", H, 0),
                ("intermediate.dense", 4 * H, H),
                ("output.dense", H, 4 * H),
                ("output.LayerNorm", H, 0),
            ] {
                add(format!("{base}encoder.layer.{i}.{key}"), out, input);
            }
        }
        if self == Self::Rank {
            add("classifier.dense".into(), H, H);
            add("classifier.out_proj".into(), 1, H);
        }
        v
    }
}
/// Pack whole sequences. The attention kernel uses per-row bounds to avoid cross-talk.
pub fn batches(lens: &[usize], limit: usize) -> Result<Vec<Range<usize>>> {
    let mut groups = Vec::new();
    let (mut base, mut used) = (0, 0);
    for (i, &n) in lens.iter().enumerate() {
        if n == 0 || n > limit {
            return Err("invalid token count".into());
        }
        if n > limit - used {
            groups.push(base..i);
            base = i;
            used = 0
        }
        used += n;
    }
    if base < lens.len() {
        groups.push(base..lens.len())
    }
    Ok(groups)
}
pub fn normalize(v: &mut [f32]) -> Result<()> {
    let norm = v.iter().map(|&x| x * x).sum::<f32>().sqrt();
    if !norm.is_finite() || norm <= 0.0 {
        return Err("invalid embedding norm".into());
    }
    for x in v {
        *x /= norm
    }
    Ok(())
}
pub fn score(logit: f32, raw: bool) -> f32 {
    if raw {
        logit
    } else {
        1.0 / (1.0 + (-logit).exp())
    }
}
pub fn rank_response(
    docs: &[&str],
    logits: &[f32],
    raw: bool,
    with_text: bool,
    wrapped: bool,
) -> Result<Value> {
    if docs.len() != logits.len() || logits.iter().any(|x| !x.is_finite()) {
        return Err("invalid logits".into());
    }
    let mut indices: Vec<_> = (0..docs.len()).collect();
    indices.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(b.cmp(&a)));
    let rows: Vec<_> = indices
        .iter()
        .map(|&i| {
            let mut row = json!({"index":i});
            row[if wrapped { "relevance_score" } else { "score" }] = json!(score(logits[i], raw));
            if with_text {
                row["text"] = json!(docs[i])
            }
            row
        })
        .collect();
    Ok(if wrapped {
        json!({"results":rows})
    } else {
        Value::Array(rows)
    })
}
#[cfg(test)]
mod tests;

pub fn texts(input: &Value, limit: usize) -> Result<Vec<&str>> {
    if let Some(s) = input.as_str() {
        return Ok(vec![nonempty(s)?]);
    }
    let list = input.as_array().ok_or("expected text or list of texts")?;
    if list.is_empty() || list.len() > limit {
        return Err("invalid batch size".into());
    }
    list.iter()
        .map(|v| nonempty(v.as_str().ok_or("expected a string")?))
        .collect()
}
pub fn nonempty(s: &str) -> Result<&str> {
    if s.is_empty() {
        Err("empty input".into())
    } else {
        Ok(s)
    }
}
pub fn check_encoding(ids: &[u32], pair: bool) -> Result<()> {
    if ids.len() < 3
        || ids.first() != Some(&0)
        || ids.last() != Some(&2)
        || ids.iter().any(|&i| i as usize >= VOCAB)
    {
        return Err("invalid XLM-R token sequence".into());
    }
    if pair && !ids.windows(2).any(|s| s == [2, 2]) {
        return Err("missing pair separator".into());
    }
    Ok(())
}

pub mod inputs;
