use crate::{Kind, Result, VOCAB, check_encoding, nonempty, texts};
use serde_json::{Value, json};
use std::path::Path;
use tokenizers::{Tokenizer, TruncationDirection, TruncationParams};
pub struct Inputs {
    tokenizer: Tokenizer,
    kind: Kind,
}
impl Inputs {
    pub fn load(root: &Path, kind: Kind) -> Result<Self> {
        let mut tokenizer = Tokenizer::from_file(root.join("tokenizer.json"))?;
        tokenizer.with_padding(None).with_truncation(None)?;
        if tokenizer.token_to_id("<s>") != Some(0)
            || tokenizer.token_to_id("</s>") != Some(2)
            || tokenizer.get_vocab_size(true) != VOCAB
        {
            return Err("wrong XLM-R tokenizer".into());
        }
        let inputs = Self { tokenizer, kind };
        inputs.encode("hello", None)?;
        inputs.encode("a", Some("b"))?;
        Ok(inputs)
    }
    pub fn configure(&mut self, req: &Value) -> Result<()> {
        if !req["prompt_name"].is_null() {
            return Err("no configured prompts".into());
        }
        let direction = match req["truncation_direction"].as_str().unwrap_or("Right") {
            "Right" | "right" => TruncationDirection::Right,
            "Left" | "left" => TruncationDirection::Left,
            _ => return Err("invalid truncation direction".into()),
        };
        let truncate = req
            .get("truncate")
            .map_or(Ok(true), |v| v.as_bool().ok_or("truncate must be boolean"))?;
        self.tokenizer
            .with_truncation(truncate.then_some(TruncationParams {
                max_length: self.kind.length(),
                direction,
                ..Default::default()
            }))?;
        Ok(())
    }
    pub fn encode(&self, text: &str, other: Option<&str>) -> Result<Vec<u32>> {
        nonempty(text)?;
        let tokens = match other {
            Some(second) => self
                .tokenizer
                .encode_fast((text, nonempty(second)?), true)?,
            None => self.tokenizer.encode_fast(text, true)?,
        };
        let ids = tokens.get_ids();
        check_encoding(ids, other.is_some())?;
        if ids.len() > self.kind.length() {
            return Err("input too long".into());
        }
        Ok(ids.to_vec())
    }
    pub fn embeddings(&self, input: &Value) -> Result<Vec<Vec<u32>>> {
        if let Some(items) = input.as_array()
            && items.first().is_some_and(|s| s.is_number() || s.is_array())
        {
            return token_arrays(input, self.kind.limit())?
                .into_iter()
                .map(|seq| {
                    if seq.len() > self.kind.length() {
                        return Err("too many token IDs".into());
                    }
                    Ok(seq)
                })
                .collect();
        }
        texts(input, self.kind.limit())?
            .iter()
            .map(|s| self.encode(s, None))
            .collect()
    }
    pub fn tokenize(&mut self, req: &Value) -> Result<Value> {
        self.tokenizer.with_truncation(None)?;
        let add = req["add_special_tokens"].as_bool().unwrap_or(true);
        let mut result = Vec::new();
        for s in texts(&req["inputs"], self.kind.limit())? {
            let en = self.tokenizer.encode(s, add)?;
            let mut entries = Vec::new();
            for (i, &id) in en.get_ids().iter().enumerate() {
                let special = en.get_special_tokens_mask()[i] != 0;
                let (a, b) = en.get_offsets()[i];
                let text = if special {
                    &en.get_tokens()[i]
                } else {
                    s.get(a..b).ok_or("invalid offset")?
                };
                entries.push(json!({"id":id,"text":text,"special":special,"start":(!special).then_some(a),"stop":(!special).then_some(b)}));
            }
            result.push(entries);
        }
        Ok(json!(result))
    }
    pub fn decode(&self, req: &Value) -> Result<Value> {
        let skip = req["skip_special_tokens"].as_bool().unwrap_or(true);
        let mut out = vec![];
        for seq in token_arrays(&req["ids"], self.kind.limit())? {
            out.push(self.tokenizer.decode(&seq, skip)?)
        }
        Ok(json!(out))
    }
}

pub fn token_arrays(v: &Value, max: usize) -> Result<Vec<Vec<u32>>> {
    let list = v.as_array().ok_or("expected an array")?;
    let rows: Vec<_> = if list.first().is_some_and(Value::is_number) {
        vec![v]
    } else {
        list.iter().collect()
    };
    if rows.is_empty() || rows.len() > max {
        return Err("invalid batch size".into());
    }
    rows.into_iter()
        .map(|r| {
            let seq = r.as_array().ok_or("expected IDs")?;
            if seq.is_empty() {
                return Err("empty token list".into());
            }
            seq.iter()
                .map(|x| {
                    x.as_u64()
                        .filter(|&x| x < VOCAB as u64)
                        .map(|x| x as u32)
                        .ok_or_else(|| "invalid token ID".into())
                })
                .collect()
        })
        .collect()
}

#[cfg(test)]
#[path = "input_tests.rs"]
mod tests;
