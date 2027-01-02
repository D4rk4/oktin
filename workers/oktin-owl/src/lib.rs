use serde_json::Value;
pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

pub fn grid(width: u32, height: u32) -> Result<(usize, usize)> {
    if width.min(height) < 16
        || u64::from(width) * u64::from(height) > 16777216
        || width.max(height) > 32 * width.min(height)
    {
        return Err("invalid image dimensions".into());
    }
    let ratio = width as f64 / height as f64;
    let h = (2048. / ratio).sqrt().round() as usize;
    let w = (2048. * ratio).sqrt().round() as usize;
    Ok((h, w))
}
pub fn prompt(req: &Value) -> Result<(String, String, Option<&str>)> {
    let mut frame = None;
    let mut pre = String::new();
    let mut text = String::new();
    for msg in req["messages"].as_array().ok_or("missing messages")? {
        let role = msg["role"].as_str().ok_or("missing role")?;
        if !matches!(role, "user" | "system" | "assistant") {
            return Err("invalid role".into());
        }
        text.push_str(&format!("<|im_start|>{role}\n"));
        append_content(msg, &mut text, &mut pre, &mut frame)?;
        text.push_str("<|im_end|>\n");
    }
    if text.is_empty() {
        return Err("empty conversation".into());
    }
    text.push_str("<|im_start|>assistant\n");
    Ok((pre, text, frame))
}
#[cfg(test)]
mod tests;

/// Only the two output contracts used by owl-point are supported.
pub fn checked_text(grammar: Option<&str>, text: String) -> Result<String> {
    match grammar {
        None => Ok(text),
        Some(r#"root ::= "yes" | "no""#) => {
            let answer = text.trim().trim_end_matches('.').to_ascii_lowercase();
            if matches!(answer.as_str(), "yes" | "no") {
                Ok(answer)
            } else {
                Err("invalid visibility response".into())
            }
        }
        Some(g) if g.contains("point_2d") => checked_point(&text),
        _ => Err("unsupported grammar".into()),
    }
}
fn checked_point(text: &str) -> Result<String> {
    let mut obj = serde_json::Deserializer::from_str(text)
        .into_iter::<Value>()
        .next()
        .ok_or("empty point")??;
    if obj.is_array() {
        obj = serde_json::json!({"point_2d":obj});
    }
    let point = obj.get("point_2d").ok_or("missing point")?;
    if obj.as_object().is_none_or(|o| o.len() != 1) {
        return Err("unexpected keys".into());
    }
    if !point.is_null() {
        let xy = point.as_array().ok_or("expected array")?;
        if xy.len() != 2 || !xy.iter().all(|v| v.as_u64().is_some_and(|x| x <= 1000)) {
            return Err("invalid coordinates".into());
        }
    }
    Ok(obj.to_string())
}
fn append_content<'a>(
    msg: &'a Value,
    text: &mut String,
    pre: &mut String,
    frame: &mut Option<&'a str>,
) -> Result<()> {
    if let Some(s) = msg["content"].as_str() {
        text.push_str(s)
    } else {
        for item in msg["content"].as_array().ok_or("invalid content")? {
            match item["type"].as_str() {
                Some("text") => text.push_str(item["text"].as_str().ok_or("invalid text")?),
                Some("image_url") if frame.is_none() => {
                    let url = item["image_url"]["url"].as_str().unwrap_or_default();
                    *frame = Some(
                        url.strip_prefix("data:image/png;base64,")
                            .or_else(|| url.strip_prefix("data:image/jpeg;base64,"))
                            .ok_or("expected inline PNG or JPEG")?,
                    );
                    text.push_str("<|vision_start|>");
                    *pre = std::mem::take(text);
                    text.push_str("<|vision_end|>");
                }
                _ => return Err("expected text and one screenshot".into()),
            }
        }
    }
    Ok(())
}

pub fn cache_tag(revision: Option<&str>) -> Result<Option<String>> {
    match revision {
        None => Ok(None),
        Some(rev) if rev.len() == 40 && rev.bytes().all(|c| c.is_ascii_hexdigit()) => {
            Ok(Some(format!("qwen3-vl:q4-v1:{rev}")))
        }
        _ => Err("OKTIN_OWL_REVISION must pin the exact checkpoint revision".into()),
    }
}

mod point;
pub use point::{PointStatus, best_point_token, point_status};

mod spec;
pub use spec::VisionSpec;

pub const POINT_START: &str = r#"{"point_2d":"#;
/// The model still chooses a coordinate pair or null. Budget covers the entire answer.
pub fn point_seed<'a>(grammar: Option<&str>, limit: usize, ids: &'a [u32]) -> &'a [u32] {
    if limit > ids.len() && grammar.is_some_and(|g| g.contains("point_2d")) {
        ids
    } else {
        &[]
    }
}

mod frame_cache;
pub use frame_cache::FrameCache;
pub mod qwen35;
pub mod speculate;
