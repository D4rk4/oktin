//! Single-frame coordinate proposals. No input driver or application automation.
mod geometry;
use base64::{Engine, engine::general_purpose::STANDARD};
use geometry::Frame;
use serde::Deserialize;
use serde_json::{Value, json};
use std::time::Instant;
pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
pub type Point = [u16; 2];
const POINT: &str = r#"root ::= ws "{" ws "\"point_2d\"" ws ":" ws ("[" ws num ws "," ws num ws "]" | "null") ws "}" ws
num ::= "1000" | [1-9] [0-9]? [0-9]? | "0"
ws ::= [ \t\n]{0,3}"#;
const YES: &str = r#"root ::= "yes" | "no""#;
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Answer {
    point_2d: Value,
}
pub fn parse_point(text: &str) -> Result<Option<Point>> {
    let a: Answer = serde_json::from_str(text)?;
    let point: Option<Point> = serde_json::from_value(a.point_2d)?;
    if point.is_some_and(|p| p.into_iter().any(|v| v > 1000)) {
        return Err("invalid coordinates".into());
    }
    Ok(point)
}

#[derive(Deserialize)]
#[serde(untagged, deny_unknown_fields)]
enum Request {
    Target {
        png: String,
        target: String,
        #[serde(default)]
        verify: bool,
    },
    Plan {
        png: String,
        steps: Vec<String>,
        confirmed: Vec<String>,
        #[serde(default)]
        verify: bool,
    },
    Row {
        png: String,
        control: String,
        row: String,
        #[serde(default)]
        verify: bool,
    },
}
pub struct Job {
    pub png: String,
    target: String,
    row: Option<String>,
    verify: bool,
    frame: Frame,
}
pub type Reply = (String, Option<u64>);
impl Job {
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        let (png, target, row, verify) = match serde_json::from_slice::<Request>(bytes)? {
            Request::Target {
                png,
                target,
                verify,
            } => (png, target, None, verify),
            Request::Plan {
                png,
                steps,
                confirmed,
                verify,
            } => {
                if confirmed.len() >= steps.len()
                    || !steps.starts_with(&confirmed)
                    || steps.iter().any(|s| s.trim().is_empty())
                {
                    return Err("invalid plan".into());
                }
                (png, steps[confirmed.len()].clone(), None, verify)
            }
            Request::Row {
                png,
                control,
                row,
                verify,
            } => {
                if row.trim().is_empty() || control.trim().is_empty() {
                    return Err("invalid row".into());
                }
                (
                    png,
                    format!("{control} in the row {row}"),
                    Some(row),
                    verify,
                )
            }
        };
        let target = target.trim().to_owned();
        if target.is_empty() || target.chars().count() > 512 {
            return Err("invalid target".into());
        }
        let frame = Frame::decode(&STANDARD.decode(&png)?)?;
        Ok(Self {
            png,
            target,
            row,
            verify,
            frame,
        })
    }
    pub fn propose(&self, mut ask: impl FnMut(&str, &str, u32) -> Result<Reply>) -> Result<Value> {
        let start = Instant::now();
        let locate = |s: &str| {
            format!(
                "Locate: {s}. Output only JSON {{\"point_2d\":[x,y]}} with coordinates normalized to 0-1000."
            )
        };
        let (content, cache) = ask(&locate(&self.target), POINT, 36)?;
        let mut p = parse_point(&content)?;
        let mut result = json!({"requires_review":true,"width":self.frame.w,"height":self.frame.h,"cache_n":cache,"visible":null});
        if p.is_some() && self.verify {
            let q = format!(
                "Is this exact UI element visible in the screenshot: {}? Verify the exact text, row identifier and icon. A different row does not count. Answer only yes or no.",
                self.target
            );
            let yes = ask(&q, YES, 5)?.0.trim() == "yes";
            result["visible"] = json!(yes);
            if !yes {
                p = None
            }
        }
        let mut lookup = |text: &str| -> Result<Option<Point>> {
            let prompt = locate(&format!("the text {}", serde_json::to_string(text)?));
            parse_point(&ask(&prompt, POINT, 36)?.0)
        };
        if let (Some(row), Some(control)) = (&self.row, p) {
            let label = lookup(row)?;
            result["control_point"] = json!(control);
            result["label_point"] = json!(label);
            p = label.map(|l| [control[0], l[1]])
        }
        if let Some(point) = p {
            result["raw_point_2d"] = json!(point);
            let (proposal, why) = self.frame.refine(&self.target, point, &mut lookup)?;
            p = proposal;
            result["refinement"] = json!(why);
        }
        result["point_2d"] = json!(p);
        result["xy"] = json!(p.map(|pt| self.frame.xy(pt)));
        result["ms"] = json!((start.elapsed().as_secs_f64() * 10000.).round() / 10.);
        Ok(result)
    }
}
#[cfg(test)]
mod tests;
