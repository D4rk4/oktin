// A small prefix recognizer for point proposals. Bare arrays are normalized
// to the same response envelope as objects. Only an object may carry null.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PointStatus {
    Prefix,
    Done,
    Invalid,
}
use PointStatus::*;

struct Cursor<'a>(&'a str);
type Step = std::result::Result<(), PointStatus>;

impl Cursor<'_> {
    fn space(&mut self) {
        self.0 = self.0.trim_start_matches([' ', '\t', '\n', '\r']);
    }
    fn literal(&mut self, s: &str) -> Step {
        self.space();
        if let Some(tail) = self.0.strip_prefix(s) {
            self.0 = tail;
            Ok(())
        } else if s.starts_with(self.0) {
            Err(Prefix)
        } else {
            Err(Invalid)
        }
    }
    fn number(&mut self) -> Step {
        self.space();
        let n = self.0.bytes().take_while(u8::is_ascii_digit).count();
        let (digits, tail) = self.0.split_at(n);
        if digits.is_empty() {
            return Err(if tail.is_empty() { Prefix } else { Invalid });
        }
        if digits.len() > 1 && digits.starts_with('0') {
            return Err(Invalid);
        }
        if !matches!(digits.parse::<u16>(), Ok(0..=1000)) {
            return Err(Invalid);
        }
        self.0 = tail;
        Ok(())
    }
    fn pair(&mut self) -> Step {
        self.literal("[")?;
        self.number()?;
        self.literal(",")?;
        self.number()?;
        self.literal("]")
    }
    fn point(&mut self) -> Step {
        self.space();
        if self.0.starts_with('[') {
            return self.pair();
        }
        self.literal("{")?;
        self.literal("\"point_2d\"")?;
        self.literal(":")?;
        self.space();
        if self.0.starts_with('n') {
            self.literal("null")?
        } else {
            self.pair()?
        }
        self.literal("}")
    }
}

pub fn point_status(s: &str) -> PointStatus {
    let mut c = Cursor(s);
    if let Err(state) = c.point() {
        return state;
    }
    c.space();
    if c.0.is_empty() { Done } else { Invalid }
}

/// Invoked only when the greedy token is illegal (including an early EOS).
pub fn best_point_token(prefix: &str, pieces: &[(u32, String)], logits: &[f32]) -> Option<u32> {
    let mut buf = prefix.to_string();
    let mut score = f32::NEG_INFINITY;
    let mut best = None;
    for (id, piece) in pieces {
        let Some(&v) = logits.get(*id as usize) else {
            continue;
        };
        if !v.is_finite() || v <= score || piece.trim().is_empty() {
            continue;
        }
        buf.truncate(prefix.len());
        buf.push_str(piece);
        if point_status(&buf) != Invalid {
            score = v;
            best = Some(*id)
        }
    }
    best
}
