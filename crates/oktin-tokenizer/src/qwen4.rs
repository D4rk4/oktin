//! Byte BPE and the text-only Qwen4 chat wire format.
use std::{
    cmp::Reverse,
    collections::{BinaryHeap, HashMap},
    fs,
    path::Path,
};
pub const EOT: u32 = 248044;
pub const START: u32 = 248045;
pub const END: u32 = 248046;
pub const THINK: u32 = 248068;
pub const FINISH: u32 = 248069;

fn unbase64(s: &str) -> Result<Vec<u8>, String> {
    let mut bits = 0u32;
    let mut left = 0;
    let mut out = Vec::new();
    for c in s.bytes() {
        let d = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' => break,
            _ => return Err("invalid BPE alphabet".into()),
        };
        bits = (bits << 6) | d as u32;
        left += 6;
        if left >= 8 {
            left -= 8;
            out.push((bits >> left) as u8);
        }
    }
    if out.is_empty() || left >= 6 || bits & ((1 << left) - 1) != 0 {
        return Err("invalid BPE piece".into());
    }
    Ok(out)
}

fn letter(c: char) -> bool {
    c.is_alphabetic()
        || matches!(c,'\u{300}'..='\u{36f}'|'\u{1ab0}'..='\u{1aff}'|'\u{fe00}'..='\u{fe0f}')
}
fn newline(c: char) -> bool {
    matches!(c, '\n' | '\r')
}
fn take(s: &str, test: impl Fn(char) -> bool) -> usize {
    s.char_indices()
        .find(|(_, c)| !test(*c))
        .map_or(s.len(), |(i, _)| i)
}
// Qwen's pre-tokenizer includes one optional leading non-letter before
// words, contractions, single digits and runs of punctuation or whitespace.
fn piece_len(s: &str) -> usize {
    let mut chars = s.chars();
    let first = chars.next().unwrap();
    if first == '\'' {
        for tail in ["s", "t", "re", "ve", "m", "ll", "d"] {
            if s.get(1..=tail.len())
                .is_some_and(|p| p.eq_ignore_ascii_case(tail))
            {
                return 1 + tail.len();
            }
        }
    }
    if first.is_numeric() {
        return first.len_utf8();
    }
    if letter(first) {
        return take(s, letter);
    }
    let next = chars.next();
    if !newline(first) && next.is_some_and(letter) {
        return first.len_utf8() + take(&s[first.len_utf8()..], letter);
    }
    let punct = |c: char| !c.is_whitespace() && !letter(c) && !c.is_numeric();
    if punct(first) || (first == ' ' && next.is_some_and(punct)) {
        let prefix = usize::from(first == ' ');
        let n = prefix + take(&s[prefix..], punct);
        return n + take(&s[n..], newline);
    }
    let n = take(s, char::is_whitespace);
    if let Some(i) = s[..n].rfind(['\n', '\r']) {
        return i + 1;
    }
    if n == s.len() || n == first.len_utf8() {
        return n;
    }
    s[..n].char_indices().next_back().unwrap().0
}

pub struct Tokenizer {
    ranks: HashMap<Vec<u8>, u32>,
    bytes: Vec<Vec<u8>>,
    longest: usize,
}
impl Tokenizer {
    pub fn load(path: &Path) -> Result<Self, String> {
        let file = fs::read_to_string(path.join("tiktoken.model")).map_err(|e| e.to_string())?;
        let mut ranks = HashMap::with_capacity(EOT as usize);
        let mut bytes = vec![Vec::new(); 248320];
        let mut longest = 1;
        for line in file.lines() {
            let (s, id) = line.split_once(' ').ok_or("malformed BPE line")?;
            let id: u32 = id.parse().map_err(|_| "invalid BPE rank")?;
            let b = unbase64(s)?;
            if id >= EOT || !bytes[id as usize].is_empty() || ranks.insert(b.clone(), id).is_some()
            {
                return Err("duplicate or out-of-range rank".into());
            }
            longest = longest.max(b.len());
            bytes[id as usize] = b;
        }
        if ranks.len() != EOT as usize || (0..=255u8).any(|b| !ranks.contains_key(&[b][..])) {
            return Err("incomplete Qwen4 BPE vocabulary".into());
        }
        let config =
            fs::read_to_string(path.join("tokenizer_config.json")).map_err(|e| e.to_string())?;
        let json = oktin_loader::json_min::parse_json(&config)?;
        let special = json
            .as_object()
            .and_then(|v| v.get("added_tokens_decoder"))
            .and_then(|v| v.as_object())
            .ok_or("missing special tokens")?;
        for (k, v) in special {
            let id: usize = k.parse().map_err(|_| "invalid special token")?;
            if !(EOT as usize..bytes.len()).contains(&id) {
                return Err("invalid special id".into());
            }
            bytes[id] = v
                .as_object()
                .and_then(|r| r.get("content"))
                .and_then(|x| x.as_str())
                .ok_or("missing special token text")?
                .as_bytes()
                .to_vec();
        }
        for (id, text) in [
            (START, "<|im_start|>"),
            (END, "<|im_end|>"),
            (EOT, "<|endoftext|>"),
            (THINK, "<think>"),
            (FINISH, "</think>"),
        ] {
            if bytes[id as usize] != text.as_bytes() {
                return Err("wrong Qwen4 special vocabulary".into());
            }
        }
        Ok(Self {
            ranks,
            bytes,
            longest,
        })
    }
    pub fn bytes(&self, id: u32) -> Option<&[u8]> {
        self.bytes.get(id as usize).map(Vec::as_slice)
    }
    fn piece(&self, s: &[u8], out: &mut Vec<u32>) {
        if let Some(id) = self.ranks.get(s) {
            out.push(*id);
            return;
        }
        let n = s.len();
        let mut next: Vec<_> = (1..=n + 1).collect();
        let mut prev: Vec<_> = (0..=n).map(|i| i.wrapping_sub(1)).collect();
        let mut heap = BinaryHeap::new();
        let push = |i: usize, next: &[usize], heap: &mut BinaryHeap<_>| {
            if i >= n || next[i] >= n {
                return;
            }
            let end = next[next[i]];
            if end - i <= self.longest
                && let Some(&rank) = self.ranks.get(&s[i..end])
            {
                heap.push(Reverse((rank, i, end)));
            }
        };
        for i in 0..n {
            push(i, &next, &mut heap)
        }
        while let Some(Reverse((_, i, end))) = heap.pop() {
            let mid = next[i];
            if mid >= n || next[mid] != end {
                continue;
            }
            next[i] = end;
            next[mid] = n;
            prev[end] = i;
            push(prev[i], &next, &mut heap);
            push(i, &next, &mut heap);
        }
        let mut i = 0;
        while i < n {
            out.push(self.ranks[&s[i..next[i]]]);
            i = next[i];
        }
    }
    pub fn encode(&self, mut text: &str, out: &mut Vec<u32>) {
        while !text.is_empty() {
            let n = piece_len(text);
            self.piece(&text.as_bytes()[..n], out);
            text = &text[n..];
        }
    }
    pub fn chat(&self, turns: &[(&str, &str, &str)], effort: &str) -> Result<Vec<u32>, String> {
        if !matches!(effort, "off" | "low" | "high" | "xhigh") {
            return Err("invalid reasoning effort".into());
        }
        let mut tokens = Vec::new();
        let intro = format!("Reasoning effort is set to {effort}.");
        for (role, text, reason) in
            std::iter::once(("system", intro.as_str(), "")).chain(turns.iter().copied())
        {
            if !matches!(role, "system" | "user" | "assistant" | "tool") {
                return Err("unsupported role".into());
            }
            tokens.push(START);
            self.encode(role, &mut tokens);
            self.encode("\n", &mut tokens);
            if role == "assistant" {
                tokens.push(THINK);
                self.encode(reason.trim(), &mut tokens);
                tokens.push(FINISH);
                self.encode(text.trim(), &mut tokens);
            } else {
                self.encode(text, &mut tokens)
            }
            tokens.push(END);
            self.encode("\n", &mut tokens);
        }
        tokens.push(START);
        self.encode("assistant\n", &mut tokens);
        tokens.push(THINK);
        if effort == "off" {
            tokens.push(FINISH)
        }
        Ok(tokens)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn boundaries() {
        for (s, p) in [
            (" Привет!", " Привет"),
            ("123", "1"),
            ("'RE!", "'RE"),
            ("  word", " "),
            ("...\nhello", "...\n"),
            ("你好，", "你好"),
        ] {
            assert_eq!(&s[..piece_len(s)], p)
        }
        assert_eq!(unbase64("SGk=").unwrap(), b"Hi");
        assert!(unbase64("!").is_err());
    }
    #[test]
    fn merge_leftmost_minimum() {
        let ranks = [("a", 0), ("b", 1), ("ba", 2), ("ab", 3), ("aba", 4)]
            .into_iter()
            .map(|(s, i)| (s.as_bytes().to_vec(), i))
            .collect();
        let t = Tokenizer {
            ranks,
            bytes: vec![],
            longest: 3,
        };
        let mut ids = Vec::new();
        t.encode("ababa", &mut ids);
        assert_eq!(ids, [4, 2]);
    }
}
