use crate::Result;
use serde_json::Value;

/// Fixed patch layout with model-selected transformer and merger dimensions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VisionSpec {
    pub width: usize,
    pub ff: usize,
    pub depth: usize,
    pub projection: usize,
    pub taps: Option<[usize; 3]>,
}
impl VisionSpec {
    pub fn parse(c: &Value) -> Result<Self> {
        Self::parse_for(c, false)
    }
    pub fn parse_for(c: &Value, hybrid: bool) -> Result<Self> {
        for (field, expected) in [
            ("num_heads", 16),
            ("patch_size", 16),
            ("temporal_patch_size", 2),
            ("spatial_merge_size", 2),
            ("num_position_embeddings", 2304),
            ("in_channels", 3),
        ] {
            if c[field] != expected {
                return Err(format!("unsupported vision {field}").into());
            }
        }
        let spec = Self {
            width: serde_json::from_value(c["hidden_size"].clone())?,
            ff: serde_json::from_value(c["intermediate_size"].clone())?,
            projection: serde_json::from_value(c["out_hidden_size"].clone())?,
            depth: serde_json::from_value(c["depth"].clone())?,
            taps: if hybrid {
                if c["deepstack_visual_indexes"]
                    .as_array()
                    .is_none_or(|a| !a.is_empty())
                {
                    return Err("Qwen3.5 requires a single vision merger".into());
                }
                None
            } else {
                Some(serde_json::from_value(
                    c["deepstack_visual_indexes"].clone(),
                )?)
            },
        };
        spec.validate(c)?;
        Ok(spec)
    }
    fn validate(&self, c: &Value) -> Result<()> {
        if c["hidden_act"] != "gelu_pytorch_tanh" || !matches!(self.width, 1024 | 1152) {
            return Err("unsupported Qwen3-VL vision block".into());
        }
        for n in [self.ff, self.projection] {
            if !(16..=16384).contains(&n) || !n.is_multiple_of(16) {
                return Err("invalid vision dimensions".into());
            }
        }
        if !(1..=128).contains(&self.depth)
            || self
                .taps
                .is_some_and(|[a, b, d]| !(a < b && b < d && d < self.depth))
        {
            return Err("invalid DeepStack indices".into());
        }
        Ok(())
    }
    pub fn planes(&self) -> usize {
        if self.taps.is_some() { 4 } else { 1 }
    }
    pub fn head_dim(&self) -> usize {
        self.width / 16
    }
    /// Must match the order of pointers consumed by owl_vision.
    pub fn weights(&self) -> Vec<(String, Vec<usize>)> {
        let d = self.width;
        let mut v = vec![
            ("patch_embed.proj.weight".into(), vec![d, 3, 2, 16, 16]),
            ("patch_embed.proj.bias".into(), vec![d]),
            ("pos_embed.weight".into(), vec![2304, d]),
        ];
        let mut pair = |key: String, out: usize, input: usize| {
            let shape = if input == 0 {
                vec![out]
            } else {
                vec![out, input]
            };
            v.push((format!("{key}.weight"), shape));
            v.push((format!("{key}.bias"), vec![out]));
        };
        for layer in 0..self.depth {
            for (name, out, input) in [
                ("norm1", d, 0),
                ("attn.qkv", 3 * d, d),
                ("attn.proj", d, d),
                ("norm2", d, 0),
                ("mlp.linear_fc1", self.ff, d),
                ("mlp.linear_fc2", d, self.ff),
            ] {
                pair(format!("blocks.{layer}.{name}"), out, input)
            }
        }
        for i in 0..self.planes() {
            let key = if i == 0 {
                "merger".into()
            } else {
                format!("deepstack_merger_list.{}", i - 1)
            };
            pair(format!("{key}.norm"), if i == 0 { d } else { 4 * d }, 0);
            pair(format!("{key}.linear_fc1"), 4 * d, 4 * d);
            pair(format!("{key}.linear_fc2"), self.projection, 4 * d);
        }
        v
    }
}
