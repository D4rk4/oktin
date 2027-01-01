//! Dense Qwen3.5-9B checkpoint contract. Reject other layouts before allocating CUDA buffers.
use crate::{Result, VisionSpec};
use serde_json::{Value, json};

pub const HIDDEN: usize = 4096;
pub const FF: usize = 12288;
pub const VOCAB: usize = 248320;
pub const LAYERS: usize = 32;
pub const CONTEXT: usize = 8192;
pub const CHUNK: usize = 512;

/// Absorb only a short fragment completing the current chunk. Leave at
/// least one live text token so prefill can produce the first answer.
pub fn prefix_extension(end: usize, tail: usize, point: bool) -> usize {
    let gap = end.next_multiple_of(CHUNK) - end;
    if point && gap <= 8 && gap < tail {
        gap
    } else {
        0
    }
}

/// Only non-initial text chunks can replay. Vision embeddings and GDN
/// resets stay eager. The current position and grid live in device memory.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct GraphKey {
    rows: usize,
    projection: usize,
    pub capacity: usize,
    emit: bool,
}

impl GraphKey {
    pub fn for_chunk(
        pos: usize,
        rows: usize,
        projection: usize,
        image: bool,
        emit: bool,
    ) -> Option<Self> {
        if image || pos == 0 || !(1..=64).contains(&rows) || pos > CONTEXT - rows {
            return None;
        }
        let capacity = (pos + rows).next_power_of_two().max(2048);
        Some(Self {
            rows,
            projection,
            capacity,
            emit,
        })
    }
}

/// Keep text chunks aligned to the original prompt when an image ends in
/// the middle of a chunk. Projection kernels switch at 64 (Q4) and 65 (BF16)
/// rows. Only the linear projections see padding, never attention or GDN.
pub fn prefill_rows(pos: usize, remaining: usize) -> (usize, usize) {
    let offset = pos % CHUNK;
    let rows = remaining.min(CHUNK - offset);
    let logical = rows + offset;
    let projection = if logical >= 64 && rows > 0 {
        rows.max(logical.min(65))
    } else {
        rows
    };
    (rows, projection)
}
pub const IMAGE: u32 = 248056;
pub const END: [u32; 2] = [248044, 248046];

pub fn validate(config: &Value, spec: &VisionSpec) -> Result<()> {
    let c = &config["text_config"];
    let rope = &c["rope_parameters"];
    if config["model_type"] != "qwen3_5"
        || config["image_token_id"] != IMAGE
        || config["vision_start_token_id"] != 248053
        || config["vision_end_token_id"] != 248054
        || spec.projection != HIDDEN
        || spec.taps.is_some()
        || c["attn_output_gate"] != true
        || c["hidden_act"] != "silu"
        || c["rms_norm_eps"] != 1e-6
        || c["hidden_size"] != HIDDEN
        || c["intermediate_size"] != FF
        || c["num_hidden_layers"] != LAYERS
        || c["vocab_size"] != VOCAB
        || c["num_attention_heads"] != 16
        || c["num_key_value_heads"] != 4
        || c["head_dim"] != 256
        || c["linear_num_key_heads"] != 16
        || c["linear_num_value_heads"] != 32
        || c["linear_key_head_dim"] != 128
        || c["linear_value_head_dim"] != 128
        || c["linear_conv_kernel_dim"] != 4
        || rope["mrope_interleaved"] != true
        || rope["mrope_section"] != json!([11, 11, 10])
        || rope["partial_rotary_factor"] != 0.25
        || rope["rope_theta"].as_f64() != Some(10_000_000.)
    {
        return Err("unsupported Qwen3.5 layout, expected dense 9B".into());
    }
    let kinds = c["layer_types"].as_array().ok_or("missing layer_types")?;
    if kinds.len() != LAYERS
        || kinds.iter().enumerate().any(|(i, k)| {
            k != if i % 4 == 3 {
                "full_attention"
            } else {
                "linear_attention"
            }
        })
    {
        return Err("expected three GDN layers followed by one full attention layer".into());
    }
    Ok(())
}

/// Use a larger grid on small screens to preserve grounding and label recognition.
/// The 1536-token target is rounded on each axis. Larger inputs keep their
/// native grid up to the shared tower's 2304-token workspace limit.
pub fn grid(width: u32, height: u32) -> Result<(usize, usize)> {
    crate::grid(width, height)?;
    let (h, w) = (height as f64 / 32., width as f64 / 32.);
    let count = h.round().max(1.) * w.round().max(1.);
    let dim = |d: f64| {
        let v = if count > 2304. {
            (d * (2304. / (h * w)).sqrt()).floor()
        } else if count < 1536. {
            (d * (1536. / (h * w)).sqrt()).round()
        } else {
            d.round()
        };
        v.max(1.) as usize
    };
    Ok((dim(h), dim(w)))
}

/// The public point worker asks for JSON. Venus was trained to return a bare
/// coordinate pair and uses [-1,-1] for a missing target.
pub fn prompt_tail(after: &str, point: bool) -> String {
    const SUFFIX: &str = concat!(
        ". Output only JSON {\"point_2d\":[x,y]} with coordinates normalized to 0-1000.",
        "<|im_end|>\n<|im_start|>assistant\n"
    );
    let mut tail = after.to_owned();
    if point
        && let Some(target) = after
            .strip_prefix("<|vision_end|>Locate: ")
            .and_then(|s| s.strip_suffix(SUFFIX))
    {
        tail = format!(
            "<|vision_end|>Return the center of the UI element described below.\n{target}\n\n\
             Output only [x,y] in the range 0 to 1000, or [-1,-1] if the instruction is infeasible.\
             <|im_end|>\n<|im_start|>assistant\n"
        );
    }
    tail.push_str("<think>\n\n</think>\n\n");
    tail
}

pub fn check(grammar: Option<&str>, text: String) -> Result<String> {
    if grammar.is_some_and(|g| g.contains("point_2d")) {
        let value: Value = serde_json::from_str(&text)?;
        if value == json!([-1, -1]) {
            return Ok(json!({"point_2d":null}).to_string());
        }
    }
    crate::checked_text(grammar, text)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn extend_only_short_shared_point_fragments() {
        assert_eq!(prefix_extension(1534, 55, true), 2);
        assert_eq!(prefix_extension(2044, 56, true), 4);
        assert_eq!(prefix_extension(2040, 9, true), 8);
        assert_eq!(prefix_extension(1512, 55, true), 0);
        assert_eq!(prefix_extension(2044, 4, true), 0);
        assert_eq!(prefix_extension(1534, 55, false), 0);
        assert_eq!(prefix_extension(2048, 55, true), 0);
    }
    #[test]
    fn graph_keys_separate_reset_output_and_attention_capacity() {
        let key = GraphKey::for_chunk;
        assert!(key(0, 1, 1, false, true).is_none());
        assert!(key(512, 32, 32, true, false).is_none());
        assert!(key(2048, 65, 65, false, true).is_none());
        assert!(key(CONTEXT, 1, 1, false, true).is_none());
        let a = key(1534, 1, 1, false, true).unwrap();
        assert_eq!(a, key(2047, 1, 1, false, true).unwrap());
        assert_ne!(a, key(2048, 1, 1, false, true).unwrap());
        assert_ne!(a, key(1534, 1, 65, false, true).unwrap());
        assert_ne!(a, key(1534, 1, 1, false, false).unwrap());
        assert_eq!(
            key(CONTEXT - 1, 1, 1, false, true).unwrap().capacity,
            CONTEXT
        );
    }
    #[test]
    fn suffix_preserves_original_projection_thresholds() {
        assert_eq!(prefill_rows(1512, 57), (24, 65));
        assert_eq!(prefill_rows(1536, 33), (33, 33));
        assert_eq!(prefill_rows(2044, 55), (4, 65));
        assert_eq!(prefill_rows(32, 32), (32, 64));
        assert_eq!(prefill_rows(1024, 513), (512, 512));
        assert_eq!(prefill_rows(12, 0), (0, 0));
    }
    #[test]
    fn one_merger_and_no_deepstack() {
        let mut cfg = json!({"hidden_size":1152,"intermediate_size":4304,"num_heads":16,
            "depth":27,"deepstack_visual_indexes":[],"out_hidden_size":4096,
            "in_channels":3,"num_position_embeddings":2304,"patch_size":16,"temporal_patch_size":2,
            "spatial_merge_size":2,"hidden_act":"gelu_pytorch_tanh"});
        let spec = VisionSpec::parse_for(&cfg, true).unwrap();
        assert_eq!(spec.weights().len(), 333);
        assert_eq!(spec.planes(), 1);
        assert!(VisionSpec::parse(&cfg).is_err());
        cfg["deepstack_visual_indexes"] = json!([8, 16, 24]);
        assert!(VisionSpec::parse_for(&cfg, true).is_err());
    }
    #[test]
    fn small_native_and_limited_screenshots() {
        assert_eq!(grid(1024, 640).unwrap(), (31, 50));
        assert_eq!(grid(1600, 992).unwrap(), (31, 50));
        assert_eq!(grid(1920, 1184).unwrap(), (37, 60));
        for (w, h) in [
            (3840, 2160),
            (2560, 1440),
            (2048, 2048),
            (32, 32),
            (48, 1024),
        ] {
            let (y, x) = grid(w, h).unwrap();
            assert!((1400..=2304).contains(&(x * y)));
        }
        assert!(grid(0, 0).is_err());
    }
    #[test]
    fn venus_points_and_abstention() {
        let checked = |s: &str| check(Some("point_2d"), s.into());
        assert_eq!(checked("[-1, -1]").unwrap(), r#"{"point_2d":null}"#);
        assert_eq!(checked("[123,456]").unwrap(), r#"{"point_2d":[123,456]}"#);
        for bad in ["[-1,1]", "[3,1001]", "[1,2] [2,3]"] {
            assert!(checked(bad).is_err());
        }
        let input = "<|vision_end|>Locate: File. Output only JSON {\"point_2d\":[x,y]} with coordinates normalized to 0-1000.<|im_end|>\n<|im_start|>assistant\n";
        let tail = prompt_tail(input, true);
        assert!(tail.contains("File") && tail.contains("[-1,-1]"));
        assert!(tail.ends_with("<think>\n\n</think>\n\n"));
    }
}
