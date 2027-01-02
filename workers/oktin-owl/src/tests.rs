use super::*;
#[test]
fn merged_grid_is_bounded_and_matches_aspect() {
    let (h, w) = grid(1024, 768).unwrap();
    assert!((h * w).abs_diff(2048) < 80);
    assert!((w as f32 / h as f32 - 4. / 3.).abs() < 0.04);
    assert!(grid(0, 720).is_err());
    assert!(grid(65535, 65535).is_err());
}
#[test]
fn preserves_chat_order_and_validates_frames() {
    let body = serde_json::json!({"messages":[{"role":"user","content":[
        {"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}},
        {"type":"text","text":"Locate"}]}]});
    let (before, after, _) = prompt(&body).unwrap();
    assert_eq!(before, "<|im_start|>user\n<|vision_start|>");
    assert_eq!(
        after,
        "<|vision_end|>Locate<|im_end|>\n<|im_start|>assistant\n"
    );
    assert!(prompt(&serde_json::json!({"messages":[]})).is_err());
}
#[test]
fn jpeg_after_text_and_system() {
    let frame =
        serde_json::json!({"type":"image_url","image_url":{"url":"data:image/jpeg;base64,abc"}});
    let mut req = serde_json::json!({"messages":[{"role":"system","content":"rules"},{"role":"user","content":[{"type":"text","text":"read"},frame]}]});
    let (before, after, image) = prompt(&req).unwrap();
    assert_eq!(image, Some("abc"));
    assert_eq!(
        before,
        "<|im_start|>system\nrules<|im_end|>\n<|im_start|>user\nread<|vision_start|>"
    );
    assert_eq!(after, "<|vision_end|><|im_end|>\n<|im_start|>assistant\n");
    req["messages"][1]["content"][0] = frame;
    assert!(prompt(&req).is_err());
}
#[test]
fn invalid_inputs() {
    for msg in [
        serde_json::json!({}),
        serde_json::json!({"role":"bad","content":"x"}),
        serde_json::json!({"role":"user","content":1}),
        serde_json::json!({"role":"user","content":[{"type":"text"}]}),
        serde_json::json!({"role":"user","content":[{"type":"image_url","image_url":{"url":"https://example.com"}}]}),
    ] {
        assert!(prompt(&serde_json::json!({"messages":[msg]})).is_err());
    }
    assert!(grid(16, 512).is_ok());
    assert!(grid(16, 513).is_err());
    assert!(grid(15, 100).is_err());
    assert!(grid(4096, 4096).is_ok());
    assert!(grid(4096, 4097).is_err());
    assert_eq!(grid(768, 1024).unwrap(), (52, 39));
}
#[test]
fn owl_point_output_contract() {
    let grammar = r#"root ::= ws "{" ws "\"point_2d\"""#;
    assert_eq!(
        checked_text(Some(grammar), "{\"point_2d\": [3,1000]}".into()).unwrap(),
        "{\"point_2d\":[3,1000]}"
    );
    for text in [
        "{}",
        "{\"point_2d\":[-1,2]}",
        "{\"point_2d\":[0,1001]}",
        "{\"point_2d\":[0]}",
        "{\"point_2d\":[0,1],\"extra\":2}",
    ] {
        assert!(checked_text(Some(grammar), text.into()).is_err());
    }
    let yes = r#"root ::= "yes" | "no""#;
    assert_eq!(checked_text(Some(yes), "Yes.".into()).unwrap(), "yes");
    assert!(checked_text(Some(yes), "not sure".into()).is_err());
    assert_eq!(checked_text(None, "hi".into()).unwrap(), "hi");
}
#[test]
fn stops_at_the_first_complete_point() {
    for s in [
        "[264,62]",
        r#"{"point_2d":[264,62]}"#,
        "{\"point_2d\":[264,62]}\n\nReasoning:",
    ] {
        assert_eq!(
            checked_text(Some("point_2d"), s.into()).unwrap(),
            r#"{"point_2d":[264,62]}"#
        );
    }
    assert!(checked_text(Some("point_2d"), "[3,4".into()).is_err());
    assert!(checked_text(Some("point_2d"), "try [2,3]".into()).is_err());
    assert!(checked_text(Some("point_2d"), "[3,4,5]".into()).is_err());
}
#[test]
fn text_only_health_probe_preserves_chat_template() {
    let body = serde_json::json!({"messages":[{"role":"user","content":"Reply only OK"}]});
    let (pre, body, frame) = prompt(&body).unwrap();
    assert!(pre.is_empty());
    assert!(frame.is_none());
    assert_eq!(
        body,
        "<|im_start|>user\nReply only OK<|im_end|>\n<|im_start|>assistant\n"
    );
}
#[test]
fn weight_cache_requires_a_pinned_revision() {
    assert_eq!(cache_tag(None).unwrap(), None);
    assert!(cache_tag(Some("main")).is_err());
    assert!(cache_tag(Some("abcd")).is_err());
    assert!(cache_tag(Some(&"z".repeat(40))).is_err());
    let rev = "06d5faecff74840bab2be2425e9c42667a5d04fc";
    assert_eq!(
        cache_tag(Some(rev)).unwrap().unwrap(),
        format!("qwen3-vl:q4-v1:{rev}")
    );
}

#[test]
fn point_decoding_blocks_early_eos_and_extra_fields() {
    for s in [
        r#"{"point_2d": [123, 456]"#,
        r#"{"point_2d":[0,1000"#,
        "[13,",
        r#"{"point_2d": nu"#,
    ] {
        assert_eq!(point_status(s), PointStatus::Prefix);
    }
    for s in [
        r#"{"point_2d": [123, 456]}"#,
        r#"{"point_2d":null}"#,
        "[0,1000]",
    ] {
        for end in 0..s.len() {
            assert_eq!(point_status(&s[..end]), PointStatus::Prefix);
        }
        assert_eq!(point_status(s), PointStatus::Done);
    }
    for s in [
        r#"{"point_2d":[1,2],"x":3}"#,
        r#"{"point_2d":[1,2],"point_2d":[3,4]}"#,
        "[-1,0]",
        "[01,1]",
        "[1001,0]",
        "[1,2.1]",
        "[1,2,3]",
        "[1,]",
        "null",
        "[]",
        "[1 2,3]",
        "[3,4] extra",
    ] {
        assert_eq!(point_status(s), PointStatus::Invalid, "{s}");
    }
}
#[test]
fn legal_logits_close_the_object_instead_of_stopping_early() {
    let choices = vec![
        (0u32, "]".into()),
        (1, "}".into()),
        (2, "9".into()),
        (3, " ]}".into()),
    ];
    let logits = [4.0, 1.0, 8.0, 6.0];
    assert_eq!(
        best_point_token(r#"{"point_2d":[10,20]"#, &choices, &logits),
        Some(1)
    );
    assert_eq!(
        best_point_token(r#"{"point_2d":[10,1000"#, &choices, &logits),
        Some(3)
    );
    assert_eq!(best_point_token("[10,", &choices, &logits), Some(2));
    assert_eq!(best_point_token("bad", &choices, &logits), None);
}

#[test]
fn selects_shapes_and_deepstack_from_checkpoint() {
    for (width, ff, depth, taps, output) in [
        (1024, 4096, 24, [5, 11, 17], 2048),
        (1024, 4096, 24, [5, 11, 17], 2560),
        (1152, 4304, 27, [8, 16, 24], 4096),
        (1152, 4304, 27, [8, 16, 24], 5120),
        (1152, 4304, 27, [8, 16, 24], 2048),
    ] {
        let mut cfg = serde_json::json!({"hidden_size":width,"intermediate_size":ff,"num_heads":16,
            "depth":depth,"deepstack_visual_indexes":taps,"out_hidden_size":output,
            "in_channels":3,"num_position_embeddings":2304,"patch_size":16,"temporal_patch_size":2,
            "spatial_merge_size":2,"hidden_act":"gelu_pytorch_tanh"});
        let spec = VisionSpec::parse(&cfg).unwrap();
        assert_eq!(spec.head_dim(), width / 16);
        assert_eq!(spec.taps, Some(taps));
        assert_eq!(spec.projection, output);
        let shapes = spec.weights();
        assert_eq!(shapes.len(), 3 + depth * 12 + 4 * 6);
        assert_eq!(shapes.last().unwrap().1, [output]);
        assert_eq!(shapes[3].1, [width]);
        assert_eq!(shapes[5].1, [3 * width, width]);
        assert_eq!(shapes[9].1, [width]);
        let merger = 3 + 12 * depth;
        assert_eq!(shapes[merger].1, [width]);
        assert_eq!(shapes[merger + 2].1, [4 * width, 4 * width]);
        assert_eq!(shapes[merger + 4].1, [output, 4 * width]);
        assert_eq!(shapes[merger + 6].0, "deepstack_merger_list.0.norm.weight");
        assert_eq!(shapes[merger + 6].1, [4 * width]);
        for invalid in [0, 17, 16385] {
            cfg["out_hidden_size"] = serde_json::json!(invalid);
            assert!(VisionSpec::parse(&cfg).is_err());
        }
        cfg["out_hidden_size"] = serde_json::json!(output);
        for bad in [[1, 1, 7], [1, 2, 2], [9, 8, 7]] {
            cfg["deepstack_visual_indexes"] = serde_json::json!(bad);
            assert!(VisionSpec::parse(&cfg).is_err());
        }
        cfg["deepstack_visual_indexes"] = serde_json::json!(taps);
        cfg["depth"] = serde_json::json!(128);
        assert!(VisionSpec::parse(&cfg).is_ok());
        cfg["depth"] = serde_json::json!(129);
        assert!(VisionSpec::parse(&cfg).is_err());
        cfg["depth"] = serde_json::json!(depth);
        cfg["num_heads"] = serde_json::json!(0);
        assert!(VisionSpec::parse(&cfg).is_err());
        cfg["num_heads"] = serde_json::json!(16);
        cfg["deepstack_visual_indexes"] = serde_json::json!([8, 15, depth]);
        assert!(VisionSpec::parse(&cfg).is_err());
    }
}

#[test]
fn fallback_ignores_invalid_scores_and_breaks_ties_stably() {
    let choices = vec![
        (0, "1".into()),
        (1, "2".into()),
        (2, " ".into()),
        (3, "9".into()),
        (4, "8".into()),
    ];
    assert_eq!(
        best_point_token("[", &choices, &[5., 5., 8., f32::INFINITY]),
        Some(0)
    );
    assert_eq!(
        best_point_token("[", &choices, &[3., 2., 9., f32::NAN]),
        Some(0)
    );
}
#[test]
fn point_seed_is_only_used_for_coordinate_requests() {
    let g = Some("point_2d");
    assert_eq!(point_seed(g, 36, &[1, 2, 3]), &[1, 2, 3]);
    assert!(point_seed(g, 3, &[1, 2, 3]).is_empty());
    assert!(point_seed(None, 512, &[1]).is_empty());
    assert!(point_seed(Some(r#"root ::= "yes" | "no""#), 12, &[1]).is_empty());
    assert_eq!(point_status(POINT_START), PointStatus::Prefix);
    for value in ["null}", "[0,1000]}"] {
        let full = format!("{POINT_START}{value}");
        assert_eq!(checked_text(g, full.clone()).unwrap(), full);
    }
}

#[test]
fn frame_slots_require_exact_bytes_and_prefix_and_evict_lru() {
    let mut store = FrameCache::default();
    let prefix = &[91, 1];
    let mut slots = vec![];
    for frame in 0..4 {
        let slot = store.insert(vec![frame], prefix, (39, 52));
        slots.push(slot);
    }
    assert_eq!(slots, [0, 1, 2, 3]);
    assert!(store.lookup(&[0], &[91, 2]).is_none());
    assert!(store.lookup(&[0, 1], prefix).is_none());
    let a = store.lookup(&[0], prefix).unwrap();
    assert_eq!(a, (0, (39, 52)));
    assert_eq!(store.insert(vec![4], prefix, (34, 60)), 1);
    assert!(store.lookup(&[1], prefix).is_none());
    assert!(store.lookup(&[0], prefix).is_some());
    store.clear();
    assert!(store.lookup(&[0], prefix).is_none());
}
#[test]
fn kv_tail_never_overlaps_the_live_sequence() {
    assert!(FrameCache::fits(16384, 7168, 2304));
    assert!(!FrameCache::fits(16384, 7169, 2304));
    assert!(!FrameCache::fits(16384, 5000, 2305));
    assert!(!FrameCache::fits(4096, 1000, 512));
    assert_eq!(FrameCache::offset(16384, 0), 7168);
    assert_eq!(FrameCache::offset(16384, 3) + 2304, 16384);
}
#[test]
fn changes_of_user_or_session_cannot_reuse_kv() {
    let mut store = FrameCache::default();
    assert!(store.select_scope("a", "s1"));
    store.insert(vec![9], &[1], (1, 1));
    assert!(!store.select_scope("a", "s1"));
    assert!(store.lookup(&[9], &[1]).is_some());
    assert!(store.select_scope("a", "s2"));
    assert!(store.lookup(&[9], &[1]).is_none());
    store.insert(vec![9], &[1], (1, 1));
    assert!(store.select_scope("b", "s2"));
    assert!(store.lookup(&[9], &[1]).is_none());
}
