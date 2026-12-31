use super::*;
use serde_json::json;
#[test]
fn selects_each_weight_namespace_and_rejects_wrong_architecture() {
    let mut cfg = json!({"model_type":"xlm-roberta","architectures":["XLMRobertaModel"],"hidden_size":1024,"num_hidden_layers":24,"num_attention_heads":16,"intermediate_size":4096,"vocab_size":250002,"layer_norm_eps":1e-5,"pad_token_id":1,"max_position_embeddings":8194,"type_vocab_size":1,"hidden_act":"gelu"});
    assert_eq!(Kind::from_config(&cfg).unwrap(), Kind::Embed);
    let shapes = Kind::Embed.weights();
    assert_eq!(shapes.len(), 389);
    assert_eq!(
        shapes[0],
        (
            "embeddings.word_embeddings.weight".into(),
            vec![250002, 1024]
        )
    );
    assert_eq!(
        shapes[5],
        (
            "encoder.layer.0.attention.self.query.weight".into(),
            vec![1024, 1024]
        )
    );
    cfg["architectures"] = json!(["XLMRobertaForSequenceClassification"]);
    assert_eq!(Kind::from_config(&cfg).unwrap(), Kind::Rank);
    let weights = Kind::Rank.weights();
    assert_eq!(weights.len(), 393);
    assert!(weights[5].0.starts_with("roberta.encoder."));
    assert_eq!(
        weights[391],
        ("classifier.out_proj.weight".into(), vec![1, 1024])
    );
    for key in [
        "pad_token_id",
        "hidden_act",
        "model_type",
        "layer_norm_eps",
        "architectures",
    ] {
        let mut bad = cfg.clone();
        bad[key] = Value::Null;
        assert!(Kind::from_config(&bad).is_err(), "{key}");
    }
}
#[test]
fn dimensions_match_the_encoder_and_classifier() {
    let w = Kind::Rank.weights();
    assert_eq!(w[2].1, [1, 1024]);
    assert_eq!(w[3].1, [1024]);
    for layer in w[5..389].as_chunks::<16>().0 {
        assert_eq!(layer[8].1, [1024]);
        assert_eq!(layer[10].1, [4096, 1024]);
        assert_eq!(layer[11].1, [4096]);
        assert_eq!(layer[12].1, [1024, 4096]);
        assert_eq!(layer[14].1, [1024]);
    }
    assert_eq!(w[392].1, [1]);
    for (kind, model, length, limit) in [
        (Kind::Embed, "BAAI/bge-m3", 8192, 4),
        (Kind::Rank, "BAAI/bge-reranker-v2-m3", 1024, 32),
    ] {
        assert_eq!(
            (kind.model(), kind.length(), kind.limit()),
            (model, length, limit)
        );
    }
}
#[test]
fn packing_never_crosses_max_tokens_or_drops_a_row() {
    let lens = [6, 4, 9, 2, 2];
    assert_eq!(batches(&lens, 10).unwrap(), vec![0..2, 2..3, 3..5]);
    assert!(batches(&[0], 10).is_err());
    assert!(batches(&[11], 10).is_err());
    assert!(batches(&[], 10).unwrap().is_empty());
    assert_eq!(batches(&[10, 4, 6, 10], 10).unwrap(), [0..1, 1..3, 3..4]);
}
#[test]
fn unit_vectors_reject_empty_and_nonfinite_results() {
    let mut v = vec![3., 4.];
    normalize(&mut v).unwrap();
    assert_eq!(v, [0.6, 0.8]);
    for mut bad in [vec![], vec![0.; 1024], vec![f32::NAN], vec![f32::INFINITY]] {
        assert!(normalize(&mut bad).is_err());
    }
}
#[test]
fn rerank_preserves_indices_and_supports_both_contracts() {
    let r = rank_response(
        &["bad", "good", "other"],
        &[-5., 4., 0.],
        false,
        true,
        false,
    )
    .unwrap();
    assert_eq!(r[0]["index"], 1);
    assert_eq!(r[0]["text"], "good");
    assert_eq!(r[1]["score"], 0.5);
    assert!(r[0]["score"].as_f64().unwrap() > 0.98);
    assert_eq!(r[2]["index"], 0);
    assert!(r[2]["score"].as_f64().unwrap() < 0.01);
    assert!(rank_response(&["bad"], &[], false, false, false).is_err());
    let r = rank_response(&["bad", "good", "other"], &[-5., 4., 0.], true, false, true).unwrap();
    assert_eq!(r["results"][0]["relevance_score"], 4.);
    assert!(rank_response(&["bad"], &[f32::NAN], false, false, false).is_err());
}
#[test]
fn rejects_empty_or_oversized_requests() {
    for case in [
        json!([]),
        json!([""]),
        json!([null]),
        json!(["x", "y", "z", "a", "b"]),
    ] {
        assert!(texts(&case, 4).is_err());
    }
    assert_eq!(texts(&json!("hello"), 1).unwrap(), ["hello"]);
    assert_eq!(texts(&json!(["a", "b"]), 2).unwrap(), ["a", "b"]);
}
#[test]
fn detects_lost_special_tokens_or_a_broken_unigram_model() {
    assert!(check_encoding(&[0, 43, 2], false).is_ok());
    assert!(check_encoding(&[0, 43, 2, 2, 100, 2], true).is_ok());
    assert!(check_encoding(&[0, 43, 2, 100, 2], true).is_err());
    assert!(check_encoding(&[0, 2], false).is_err());
    assert!(check_encoding(&[1, 43, 2], false).is_err());
    assert!(check_encoding(&[0, 43, 1], false).is_err());
    assert!(check_encoding(&[0, 250002, 2], false).is_err());
}
#[test]
fn raw_ids_require_valid_nonempty_sequences() {
    assert_eq!(
        inputs::token_arrays(&json!([0, 44, 2]), 4).unwrap(),
        [vec![0, 44, 2]]
    );
    assert_eq!(
        inputs::token_arrays(&json!([[1], [2, 3]]), 2).unwrap(),
        [vec![1], vec![2, 3]]
    );
    for bad in [
        json!([250002]),
        json!([[-1]]),
        json!([[]]),
        json!([]),
        json!([[0], [1], [2]]),
        json!([3, "a"]),
    ] {
        assert!(inputs::token_arrays(&bad, 2).is_err());
    }
}
