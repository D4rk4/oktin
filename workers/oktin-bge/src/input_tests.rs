use super::*;
use tokenizers::{
    models::wordlevel::WordLevel, pre_tokenizers::whitespace::WhitespaceSplit,
    processors::roberta::RobertaProcessing,
};

fn sample(kind: Kind) -> Inputs {
    // A six-token vocabulary keeps truncation and offset tests independent of model files.
    let vocab = ["<s>", "<pad>", "</s>", "<unk>", "a", "猫"]
        .into_iter()
        .enumerate()
        .map(|(id, word)| (word.into(), id as u32))
        .collect();
    let model = WordLevel::builder()
        .vocab(vocab)
        .unk_token("<unk>".into())
        .build()
        .unwrap();
    let mut tokenizer = Tokenizer::new(model);
    tokenizer.add_special_tokens(&[
        tokenizers::AddedToken::from("<s>", true),
        tokenizers::AddedToken::from("</s>", true),
    ]);
    tokenizer
        .with_pre_tokenizer(Some(WhitespaceSplit))
        .with_post_processor(Some(
            RobertaProcessing::new(("</s>".into(), 2), ("<s>".into(), 0))
                .trim_offsets(false)
                .add_prefix_space(false),
        ));
    Inputs { tokenizer, kind }
}

#[test]
fn raw_ids_bypass_text_special_tokens_and_respect_limits() {
    let inputs = sample(Kind::Embed);
    assert_eq!(
        inputs.decode(&json!({"ids":[0,4,2]})).unwrap(),
        json!(["a"])
    );
    assert_eq!(
        inputs
            .decode(&json!({"ids":[0,4,2],"skip_special_tokens":false}))
            .unwrap(),
        json!(["<s> a </s>"])
    );
    assert_eq!(
        inputs.embeddings(&json!(["猫", "a"])).unwrap(),
        [vec![0, 5, 2], vec![0, 4, 2]]
    );
    assert_eq!(inputs.embeddings(&json!([4, 5])).unwrap(), [vec![4, 5]]);
    assert_eq!(
        inputs.embeddings(&json!([[4], [5]])).unwrap(),
        [vec![4], vec![5]]
    );
    assert_eq!(
        inputs.embeddings(&json!(vec![4; 8192])).unwrap()[0].len(),
        8192
    );
    assert!(inputs.embeddings(&json!(vec![4; 8193])).is_err());
    assert_eq!(
        inputs.decode(&json!({"ids":[4,5]})).unwrap(),
        json!(["a 猫"])
    );
    assert!(inputs.decode(&json!({"ids":[250002]})).is_err());
}

#[test]
fn one_pair_keeps_both_separators_and_query_order() {
    let mut input = sample(Kind::Rank);
    input.configure(&json!({})).unwrap();
    assert_eq!(input.encode("猫", Some("a")).unwrap(), [0, 5, 2, 2, 4, 2]);
    assert!(input.encode("猫", Some("")).is_err());
    let batch = input.tokenize(&json!({"inputs":"猫 a"})).unwrap();
    assert_eq!(batch[0][0]["start"], Value::Null);
    assert_eq!(
        batch[0][1],
        json!({"text":"猫","id":5,"start":0,"stop":3,"special":false})
    );
    assert_eq!(batch[0][2]["start"], 4);
    let plain = input
        .tokenize(&json!({"inputs":"猫 a","add_special_tokens":false}))
        .unwrap();
    assert_eq!(plain[0].as_array().unwrap().len(), 2);
}

#[test]
fn truncation_is_request_local_and_counts_special_tokens() {
    let mut input = sample(Kind::Rank);
    let long = format!("猫 {}猫", "a ".repeat(1022));
    input
        .configure(&json!({"truncation_direction":"Left"}))
        .unwrap();
    let left = input.encode(&long, None).unwrap();
    assert_eq!((left.len(), left[1], left[1022]), (1024, 4, 5));
    input.configure(&json!({})).unwrap();
    let right = input.encode(&long, None).unwrap();
    assert_eq!((right.len(), right[1], right[1022]), (1024, 5, 4));
    input.configure(&json!({"truncate":false})).unwrap();
    assert!(input.encode(&long, None).is_err());
    assert_eq!(input.encode(&"a ".repeat(1022), None).unwrap().len(), 1024);
    for req in [
        json!({"truncate":"yes"}),
        json!({"prompt_name":"unknown"}),
        json!({"truncation_direction":"middle"}),
    ] {
        assert!(input.configure(&req).is_err());
    }
}
