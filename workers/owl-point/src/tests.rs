use super::*;
use std::collections::VecDeque;
fn png(boxes: &[[usize; 4]], bg: u8, fg: u8) -> String {
    let mut data = vec![bg; 500 * 300];
    for &[l, t, r, b] in boxes {
        for y in t..=b {
            for x in l..=r {
                if x == l || x == r || y == t || y == b {
                    data[y * 500 + x] = fg
                }
            }
        }
    }
    let mut bytes = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut bytes, 500, 300);
        enc.set_color(png::ColorType::Grayscale);
        enc.write_header().unwrap().write_image_data(&data).unwrap();
    }
    STANDARD.encode(bytes)
}
fn run(mut payload: Value, boxes: &[[usize; 4]], answers: &[&str]) -> Value {
    payload["png"] = json!(png(boxes, 255, 0));
    let job = Job::parse(&serde_json::to_vec(&payload).unwrap()).unwrap();
    let mut q: VecDeque<_> = answers.iter().collect();
    let value = job
        .propose(|_, _, _| Ok((q.pop_front().unwrap().to_string(), Some(7))))
        .unwrap();
    assert!(q.is_empty());
    assert_eq!(value["requires_review"], true);
    value
}
#[test]
fn rejects_invalid_backend_points() {
    for s in [
        "{}",
        "null",
        "[1,2]",
        r#"{"point_2d":[0.0,12]}"#,
        r#"{"point_2d":[1,2,3]}"#,
        r#"{"point_2d":[-1,2]}"#,
        r#"{"point_2d":[true,1]}"#,
        r#"{"point_2d":[1001,1]}"#,
        r#"{"point_2d":[1,2],"x":3}"#,
        r#"{"point_2d":[1,2],"point_2d":null}"#,
        r#"{"point_2d":null} junk"#,
    ] {
        assert!(parse_point(s).is_err(), "{s}");
    }
    assert_eq!(parse_point(r#"{"point_2d":null}"#).unwrap(), None);
}
#[test]
fn one_target_and_exact_plan() {
    let image = png(&[], 255, 0);
    for mut v in [
        json!({"target":""}),
        json!({"target":"T","row":"x"}),
        json!({"target":"x","verify":1}),
        json!({"steps":["a"],"confirmed":["a"]}),
        json!({"steps":["a","b"],"confirmed":["b"]}),
        json!({"row":"x","control":" "}),
    ] {
        v["png"] = json!(image);
        assert!(Job::parse(&serde_json::to_vec(&v).unwrap()).is_err())
    }
    let req = json!({"png":image,"steps":["x","x","y"],"confirmed":["x"]});
    assert_eq!(
        Job::parse(&serde_json::to_vec(&req).unwrap())
            .unwrap()
            .target,
        "x"
    );
}
#[test]
fn verify_and_bounds() {
    let text = r#"{"point_2d":[1000,0]}"#;
    let r = run(json!({"target":"T","verify":true}), &[], &[text, "no"]);
    assert_eq!(r["visible"], false);
    assert!(r["xy"].is_null());
    let r = run(json!({"target":"T","verify":true}), &[], &[text, "yes"]);
    assert_eq!(r["xy"], json!([499.0, 0.0]));
}
#[test]
fn confirms_aligned_field() {
    let boxes = [
        [40, 40, 128, 52],
        [352, 40, 422, 52],
        [40, 80, 128, 92],
        [352, 80, 422, 92],
    ];
    let first = r#"{"point_2d":[452,290]}"#;
    let payload = json!({"target":"Fan mode value"});
    let r = run(
        payload.clone(),
        &boxes,
        &[first, r#"{"point_2d":[160,290]}"#],
    );
    assert_eq!(r["raw_point_2d"], json!([452, 290]));
    assert_eq!(r["point_2d"], json!([775, 288]));
    for s in [r#"{"point_2d":[160,155]}"#, r#"{"point_2d":null}"#] {
        let r = run(payload.clone(), &boxes, &[first, s]);
        assert!(r["point_2d"].is_null());
    }
}
#[test]
fn checkbox_only_when_unique() {
    let p = r#"{"point_2d":[196,354]}"#;
    let boxes = [[100, 100, 112, 112]];
    let r = run(json!({"target":"checkbox in a row"}), &boxes, &[p]);
    assert_eq!(r["point_2d"], json!([213, 355]));
    assert_eq!(
        run(json!({"target":"button"}), &boxes, &[p])["point_2d"],
        json!([196, 354])
    );
    let both = [[100, 100, 112, 112], [116, 100, 128, 112]];
    assert_eq!(
        run(
            json!({"target":"флажок"}),
            &both,
            &[r#"{"point_2d":[229,354]}"#]
        )["point_2d"],
        json!([229, 354])
    );
}
#[test]
fn row_proposals_use_the_label_y() {
    let r = run(
        json!({"control":"edit","row":"abc"}),
        &[],
        &[r#"{"point_2d":[800,111]}"#, r#"{"point_2d":[23,293]}"#],
    );
    assert_eq!(r["point_2d"], json!([800, 293]));
}
#[test]
fn rejects_broken_png_and_ambiguous_request() {
    for data in [
        json!({"target":"go","png":"AA=="}),
        json!({"png":"?!" ,"target":"x"}),
        json!({"target":"x","control":"y","row":"z","png":png(&[],255,0)}),
    ] {
        assert!(Job::parse(&serde_json::to_vec(&data).unwrap()).is_err())
    }
}
#[test]
fn rejects_small_and_animated_png() {
    for animated in [false, true] {
        let mut bytes = Vec::new();
        let side = if animated { 64 } else { 24 };
        {
            let mut e = png::Encoder::new(&mut bytes, side, side);
            if animated {
                e.set_animated(1, 0).unwrap();
            }
            e.write_header()
                .unwrap()
                .write_image_data(&vec![0; (side * side) as usize])
                .unwrap();
        }
        assert!(Frame::decode(&bytes).is_err());
    }
}
#[test]
fn no_refinement_on_non_unique_or_distant_control() {
    let pt = r#"{"point_2d":[229,354]}"#;
    let both = [[100, 100, 112, 112], [116, 100, 128, 112]];
    for boxes in [&both[..], &[[240, 100, 252, 112]][..], &[][..]] {
        assert_eq!(
            run(json!({"target":"checkbox"}), boxes, &[pt])["point_2d"],
            json!([229, 354])
        );
    }
}

#[test]
fn target_limit_applies_to_characters_after_trimming() {
    let image = png(&[], 255, 0);
    for n in [512, 513] {
        let request = json!({"png":image,"target":format!(" {} ","я".repeat(n))});
        assert_eq!(
            Job::parse(&serde_json::to_vec(&request).unwrap()).is_ok(),
            n == 512
        );
    }
}
