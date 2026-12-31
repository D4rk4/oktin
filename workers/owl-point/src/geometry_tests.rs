use super::*;

fn frame(w: usize, h: usize, bg: u8) -> Frame {
    Frame {
        w,
        h,
        gray: vec![bg; w * h],
    }
}

fn outline(f: &mut Frame, x: usize, y: usize, w: usize, h: usize, color: u8) {
    for j in 0..h {
        for i in 0..w {
            if i == 0 || i + 1 == w || j == 0 || j + 1 == h {
                f.gray[(j + y) * f.w + i + x] = color
            }
        }
    }
}

#[test]
fn accepts_minimum_side_and_converts_rgb_to_luma() {
    let mut image = vec![];
    {
        let mut e = png::Encoder::new(&mut image, 32, 32);
        e.set_color(png::ColorType::Rgb);
        let mut data = vec![255; 32 * 32 * 3];
        data[..9].copy_from_slice(&[255, 0, 0, 0, 255, 0, 0, 0, 255]);
        e.write_header().unwrap().write_image_data(&data).unwrap();
    }
    let decoded = Frame::decode(&image).unwrap();
    assert_eq!(decoded.gray.len(), 1024);
    assert_eq!(&decoded.gray[..4], &[76, 150, 29, 255]);
}

#[test]
fn boxes_at_each_edge_require_the_entire_search_window() {
    for (x, y, found) in [
        (22, 22, true),
        (77, 77, true),
        (21, 50, false),
        (78, 50, false),
        (50, 21, false),
        (50, 78, false),
    ] {
        let mut f = frame(100, 100, 255);
        outline(&mut f, x - 4, y - 4, 9, 9, 0);
        let p = f.checkbox(x as f64, y as f64);
        assert_eq!(p.is_some(), found, "{x},{y}");
    }
}

#[test]
fn box_contrast_size_aspect_and_distance() {
    for (bg, fg, ok) in [
        (30, 70, true),
        (70, 30, true),
        (230, 191, false),
        (10, 240, true),
    ] {
        let mut f = frame(100, 100, bg);
        outline(&mut f, 45, 45, 10, 10, fg);
        assert_eq!(f.checkbox(50., 50.).is_some(), ok);
    }
    for (w, h, ok) in [
        (7, 7, true),
        (6, 6, false),
        (7, 9, true),
        (10, 7, false),
        (26, 26, true),
        (27, 27, false),
    ] {
        let mut f = frame(100, 100, 255);
        outline(&mut f, 50 - w / 2, 50 - h / 2, w, h, 0);
        assert_eq!(f.checkbox(50., 50.).is_some(), ok, "{w}x{h}");
    }
    let mut f = frame(100, 100, 0);
    outline(&mut f, 45, 45, 10, 10, 255);
    assert_eq!(f.checkbox(59., 50.), Some([500, 500]));
    assert_eq!(f.checkbox(60., 50.), None);
}

#[test]
fn rejects_broken_edges_and_nonsquare_components() {
    for (edge, ok) in [(8, false), (9, true)] {
        let mut mask = [false; 45 * 45];
        for i in 0..20 {
            mask[i] = i < edge - 1 || i == 19;
            mask[45 * 19 + i] = true;
            mask[45 * i] = true;
            mask[45 * i + 19] = true;
        }
        assert_eq!(square(&mut mask, 0).is_some(), ok);
        assert!(!mask.contains(&true));
    }
    let mut corners = [false; 45 * 45];
    for i in [0, 44, 45, 45 * 44, 45 * 45 - 1] {
        corners[i] = true
    }
    for i in [0, 44, 45 * 44, 45 * 45 - 1] {
        assert!(corners[i]);
        assert!(square(&mut corners, i).is_none());
    }
}

fn form(left: usize, start: usize, end: usize) -> Frame {
    let mut f = frame(300, 300, 255);
    outline(&mut f, 20, 129, 60, 10, 0);
    outline(&mut f, left, 175, 60, 10, 0);
    outline(&mut f, 200, 129, 30, 10, 0);
    outline(&mut f, start, 175, end + 1 - start, 10, 0);
    f
}

#[test]
fn matches_only_a_gap_in_a_repeated_column() {
    let f = form(29, 209, 249);
    let bounds = Some([129, 138, 20, 79, 200, 229]);
    for (x, y, want) in [
        (90., 126., true),
        (90., 141., true),
        (90., 125., false),
        (90., 142., false),
        (82., 130., false),
        (83., 130., true),
        (196., 130., true),
        (197., 130., false),
    ] {
        assert_eq!(f.field(x, y), if want { bounds } else { None }, "{x},{y}");
    }
    for (left, start, end, ok) in [
        (30, 200, 229, false),
        (20, 210, 239, false),
        (21, 210, 238, true),
        (21, 210, 240, false),
    ] {
        assert_eq!(form(left, start, end).field(100., 130.).is_some(), ok);
    }
    for (x, y, ok) in [
        (17.1, 126., true),
        (81.9, 141., true),
        (16., 130., false),
        (83., 130., false),
        (40., 125., false),
        (40., 142., false),
    ] {
        let p = f.normalized(x, y);
        let result = f
            .refine("Fan value", [400, 440], &mut |label| {
                assert_eq!(label, "Fan");
                Ok(Some(p))
            })
            .unwrap();
        assert_eq!(result.0.is_some(), ok, "{x},{y}");
    }
}

#[test]
fn separates_lines_and_requires_clear_space_between_columns() {
    assert_eq!(
        spans(
            [true, false, false, true, false, false, false, true].into_iter(),
            3
        ),
        [(0, 3), (7, 7)]
    );
    for (y, h, gap, ok) in [
        (0, 10, 40, false),
        (1, 7, 15, true),
        (1, 6, 40, false),
        (1, 55, 111, true),
        (1, 56, 120, false),
        (1, 10, 20, false),
        (1, 10, 21, true),
        (190, 10, 40, false),
    ] {
        let mut f = frame(300, 200, 255);
        outline(&mut f, 10, y, 40, h, 200);
        outline(&mut f, 49 + gap, y, 40, h, 200);
        assert_eq!(!f.lines(100).is_empty(), ok, "{y},{h},{gap}");
    }
    let mut f = form(20, 200, 229);
    for (i, p) in f.gray.iter_mut().enumerate() {
        *p = (i % 256) as u8;
    }
    assert!(f.lines(130).is_empty());
}

#[test]
fn scans_a_component_from_the_bottom_right_and_respects_row_edges() {
    let mut mask = [false; 45 * 45];
    for i in 0..7 {
        mask[i] = true;
        mask[6 * 45 + i] = true;
        mask[i * 45] = true;
        mask[i * 45 + 6] = true;
    }
    assert_eq!(square(&mut mask, 6 * 45 + 6), Some((3.5, 3.5, 7.)));
    assert!(!mask.contains(&true));
    let mut pair = [false; 45 * 45];
    pair[0] = true;
    pair[45] = true;
    assert!(square(&mut pair, 45).is_none());
    assert!(!pair[0]);
}

#[test]
fn lines_detect_dark_themes_and_exclude_clipped_text() {
    let mut f = frame(200, 300, 0);
    for y in [70, 200] {
        outline(&mut f, 10, y, 14, 20, 255);
        outline(&mut f, 50, y, 14, 20, 255);
        outline(&mut f, 150, y, 15, 20, 255);
    }
    assert_eq!(f.lines(109), [[70, 89, 10, 63, 150, 164]]);
    assert_eq!(f.lines(111).len(), 2);
}

#[test]
fn checkbox_at_midpoint_and_majority_thresholds() {
    let mut f = frame(100, 100, 100);
    f.gray[28 * 100 + 28] = 200;
    outline(&mut f, 45, 45, 10, 10, 0);
    assert_eq!(f.checkbox(50., 50.), Some([500, 500]));
    let mut f = frame(100, 100, 200);
    for i in 0..976 {
        let x = i % 45;
        let y = i / 45;
        let y = if y < 11 { y } else { y + 23 };
        f.gray[(28 + y) * 100 + 28 + x] = 0;
    }
    outline(&mut f, 45, 45, 10, 10, 0);
    assert_eq!(f.checkbox(50., 50.), Some([500, 500]));
}
