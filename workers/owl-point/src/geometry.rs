use crate::{Point, Result};
use std::io::Cursor;
pub(crate) struct Frame {
    pub w: usize,
    pub h: usize,
    gray: Vec<u8>,
}
type Line = [usize; 6];
type Proposal = (Option<Point>, Option<&'static str>);

impl Frame {
    pub fn decode(bytes: &[u8]) -> Result<Self> {
        let mut d = png::Decoder::new(Cursor::new(bytes));
        d.set_transformations(png::Transformations::normalize_to_color8());
        d.set_limits(png::Limits {
            bytes: 80 * 1024 * 1024,
        });
        let mut reader = d.read_info()?;
        let (w, h) = (reader.info().width as usize, reader.info().height as usize);
        if w.min(h) < 32 || w > 16_777_216 / h || reader.info().animation_control.is_some() {
            return Err("invalid image dimensions or animation".into());
        }
        let mut rgb = vec![0u8; reader.output_buffer_size().ok_or("invalid PNG")?];
        let info = reader.next_frame(&mut rgb)?;
        reader.finish()?;
        let gray = rgb[..info.buffer_size()]
            .chunks_exact(info.color_type.samples())
            .map(|px| match px {
                [r, g, b, ..] => {
                    ((19595 * u32::from(*r) + 38470 * u32::from(*g) + 7471 * u32::from(*b) + 32768)
                        >> 16) as u8
                }
                _ => px[0],
            })
            .collect();
        Ok(Self { w, h, gray })
    }
    pub fn xy(&self, p: Point) -> [f64; 2] {
        let axis = |v: u16, n: usize| (f64::from(v) * n as f64 / 1000.).min((n - 1) as f64);
        [axis(p[0], self.w), axis(p[1], self.h)]
    }
    fn normalized(&self, x: f64, y: f64) -> Point {
        [
            (x * 1000. / self.w as f64).round_ties_even() as u16,
            (y * 1000. / self.h as f64).round_ties_even() as u16,
        ]
    }
    pub fn refine(
        &self,
        target: &str,
        p: Point,
        lookup: &mut impl FnMut(&str) -> Result<Option<Point>>,
    ) -> Result<Proposal> {
        let lower = target.to_lowercase();
        let words: Vec<_> = lower
            .split(|c: char| !c.is_alphanumeric() && c != '_')
            .collect();
        let [x, y] = self.xy(p);
        if words
            .iter()
            .any(|s| matches!(*s, "checkbox" | "флажок" | "чекбокс"))
            || words.windows(2).any(|s| s == ["check", "box"])
        {
            if let Some(center) = self.checkbox(x, y) {
                return Ok((Some(center), Some("checkbox")));
            }
        } else if target.len() > 6
            && lower.ends_with(" value")
            && let Some([top, bottom, l, r, start, end]) = self.field(x, y)
        {
            let label = target[..target.len() - 6].trim_end();
            let valid = lookup(label)?.is_some_and(|pt| {
                let [ax, ay] = self.xy(pt);
                (l as f64 - 3. ..=r as f64 + 3.).contains(&ax)
                    && (top as f64 - 3. ..=bottom as f64 + 3.).contains(&ay)
            });
            if !valid {
                return Ok((None, Some("unconfirmed_row")));
            }
            return Ok((
                Some(self.normalized(
                    (start + end + 1) as f64 / 2.,
                    (top + bottom + 1) as f64 / 2.,
                )),
                Some("field"),
            ));
        }
        Ok((Some(p), None))
    }
    fn checkbox(&self, x: f64, y: f64) -> Option<Point> {
        let a = x.round_ties_even() as usize;
        let b = y.round_ties_even() as usize;
        if a < 22 || b < 22 || a + 22 >= self.w || b + 22 >= self.h {
            return None;
        }
        let mut roi = [0; 45 * 45];
        for (j, row) in roi.chunks_mut(45).enumerate() {
            let i = (b + j - 22) * self.w + a - 22;
            row.copy_from_slice(&self.gray[i..i + 45])
        }
        let lo = *roi.iter().min()?;
        let hi = *roi.iter().max()?;
        if hi - lo < 40 {
            return None;
        }
        let cut = (u16::from(hi) + u16::from(lo)).div_ceil(2) as u8;
        let dark = roi.iter().filter(|&&v| v < cut).count() <= (45 * 45) / 2;
        let mut mask = roi.map(|v| (v < cut) == dark);
        let mut result = None;
        for i in 0..mask.len() {
            if !mask[i] {
                continue;
            }
            if let Some((cx, cy, side)) = square(&mut mask, i) {
                let sx = (a - 22) as f64 + cx;
                let sy = (b - 22) as f64 + cy;
                if (x - sx).hypot(y - sy) < side {
                    if result.is_some() {
                        return None;
                    }
                    result = Some(self.normalized(sx, sy))
                }
            }
        }
        result
    }
    fn lines(&self, y: usize) -> Vec<Line> {
        let top = y.saturating_sub(110);
        let bottom = (y + 111).min(self.h);
        let strip = &self.gray[top * self.w..bottom * self.w];
        let mut histogram = [0usize; 256];
        for &v in strip {
            histogram[v as usize] += 1;
        }
        let bg = (0..256).rev().max_by_key(|&i| histogram[i]).unwrap();
        if histogram[bg] * 2 < strip.len() {
            return vec![];
        }
        let ink = |v: u8| v.abs_diff(bg as u8) >= 55;
        let rows = spans(
            strip
                .chunks_exact(self.w)
                .map(|row| row.iter().copied().any(ink)),
            3,
        );
        let mut lines = vec![];
        for (t, b) in rows {
            let height = b + 1 - t;
            if !(7..=55).contains(&height) || t == 0 || b + 1 == bottom - top {
                continue;
            }
            let xs = spans(
                (0..self.w).map(|x| (t..=b).any(|i| ink(strip[i * self.w + x]))),
                12.max((height as f64 * 1.35).round_ties_even() as usize),
            );
            if let [(l, r), (start, end)] = xs[..]
                && start - r > height * 2
            {
                lines.push([top + t, top + b, l, r, start, end])
            }
        }
        lines
    }
    fn field(&self, x: f64, y: f64) -> Option<Line> {
        let rows = self.lines(y.round_ties_even() as usize);
        let mut eligible = rows.iter().filter(|r| {
            r[0] as f64 - 3. <= y
                && y <= r[1] as f64 + 3.
                && r[3] as f64 + 3. < x
                && x < r[4] as f64 - 3.
        });
        let line = *eligible.next()?;
        if eligible.next().is_some() {
            return None;
        }
        rows.iter()
            .any(|r| {
                *r != line
                    && r[2].abs_diff(line[2]) < 10
                    && (r[5].abs_diff(line[5]) < 10 || r[4].abs_diff(line[4]) < 10)
            })
            .then_some(line)
    }
}
fn spans(values: impl Iterator<Item = bool>, gap: usize) -> Vec<(usize, usize)> {
    let mut v: Vec<(usize, usize)> = vec![];
    for (i, on) in values.enumerate() {
        if !on {
            continue;
        }
        if let Some(last) = v.last_mut()
            && i - last.1 <= gap
        {
            last.1 = i
        } else {
            v.push((i, i))
        }
    }
    v
}
fn square(mask: &mut [bool; 45 * 45], i: usize) -> Option<(f64, f64, f64)> {
    let mut todo = vec![i];
    mask[i] = false;
    let (mut x, mut y) = ([0usize; 45], [0usize; 45]);
    while let Some(p) = todo.pop() {
        x[p % 45] += 1;
        y[p / 45] += 1;
        for (valid, next) in [
            (p % 45 > 0, p.wrapping_sub(1)),
            (p % 45 < 44, p + 1),
            (p >= 45, p.wrapping_sub(45)),
            (p < 45 * 44, p + 45),
        ] {
            if valid && mask[next] {
                mask[next] = false;
                todo.push(next)
            }
        }
    }
    let ends = |a: &[usize]| {
        (
            a.iter().position(|&n| n > 0).unwrap(),
            a.iter().rposition(|&n| n > 0).unwrap(),
        )
    };
    let (l, r) = ends(&x);
    let (t, b) = ends(&y);
    let (w, h) = (r + 1 - l, b + 1 - t);
    if w.min(h) < 7
        || w.max(h) > 26
        || w.abs_diff(h) > 2
        || x[l].min(x[r]).min(y[t]).min(y[b]) * 100 < w.min(h) * 45
    {
        return None;
    }
    Some((
        (l + r + 1) as f64 / 2.,
        (t + b + 1) as f64 / 2.,
        w.min(h) as f64,
    ))
}

#[cfg(test)]
#[path = "geometry_tests.rs"]
mod tests;
