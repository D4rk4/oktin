//! Causal target verification. Row zero consumes the last committed token.
//! Row i predicts draft[i] and the last row predicts a bonus token. Only
//! predictions through the first disagreement can be used.
use super::{
    Buf, DeviceWeight, F, H, Hybrid, Linear, Mixer, Raw, Result, Span, VOCAB, check, graph,
    oktin_cuda_memcpy_d2h, oktin_cuda_memcpy_h2d, owl35_copy,
};
use oktin_owl::{
    qwen35::{CONTEXT, GraphKey},
    speculate::accepted,
};
use std::ptr;

const MAX_ROWS: usize = 3;
unsafe extern "C" {
    fn owl35_verify_q4(
        w: Raw,
        scales: Raw,
        x: F,
        out: F,
        m: i32,
        n: i32,
        k: i32,
        stream: Raw,
    ) -> i32;
    fn owl35_verify_head(w: Raw, x: F, work: Raw, tokens: Raw, m: i32, stream: Raw) -> i32;
}

#[derive(Clone, Copy)]
pub(super) enum OutputMode<'a> {
    None,
    Last,
    All(&'a Verifier),
}

#[derive(Default)]
pub(super) struct Stats {
    pub blocks: usize,
    pub proposed: usize,
    pub accepted: usize,
    pub rollbacks: usize,
}

impl Linear {
    pub(super) fn verify_rows(&self, x: &Buf, out: &Buf, rows: usize, stream: Raw) -> Result<()> {
        assert!((2..=MAX_ROWS).contains(&rows));
        assert!(rows * self.k * 4 <= x.bytes() && rows * self.n * 4 <= out.bytes());
        // SAFETY: Model upload checked each matrix. Input/output allocations
        // are disjoint, and the two small BF16 projections use aligned rows.
        unsafe {
            match &self.weight {
                DeviceWeight::Q4 { data, scales } => check(owl35_verify_q4(
                    data.as_ptr(),
                    scales.as_ptr(),
                    x.as_f32_ptr(),
                    out.as_f32_ptr(),
                    rows as i32,
                    self.n as i32,
                    self.k as i32,
                    stream,
                )),
                DeviceWeight::Bf16(_) => {
                    for r in 0..rows {
                        check(self.weight.gemv(
                            x.as_f32_ptr().add(r * self.k),
                            out.as_f32_ptr().add(r * self.n),
                            self.n as i32,
                            self.k as i32,
                        ))?;
                    }
                    Ok(())
                }
            }
        }
    }
}

pub(super) struct Verifier {
    // Separate graph namespace: identical shapes in prefill have different
    // arithmetic, produce only one token and must never hit this graph.
    graphs: Option<graph::Graphs>,
    winners: Buf,
    tokens: Buf,
    checkpoint: Buf,
}

fn recurrent_buffers(decoder: &Hybrid) -> impl Iterator<Item = &Buf> {
    decoder
        .layers
        .iter()
        .filter_map(|layer| match &layer.mixer {
            Mixer::Gdn { history, state, .. } => Some([history, state]),
            Mixer::Attention { .. } => None,
        })
        .flatten()
}

impl Verifier {
    pub fn new(decoder: &Hybrid) -> Result<Self> {
        let bytes = recurrent_buffers(decoder).map(Buf::bytes).sum();
        Ok(Self {
            graphs: decoder.graphs.as_ref().map(|_| graph::Graphs::default()),
            winners: Buf::alloc(MAX_ROWS * 256 * size_of::<u64>())?,
            tokens: Buf::alloc(MAX_ROWS * size_of::<u32>())?,
            checkpoint: Buf::alloc(bytes)?,
        })
    }

    pub fn score(&self, head: &Linear, x: &Buf, rows: usize, stream: Raw) -> Result<()> {
        let DeviceWeight::Bf16(weight) = &head.weight else {
            return Err("verification needs BF16 head".into());
        };
        assert_eq!((head.n, head.k), (VOCAB, H));
        assert!((2..=MAX_ROWS).contains(&rows) && rows * H * 4 <= x.bytes());
        // SAFETY: checked shape, full vocabulary and one reduction workspace per row.
        unsafe {
            check(owl35_verify_head(
                weight.as_ptr(),
                x.as_f32_ptr(),
                self.winners.as_ptr(),
                self.tokens.as_ptr(),
                rows as i32,
                stream,
            ))
        }
    }

    fn copy_state(&self, decoder: &Hybrid, restore: bool) -> Result<()> {
        let mut offset = 0;
        for buf in recurrent_buffers(decoder) {
            let end = offset + buf.bytes();
            assert!(end <= self.checkpoint.bytes());
            // SAFETY: stable live buffers, disjoint checkpoint and stream-zero
            // ordering with graph execution and the synchronous result copy.
            unsafe {
                let saved = self.checkpoint.as_ptr().byte_add(offset);
                let live = buf.as_ptr();
                let (dst, src) = if restore {
                    (live, saved)
                } else {
                    (saved, live)
                };
                check(owl35_copy(dst, src, buf.bytes()))?;
            }
            offset = end;
        }
        Ok(())
    }

    pub fn run(
        &mut self,
        decoder: &mut Hybrid,
        token: u32,
        draft: &[u32],
        stats: &mut Stats,
    ) -> Result<Vec<u32>> {
        let rows = draft.len() + 1;
        let pos = decoder.span.pos as usize;
        if !(2..=MAX_ROWS).contains(&rows)
            || pos == 0
            || pos + rows > CONTEXT
            || token as usize >= VOCAB
            || draft.iter().any(|&v| v as usize >= VOCAB)
            || decoder.span.pos < decoder.span.first + decoder.span.height * decoder.span.width
        {
            return Err("invalid speculative token block".into());
        }
        let mut input = [token; MAX_ROWS];
        input[1..rows].copy_from_slice(draft);
        let s = Span {
            count: rows as i32,
            ..decoder.span
        };
        let t = &decoder.scratch;
        self.copy_state(decoder, false)?;
        // SAFETY: upload only the live rows and update the position outside capture.
        unsafe {
            check(oktin_cuda_memcpy_h2d(
                t.ids.as_ptr(),
                input.as_ptr().cast(),
                rows * 4,
            ))?;
            check(oktin_cuda_memcpy_h2d(
                t.position.as_ptr(),
                ptr::from_ref(&s).cast(),
                size_of::<Span>(),
            ))?;
        }
        let mut graphs = self.graphs.take();
        let launch = if let Some(g) = graphs.as_mut() {
            let key = GraphKey::for_chunk(pos, rows, rows, false, true)
                .ok_or("invalid verification graph")?;
            g.run(key, None, |stream| {
                decoder.enqueue(
                    s,
                    ptr::null_mut(),
                    rows,
                    OutputMode::All(self),
                    stream,
                    key.capacity,
                )
            })
        } else {
            decoder.enqueue(
                s,
                ptr::null_mut(),
                rows,
                OutputMode::All(self),
                ptr::null_mut(),
                0,
            )
        };
        self.graphs = graphs;
        launch?;
        let mut target = vec![0u32; rows];
        // SAFETY: the target writes one full-vocabulary argmax ID per row.
        unsafe {
            check(oktin_cuda_memcpy_d2h(
                target.as_mut_ptr().cast(),
                self.tokens.as_ptr(),
                rows * 4,
            ))?;
        }
        stats.blocks += 1;
        stats.proposed += draft.len();
        let matched = accepted(draft, &target);
        stats.accepted += matched;
        if matched == draft.len() && target[matched] < VOCAB as u32 {
            decoder.span.pos += rows as i32;
            return Ok(target);
        }

        // Recurrent state is destructive; KV is append-only. Restoring the
        // matrices/history and retaining the old position hides every tentative
        // KV row. Scalar replay overwrites the accepted prefix and emits the
        // target correction. Never use a prediction after a rejected token.
        stats.rollbacks += 1;
        self.copy_state(decoder, true)?;
        let mut corrected = Vec::with_capacity(matched + 1);
        for (i, &id) in input[..=matched].iter().enumerate() {
            let prediction = decoder.decode(id)?;
            corrected.push(prediction);
            if draft.get(i) != Some(&prediction) {
                break;
            }
        }
        Ok(corrected)
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Mixer, Span, oktin_cuda_memcpy_d2h};
    use super::*;
    use crate::Runner;
    use std::path::Path;

    fn live_state(decoder: &Hybrid) -> Result<Vec<u8>> {
        let mut state = Vec::new();
        let mut push = |buf: &Buf, len: usize| -> Result<()> {
            assert!(len <= buf.bytes());
            let start = state.len();
            state.resize(start + len, 0u8);
            // SAFETY: the host slice and active device region both contain len bytes.
            unsafe {
                check(oktin_cuda_memcpy_d2h(
                    state[start..].as_mut_ptr().cast(),
                    buf.as_ptr(),
                    len,
                ))
            }
        };
        for b in recurrent_buffers(decoder) {
            push(b, b.bytes())?;
        }
        for layer in &decoder.layers {
            if let Mixer::Attention { kc, vc, .. } = &layer.mixer {
                let len = decoder.span.pos as usize * super::super::KV * 2;
                push(kc, len)?;
                push(vc, len)?;
            }
        }
        Ok(state)
    }

    #[test]
    #[ignore = "requires CUDA and OKTIN_MODEL_DIR containing a supported hybrid checkpoint"]
    fn live_verification_parity() -> Result<()> {
        let path = std::env::var_os("OKTIN_MODEL_DIR").ok_or("missing OKTIN_MODEL_DIR")?;
        let Runner::Hybrid(mut worker) = Runner::load(Path::new(&path))? else {
            return Err("hybrid checkpoint required".into());
        };
        let prompt = worker
            .tok
            .encode("Count from one to ten, separated by commas.", false)?;
        let decoder = &mut worker.decoder;
        let mut verifier = Verifier::new(decoder)?;
        let start = |d: &mut Hybrid| -> Result<u32> {
            d.span = Span::default();
            d.consume(prompt.get_ids(), ptr::null_mut())?;
            d.next()
        };
        let first = start(decoder)?;
        let mut next = first;
        let mut reference = Vec::new();
        for _ in 0..6 {
            next = decoder.decode(next)?;
            reference.push(next);
        }
        let state = live_state(decoder)?;
        for (len, accepted) in [(2, 2), (2, 0), (2, 1), (1, 1), (1, 0), (2, 2)] {
            assert_eq!(start(decoder)?, first);
            let mut draft = reference[..len].to_vec();
            if accepted < len {
                draft[accepted] = (draft[accepted] + 1) % VOCAB as u32;
            }
            let mut stats = Stats::default();
            let mut actual = verifier.run(decoder, first, &draft, &mut stats)?;
            assert_eq!(stats.accepted, accepted);
            assert_eq!(stats.rollbacks, usize::from(accepted < len));
            assert_eq!(actual, reference[..accepted + 1]);
            assert_eq!(decoder.span.pos as usize, prompt.len() + actual.len());
            while actual.len() < reference.len() {
                actual.push(decoder.decode(*actual.last().unwrap())?);
            }
            assert_eq!(actual, reference);
            let check = live_state(decoder)?;
            assert!(
                state == check,
                "live KV, convolution or recurrent state differs"
            );
        }
        Ok(())
    }
}
