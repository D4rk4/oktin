//! A point-format drafter. Proposals depend only on generated token IDs.
//! The decoder evaluates the full vocabulary for every proposed position.
#[derive(Clone, Copy)]
pub struct Drafter {
    open: u32,
    digits: [u32; 10],
    separator: [u32; 2],
}

impl Drafter {
    pub fn from_tokenizer(tok: &tokenizers::Tokenizer) -> Option<Self> {
        let token = |text: &str| {
            let ids = tok.encode(text, false).ok()?;
            let &[id] = ids.get_ids() else { return None };
            (tok.decode(&[id], true).ok()? == text).then_some(id)
        };
        let mut digits = [0; 10];
        for (i, id) in digits.iter_mut().enumerate() {
            *id = token(&i.to_string())?;
        }
        Some(Self {
            open: token("[")?,
            digits,
            separator: [token(",")?, token(" ")?],
        })
    }

    /// Stop the single-token loop at the first likely verification point.
    pub fn stride(&self, answer: &[u32], remaining: usize) -> usize {
        if answer == [self.open] && remaining > 3 {
            3
        } else {
            remaining
        }
    }

    /// Only speculate if at least one additional target prediction fits.
    pub fn propose(&self, answer: &[u32], remaining: usize) -> &[u32] {
        let Some((&first, rest)) = answer.split_first() else {
            return &[];
        };
        if first != self.open || remaining < 2 {
            return &[];
        }
        let digits = rest
            .iter()
            .take_while(|id| self.digits.contains(id))
            .count();
        let start = match &rest[digits..] {
            [] if digits == 3 || rest == [self.digits[0]] => 0,
            [comma] if digits > 0 && *comma == self.separator[0] => 1,
            _ => return &[],
        };
        &self.separator[start..2.min(start + remaining - 1)]
    }
}

/// A request can opt out but cannot enable a disabled worker. No checkpoint
/// name or model-specific token IDs participate in this decision.
pub fn enabled(worker: bool, point: bool, request: &serde_json::Value) -> bool {
    worker && point && request["speculative"] != false
}

/// Return the length of the matching prefix. A mismatched token invalidates
/// every prediction conditioned on it, even if a later ID happens to match.
pub fn accepted(draft: &[u32], target: &[u32]) -> usize {
    draft.iter().zip(target).take_while(|(a, b)| a == b).count()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn speculation_requires_both_opt_in_and_the_point_contract() {
        let req = serde_json::json!({"speculative": true});
        assert!(!enabled(false, true, &req));
        assert!(!enabled(true, false, &req));
        assert!(enabled(true, true, &req));
        assert!(!enabled(
            true,
            true,
            &serde_json::json!({"speculative":false})
        ));
    }

    #[test]
    fn proposal_uses_only_generated_syntax_and_reserves_a_bonus() {
        let d = Drafter {
            open: 50,
            digits: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
            separator: [11, 12],
        };
        assert_eq!(d.stride(&[50], 32), 3);
        assert_eq!(d.stride(&[50], 2), 2);
        assert_eq!(d.propose(&[50, 1, 2, 3], 12), [11, 12]);
        assert_eq!(d.propose(&[50, 1, 2, 3], 2), [11]);
        assert_eq!(d.propose(&[50, 1, 2, 11], 11), [12]);
        assert_eq!(d.propose(&[50, 0], 3), [11, 12]);
        assert!(d.propose(&[50, 1, 2, 3], 1).is_empty());
        assert!(d.propose(&[50, 1, 2, 3, 4], 7).is_empty());
        assert!(d.propose(&[50, 1, 2, 11, 12], 7).is_empty());
        assert!(d.propose(&[51, 1, 2, 3], 7).is_empty());
    }

    #[test]
    fn reject_all_predictions_after_the_first_disagreement() {
        let guess = [11, 12];
        assert_eq!(accepted(&guess, &[11, 12, 7]), 2);
        assert_eq!(accepted(&guess, &[11, 6, 7]), 1);
        assert_eq!(accepted(&guess, &[0, 12, 7]), 0);
        assert_eq!(accepted(&guess, &[248046, 12, 7]), 0);
    }
}
