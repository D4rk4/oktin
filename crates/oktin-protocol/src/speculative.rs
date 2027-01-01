/// A process startup choice. Absence preserves legacy configuration, including
/// the distinction between an explicit opt-out and no preference.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpeculativeMode {
    Off,
    Ngram,
    Draft,
    Mtp,
    Dflash2,
}

impl SpeculativeMode {
    pub const ENV: &'static str = "OKTIN_SPECULATIVE";

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Ngram => "ngram",
            Self::Draft => "draft",
            Self::Mtp => "mtp",
            Self::Dflash2 => "dflash2",
        }
    }

    /// Scan startup arguments, skipping values such as a literal system prompt.
    /// An explicit CLI value wins even when the environment value is invalid.
    pub fn resolve(
        args: &[String],
        env: Option<&str>,
        value_flags: &[&str],
    ) -> Result<Option<Self>, &'static str> {
        let mut cli = None;
        let mut args = args.iter().map(String::as_str);
        while let Some(arg) = args.next() {
            let raw = match arg {
                "--" => break,
                "--speculative" => args.next().ok_or("missing --speculative mode")?,
                _ if value_flags.contains(&arg) => {
                    args.next();
                    continue;
                }
                _ => match arg.strip_prefix("--speculative=") {
                    Some(raw) => raw,
                    None => continue,
                },
            };
            if cli.replace(raw).is_some() {
                return Err("duplicate --speculative mode");
            }
        }
        let Some(raw) = cli.or(env) else {
            return Ok(None);
        };
        let modes = [
            Self::Off,
            Self::Ngram,
            Self::Draft,
            Self::Mtp,
            Self::Dflash2,
        ];
        modes.into_iter().find(|mode| mode.as_str() == raw)
            .map(Some)
            .ok_or("expected --speculative or OKTIN_SPECULATIVE to be off, ngram, draft, mtp or dflash2")
    }
}

#[cfg(test)]
mod tests {
    use super::SpeculativeMode as Mode;

    #[test]
    fn cli_overrides_environment_and_missing_is_distinct_from_off() {
        assert_eq!(Mode::resolve(&[], None, &[]), Ok(None));
        for mode in [
            Mode::Off,
            Mode::Ngram,
            Mode::Draft,
            Mode::Mtp,
            Mode::Dflash2,
        ] {
            let args = ["--speculative", mode.as_str()].map(String::from);
            assert_eq!(Mode::resolve(&args, Some("bad"), &[]), Ok(Some(mode)));
            assert_eq!(Mode::resolve(&[], Some(mode.as_str()), &[]), Ok(Some(mode)));
        }
        let args = [
            "--system",
            "--speculative",
            "--speculative=off",
            "--",
            "--speculative",
        ]
        .map(String::from);
        assert_eq!(
            Mode::resolve(&args, Some("draft"), &["--system"]),
            Ok(Some(Mode::Off))
        );
    }

    #[test]
    fn invalid_or_duplicate_explicit_values_do_not_fall_back() {
        for args in [
            vec!["--speculative"],
            vec!["--speculative="],
            vec!["--speculative", "--q4"],
            vec!["--speculative", "auto"],
            vec!["--speculative=off", "--speculative", "ngram"],
        ] {
            let args = args.into_iter().map(String::from).collect::<Vec<_>>();
            assert!(Mode::resolve(&args, Some("off"), &[]).is_err());
        }
        assert!(Mode::resolve(&[], Some("unknown"), &[]).is_err());
    }
}
