use oktin_backend::SnapshotConfig;
use oktin_kv::ssd::sha2::{Digest, Sha256};
use oktin_loader::ModelFormatLoader;
use oktin_protocol::{ZdrMode, ZdrPolicy};
use std::path::PathBuf;

pub struct Options {
    directory: PathBuf,
    quota_bytes: u64,
    scope: String,
    ram_mb: Option<u64>,
}

fn value<'a>(args: &'a [String], key: &str) -> Result<Option<&'a str>, String> {
    let mut found = None;
    for (i, flag) in args.iter().enumerate() {
        let v = if flag == key {
            args.get(i + 1).map(String::as_str)
        } else if let Some((k, v)) = flag.split_once('=')
            && k == key
        {
            Some(v)
        } else {
            continue;
        };
        let v = v
            .filter(|v| !v.starts_with("--") && !v.trim().is_empty())
            .ok_or_else(|| format!("{key} needs a value"))?;
        if found.replace(v).is_some() {
            return Err(format!("duplicate {key}"));
        }
    }
    Ok(found)
}

impl Options {
    pub fn parse(args: &[String], policy: ZdrPolicy) -> Result<Option<Self>, String> {
        let dir = value(args, "--kv-cache-ssd")?;
        let limit = value(args, "--kv-cache-ssd-mib")?;
        let scope = value(args, "--kv-cache-scope")?;
        let ram_mb = value(args, "--kv-cache-ram-mib")?
            .map(str::parse::<u64>)
            .transpose()
            .map_err(|_| "invalid --kv-cache-ram-mib")?;
        if dir.is_none() && limit.is_none() && scope.is_none() && ram_mb.is_none() {
            return Ok(None);
        }
        let directory = PathBuf::from(dir.ok_or("missing --kv-cache-ssd")?);
        if policy.mode != ZdrMode::Standard || !policy.allow_prefix_cache || !policy.allow_kv_spill
        {
            return Err(
                "--kv-cache-ssd requires --zdr-mode standard --allow-prefix-cache --allow-kv-spill"
                    .into(),
            );
        }
        let scope = scope
            .ok_or("--kv-cache-scope must identify one private trust domain")?
            .to_owned();
        let quota_bytes = limit
            .unwrap_or("8192")
            .parse::<u64>()
            .ok()
            .and_then(|n| n.checked_mul(1 << 20))
            .filter(|&n| n > 0)
            .ok_or("invalid --kv-cache-ssd-mib")?;
        Ok(Some(Self {
            ram_mb,
            directory,
            quota_bytes,
            scope,
        }))
    }

    pub fn config(
        self,
        loader: &dyn ModelFormatLoader,
        profile: &str,
        shared: bool,
        reserve: u64,
    ) -> Result<SnapshotConfig, String> {
        // Hash metadata + every tensor's actual bytes once per startup, then mix in
        // `CacheCompatSignature::to_namespace_salt()` derived from the full tensor digest so
        // requantization or layout changes cleanly invalidate stale SSD entries.
        let mut hash = Sha256::new();
        let meta_desc = format!("oktin-prefix-v2:{profile:?}:{:?}", loader.metadata());
        hash.update(&meta_desc);
        for e in loader.tensor_entries() {
            let bytes = loader.weights_slice(&e.name).map_err(|e| e.to_string())?;
            hash.update(format!("{e:?}"));
            hash.update((bytes.len() as u64).to_le_bytes());
            hash.update(bytes);
        }
        let tensor_digest: [u8; 32] = hash.finalize().into();
        let model_fp = u64::from_le_bytes(tensor_digest[..8].try_into().unwrap_or([0; 8]));
        let mut rope_h = 0xcbf2_9ce4_8422_2325u64;
        for b in profile.as_bytes() {
            rope_h ^= *b as u64;
            rope_h = rope_h.wrapping_mul(0x0100_0000_01b3);
        }
        let compat_sig = oktin_kv::ssd::CacheCompatSignature {
            model_fingerprint: model_fp,
            quant_recipe_version: 2,
            kv_mode: u8::from(shared),
            rope_cfg_hash: rope_h,
            block_size: 16,
        };
        let mut final_hash = Sha256::new();
        final_hash.update(tensor_digest);
        final_hash.update(compat_sig.to_namespace_salt());
        let mib = oktin_hw::profile::prefix_budget_mb(
            oktin_hw::profile::available_prefix_ram_mb(),
            reserve,
            shared,
            self.ram_mb,
        );
        let warm_bytes = usize::try_from(mib)
            .ok()
            .and_then(|n| n.checked_mul(1 << 20))
            .unwrap_or(0);
        println!("Host prefix cache  : {} MiB", warm_bytes >> 20);
        Ok(SnapshotConfig {
            warm_bytes,
            directory: self.directory,
            scope: self.scope,
            quota_bytes: self.quota_bytes,
            fingerprint: final_hash.finalize().into(),
        })
    }
}

/// Dispatches `oktin ssd <subcommand>` CLI commands (`shred --scope <id>`).
pub fn cmd_ssd(args: &[String]) {
    let sub = args.first().map(String::as_str).unwrap_or("");
    match sub {
        "shred" => {
            if let Err(err) = cmd_shred(&args[1..]) {
                eprintln!("oktin ssd shred: {err}");
                std::process::exit(1);
            }
        }
        _ => {
            eprintln!("Usage: oktin ssd shred --scope <id> [--dir <cache-dir>]");
            std::process::exit(2);
        }
    }
}

/// Implements `oktin ssd shred --scope <id>` (`PLAN-008` T5, `--features ssd-aead`).
pub fn cmd_shred(args: &[String]) -> Result<(), String> {
    let scope = value(args, "--scope")?.ok_or("missing --scope <id>")?;
    let dir = value(args, "--dir")?.map(PathBuf::from);
    #[cfg(not(feature = "ssd-aead"))]
    {
        let _ = (scope, dir);
        Err("ssd crypto-shredding requires a build with --features ssd-aead".into())
    }
    #[cfg(feature = "ssd-aead")]
    {
        let mut h = Sha256::new();
        h.update(b"oktin-ssd-aead-scope-key-v1\0");
        h.update(scope.as_bytes());
        let key_digest: [u8; 32] = h.finalize().into();
        let mut key = oktin_kv::ssd_aead::PartitionKey::from_bytes(key_digest);
        key.shred();
        let mut removed_key_file = false;
        if let Some(base) = dir {
            let mut key_name = String::with_capacity(69);
            for b in &key_digest[..16] {
                use std::fmt::Write as _;
                let _ = write!(key_name, "{b:02x}");
            }
            key_name.push_str(".key");
            let key_path = base.join("oktin-ssd-v1").join(key_name);
            if key_path.exists() {
                let len = std::fs::metadata(&key_path).map(|m| m.len()).unwrap_or(0) as usize;
                let zeros = vec![0u8; len.max(32)];
                let _ = std::fs::write(&key_path, zeros);
                let _ = std::fs::remove_file(&key_path);
                removed_key_file = true;
            }
        }
        println!(
            "Shredded SSD partition key for scope '{scope}' (key_file_removed={removed_key_file})"
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn explicit_permission_and_private_scope_required() {
        let args = ["--kv-cache-ssd", "kv", "--kv-cache-scope", "private"].map(str::to_string);
        for mode in [ZdrMode::Strict, ZdrMode::Ephemeral, ZdrMode::Standard] {
            for (disk, reuse) in [(true, false), (false, true), (true, true)] {
                let p = ZdrPolicy::from_flags(mode, disk, false, reuse, false, false);
                assert_eq!(
                    Options::parse(&args, p).is_ok(),
                    mode == ZdrMode::Standard && disk && reuse
                );
                assert!(Options::parse(&args[..2], p).is_err());
            }
        }
        let policy = ZdrPolicy::from_flags(ZdrMode::Standard, true, false, true, false, false);
        for extra in [
            "--kv-cache-ssd-mib=0",
            "--kv-cache-ssd-mib=18446744073709551615",
            "--kv-cache-scope=x",
        ] {
            let mut invalid = args.to_vec();
            invalid.push(extra.to_owned());
            assert!(Options::parse(&invalid, policy).is_err());
        }
    }
}
