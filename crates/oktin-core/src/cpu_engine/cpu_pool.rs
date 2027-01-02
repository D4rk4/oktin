use super::*;
use oktin_loader::TensorDtype;
use oktin_quant::quant_ladder::f16_bits_to_f32;
use std::borrow::Cow;

/// IEEE-754 round-to-nearest-even conversion from `f32` to `bfloat16` bits.
#[inline]
pub fn f32_to_bf16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let exp = (bits >> 23) & 0xFF;
    if exp == 0xFF {
        // Preserve Inf/NaN payload as quiet NaN if non-zero mantissa.
        return if (bits & 0x007F_FFFF) != 0 {
            ((bits >> 16) as u16) | 0x0040
        } else {
            (bits >> 16) as u16
        };
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7FFF + lsb;
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

pub(crate) fn to_bf16_bytes<'a>(
    name: &str,
    dtype: TensorDtype,
    raw: &'a [u8],
) -> Result<Cow<'a, [u8]>, String> {
    match dtype {
        TensorDtype::BF16 => Ok(Cow::Borrowed(raw)),
        TensorDtype::F16 => {
            if !raw.len().is_multiple_of(2) {
                return Err(format!(
                    "tensor '{name}' has odd F16 byte length {}",
                    raw.len()
                ));
            }
            let mut out = Vec::with_capacity(raw.len());
            for c in raw.as_chunks::<2>().0 {
                let f = f16_bits_to_f32(u16::from_le_bytes([c[0], c[1]]));
                out.extend_from_slice(&f32_to_bf16_bits(f).to_le_bytes());
            }
            Ok(Cow::Owned(out))
        }
        TensorDtype::F32 => {
            if !raw.len().is_multiple_of(4) {
                return Err(format!(
                    "tensor '{name}' has invalid F32 byte length {}",
                    raw.len()
                ));
            }
            let mut out = Vec::with_capacity(raw.len() / 2);
            for c in raw.as_chunks::<4>().0 {
                let f = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                out.extend_from_slice(&f32_to_bf16_bits(f).to_le_bytes());
            }
            Ok(Cow::Owned(out))
        }
        other => Err(format!(
            "unsupported tensor dtype '{other:?}' for '{name}' on CPU backend (expected BF16, F16, or F32)"
        )),
    }
}

pub(crate) fn decode_tensor_to_f32(
    name: &str,
    dtype: TensorDtype,
    raw: &[u8],
) -> Result<Vec<f32>, String> {
    match dtype {
        TensorDtype::BF16 => {
            if !raw.len().is_multiple_of(2) {
                return Err(format!(
                    "tensor '{name}' has odd BF16 byte length {}",
                    raw.len()
                ));
            }
            Ok(decode_bf16(raw))
        }
        TensorDtype::F16 => {
            if !raw.len().is_multiple_of(2) {
                return Err(format!(
                    "tensor '{name}' has odd F16 byte length {}",
                    raw.len()
                ));
            }
            Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f16_bits_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect())
        }
        TensorDtype::F32 => {
            if !raw.len().is_multiple_of(4) {
                return Err(format!(
                    "tensor '{name}' has invalid F32 byte length {}",
                    raw.len()
                ));
            }
            Ok(raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect())
        }
        other => Err(format!(
            "unsupported tensor dtype '{other:?}' for '{name}' on CPU backend (expected BF16, F16, or F32)"
        )),
    }
}

/// Maximum number of prompt tokens processed together in one batched prefill step.
pub(crate) const PREFILL_CHUNK: usize = 64;
/// Minimum rows handled by one pool task (keeps scheduling overhead below the useful work).
pub(crate) const MIN_ROWS_PER_TASK: usize = 16;
/// Default repetition penalty, identical to the CUDA engine so CPU, GPU and Hybrid agree.
pub(crate) const DEFAULT_REPETITION_PENALTY: f32 = 1.12;
pub(crate) const DEFAULT_REPETITION_WINDOW: usize = 128;

pub use oktin_backend::math::{SamplingConfig, sample_logits};

use std::sync::atomic::{AtomicUsize, Ordering};

static ACTIVE_WORKERS: AtomicUsize = AtomicUsize::new(0);
static MAX_POOL_WORKERS: AtomicUsize = AtomicUsize::new(0);

/// Returns the maximum number of threads spawned in the CPU pool.
pub fn max_pool_threads() -> usize {
    let _ = cpu_pool();
    let max = MAX_POOL_WORKERS.load(Ordering::Relaxed);
    if max > 0 {
        max
    } else {
        rayon::current_num_threads().max(1)
    }
}

/// Returns the currently active worker target controlled by the Elastic Governor.
pub fn active_workers() -> usize {
    let max = max_pool_threads();
    let cur = ACTIVE_WORKERS.load(Ordering::Relaxed);
    if cur == 0 { max } else { cur.clamp(1, max) }
}

/// Dynamically adjusts the live active worker budget without respawning threads.
pub fn set_active_workers(n: usize) {
    let max = max_pool_threads();
    ACTIVE_WORKERS.store(n.clamp(1, max), Ordering::Relaxed);
}

/// Returns the number of worker threads currently active for CPU inference.
pub fn cpu_threads() -> usize {
    active_workers()
}

/// Parses comma-separated logical CPU IDs from `OKTIN_CPU_ORDER` (e.g., `"4,5,6,7"`).
/// Ignores whitespace, empty segments, and invalid entries.
pub(crate) fn parse_cpu_order(raw: &str) -> Vec<usize> {
    raw.split(',')
        .filter_map(|tok| tok.trim().parse::<usize>().ok())
        .collect()
}

/// Orders heterogeneous CPU IDs with highest `cpu_capacity` (big/P-cores) first.
/// Returns an empty `Vec` when capacities are homogeneous or fewer than 2 valid entries exist.
pub(crate) fn parse_cpu_capacity_entries(entries: &[(usize, &str)]) -> Vec<usize> {
    let mut parsed: Vec<(usize, u64)> = entries
        .iter()
        .filter_map(|&(cpu_id, raw)| {
            let cap = raw.trim().parse::<u64>().ok()?;
            (cap > 0).then_some((cpu_id, cap))
        })
        .collect();
    if parsed.len() < 2 {
        return Vec::new();
    }
    let first = parsed[0].1;
    if parsed.iter().all(|&(_, cap)| cap == first) {
        return Vec::new();
    }
    parsed.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    parsed.into_iter().map(|(cpu_id, _)| cpu_id).collect()
}

#[cfg(target_os = "linux")]
fn detect_linux_cpu_capacity_order() -> Vec<usize> {
    let Ok(read_dir) = std::fs::read_dir("/sys/devices/system/cpu") else {
        return Vec::new();
    };
    let mut raw_entries: Vec<(usize, String)> = Vec::new();
    for entry in read_dir.flatten() {
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        let Some(cpu_str) = name_str.strip_prefix("cpu") else {
            continue;
        };
        let Ok(cpu_id) = cpu_str.parse::<usize>() else {
            continue;
        };
        if let Ok(cap) = std::fs::read_to_string(entry.path().join("cpu_capacity")) {
            raw_entries.push((cpu_id, cap));
        }
    }
    let refs: Vec<(usize, &str)> = raw_entries
        .iter()
        .map(|(id, s)| (*id, s.as_str()))
        .collect();
    parse_cpu_capacity_entries(&refs)
}

pub(crate) fn cpu_pool() -> Option<&'static rayon::ThreadPool> {
    static POOL: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();
    POOL.get_or_init(|| {
        let mut cpu_order = std::env::var("OKTIN_CPU_ORDER")
            .ok()
            .map(|s| parse_cpu_order(&s))
            .unwrap_or_default();
        #[cfg(target_os = "linux")]
        if cpu_order.is_empty() {
            cpu_order = detect_linux_cpu_capacity_order();
        }
        let (cores, is_heterogeneous) = physical_cores_info();
        let default_active = if is_heterogeneous {
            cores.max(1)
        } else if cores >= 4 {
            cores - 1
        } else {
            cores.max(1)
        };
        let n = std::env::var("OKTIN_THREADS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&n| n > 0)
            .unwrap_or(default_active);
        MAX_POOL_WORKERS.store(n.max(1), Ordering::Relaxed);
        ACTIVE_WORKERS.store(n.max(1), Ordering::Relaxed);
        let mut builder = rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .thread_name(|i| format!("oktin-cpu-{i}"));
        #[cfg(target_os = "linux")]
        if !cpu_order.is_empty() {
            builder = builder.start_handler(move |idx| {
                const CPU_SET_WORDS: usize = 16; // 1024 CPUs (128 B Linux cpu_set_t)
                const MAX_CPUS: usize = CPU_SET_WORDS * 64;
                unsafe extern "C" {
                    fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const u64) -> i32;
                }
                let target_cpu = cpu_order[idx % cpu_order.len()];
                if target_cpu < MAX_CPUS {
                    let mut mask = [0u64; CPU_SET_WORDS];
                    mask[target_cpu / 64] = 1u64 << (target_cpu % 64);
                    // SAFETY: `mask` is 128-byte initialized POD; `pid = 0` targets only the calling worker thread.
                    unsafe {
                        let _ = sched_setaffinity(0, std::mem::size_of_val(&mask), mask.as_ptr());
                    }
                }
            });
        }
        #[cfg(not(target_os = "linux"))]
        let _ = cpu_order;
        builder.build().ok()
    })
    .as_ref()
}

#[inline]
pub(crate) fn run_in_cpu_pool<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    if let Some(pool) = cpu_pool() {
        if pool.current_thread_index().is_some() {
            f()
        } else {
            pool.install(f)
        }
    } else {
        f()
    }
}

/// Returns `(compute_cores, is_heterogeneous)`.
/// On Windows hybrid P/E CPUs, `compute_cores` is the P-core count (`EfficiencyClass == max`).
pub(crate) fn physical_cores_info() -> (usize, bool) {
    let logical = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    #[cfg(target_os = "linux")]
    {
        if let Ok(info) = std::fs::read_to_string("/proc/cpuinfo") {
            let mut cores = std::collections::HashSet::new();
            let mut physical_id = String::new();
            for line in info.lines() {
                if let Some(v) = line.strip_prefix("physical id") {
                    physical_id = v.trim_start_matches([' ', '\t', ':']).to_string();
                } else if let Some(v) = line.strip_prefix("core id") {
                    cores.insert((
                        physical_id.clone(),
                        v.trim_start_matches([' ', '\t', ':']).to_string(),
                    ));
                }
            }
            if !cores.is_empty() {
                return (cores.len().min(logical), false);
            }
        }
    }
    #[cfg(target_os = "macos")]
    {
        if let Ok(out) = std::process::Command::new("sysctl")
            .args(["-n", "hw.physicalcpu"])
            .output()
        {
            if out.status.success() {
                if let Ok(n) = String::from_utf8_lossy(&out.stdout).trim().parse::<usize>() {
                    if n > 0 {
                        return (n.min(logical), false);
                    }
                }
            }
        }
    }
    #[cfg(target_os = "windows")]
    {
        if let Some(info) = windows_physical_cores_info() {
            return (info.0.clamp(1, logical), info.1);
        }
        if logical > 2 {
            return ((logical / 2).max(1), false);
        }
    }
    (logical, false)
}

#[cfg(target_os = "windows")]
fn windows_physical_cores_info() -> Option<(usize, bool)> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetLogicalProcessorInformationEx(
            relationship_type: i32,
            buffer: *mut u8,
            returned_length: *mut u32,
        ) -> i32;
        fn GetLastError() -> u32;
    }
    const RELATION_PROCESSOR_CORE: i32 = 0;
    const ERROR_INSUFFICIENT_BUFFER: u32 = 122;

    let mut len: u32 = 0;
    // SAFETY: First call with null buffer queries required byte length.
    let ok = unsafe {
        GetLogicalProcessorInformationEx(RELATION_PROCESSOR_CORE, std::ptr::null_mut(), &mut len)
    };
    if ok != 0 || len == 0 {
        return None;
    }
    // SAFETY: `GetLastError` takes no pointers and reads the calling thread's last-error slot.
    if unsafe { GetLastError() } != ERROR_INSUFFICIENT_BUFFER {
        return None;
    }
    // Back the buffer with `u64` words so `SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX`
    // (8-byte aligned due to `KAFFINITY`) always meets its alignment contract.
    let mut words = vec![0u64; (len as usize).div_ceil(8)];
    // SAFETY: `words` provides at least `len` writable, 8-byte aligned bytes.
    let ok2 = unsafe {
        GetLogicalProcessorInformationEx(
            RELATION_PROCESSOR_CORE,
            words.as_mut_ptr().cast::<u8>(),
            &mut len,
        )
    };
    if ok2 == 0 {
        return None;
    }
    // SAFETY: `words` is initialized `u64` storage of length `words.len() * 8` bytes.
    let buf: &[u8] =
        unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), words.len() * 8) };
    let total = (len as usize).min(buf.len());
    let mut offset = 0usize;
    let mut classes: Vec<u8> = Vec::new();
    while offset + 10 <= total {
        let rel = i32::from_le_bytes([
            buf[offset],
            buf[offset + 1],
            buf[offset + 2],
            buf[offset + 3],
        ]);
        let size = u32::from_le_bytes([
            buf[offset + 4],
            buf[offset + 5],
            buf[offset + 6],
            buf[offset + 7],
        ]) as usize;
        if size < 10 || size > total - offset {
            break;
        }
        if rel == RELATION_PROCESSOR_CORE {
            // PROCESSOR_RELATIONSHIP.EfficiencyClass sits at offset + 9.
            classes.push(buf[offset + 9]);
        }
        offset += size;
    }
    if classes.is_empty() {
        return None;
    }
    let min_eff = *classes.iter().min().unwrap_or(&0);
    let max_eff = *classes.iter().max().unwrap_or(&0);
    if max_eff > min_eff {
        let p_cores = classes.iter().filter(|&&e| e == max_eff).count();
        Some((p_cores.max(1), true))
    } else {
        Some((classes.len(), false))
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) fn has_avx2_fma() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    })
}

#[cfg(test)]
mod tests {
    use super::{parse_cpu_capacity_entries, parse_cpu_order};

    #[test]
    fn parse_cpu_order_handles_whitespace_and_invalid_entries() {
        assert_eq!(parse_cpu_order("4, 5,6 ,7"), vec![4, 5, 6, 7]);
        assert_eq!(parse_cpu_order("0,,bad,-1,3"), vec![0, 3]);
        assert!(parse_cpu_order("   ").is_empty());
    }

    #[test]
    fn parse_cpu_capacity_orders_big_cores_first_and_skips_homogeneous() {
        let hybrid = [
            (0, "428\n"),
            (1, "428"),
            (4, "1024\n"),
            (5, "1024"),
            (6, "bad"),
        ];
        assert_eq!(parse_cpu_capacity_entries(&hybrid), vec![4, 5, 0, 1]);

        let homogeneous = [(0, "1024"), (1, "1024"), (2, "1024")];
        assert!(parse_cpu_capacity_entries(&homogeneous).is_empty());
        assert!(parse_cpu_capacity_entries(&[(0, "1024")]).is_empty());
        assert!(parse_cpu_capacity_entries(&[]).is_empty());
    }
}
