//! Elastic Resource Governor for coexistence (`shared`), full-silicon (`dedicated`),
//! and adaptive (`auto`) execution across laptops, desktops, servers, and ARM64 SBCs.

use std::fmt;
#[cfg(any(target_os = "linux", target_os = "android"))]
use std::fs;
#[cfg(any(target_os = "linux", target_os = "android"))]
use std::path::Path;

/// Live-switchable resource governance profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GovernorMode {
    /// Adapts smoothly between `Shared` and `Dedicated` based on host pressure.
    #[default]
    Auto,
    /// Protects OS/desktop compositor headroom with adaptive yields and thermal backoff.
    Shared,
    /// Unlocks full silicon bandwidth with minimal safety floor and zero voluntary yields.
    Dedicated,
}

impl GovernorMode {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "shared" | "coexist" => Some(Self::Shared),
            "dedicated" | "full" | "max" => Some(Self::Dedicated),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Shared => "shared",
            Self::Dedicated => "dedicated",
        }
    }
}

impl fmt::Display for GovernorMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// User-selectable OOM/memory guard tier (inspired by oMLX memory-guard profiles).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MemoryGuardTier {
    /// Conservative headroom: caps hot AI RAM to ~60% of available (keeps OS/desktop responsive).
    Safe,
    /// Default balanced headroom: caps hot AI RAM to ~75% of available.
    #[default]
    Balanced,
    /// Maximum capacity: caps hot AI RAM to ~90% of available (min 512 MB safety floor).
    Aggressive,
}

impl MemoryGuardTier {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Safe => "safe",
            Self::Balanced => "balanced",
            Self::Aggressive => "aggressive",
        }
    }
}

/// Parses `--memory-guard <safe|balanced|aggressive|NG>` (e.g. `safe`, `aggressive`, `12` / `12g` / `12gb`).
pub fn parse_memory_guard(raw: &str) -> Option<(MemoryGuardTier, Option<u64>)> {
    let s = raw.trim().to_ascii_lowercase();
    match s.as_str() {
        "safe" => Some((MemoryGuardTier::Safe, None)),
        "balanced" | "default" => Some((MemoryGuardTier::Balanced, None)),
        "aggressive" | "max" => Some((MemoryGuardTier::Aggressive, None)),
        _ => {
            let num = s
                .strip_suffix("gb")
                .or_else(|| s.strip_suffix('g'))
                .unwrap_or(&s);
            let gb = num.parse::<u64>().ok()?;
            if gb == 0 {
                return None;
            }
            Some((MemoryGuardTier::Balanced, Some(gb.saturating_mul(1024))))
        }
    }
}

/// Computes effective hot RAM budget (MB) enforcing OOM safety floor and optional explicit cap.
pub fn apply_memory_guard(
    total_mb: u64,
    avail_mb: u64,
    tier: MemoryGuardTier,
    cap_mb: Option<u64>,
) -> u64 {
    let floor_mb = match tier {
        MemoryGuardTier::Safe => 2048,
        MemoryGuardTier::Balanced => 1024,
        MemoryGuardTier::Aggressive => 512,
    };
    let pct = match tier {
        MemoryGuardTier::Safe => 60,
        MemoryGuardTier::Balanced => 75,
        MemoryGuardTier::Aggressive => 90,
    };
    let base = avail_mb.min(total_mb);
    let safe_avail = base.saturating_sub(floor_mb);
    let tier_budget = (base.saturating_mul(pct) / 100).min(safe_avail);
    let guarded = match cap_mb {
        Some(cap) => tier_budget.min(cap),
        None => tier_budget,
    };
    guarded.max(if base > 256 { 256 } else { base })
}

pub use oktin_protocol::TrimLevel;

/// Parsed Linux Pressure Stall Information (PSI) reading from `/proc/pressure/*`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PsiSample {
    pub some_avg10: f32,
    pub some_avg60: f32,
    pub full_avg10: f32,
    pub full_avg60: f32,
}

/// Parses Linux `/proc/pressure/memory` or `/proc/pressure/cpu` contents.
pub fn parse_psi_pressure(contents: &str) -> PsiSample {
    let mut sample = PsiSample::default();
    for line in contents.lines() {
        let mut parts = line.split_whitespace();
        let kind = parts.next().unwrap_or("");
        let mut avg10 = 0.0f32;
        let mut avg60 = 0.0f32;
        for kv in parts {
            if let Some(v) = kv.strip_prefix("avg10=") {
                avg10 = v.parse::<f32>().unwrap_or(0.0);
            } else if let Some(v) = kv.strip_prefix("avg60=") {
                avg60 = v.parse::<f32>().unwrap_or(0.0);
            }
        }
        match kind {
            "some" => {
                sample.some_avg10 = avg10;
                sample.some_avg60 = avg60;
            }
            "full" => {
                sample.full_avg10 = avg10;
                sample.full_avg60 = avg60;
            }
            _ => {}
        }
    }
    sample
}

/// Reads Linux `/proc/pressure/memory` if available.
pub fn read_psi_memory() -> PsiSample {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        if let Ok(text) = fs::read_to_string("/proc/pressure/memory") {
            return parse_psi_pressure(&text);
        }
    }
    PsiSample::default()
}

/// Reads Linux `/proc/pressure/cpu` if available.
pub fn read_psi_cpu() -> PsiSample {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        if let Ok(text) = fs::read_to_string("/proc/pressure/cpu") {
            return parse_psi_pressure(&text);
        }
    }
    PsiSample::default()
}

/// Reads Linux `/proc/pressure/io` if available (zero-fork NVMe/disk contention sensor).
#[inline(never)]
pub fn read_psi_io() -> PsiSample {
    #[cfg(target_os = "linux")]
    {
        if let Ok(text) = fs::read_to_string("/proc/pressure/io") {
            return parse_psi_pressure(&text);
        }
    }
    PsiSample::default()
}

/// Parses Linux `/proc/vmstat` returning `(pswpin, pswpout)` page counters.
pub fn parse_vmstat_swap(contents: &str) -> Option<(u64, u64)> {
    let mut pswpin = None;
    let mut pswpout = None;
    for line in contents.lines() {
        let mut it = line.split_whitespace();
        match it.next() {
            Some("pswpin") => pswpin = it.next().and_then(|v| v.parse::<u64>().ok()),
            Some("pswpout") => pswpout = it.next().and_then(|v| v.parse::<u64>().ok()),
            _ => {}
        }
        if pswpin.is_some() && pswpout.is_some() {
            break;
        }
    }
    Some((pswpin?, pswpout?))
}

/// Reads Linux `/proc/vmstat` swap page counters (`(pswpin, pswpout)`).
#[inline(never)]
pub fn read_swap_activity() -> Option<(u64, u64)> {
    #[cfg(target_os = "linux")]
    {
        let text = fs::read_to_string("/proc/vmstat").ok()?;
        parse_vmstat_swap(&text)
    }
    #[cfg(not(target_os = "linux"))]
    None
}

/// Detects whether AC/mains power is online (`Some(true)` = AC, `Some(false)` = battery).
#[inline(never)]
pub fn read_ac_online() -> Option<bool> {
    #[cfg(target_os = "linux")]
    {
        let entries = fs::read_dir("/sys/class/power_supply").ok()?;
        let mut saw_supply = false;
        for entry in entries.flatten() {
            let p = entry.path();
            let kind = fs::read_to_string(p.join("type")).unwrap_or_default();
            let kind = kind.trim();
            if matches!(kind, "Mains" | "USB")
                && let Ok(online) = fs::read_to_string(p.join("online"))
            {
                saw_supply = true;
                if online.trim() == "1" {
                    return Some(true);
                }
            }
        }
        saw_supply.then_some(false)
    }
    #[cfg(not(target_os = "linux"))]
    None
}

/// Reads the hottest GPU temperature (°C) directly from Linux `hwmon` sysfs (zero-fork).
#[inline(never)]
pub fn read_gpu_temp_sysfs_c() -> Option<f32> {
    #[cfg(target_os = "linux")]
    {
        let entries = fs::read_dir("/sys/class/hwmon").ok()?;
        let mut hottest: Option<f32> = None;
        for entry in entries.flatten() {
            let dir = entry.path();
            let Ok(name) = fs::read_to_string(dir.join("name")) else {
                continue;
            };
            let name = name.trim();
            if !matches!(name, "amdgpu" | "i915" | "xe" | "nouveau" | "nvidia") {
                continue;
            }
            if let Ok(files) = fs::read_dir(&dir) {
                for f in files.flatten() {
                    let fname = f.file_name();
                    let s = fname.to_string_lossy();
                    if s.starts_with("temp")
                        && s.ends_with("_input")
                        && let Ok(raw) = fs::read_to_string(f.path())
                        && let Some(c) = parse_thermal_millic(&raw)
                    {
                        hottest = Some(hottest.map_or(c, |prev| prev.max(c)));
                    }
                }
            }
        }
        hottest
    }
    #[cfg(not(target_os = "linux"))]
    None
}

/// Applies Linux process I/O scheduling priority (`ioprio_set`, best-effort class).
/// Uses priority `7` (soft/background) during contention or cold-load coexistence, and `4` otherwise.
#[inline(never)]
pub fn apply_io_qos(soft: bool) -> bool {
    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    {
        #[cfg(target_arch = "x86_64")]
        const SYS_IOPRIO_SET: i64 = 251;
        #[cfg(target_arch = "aarch64")]
        const SYS_IOPRIO_SET: i64 = 30;
        const IOPRIO_WHO_PROCESS: i32 = 1;
        const IOPRIO_CLASS_BE: i32 = 2;
        const IOPRIO_CLASS_SHIFT: i32 = 13;
        let data = if soft { 7 } else { 4 };
        let ioprio = (IOPRIO_CLASS_BE << IOPRIO_CLASS_SHIFT) | data;
        unsafe extern "C" {
            fn syscall(num: i64, ...) -> i64;
        }
        // SAFETY: Standard Linux ioprio_set(IOPRIO_WHO_PROCESS, 0, ioprio) targeting calling process.
        unsafe { syscall(SYS_IOPRIO_SET, IOPRIO_WHO_PROCESS, 0i32, ioprio) == 0 }
    }
    #[cfg(not(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    )))]
    {
        let _ = soft;
        true
    }
}

/// Parses a thermal zone temperature value (millidegrees C on Linux sysfs) to °C.
pub fn parse_thermal_millic(raw: &str) -> Option<f32> {
    let val = raw.trim().parse::<i64>().ok()?;
    if val <= -40_000 || val >= 200_000 {
        return None;
    }
    Some(val as f32 / 1000.0)
}

/// Reads the hottest valid temperature (°C) across `/sys/class/thermal/thermal_zone*/temp`.
pub fn read_thermal_max_c() -> Option<f32> {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        let base = Path::new("/sys/class/thermal");
        let entries = fs::read_dir(base).ok()?;
        let mut hottest: Option<f32> = None;
        for entry in entries.flatten() {
            let name = entry.file_name();
            if !name.to_string_lossy().starts_with("thermal_zone") {
                continue;
            }
            let temp_path = entry.path().join("temp");
            if let Ok(raw) = fs::read_to_string(temp_path)
                && let Some(c) = parse_thermal_millic(&raw)
            {
                hottest = Some(hottest.map_or(c, |prev| prev.max(c)));
            }
        }
        hottest
    }
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    None
}

/// CPU topology summary supporting homogeneous cores, x86 P/E, and ARM `big.LITTLE`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CoreTopology {
    pub logical_cores: usize,
    pub big_cores: usize,
    pub little_cores: usize,
}

/// Detects big/LITTLE or P/E topology using Linux `cpu_capacity` sysfs entries when present.
pub fn detect_core_topology(logical_cores: usize) -> CoreTopology {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        let base = Path::new("/sys/devices/system/cpu");
        let mut caps: Vec<u64> = Vec::new();
        if let Ok(entries) = fs::read_dir(base) {
            for entry in entries.flatten() {
                let name = entry.file_name();
                let s = name.to_string_lossy();
                if let Some(idx) = s.strip_prefix("cpu")
                    && !idx.is_empty()
                    && idx.chars().all(|c| c.is_ascii_digit())
                {
                    let cap_path = entry.path().join("cpu_capacity");
                    if let Ok(raw) = fs::read_to_string(cap_path)
                        && let Ok(c) = raw.trim().parse::<u64>()
                    {
                        caps.push(c);
                    }
                }
            }
        }
        if !caps.is_empty() {
            let max_cap = *caps.iter().max().unwrap_or(&0);
            if max_cap > 0 {
                let big = caps.iter().filter(|&&c| c * 10 >= max_cap * 8).count();
                let little = caps.len().saturating_sub(big);
                if little > 0 {
                    return CoreTopology {
                        logical_cores,
                        big_cores: big.max(1),
                        little_cores: little,
                    };
                }
            }
        }
    }
    #[cfg(target_os = "macos")]
    {
        let sysctl_usize = |key: &str| -> Option<usize> {
            let out = std::process::Command::new("sysctl")
                .args(["-n", key])
                .output()
                .ok()?;
            if !out.status.success() {
                return None;
            }
            String::from_utf8_lossy(&out.stdout)
                .trim()
                .parse::<usize>()
                .ok()
        };
        if let (Some(p), Some(e)) = (
            sysctl_usize("hw.perflevel0.physicalcpu"),
            sysctl_usize("hw.perflevel1.physicalcpu"),
        ) {
            if p > 0 && e > 0 {
                return CoreTopology {
                    logical_cores,
                    big_cores: p,
                    little_cores: e,
                };
            }
        }
    }
    CoreTopology {
        logical_cores,
        big_cores: logical_cores.max(1),
        little_cores: 0,
    }
}

/// Evaluates memory-only `TRIM` escalation (ignores thermal readings so thermal
/// backoff paces prefill/yield without wiping active KV caches).
pub fn evaluate_memory_trim_level(
    mode: GovernorMode,
    avail_ram_mb: u64,
    psi_mem: PsiSample,
) -> TrimLevel {
    evaluate_trim_level(mode, avail_ram_mb, psi_mem, None)
}

/// Evaluates the deterministic `TRIM` escalation level from memory, PSI, and thermal inputs.
pub fn evaluate_trim_level(
    mode: GovernorMode,
    avail_ram_mb: u64,
    psi_mem: PsiSample,
    thermal_c: Option<f32>,
) -> TrimLevel {
    if avail_ram_mb < 256 || thermal_c.is_some_and(|t| t >= 90.0) {
        return TrimLevel::L4RejectNew;
    }

    if mode == GovernorMode::Dedicated {
        // Dedicated mode ignores soft coexistence pressure and only backs off on severe hazards.
        return if avail_ram_mb < 512
            || psi_mem.full_avg10 >= 15.0
            || thermal_c.is_some_and(|t| t >= DEDICATED_CRITICAL_THERMAL_C)
        {
            TrimLevel::L3DowngradeOrUnload
        } else {
            TrimLevel::L0Normal
        };
    }

    if avail_ram_mb < 512 || psi_mem.full_avg10 >= 5.0 || thermal_c.is_some_and(|t| t >= 82.0) {
        return TrimLevel::L3DowngradeOrUnload;
    }
    if avail_ram_mb < 1024 || psi_mem.some_avg10 >= 15.0 || thermal_c.is_some_and(|t| t >= 76.0) {
        return TrimLevel::L2EvictColdKv;
    }
    if psi_mem.some_avg10 >= 5.0 || thermal_c.is_some_and(|t| t >= 70.0) {
        return TrimLevel::L1ShrinkScratch;
    }
    TrimLevel::L0Normal
}

/// Threshold constants for zero-freeze desktop coexistence.
const AUTO_PRESSURE_CPU_SOME_AVG10: f32 = 15.0;
const AUTO_PRESSURE_MEM_SOME_AVG10: f32 = 5.0;
const AUTO_PRESSURE_THERMAL_C: f32 = 80.0;
const AUTO_IDLE_CPU_SOME_AVG10: f32 = 2.0;
const AUTO_IDLE_MEM_SOME_AVG10: f32 = 1.0;
const AUTO_IDLE_THERMAL_C: f32 = 75.0;
const DEDICATED_CRITICAL_THERMAL_C: f32 = 92.0;

/// Returns `true` when CPU/memory PSI or thermal readings indicate active host contention.
pub fn is_desktop_pressured(
    psi_mem: PsiSample,
    psi_cpu: PsiSample,
    thermal_c: Option<f32>,
) -> bool {
    psi_cpu.some_avg10 >= AUTO_PRESSURE_CPU_SOME_AVG10
        || psi_mem.some_avg10 >= AUTO_PRESSURE_MEM_SOME_AVG10
        || thermal_c.is_some_and(|t| t >= AUTO_PRESSURE_THERMAL_C)
}

/// Returns `true` when the host is cool and idle enough to unlock full throughput in `Auto` mode.
fn is_host_idle_and_cool(psi_mem: PsiSample, psi_cpu: PsiSample, thermal_c: Option<f32>) -> bool {
    psi_cpu.some_avg10 < AUTO_IDLE_CPU_SOME_AVG10
        && psi_mem.some_avg10 < AUTO_IDLE_MEM_SOME_AVG10
        && thermal_c.is_none_or(|t| t < AUTO_IDLE_THERMAL_C)
}

/// Target POSIX `nice` value for the given governor mode and contention state.
#[cfg(any(target_os = "linux", target_os = "android", test))]
fn target_nice(mode: GovernorMode, pressured: bool) -> i32 {
    match mode {
        GovernorMode::Shared => 5,
        GovernorMode::Auto if pressured => 5,
        GovernorMode::Auto | GovernorMode::Dedicated => 0,
    }
}

/// Effective runtime parameters derived by the Elastic Resource Governor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GovernorPlan {
    pub mode: GovernorMode,
    pub trim_level: TrimLevel,
    /// Memory-only trim level driven strictly by `avail_ram_mb` and `psi_mem` (never thermal).
    pub memory_trim_level: TrimLevel,
    /// True when live CPU/memory PSI or thermal readings indicate desktop contention.
    pub desktop_pressured: bool,
    pub prefill_chunk: usize,
    pub yield_ms: u64,
    /// Sub-millisecond compositor pacing delay (microseconds) for smooth 60/120 Hz UI.
    pub yield_us: u64,
    /// Fraction of physical CPU pool workers to keep active (`0.25..=1.0`).
    pub active_worker_ratio: f32,
    /// True when I/O priority should soften to keep desktop/disk responsive.
    pub io_soft: bool,
    /// True when running on battery power (enables cooler thermal curve).
    pub on_battery: bool,
    /// True when zero-VRAM adaptive speculative boost is thermally and memory safe.
    pub auto_spec_allowed: bool,
    pub recommended_kv_quant: &'static str,
    pub psi_mem_some: f32,
    pub thermal_c: Option<f32>,
}

/// Computes the live governor plan for the current host state (memory PSI + thermal).
pub fn compute_governor_plan(
    mode: GovernorMode,
    total_ram_mb: u64,
    avail_ram_mb: u64,
    psi_mem: PsiSample,
    thermal_c: Option<f32>,
) -> GovernorPlan {
    compute_governor_plan_with_cpu(
        mode,
        total_ram_mb,
        avail_ram_mb,
        psi_mem,
        PsiSample::default(),
        thermal_c,
    )
}

/// Computes the live governor plan using memory PSI, CPU PSI, and thermal inputs.
pub fn compute_governor_plan_with_cpu(
    mode: GovernorMode,
    total_ram_mb: u64,
    avail_ram_mb: u64,
    psi_mem: PsiSample,
    psi_cpu: PsiSample,
    thermal_c: Option<f32>,
) -> GovernorPlan {
    compute_governor_plan_full(
        mode,
        total_ram_mb,
        avail_ram_mb,
        psi_mem,
        psi_cpu,
        PsiSample::default(),
        thermal_c,
        false,
        None,
        0,
    )
}

/// Full Elastic Governor v2 planner incorporating IO PSI, AC/battery thermal curve,
/// live GPU free VRAM, and swap-thrashing delta detection.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub fn compute_governor_plan_full(
    mode: GovernorMode,
    total_ram_mb: u64,
    avail_ram_mb: u64,
    psi_mem: PsiSample,
    psi_cpu: PsiSample,
    psi_io: PsiSample,
    thermal_c: Option<f32>,
    on_battery: bool,
    free_vram_mb: Option<u64>,
    swap_delta_pages: u64,
) -> GovernorPlan {
    let mut trim_level = evaluate_trim_level(mode, avail_ram_mb, psi_mem, thermal_c);
    let mut memory_trim_level = evaluate_memory_trim_level(mode, avail_ram_mb, psi_mem);

    // Battery-aware cooler thermal threshold (-10 C on Auto).
    let battery_crit_temp = if mode == GovernorMode::Dedicated {
        DEDICATED_CRITICAL_THERMAL_C
    } else if on_battery {
        82.0
    } else {
        90.0
    };
    let hard_oom_hazard = avail_ram_mb < 256
        || free_vram_mb.is_some_and(|v| v < 128)
        || swap_delta_pages >= 2048
        || psi_mem.full_avg10 >= 25.0
        || (mode != GovernorMode::Dedicated && thermal_c.is_some_and(|t| t >= battery_crit_temp));
    if hard_oom_hazard {
        trim_level = TrimLevel::L4RejectNew;
        if avail_ram_mb < 256
            || free_vram_mb.is_some_and(|v| v < 128)
            || swap_delta_pages >= 2048
            || psi_mem.full_avg10 >= 25.0
        {
            memory_trim_level = TrimLevel::L4RejectNew;
        }
    } else if free_vram_mb.is_some_and(|v| v < 256) && memory_trim_level < TrimLevel::L2EvictColdKv
    {
        memory_trim_level = TrimLevel::L2EvictColdKv;
        if trim_level < TrimLevel::L2EvictColdKv {
            trim_level = TrimLevel::L2EvictColdKv;
        }
    }

    let io_pressured = psi_io.some_avg10 >= 15.0;
    let desktop_pressured = is_desktop_pressured(psi_mem, psi_cpu, thermal_c) || io_pressured;
    let hot_battery = on_battery && thermal_c.is_some_and(|t| t >= 75.0);

    let (prefill_chunk, yield_ms, yield_us, active_worker_ratio) = match mode {
        GovernorMode::Dedicated => {
            if thermal_c.is_some_and(|t| t >= DEDICATED_CRITICAL_THERMAL_C) {
                (32, 4, 4_000, 0.75)
            } else {
                (0, 0, 0, 1.0)
            }
        }
        GovernorMode::Shared => match trim_level {
            TrimLevel::L0Normal => (32, 1, 500, if on_battery { 0.50 } else { 0.65 }),
            TrimLevel::L1ShrinkScratch => (16, 2, 1_500, 0.50),
            TrimLevel::L2EvictColdKv | TrimLevel::L3DowngradeOrUnload | TrimLevel::L4RejectNew => {
                (8, 4, 4_000, 0.35)
            }
        },
        GovernorMode::Auto => {
            let critical = matches!(
                memory_trim_level,
                TrimLevel::L3DowngradeOrUnload | TrimLevel::L4RejectNew
            ) || psi_cpu.some_avg10 >= 40.0
                || psi_mem.some_avg10 >= 15.0
                || thermal_c.is_some_and(|t| t >= if on_battery { 78.0 } else { 88.0 });
            let high = matches!(memory_trim_level, TrimLevel::L2EvictColdKv)
                || psi_cpu.some_avg10 >= 25.0
                || psi_mem.some_avg10 >= 10.0
                || hot_battery
                || thermal_c.is_some_and(|t| t >= if on_battery { 72.0 } else { 80.0 });
            let moderate =
                desktop_pressured || matches!(memory_trim_level, TrimLevel::L1ShrinkScratch);

            let contended = psi_cpu.some_avg10 >= AUTO_PRESSURE_CPU_SOME_AVG10
                || psi_mem.some_avg10 >= AUTO_PRESSURE_MEM_SOME_AVG10
                || io_pressured;
            let worker_ratio = if contended {
                if critical {
                    0.50
                } else if high || on_battery {
                    0.65
                } else {
                    0.75
                }
            } else if on_battery {
                if critical {
                    0.50
                } else if thermal_c.is_some_and(|t| t >= 80.0) {
                    0.60
                } else {
                    0.70
                }
            } else if thermal_c.is_some_and(|t| t >= 94.0) {
                0.75
            } else {
                // Single-user AC workload without desktop contention: keep full worker count
                // even during normal 82-90 C laptop CPU boost (chunk/yield handle thermal curve).
                1.0
            };

            if critical {
                (32, 4, 4_000, worker_ratio)
            } else if high {
                (64, 2, 1_500, worker_ratio)
            } else if moderate {
                (64, 1, 350, worker_ratio)
            } else if is_host_idle_and_cool(psi_mem, psi_cpu, thermal_c) && !on_battery {
                // Idle/cool/AC: unlock 100% physical cores, full chunk, zero yield.
                (0, 0, 0, 1.0)
            } else if on_battery {
                (64, 0, 250, worker_ratio)
            } else {
                // Transition hysteresis band between idle and pressured.
                (64, 1, 250, worker_ratio)
            }
        }
    };

    let io_soft = matches!(mode, GovernorMode::Shared) || desktop_pressured || on_battery;
    let auto_spec_allowed = trim_level <= TrimLevel::L1ShrinkScratch
        && !thermal_c.is_some_and(|t| t >= if on_battery { 75.0 } else { 85.0 });

    // Adaptive low-RAM rule derived from available memory headroom (pure, no fixed total-RAM ceiling).
    let recommended_kv_quant = if (avail_ram_mb > 0 && avail_ram_mb <= 4096)
        || (total_ram_mb > 0 && avail_ram_mb > 0 && avail_ram_mb.saturating_mul(4) < total_ram_mb)
    {
        "k8v4"
    } else {
        "bf16"
    };
    GovernorPlan {
        mode,
        trim_level,
        memory_trim_level,
        desktop_pressured,
        prefill_chunk,
        yield_ms,
        yield_us,
        active_worker_ratio,
        io_soft,
        on_battery,
        auto_spec_allowed,
        recommended_kv_quant,
        psi_mem_some: psi_mem.some_avg10,
        thermal_c,
    }
}

/// Applies best-effort OS-native scheduling priority / QoS for the active governor mode
/// using live host pressure signals for `Auto` mode.
/// - Linux: `setpriority(PRIO_PROCESS, 0, nice)` (`+5` in `shared` or pressured `auto`, `0` otherwise)
/// - macOS: `pthread_set_qos_class_self_np` (`UTILITY` in `shared` or pressured `auto`, `USER_INTERACTIVE` in `dedicated`)
/// - Windows: `SetProcessInformation(ProcessPowerThrottling)` (`EcoQoS` on in `shared` or pressured `auto`, off otherwise)
pub fn apply_os_qos(mode: GovernorMode) {
    let pressured = mode == GovernorMode::Auto
        && is_desktop_pressured(read_psi_memory(), read_psi_cpu(), read_thermal_max_c());
    apply_os_qos_with_pressure(mode, pressured);
}

/// Applies best-effort OS-native scheduling priority / QoS for an explicit contention state.
pub fn apply_os_qos_with_pressure(mode: GovernorMode, pressured: bool) {
    let _ = try_apply_os_qos_with_pressure(mode, pressured);
}

/// Applies OS-native scheduling priority / QoS and returns `true` when the OS accepted the change.
pub fn try_apply_os_qos_with_pressure(mode: GovernorMode, pressured: bool) -> bool {
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    let soften = matches!(mode, GovernorMode::Shared) || (mode == GovernorMode::Auto && pressured);

    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        unsafe extern "C" {
            fn setpriority(which: i32, who: u32, prio: i32) -> i32;
            fn geteuid() -> u32;
        }
        const PRIO_PROCESS: i32 = 0;
        let prio = target_nice(mode, pressured);
        // Unprivileged Linux processes cannot lower nice back from +5 to 0 (EACCES).
        // Avoid one-way nice escalation in Auto mode unless running as root.
        if mode == GovernorMode::Auto && prio > 0 && unsafe { geteuid() } != 0 {
            return true;
        }
        // SAFETY: Standard POSIX setpriority syscall on current process (who=0).
        unsafe { setpriority(PRIO_PROCESS, 0, prio) == 0 }
    }

    #[cfg(target_os = "macos")]
    {
        unsafe extern "C" {
            fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
        }
        const QOS_CLASS_USER_INTERACTIVE: u32 = 0x21;
        const QOS_CLASS_DEFAULT: u32 = 0x15;
        const QOS_CLASS_UTILITY: u32 = 0x11;
        let cls = if soften {
            QOS_CLASS_UTILITY
        } else if mode == GovernorMode::Dedicated {
            QOS_CLASS_USER_INTERACTIVE
        } else {
            QOS_CLASS_DEFAULT
        };
        // SAFETY: Standard Apple libpthread QoS hint for the current thread.
        unsafe { pthread_set_qos_class_self_np(cls, 0) == 0 }
    }

    #[cfg(target_os = "windows")]
    {
        #[repr(C)]
        struct ProcessPowerThrottlingState {
            version: u32,
            control_mask: u32,
            state_mask: u32,
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentProcess() -> *mut core::ffi::c_void;
            fn SetProcessInformation(
                hprocess: *mut core::ffi::c_void,
                class: u32,
                info: *const core::ffi::c_void,
                size: u32,
            ) -> i32;
        }
        const PROCESS_POWER_THROTTLING: u32 = 4;
        const PROCESS_POWER_THROTTLING_CURRENT_VERSION: u32 = 1;
        const PROCESS_POWER_THROTTLING_EXECUTION_SPEED: u32 = 0x1;
        let state = ProcessPowerThrottlingState {
            version: PROCESS_POWER_THROTTLING_CURRENT_VERSION,
            control_mask: PROCESS_POWER_THROTTLING_EXECUTION_SPEED,
            state_mask: if soften {
                PROCESS_POWER_THROTTLING_EXECUTION_SPEED
            } else {
                0
            },
        };
        // SAFETY: Valid repr(C) PROCESS_POWER_THROTTLING_STATE for current process handle.
        unsafe {
            SetProcessInformation(
                GetCurrentProcess(),
                PROCESS_POWER_THROTTLING,
                (&state as *const ProcessPowerThrottlingState).cast(),
                core::mem::size_of::<ProcessPowerThrottlingState>() as u32,
            ) != 0
        }
    }

    #[cfg(not(any(
        target_os = "linux",
        target_os = "android",
        target_os = "macos",
        target_os = "windows"
    )))]
    {
        let _ = soften;
        true
    }
}

/// Predictive 2-parameter RC thermal forecaster (`E-04`, `CR-10`).
///
/// Tracks an EWMA temperature and heating slope so chunked-prefill budgets step down
/// smoothly *before* hitting TJMax trip points, preventing sawtooth throttling.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThermalPredictor {
    pub ema_temp_c: f32,
    pub ema_slope_c_per_s: f32,
    pub horizon_s: f32,
    pub throttle_temp_c: f32,
    initialized: bool,
}

impl ThermalPredictor {
    pub const RAMP_BAND_C: f32 = 10.0;
    pub const MIN_SCALE: f32 = 0.25;

    pub const fn new(horizon_s: f32, throttle_temp_c: f32) -> Self {
        Self {
            ema_temp_c: 0.0,
            ema_slope_c_per_s: 0.0,
            horizon_s,
            throttle_temp_c,
            initialized: false,
        }
    }

    pub const fn for_mode(mode: GovernorMode) -> Self {
        Self::for_mode_power(mode, false)
    }

    pub const fn for_mode_power(mode: GovernorMode, on_battery: bool) -> Self {
        match (mode, on_battery) {
            (GovernorMode::Shared, true) => Self::new(2.5, 72.0),
            (GovernorMode::Shared, false) => Self::new(2.5, 80.0),
            (GovernorMode::Auto, true) => Self::new(2.0, 75.0),
            (GovernorMode::Auto, false) => Self::new(2.0, 85.0),
            (GovernorMode::Dedicated, _) => Self::new(1.5, 90.0),
        }
    }

    /// Updates the EWMA temperature and derivative with a new sensor reading.
    pub fn update(&mut self, temp_c: f32, dt_s: f32) {
        if !temp_c.is_finite() || !dt_s.is_finite() || dt_s <= 0.0 {
            return;
        }
        if !self.initialized {
            self.ema_temp_c = temp_c;
            self.ema_slope_c_per_s = 0.0;
            self.initialized = true;
            return;
        }
        let prev = self.ema_temp_c;
        let alpha = 0.35f32;
        let next = prev + alpha * (temp_c - prev);
        let inst_slope = ((temp_c - prev) / dt_s).clamp(-20.0, 20.0);
        self.ema_temp_c = next;
        self.ema_slope_c_per_s += alpha * (inst_slope - self.ema_slope_c_per_s);
    }

    /// Returns predicted temperature `T_hat = ema_temp_c + ema_slope_c_per_s * horizon_s`.
    pub fn predicted_temp_c(&self) -> f32 {
        if !self.initialized {
            return 0.0;
        }
        self.ema_temp_c + self.ema_slope_c_per_s.max(0.0) * self.horizon_s
    }

    /// Smoothly scales prefill chunk budget in `[0.25, 1.0]` as `T_hat` approaches `throttle_temp_c`.
    pub fn prefill_budget_scale(&self) -> f32 {
        if !self.initialized {
            return 1.0;
        }
        let ramp_start = self.throttle_temp_c - Self::RAMP_BAND_C;
        let t_hat = self.predicted_temp_c();
        if t_hat <= ramp_start {
            1.0
        } else if t_hat >= self.throttle_temp_c {
            Self::MIN_SCALE
        } else {
            let frac = (t_hat - ramp_start) / Self::RAMP_BAND_C;
            (1.0 - frac * (1.0 - Self::MIN_SCALE)).clamp(Self::MIN_SCALE, 1.0)
        }
    }

    /// Applies the predicted thermal scale to a governor prefill chunk size.
    /// Keeps the SMEM DP4A floor (`>= 32`) when throttling unrestricted (`0`) or `>= 32` chunks.
    pub fn scale_prefill_chunk(&self, base_chunk: usize) -> usize {
        let scale = self.prefill_budget_scale();
        if scale >= 0.999 {
            return base_chunk;
        }
        let effective_base = if base_chunk == 0 { 128 } else { base_chunk };
        let min_floor = if effective_base >= 32 { 32 } else { 1 };
        ((effective_base as f32 * scale).round() as usize).clamp(min_floor, effective_base)
    }
}

/// Convenience helper sampling live host metrics and computing the active plan.
pub fn sample_live_plan(mode: GovernorMode, total_ram_mb: u64) -> GovernorPlan {
    let avail = crate::available_ram_mb();
    let psi_mem = read_psi_memory();
    let psi_cpu = read_psi_cpu();
    let thermal = read_thermal_max_c();
    compute_governor_plan_with_cpu(mode, total_ram_mb, avail, psi_mem, psi_cpu, thermal)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_psi_pressure() {
        let sample = "\
some avg10=12.50 avg60=4.20 avg300=1.00 total=123456
full avg10=2.75 avg60=0.50 avg300=0.10 total=4567
";
        let psi = parse_psi_pressure(sample);
        assert!((psi.some_avg10 - 12.5).abs() < 1e-4);
        assert!((psi.some_avg60 - 4.2).abs() < 1e-4);
        assert!((psi.full_avg10 - 2.75).abs() < 1e-4);
    }

    #[test]
    fn test_trim_escalation_and_dedicated_mode() {
        let calm = PsiSample::default();
        assert_eq!(
            evaluate_trim_level(GovernorMode::Auto, 4096, calm, Some(55.0)),
            TrimLevel::L0Normal
        );
        assert_eq!(
            evaluate_trim_level(GovernorMode::Shared, 4096, calm, Some(72.0)),
            TrimLevel::L1ShrinkScratch
        );
        assert_eq!(
            evaluate_trim_level(GovernorMode::Shared, 900, calm, Some(60.0)),
            TrimLevel::L2EvictColdKv
        );
        let severe = PsiSample {
            some_avg10: 25.0,
            full_avg10: 8.0,
            ..Default::default()
        };
        assert_eq!(
            evaluate_trim_level(GovernorMode::Auto, 4096, severe, Some(60.0)),
            TrimLevel::L3DowngradeOrUnload
        );
        // Dedicated ignores mild/moderate pressure until severe hazard.
        assert_eq!(
            evaluate_trim_level(GovernorMode::Dedicated, 4096, severe, Some(75.0)),
            TrimLevel::L0Normal
        );
        assert_eq!(
            evaluate_trim_level(GovernorMode::Dedicated, 200, calm, Some(60.0)),
            TrimLevel::L4RejectNew
        );
        // Thermal >= 82 C escalates overall trim_level for pacing, but memory_trim_level stays L0
        // so active KV caches are not wiped on thermal spikes when RAM is plentiful.
        let hot_plan = compute_governor_plan(GovernorMode::Auto, 16384, 8192, calm, Some(85.0));
        assert_eq!(hot_plan.trim_level, TrimLevel::L3DowngradeOrUnload);
        assert_eq!(hot_plan.memory_trim_level, TrimLevel::L0Normal);
        assert!(hot_plan.desktop_pressured);
        assert!(hot_plan.prefill_chunk > 0);
    }

    #[test]
    fn test_sbc_low_ram_selects_k8v4() {
        let p = compute_governor_plan(GovernorMode::Auto, 8192, 4096, PsiSample::default(), None);
        assert_eq!(p.recommended_kv_quant, "k8v4");
        let p16 =
            compute_governor_plan(GovernorMode::Auto, 16384, 8192, PsiSample::default(), None);
        assert_eq!(p16.recommended_kv_quant, "bf16");
    }

    #[test]
    fn test_thermal_parsing() {
        assert_eq!(parse_thermal_millic("68500\n"), Some(68.5));
        assert_eq!(parse_thermal_millic("bad"), None);
        assert_eq!(parse_thermal_millic("-50000"), None);
    }

    #[test]
    fn test_auto_mode_idle_cool_and_pressure_step_down() {
        let calm = PsiSample {
            some_avg10: 0.5,
            ..Default::default()
        };
        // Idle & cool unlocks unrestricted throughput (0 = 128) with zero yield.
        let idle = compute_governor_plan_with_cpu(
            GovernorMode::Auto,
            16384,
            12288,
            calm,
            calm,
            Some(55.0),
        );
        assert_eq!(idle.prefill_chunk, 0);
        assert_eq!(idle.yield_ms, 0);
        assert!(!is_desktop_pressured(calm, calm, Some(55.0)));
        assert_eq!(target_nice(GovernorMode::Auto, false), 0);

        // Moderate CPU pressure (>= 15.0) steps down to 64 / 1ms and softens OS priority.
        let cpu_mod = PsiSample {
            some_avg10: 15.0,
            ..Default::default()
        };
        let p_cpu_mod = compute_governor_plan_with_cpu(
            GovernorMode::Auto,
            16384,
            12288,
            calm,
            cpu_mod,
            Some(55.0),
        );
        assert_eq!(p_cpu_mod.prefill_chunk, 64);
        assert_eq!(p_cpu_mod.yield_ms, 1);
        assert!(is_desktop_pressured(calm, cpu_mod, Some(55.0)));
        assert_eq!(target_nice(GovernorMode::Auto, true), 5);

        // Higher CPU pressure (>= 25.0) keeps SMEM DP4A active at 64 / 2ms.
        let cpu_high = PsiSample {
            some_avg10: 30.0,
            ..Default::default()
        };
        let p_cpu_high = compute_governor_plan_with_cpu(
            GovernorMode::Auto,
            16384,
            12288,
            calm,
            cpu_high,
            Some(55.0),
        );
        assert_eq!(p_cpu_high.prefill_chunk, 64);
        assert_eq!(p_cpu_high.yield_ms, 2);

        // Severe CPU pressure (>= 40.0) steps down to 32 / 4ms (SMEM DP4A floor).
        let cpu_sev = PsiSample {
            some_avg10: 42.0,
            ..Default::default()
        };
        let p_cpu_sev = compute_governor_plan_with_cpu(
            GovernorMode::Auto,
            16384,
            12288,
            calm,
            cpu_sev,
            Some(55.0),
        );
        assert_eq!(p_cpu_sev.prefill_chunk, 32);
        assert_eq!(p_cpu_sev.yield_ms, 4);

        // Memory pressure (>= 5.0) and thermal pressure (>= 80.0) trigger coexistence backoff.
        let mem_press = PsiSample {
            some_avg10: 5.0,
            ..Default::default()
        };
        let p_mem = compute_governor_plan_with_cpu(
            GovernorMode::Auto,
            16384,
            12288,
            mem_press,
            calm,
            Some(55.0),
        );
        assert_eq!(p_mem.prefill_chunk, 64);
        assert!(p_mem.yield_ms >= 1);
        assert!(is_desktop_pressured(mem_press, calm, Some(55.0)));

        let p_therm = compute_governor_plan_with_cpu(
            GovernorMode::Auto,
            16384,
            12288,
            calm,
            calm,
            Some(80.0),
        );
        assert_eq!(p_therm.prefill_chunk, 64);
        assert!(p_therm.yield_ms >= 2);
        assert!(is_desktop_pressured(calm, calm, Some(80.0)));
    }

    #[test]
    fn test_shared_mode_always_protects_desktop() {
        let calm = PsiSample::default();
        let p = compute_governor_plan_with_cpu(
            GovernorMode::Shared,
            16384,
            12288,
            calm,
            calm,
            Some(45.0),
        );
        assert!(p.prefill_chunk > 0 && p.prefill_chunk <= 32);
        assert!(p.yield_ms >= 1);
        assert_eq!(target_nice(GovernorMode::Shared, false), 5);
        assert_eq!(target_nice(GovernorMode::Shared, true), 5);

        let pressured = PsiSample {
            some_avg10: 20.0,
            full_avg10: 6.0,
            ..Default::default()
        };
        let p_high = compute_governor_plan_with_cpu(
            GovernorMode::Shared,
            16384,
            12288,
            pressured,
            pressured,
            Some(83.0),
        );
        assert!(p_high.prefill_chunk > 0 && p_high.prefill_chunk <= 32);
        assert!(p_high.yield_ms >= 1);
    }

    #[test]
    fn test_dedicated_mode_full_throughput_and_critical_thermal_backoff() {
        let heavy = PsiSample {
            some_avg10: 50.0,
            full_avg10: 10.0,
            ..Default::default()
        };
        let normal = compute_governor_plan_with_cpu(
            GovernorMode::Dedicated,
            16384,
            12288,
            heavy,
            heavy,
            Some(88.0),
        );
        assert_eq!(normal.prefill_chunk, 0);
        assert_eq!(normal.yield_ms, 0);
        assert_eq!(target_nice(GovernorMode::Dedicated, true), 0);

        let critical = compute_governor_plan_with_cpu(
            GovernorMode::Dedicated,
            16384,
            12288,
            PsiSample::default(),
            PsiSample::default(),
            Some(92.0),
        );
        assert_eq!(critical.prefill_chunk, 32);
        assert!(critical.yield_ms >= 1);
    }

    #[test]
    fn test_memory_guard_tiers_and_caps() {
        assert_eq!(
            parse_memory_guard("safe"),
            Some((MemoryGuardTier::Safe, None))
        );
        assert_eq!(
            parse_memory_guard("balanced"),
            Some((MemoryGuardTier::Balanced, None))
        );
        assert_eq!(
            parse_memory_guard("aggressive"),
            Some((MemoryGuardTier::Aggressive, None))
        );
        assert_eq!(
            parse_memory_guard("12gb"),
            Some((MemoryGuardTier::Balanced, Some(12 * 1024)))
        );
        assert_eq!(parse_memory_guard("0g"), None);
        assert_eq!(parse_memory_guard("bogus"), None);

        let safe = apply_memory_guard(16_384, 14_000, MemoryGuardTier::Safe, None);
        let bal = apply_memory_guard(16_384, 14_000, MemoryGuardTier::Balanced, None);
        let agg = apply_memory_guard(16_384, 14_000, MemoryGuardTier::Aggressive, None);
        assert!(safe < bal && bal < agg);
        assert_eq!(
            apply_memory_guard(16_384, 14_000, MemoryGuardTier::Aggressive, Some(4096)),
            4096
        );
    }

    #[test]
    fn test_governor_plan_unknown_avail_ram_does_not_overflow() {
        // available_ram_mb() returns u64::MAX when /proc/meminfo is unreadable.
        // The low-RAM heuristic multiplies avail by 4; that must not overflow
        // (debug panic / release wrap selecting the wrong KV quant).
        let calm = PsiSample::default();
        let plan = compute_governor_plan_with_cpu(
            GovernorMode::Auto,
            16_384,
            u64::MAX,
            calm,
            calm,
            Some(55.0),
        );
        // Unknown-but-huge headroom must not trigger the low-RAM downgrade.
        assert_eq!(plan.recommended_kv_quant, "bf16");
    }

    #[test]
    fn test_auto_mode_thermal_tiers_do_not_cliff_at_82c() {
        let calm = PsiSample::default();
        let cool = compute_governor_plan_with_cpu(
            GovernorMode::Auto,
            16_384,
            12_288,
            calm,
            calm,
            Some(74.0),
        );
        assert_eq!((cool.prefill_chunk, cool.yield_ms), (0, 0));

        for warm_c in [80.0f32, 84.0, 87.5] {
            let warm = compute_governor_plan_with_cpu(
                GovernorMode::Auto,
                16_384,
                12_288,
                calm,
                calm,
                Some(warm_c),
            );
            assert_eq!(
                (warm.prefill_chunk, warm.yield_ms),
                (64, 2),
                "Auto mode at {warm_c} C must stay at (64, 2) without cliffing to (32, 4)"
            );
        }

        let hot = compute_governor_plan_with_cpu(
            GovernorMode::Auto,
            16_384,
            12_288,
            calm,
            calm,
            Some(88.0),
        );
        assert_eq!((hot.prefill_chunk, hot.yield_ms), (32, 4));

        let ded = compute_governor_plan_with_cpu(
            GovernorMode::Dedicated,
            16_384,
            12_288,
            calm,
            calm,
            Some(88.0),
        );
        assert_eq!(ded.trim_level, TrimLevel::L0Normal);
        assert_eq!((ded.prefill_chunk, ded.yield_ms), (0, 0));
    }

    #[test]
    fn test_thermal_predictor_step_response_and_scaling() {
        let mut p = ThermalPredictor::for_mode(GovernorMode::Auto);
        assert_eq!(p.prefill_budget_scale(), 1.0);
        assert_eq!(p.scale_prefill_chunk(0), 0);

        // Cool steady state stays at 1.0x.
        for _ in 0..4 {
            p.update(55.0, 0.5);
        }
        assert_eq!(p.prefill_budget_scale(), 1.0);
        assert_eq!(p.scale_prefill_chunk(128), 128);

        // Rapid heating curve predicts ahead of TJMax and smoothly scales down before 85 C.
        for temp in [62.0, 68.0, 74.0, 79.0] {
            p.update(temp, 0.5);
        }
        assert!(p.predicted_temp_c() > p.ema_temp_c);
        let warm_scale = p.prefill_budget_scale();
        assert!(
            (ThermalPredictor::MIN_SCALE..1.0).contains(&warm_scale),
            "expected predictive backoff before trip point, got scale={warm_scale}"
        );
        let scaled_unrestricted = p.scale_prefill_chunk(0);
        assert!((32..128).contains(&scaled_unrestricted));

        // Sustained overheat clamps cleanly at MIN_SCALE and respects SMEM DP4A floor.
        for _ in 0..8 {
            p.update(92.0, 0.5);
        }
        assert_eq!(p.prefill_budget_scale(), ThermalPredictor::MIN_SCALE);
        assert_eq!(p.scale_prefill_chunk(128), 32);
        assert_eq!(p.scale_prefill_chunk(8), 2);
    }

    #[test]
    fn test_elastic_v2_battery_vram_swap_and_idle_unlock() {
        let calm = PsiSample::default();
        // Idle + cool + AC unlocks 100% physical cores, zero yield, auto_spec_allowed=true.
        let idle = compute_governor_plan_full(
            GovernorMode::Auto,
            16384,
            12000,
            calm,
            calm,
            calm,
            Some(55.0),
            false,
            Some(3072),
            0,
        );
        assert_eq!(idle.active_worker_ratio, 1.0);
        assert_eq!(idle.yield_us, 0);
        assert!(!idle.io_soft);
        assert!(idle.auto_spec_allowed);

        // Battery uses cooler curve and softens worker ratio & IO priority.
        let batt = compute_governor_plan_full(
            GovernorMode::Auto,
            16384,
            12000,
            calm,
            calm,
            calm,
            Some(76.0),
            true,
            Some(3072),
            0,
        );
        assert!(batt.active_worker_ratio <= 0.70);
        assert!(batt.io_soft);
        assert!(batt.yield_us > 0);
        assert!(!batt.auto_spec_allowed);

        // Low VRAM (< 128 MiB) triggers L4RejectNew before cudaErrorMemoryAllocation.
        let oom_vram = compute_governor_plan_full(
            GovernorMode::Auto,
            16384,
            12000,
            calm,
            calm,
            calm,
            Some(55.0),
            false,
            Some(64),
            0,
        );
        assert_eq!(oom_vram.trim_level, TrimLevel::L4RejectNew);

        // Swap thrashing triggers L4RejectNew.
        let thrash = compute_governor_plan_full(
            GovernorMode::Auto,
            16384,
            4096,
            calm,
            calm,
            calm,
            Some(55.0),
            false,
            Some(3072),
            4096,
        );
        assert_eq!(thrash.trim_level, TrimLevel::L4RejectNew);

        assert_eq!(
            parse_vmstat_swap("nr_free_pages 100\npswpin 12\npswpout 34\n"),
            Some((12, 34))
        );
        assert_eq!(
            ThermalPredictor::for_mode_power(GovernorMode::Auto, true).throttle_temp_c,
            75.0
        );
        assert_eq!(
            ThermalPredictor::for_mode_power(GovernorMode::Auto, false).throttle_temp_c,
            85.0
        );

        // AC + calm PSI + normal 88 C laptop boost keeps full workers & L0 memory_trim_level.
        let boost = compute_governor_plan_full(
            GovernorMode::Auto,
            16384,
            12000,
            calm,
            calm,
            calm,
            Some(88.0),
            false,
            Some(3072),
            0,
        );
        assert_eq!(boost.active_worker_ratio, 1.0);
        assert_eq!(boost.memory_trim_level, TrimLevel::L0Normal);

        // Real desktop contention (CPU PSI >= 15) steps down workers and enables yield_us pacing.
        let contended = PsiSample {
            some_avg10: 25.0,
            ..Default::default()
        };
        let shared_like = compute_governor_plan_full(
            GovernorMode::Auto,
            16384,
            12000,
            calm,
            contended,
            calm,
            Some(65.0),
            false,
            Some(3072),
            0,
        );
        assert!(shared_like.active_worker_ratio < 1.0);
        assert!(shared_like.yield_us > 0);
        assert_eq!(oom_vram.memory_trim_level, TrimLevel::L4RejectNew);
        assert_eq!(thrash.memory_trim_level, TrimLevel::L4RejectNew);
    }
}
