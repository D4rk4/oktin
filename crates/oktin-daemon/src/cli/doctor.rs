use crate::*;

pub(crate) fn cmd_profile() {
    let profile = HardwareProfile::detect();
    println!("{}", profile.format_report());
}

pub(crate) fn cmd_doctor() {
    let as_json = std::env::args().any(|a| a == "--json");
    let profile = HardwareProfile::detect();
    let gpu = gpu_info_with_rocm_fallback();
    let vram = VramBudget::from_info(&gpu, 512);
    let models = discover_installed_models();
    let sock = default_socket_path();
    let daemon_online = IpcClient::connect_at(&sock).is_ok();
    let cuda_compiled = cfg!(feature = "cuda");

    let vk = oktin_hw::backend::VulkanPreflight::detect();
    // Only probe the in-process Vulkan loader when CUDA/ROCm did not already find a GPU.
    let vk_summary = (!gpu.available)
        .then(oktin_vulkan::probe_device_summary)
        .flatten();
    if as_json {
        let cuda_arg = if gpu.available {
            Some((gpu.name.clone(), gpu.compute_cap.clone()))
        } else {
            None
        };
        let dev_profile = oktin_hw::profile::OktinDeviceProfile::detect(
            oktin_hw::governor::GovernorMode::Auto,
            cuda_arg,
        );
        let exec_plan = dev_profile.build_execution_plan(None);
        println!(
            "{}",
            format_doctor_json(&DoctorJsonContext {
                profile: &profile,
                gpu: &gpu,
                vk: &vk,
                vk_summary: vk_summary.as_ref(),
                vram: &vram,
                dev_profile: &dev_profile,
                exec_plan: &exec_plan,
                models_installed: models.len(),
                daemon_online,
                sock: &sock,
            })
        );
        return;
    }

    println!(
        "=== Oktin Doctor Diagnostic Report (v{}) ===",
        oktin_daemon::DISPLAY_VERSION
    );
    println!(
        "[✓] OS / Arch          : {} / {}",
        std::env::consts::OS,
        std::env::consts::ARCH
    );
    let cpu_pool_threads = oktin_core::cpu_engine::cpu_threads();
    println!(
        "[✓] CPU Logical Cores  : {} (policy budget: {}, cpu pool: {})",
        profile.logical_cores, profile.budget.thread_budget, cpu_pool_threads
    );
    println!(
        "[✓] CPU SIMD           : {}",
        if profile.simd_features.is_empty() {
            "none".to_string()
        } else {
            profile.simd_features.join(", ")
        }
    );
    if profile.memory.available_mb < 1024 {
        println!(
            "[WARN] System RAM         : {} MB total, {} MB available (low headroom)\n       Fix: close heavy apps or run 'oktin trim' to reclaim KV/scratch memory.",
            profile.memory.total_mb, profile.memory.available_mb
        );
    } else {
        println!(
            "[✓] System RAM         : {} MB total, {} MB available (Hot budget: {} MB)",
            profile.memory.total_mb, profile.memory.available_mb, profile.budget.hot_ram_budget_mb
        );
    }
    let vk_effective_available = vk.available || vk_summary.is_some();
    let vk_display_name = vk_summary
        .as_ref()
        .map(|s| s.device_name.as_str())
        .filter(|n| !n.is_empty())
        .unwrap_or(vk.device_name.as_str());
    let vk_display_api = vk_summary
        .as_ref()
        .map(|s| s.api_version.as_str())
        .filter(|a| !a.is_empty())
        .unwrap_or(vk.api_version.as_str());
    let vk_display_ready = vk_effective_available && {
        let parts: Vec<u32> = vk_display_api
            .split('.')
            .take(2)
            .filter_map(|p| p.parse::<u32>().ok())
            .collect();
        parts.len() >= 2 && (parts[0], parts[1]) >= (1, 3)
    };
    if gpu.available {
        println!(
            "[✓] GPU Detected       : {} ({}, driver {}, {} MB total / {} MB free, usable {} MB)",
            gpu.name,
            gpu.compute_cap,
            gpu.driver_version,
            gpu.total_vram_mb,
            gpu.free_vram_mb,
            vram.usable_vram_mb
        );
    } else if vk_effective_available {
        println!(
            "[i] GPU Detected       : None via CUDA/ROCm (Vulkan detected: {})",
            vk_display_name
        );
    } else {
        println!(
            "[WARN] GPU Detected    : None (CPU-only mode)\n       Fix: verify GPU drivers with 'nvidia-smi' or continue with '--device cpu'."
        );
    }
    println!(
        "{}",
        gpu_backend_status(
            cuda_compiled,
            oktin_rocm::is_compiled(),
            oktin_vulkan::is_compiled(),
            vk_effective_available,
            gpu.available,
            &gpu.compute_cap
        )
    );
    let unified = oktin_hw::backend::is_unified_memory_host()
        || (!gpu.available
            && match vk_summary.as_ref() {
                Some(s) => s.is_unified_memory || s.is_integrated,
                None => vk.is_integrated,
            });
    if unified {
        let ub = oktin_hw::backend::UnifiedMemoryBudget::compute(
            true,
            profile.memory.total_mb,
            profile.budget.reserved_os_mb,
        );
        println!(
            "[✓] Memory Topology    : Unified Memory ({} MB pool, {} MB usable AI budget)",
            ub.total_pool_mb, ub.usable_ai_pool_mb
        );
    } else {
        println!("[✓] Memory Topology    : Discrete host RAM + device VRAM");
    }
    if vk_display_ready {
        println!(
            "[✓] Vulkan Preflight   : {} (API {}, FP64-free ready)",
            vk_display_name, vk_display_api
        );
    } else if vk_effective_available {
        println!(
            "[i] Vulkan Preflight   : {} (API {} < 1.3)",
            vk_display_name, vk_display_api
        );
    } else {
        println!("[i] Vulkan Preflight   : Not detected (install vulkan-tools for probe)");
    }
    let metal = oktin_hw::backend::MetalPreflight::detect();
    if metal.available {
        println!(
            "[✓] Metal Preflight    : {} ({}, unified={}; experimental shader)",
            metal.device_name, metal.metal_family, metal.unified_memory
        );
    } else if cfg!(target_os = "macos") {
        println!("[i] Metal Preflight    : Not detected");
    }
    let rocm = oktin_hw::backend::RocmPreflight::detect();
    if rocm.available {
        println!(
            "[✓] ROCm Preflight     : {} ({}; experimental HIP kernel)",
            rocm.device_name, rocm.gfx_arch
        );
    } else if is_amd_gpu(gpu.available, &gpu.compute_cap) {
        println!(
            "[✓] ROCm Preflight     : {} ({}; detected via HIP runtime)",
            gpu.name, gpu.compute_cap
        );
    } else {
        println!("[i] ROCm Preflight     : Not detected (install rocminfo for AMD probe)");
    }
    let cuda_arg = if gpu.available {
        Some((gpu.name, gpu.compute_cap))
    } else {
        None
    };
    let dev_profile = oktin_hw::profile::OktinDeviceProfile::detect(
        oktin_hw::governor::GovernorMode::Auto,
        cuda_arg,
    );
    let exec_plan = dev_profile.build_execution_plan(None);
    println!(
        "[✓] Storage / Page     : {} (page {} B, sector {} B, I/O {:?}, chunk {} KB, KV {})",
        dev_profile.storage_class.as_str(),
        dev_profile.page_size,
        dev_profile.fs_sector_size,
        exec_plan.io_strategy,
        exec_plan.io_chunk_bytes / 1024,
        exec_plan.kv_compressor
    );
    let models_dir = if cfg!(windows) {
        "%LOCALAPPDATA%\\oktin\\models\\"
    } else {
        "~/.local/share/oktin/models/"
    };
    if models.is_empty() {
        println!(
            "[WARN] Installed Models: 0 models found in {models_dir}\n       Fix: oktin pull Qwen/Qwen2.5-3B-Instruct"
        );
    } else {
        println!(
            "[✓] Installed Models   : {} non-GGUF model(s) in {models_dir}",
            models.len()
        );
    }
    println!(
        "[i] Compiled Backends  : cpu=true cuda={} rocm={} metal={} vulkan={}",
        cfg!(feature = "cuda"),
        oktin_rocm::is_compiled(),
        oktin_metal::is_compiled(),
        oktin_vulkan::is_compiled()
    );
    if daemon_online {
        println!("[✓] Daemon UDS Socket  : {} (online)", sock.display());
    } else {
        println!(
            "[i] Daemon UDS Socket  : {} (idle/stopped)\n       Fix: oktin serve --device auto --quant q4",
            sock.display()
        );
    }
    println!(
        "[Tip] Recommended      : {}",
        recommended_run_tip(gpu.available, vram.usable_vram_mb)
    );
}

fn gpu_info_with_rocm_fallback() -> CudaDeviceInfo {
    let cuda = CudaDeviceInfo::detect();
    if cuda.available {
        return cuda;
    }
    match oktin_rocm::device_info() {
        Ok(rocm) => CudaDeviceInfo {
            device_id: 0,
            available: true,
            name: rocm.name,
            total_vram_mb: (rocm.total_vram_bytes / (1024 * 1024)) as u64,
            free_vram_mb: (rocm.free_vram_bytes / (1024 * 1024)) as u64,
            driver_version: rocm.driver_version,
            compute_cap: rocm.gfx_arch,
            // Tensor cores and dp4a are NVIDIA kernel capabilities, so they are never
            // present on AMD hardware; classify_gpu_caps yields false for non-sm_ archs (AMD gfx*).
            has_tensor_cores: false,
            has_dp4a: false,
        },
        Err(_) => cuda,
    }
}

fn is_amd_gpu(gpu_available: bool, compute_cap: &str) -> bool {
    gpu_available && compute_cap.starts_with("gfx")
}

fn gpu_backend_status(
    cuda_compiled: bool,
    rocm_compiled: bool,
    vulkan_compiled: bool,
    vulkan_available: bool,
    gpu_available: bool,
    compute_cap: &str,
) -> &'static str {
    if cuda_compiled {
        "[✓] GPU Backend        : Compiled with --features cuda"
    } else if is_amd_gpu(gpu_available, compute_cap) {
        if rocm_compiled {
            "[✓] GPU Backend        : Compiled with --features rocm"
        } else {
            "[WARN] GPU Backend     : CPU-only build, but AMD GPU was detected\n       Fix: cargo build --release -p oktin-daemon --features rocm"
        }
    } else if gpu_available {
        "[WARN] GPU Backend     : CPU-only build, but NVIDIA GPU was detected\n       Fix: cargo build --release -p oktin-daemon --features cuda"
    } else if vulkan_compiled && vulkan_available {
        "[✓] GPU Backend        : Compiled with --features vulkan (shader/compute ready; daemon dispatch WIP)"
    } else if vulkan_available {
        "[i] GPU Backend        : CPU build (Vulkan GPU detected; pass --features vulkan, or --features cuda/--features rocm)"
    } else {
        "[i] GPU Backend        : CPU build (pass --features cuda on NVIDIA, --features rocm on AMD, or --features vulkan for Vulkan 1.3)"
    }
}

pub(crate) fn recommended_run_tip(gpu_available: bool, usable_vram_mb: u64) -> &'static str {
    if gpu_available && usable_vram_mb >= 3000 {
        "oktin run <model> --device gpu --quant q4 (add --mode shared for zero-freeze laptop/desktop coexistence)"
    } else if gpu_available {
        "oktin run <model> --device auto --quant q4 --mode shared"
    } else {
        "oktin run <model> --device cpu --quant q4 --mode shared"
    }
}

struct DoctorJsonContext<'a> {
    profile: &'a HardwareProfile,
    gpu: &'a CudaDeviceInfo,
    vk: &'a oktin_hw::backend::VulkanPreflight,
    vk_summary: Option<&'a oktin_vulkan::VulkanDeviceSummary>,
    vram: &'a VramBudget,
    dev_profile: &'a oktin_hw::profile::OktinDeviceProfile,
    exec_plan: &'a oktin_hw::profile::ExecutionPlan,
    models_installed: usize,
    daemon_online: bool,
    sock: &'a std::path::Path,
}

fn format_doctor_json(ctx: &DoctorJsonContext<'_>) -> String {
    let DoctorJsonContext {
        profile,
        gpu,
        vk,
        vk_summary,
        vram,
        dev_profile,
        exec_plan,
        models_installed,
        daemon_online,
        sock,
    } = *ctx;
    let simd_json: Vec<String> = profile
        .simd_features
        .iter()
        .map(|s| format!("\"{}\"", oktin_ipc::escape_json(s)))
        .collect();
    let all_gpus = CudaDeviceInfo::detect_all();
    let fallback_vk_gpu = (!gpu.available && (vk.available || vk_summary.is_some())).then(|| {
        if let Some(s) = vk_summary {
            let name = if !s.device_name.is_empty() {
                s.device_name.clone()
            } else {
                vk.device_name.clone()
            };
            let api_version = if !s.api_version.is_empty() {
                s.api_version.clone()
            } else {
                vk.api_version.clone()
            };
            // Only borrow `vk.driver_version` when `vulkaninfo` selected the exact same GPU.
            let driver_version = if !s.driver_version.is_empty() {
                s.driver_version.clone()
            } else if vk.device_name == name {
                vk.driver_version.clone()
            } else {
                String::new()
            };
            let total_vram_mb = s.device_local_mb;
            let unified_vk = s.is_unified_memory || s.is_integrated;
            let free_vram_mb = if unified_vk && total_vram_mb > 0 {
                profile.memory.available_mb.min(total_vram_mb)
            } else {
                0
            };
            CudaDeviceInfo {
                device_id: 0,
                available: true,
                name,
                total_vram_mb,
                free_vram_mb,
                driver_version,
                compute_cap: format!("vulkan-{api_version}"),
                has_tensor_cores: false,
                has_dp4a: false,
            }
        } else {
            CudaDeviceInfo {
                device_id: 0,
                available: true,
                name: vk.device_name.clone(),
                total_vram_mb: 0,
                free_vram_mb: 0,
                driver_version: vk.driver_version.clone(),
                compute_cap: format!("vulkan-{}", vk.api_version),
                has_tensor_cores: false,
                has_dp4a: false,
            }
        }
    });
    let fallback_vram = fallback_vk_gpu
        .as_ref()
        .map(|g| VramBudget::from_info(g, vram.safety_margin_mb));
    let gpu = fallback_vk_gpu.as_ref().unwrap_or(gpu);
    let vram = fallback_vram.as_ref().unwrap_or(vram);
    let gpus_json: Vec<String> = if all_gpus.is_empty() && fallback_vk_gpu.is_some() {
        vec![format!(
            "{{\"id\":0,\"name\":\"{}\",\"sm\":\"{}\",\"driver_version\":\"{}\",\"vram_total_mb\":{},\"vram_free_mb\":{},\"has_tensor_cores\":false,\"has_dp4a\":false}}",
            oktin_ipc::escape_json(&gpu.name),
            oktin_ipc::escape_json(&gpu.compute_cap),
            oktin_ipc::escape_json(&gpu.driver_version),
            gpu.total_vram_mb,
            gpu.free_vram_mb,
        )]
    } else {
        all_gpus
            .iter()
            .map(|g| {
                format!(
                    "{{\"id\":{},\"name\":\"{}\",\"sm\":\"{}\",\"driver_version\":\"{}\",\"vram_total_mb\":{},\"vram_free_mb\":{},\"has_tensor_cores\":{},\"has_dp4a\":{}}}",
                    g.device_id,
                    oktin_ipc::escape_json(&g.name),
                    oktin_ipc::escape_json(&g.compute_cap),
                    oktin_ipc::escape_json(&g.driver_version),
                    g.total_vram_mb,
                    g.free_vram_mb,
                    g.has_tensor_cores,
                    g.has_dp4a,
                )
            })
            .collect()
    };
    let cpu_pool_threads = oktin_core::cpu_engine::cpu_threads();
    format!(
        "{{\"schema\":\"oktin.doctor.v1\",\"version\":\"{}\",\"os\":\"{}\",\"arch\":\"{}\",\"cpu\":{{\"logical_cores\":{},\"thread_budget\":{},\"cpu_pool_threads\":{},\"simd_features\":[{}]}},\"memory\":{{\"total_mb\":{},\"available_mb\":{},\"hot_ram_budget_mb\":{}}},\"gpu\":{{\"available\":{},\"name\":\"{}\",\"sm\":\"{}\",\"driver_version\":\"{}\",\"vram_total_mb\":{},\"vram_free_mb\":{},\"vram_usable_mb\":{},\"has_tensor_cores\":{},\"has_dp4a\":{}}},\"gpus\":[{}],\"storage\":{{\"class\":\"{}\",\"page_size\":{},\"sector_size\":{},\"io_strategy\":\"{:?}\",\"io_chunk_kb\":{},\"kv_compressor\":\"{}\"}},\"models_installed\":{},\"backends\":{{\"cpu\":true,\"cuda\":{},\"rocm\":{},\"metal\":{},\"vulkan\":{}}},\"daemon\":{{\"online\":{},\"socket\":\"{}\"}}}}",
        oktin_ipc::escape_json(oktin_daemon::DISPLAY_VERSION),
        oktin_ipc::escape_json(std::env::consts::OS),
        oktin_ipc::escape_json(std::env::consts::ARCH),
        profile.logical_cores,
        profile.budget.thread_budget,
        cpu_pool_threads,
        simd_json.join(","),
        profile.memory.total_mb,
        profile.memory.available_mb,
        profile.budget.hot_ram_budget_mb,
        gpu.available,
        oktin_ipc::escape_json(&gpu.name),
        oktin_ipc::escape_json(&gpu.compute_cap),
        oktin_ipc::escape_json(&gpu.driver_version),
        gpu.total_vram_mb,
        gpu.free_vram_mb,
        vram.usable_vram_mb,
        gpu.has_tensor_cores,
        gpu.has_dp4a,
        gpus_json.join(","),
        oktin_ipc::escape_json(dev_profile.storage_class.as_str()),
        dev_profile.page_size,
        dev_profile.fs_sector_size,
        exec_plan.io_strategy,
        exec_plan.io_chunk_bytes / 1024,
        oktin_ipc::escape_json(exec_plan.kv_compressor),
        models_installed,
        cfg!(feature = "cuda"),
        oktin_rocm::is_compiled(),
        oktin_metal::is_compiled(),
        oktin_vulkan::is_compiled(),
        daemon_online,
        oktin_ipc::escape_json(&sock.display().to_string()),
    )
}

pub(crate) fn parse_zdr_policy(args: &[String]) -> oktin_protocol::ZdrPolicy {
    let mode_str = parse_flag_value(args, "--zdr-mode")
        .or_else(|| std::env::var("OKTIN_ZDR_MODE").ok())
        .unwrap_or_else(|| "strict".to_string());
    let Some(mode) = oktin_protocol::ZdrMode::parse(&mode_str) else {
        oktin_protocol::oktin_log!(
            oktin_protocol::LogLevel::Error,
            "oktin-cli",
            "invalid_zdr_mode",
            "Unsupported --zdr-mode '{mode_str}'. Valid options: strict, ephemeral, standard."
        );
        process::exit(1);
    };
    let allow_kv_spill = args.iter().any(|a| a == "--allow-kv-spill");
    let no_telemetry = args.iter().any(|a| a == "--no-telemetry");
    let allow_runs_log = !no_telemetry && args.iter().any(|a| a == "--allow-runs-log");
    let allow_prefix_cache = args.iter().any(|a| a == "--allow-prefix-cache");
    oktin_protocol::ZdrPolicy::from_flags(
        mode,
        allow_kv_spill,
        allow_runs_log,
        allow_prefix_cache,
        false,
        false,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn doctor_json_contains_schema_and_sections() {
        let profile = HardwareProfile::detect();
        let gpu = CudaDeviceInfo::detect();
        let vram = VramBudget::from_info(&gpu, 512);
        let dev_profile = oktin_hw::profile::OktinDeviceProfile::detect(
            oktin_hw::governor::GovernorMode::Auto,
            None,
        );
        let exec_plan = dev_profile.build_execution_plan(None);
        let vk = oktin_hw::backend::VulkanPreflight::detect();
        let json = format_doctor_json(&DoctorJsonContext {
            profile: &profile,
            gpu: &gpu,
            vk: &vk,
            vk_summary: None,
            vram: &vram,
            dev_profile: &dev_profile,
            exec_plan: &exec_plan,
            models_installed: 0,
            daemon_online: false,
            sock: std::path::Path::new("/run/user/1000/oktin/oktin.sock"),
        });
        assert!(json.starts_with('{') && json.ends_with('}'));
        assert!(json.contains("\"schema\":\"oktin.doctor.v1\""));
        assert!(json.contains("\"cpu\":{"));
        assert!(json.contains("\"memory\":{"));
        assert!(json.contains("\"gpu\":{"));
        assert!(json.contains("\"storage\":{"));
        assert!(json.contains("\"backends\":{\"cpu\":true,"));
        assert!(json.contains(
            "\"daemon\":{\"online\":false,\"socket\":\"/run/user/1000/oktin/oktin.sock\"}"
        ));
    }

    #[test]
    fn doctor_json_populates_vulkan_driver_and_vram_metadata() {
        let mut profile = HardwareProfile::detect();
        profile.memory.available_mb = 3500;
        let gpu = CudaDeviceInfo {
            device_id: 0,
            available: false,
            name: String::new(),
            total_vram_mb: 0,
            free_vram_mb: 0,
            driver_version: String::new(),
            compute_cap: String::new(),
            has_tensor_cores: false,
            has_dp4a: false,
        };
        let vram = VramBudget::from_info(&gpu, 512);
        let dev_profile = oktin_hw::profile::OktinDeviceProfile::detect(
            oktin_hw::governor::GovernorMode::Auto,
            None,
        );
        let exec_plan = dev_profile.build_execution_plan(None);
        let vk = oktin_hw::backend::VulkanPreflight::parse_vulkaninfo(
            "GPU0:\n  apiVersion = 1.3.219\n  driverVersion = 38.1.0 (0x09801000)\n  deviceType = PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU\n  deviceName = Mali-G68\n",
        );
        let summary = oktin_vulkan::VulkanDeviceSummary {
            device_name: "Mali-G68".to_string(),
            api_version: "1.3.219".to_string(),
            driver_version: "38.1.0".to_string(),
            device_local_mb: 5862,
            is_integrated: true,
            is_unified_memory: true,
        };
        let json = format_doctor_json(&DoctorJsonContext {
            profile: &profile,
            gpu: &gpu,
            vk: &vk,
            vk_summary: Some(&summary),
            vram: &vram,
            dev_profile: &dev_profile,
            exec_plan: &exec_plan,
            models_installed: 0,
            daemon_online: false,
            sock: std::path::Path::new("/tmp/oktin.sock"),
        });
        assert!(json.contains("\"name\":\"Mali-G68\""));
        assert!(json.contains("\"sm\":\"vulkan-1.3.219\""));
        assert!(json.contains("\"driver_version\":\"38.1.0\""));
        assert!(json.contains("\"vram_total_mb\":5862"));
        assert!(json.contains("\"vram_free_mb\":3500"));
        assert!(json.contains("\"vram_usable_mb\":2988"));

        // Discrete Vulkan GPU must never fabricate vram_free_mb from host RAM even if `vk`
        // reported a different integrated GPU.
        let discrete_summary = oktin_vulkan::VulkanDeviceSummary {
            device_name: "AMD Radeon RX 7900 XTX".to_string(),
            api_version: "1.3.296".to_string(),
            driver_version: "24.8.1".to_string(),
            device_local_mb: 24576,
            is_integrated: false,
            is_unified_memory: false,
        };
        let discrete_json = format_doctor_json(&DoctorJsonContext {
            profile: &profile,
            gpu: &gpu,
            vk: &vk,
            vk_summary: Some(&discrete_summary),
            vram: &vram,
            dev_profile: &dev_profile,
            exec_plan: &exec_plan,
            models_installed: 0,
            daemon_online: false,
            sock: std::path::Path::new("/tmp/oktin.sock"),
        });
        assert!(discrete_json.contains("\"name\":\"AMD Radeon RX 7900 XTX\""));
        assert!(discrete_json.contains("\"driver_version\":\"24.8.1\""));
        assert!(discrete_json.contains("\"vram_total_mb\":24576"));
        assert!(discrete_json.contains("\"vram_free_mb\":0"));
        assert!(discrete_json.contains("\"vram_usable_mb\":0"));
    }

    #[test]
    fn rocm_fallback_is_noop_without_rocm_feature() {
        if oktin_rocm::is_compiled() {
            return;
        }
        let cuda = CudaDeviceInfo::detect();
        let fallback = gpu_info_with_rocm_fallback();
        assert_eq!(fallback.device_id, cuda.device_id);
        assert_eq!(fallback.available, cuda.available);
        assert_eq!(fallback.name, cuda.name);
        assert_eq!(fallback.total_vram_mb, cuda.total_vram_mb);
        assert_eq!(fallback.free_vram_mb, cuda.free_vram_mb);
        assert_eq!(fallback.driver_version, cuda.driver_version);
        assert_eq!(fallback.compute_cap, cuda.compute_cap);
        assert_eq!(fallback.has_tensor_cores, cuda.has_tensor_cores);
        assert_eq!(fallback.has_dp4a, cuda.has_dp4a);
    }

    #[test]
    fn recommended_run_tip_matches_hardware_tier() {
        let gpu_high = recommended_run_tip(true, 3000);
        assert!(gpu_high.contains("--device gpu --quant q4"));
        assert!(gpu_high.contains("--mode shared"));

        let gpu_low = recommended_run_tip(true, 2999);
        assert_eq!(
            gpu_low,
            "oktin run <model> --device auto --quant q4 --mode shared"
        );

        let cpu_only = recommended_run_tip(false, 8192);
        assert_eq!(
            cpu_only,
            "oktin run <model> --device cpu --quant q4 --mode shared"
        );
    }

    #[test]
    fn gpu_backend_status_distinguishes_amd_from_nvidia() {
        let amd_rocm = gpu_backend_status(false, true, false, false, true, "gfx1201");
        assert!(amd_rocm.contains("--features rocm") && amd_rocm.starts_with("[✓]"));

        let amd_cpu_build = gpu_backend_status(false, false, false, false, true, "gfx1100");
        assert!(amd_cpu_build.contains("AMD GPU") && amd_cpu_build.contains("--features rocm"));
        assert!(!amd_cpu_build.contains("NVIDIA"));

        let nvidia_cpu_build = gpu_backend_status(false, false, false, false, true, "8.6");
        assert!(
            nvidia_cpu_build.contains("NVIDIA GPU") && nvidia_cpu_build.contains("--features cuda")
        );

        let vulkan_ready = gpu_backend_status(false, false, true, true, false, "");
        assert!(vulkan_ready.contains("--features vulkan") && vulkan_ready.starts_with("[✓]"));

        let vulkan_cpu_build = gpu_backend_status(false, false, false, true, false, "");
        assert!(vulkan_cpu_build.contains("Vulkan GPU detected"));

        assert!(
            gpu_backend_status(true, false, false, false, true, "8.6").contains("--features cuda")
        );
        assert!(gpu_backend_status(false, false, false, false, false, "").starts_with("[i]"));
    }

    #[test]
    fn is_amd_gpu_requires_gfx_arch_and_availability() {
        assert!(is_amd_gpu(true, "gfx1201"));
        assert!(!is_amd_gpu(false, "gfx1201"));
        assert!(!is_amd_gpu(true, "8.6"));
    }
}
