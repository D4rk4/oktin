//! Optional Vulkan 1.3 FP64-free GPU compute backend for Oktin.
//!
//! Dynamically loads `libvulkan.so.1` / `vulkan-1.dll` via `ash` (`loaded` feature) and
//! dispatches `backends/vulkan/{q4_gemv,rmsnorm}.comp` compiled to SPIR-V at build time.

use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VulkanError {
    NotCompiledWithVulkan,
    LoaderError(String),
    NoDeviceFound,
    NoComputeQueue,
    NoMemoryType,
    DriverError(String),
}

impl fmt::Display for VulkanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotCompiledWithVulkan => write!(
                f,
                "Oktin was built without '--features vulkan'. Rebuild with: cargo build --release -p oktin-daemon --features vulkan"
            ),
            Self::LoaderError(m) => write!(f, "Vulkan loader error: {m}"),
            Self::NoDeviceFound => write!(f, "no compatible Vulkan 1.3 GPU device found"),
            Self::NoComputeQueue => write!(f, "Vulkan GPU exposes no compute queue family"),
            Self::NoMemoryType => write!(f, "no host-visible coherent Vulkan memory type found"),
            Self::DriverError(m) => write!(f, "Vulkan driver error: {m}"),
        }
    }
}

impl std::error::Error for VulkanError {}

pub fn is_compiled() -> bool {
    cfg!(feature = "vulkan")
}

/// Lightweight physical device metadata probed directly via the Vulkan loader
/// (without allocating compute queues or compiling shader pipelines).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct VulkanDeviceSummary {
    pub device_name: String,
    pub api_version: String,
    pub driver_version: String,
    pub device_local_mb: u64,
    pub is_integrated: bool,
    pub is_unified_memory: bool,
}

/// Decodes vendor-specific Vulkan `VkPhysicalDeviceProperties::driverVersion` bit encodings.
pub fn decode_driver_version(vendor_id: u32, raw: u32) -> String {
    match vendor_id {
        // NVIDIA (0x10DE): 10-bit major, 8-bit minor, 8-bit secondary, 6-bit tertiary
        0x10DE => format!(
            "{}.{}.{}.{}",
            (raw >> 22) & 0x3FF,
            (raw >> 14) & 0xFF,
            (raw >> 6) & 0xFF,
            raw & 0x3F
        ),
        // Intel Windows (0x8086): 18-bit major, 14-bit minor
        0x8086 if cfg!(target_os = "windows") => format!("{}.{}", raw >> 14, raw & 0x3FFF),
        // Standard Khronos encoding (ARM Mali, AMD, Mesa/RADV/ANV, Qualcomm, etc.): 10/10/12 bits
        _ => format!(
            "{}.{}.{}",
            (raw >> 22) & 0x3FF,
            (raw >> 12) & 0x3FF,
            raw & 0xFFF
        ),
    }
}

#[cfg(feature = "vulkan")]
pub fn probe_device_summary() -> Option<VulkanDeviceSummary> {
    use ash::vk;
    use std::sync::OnceLock;

    // Keep the loaded `ash::Entry` alive for process lifetime (avoiding ICD `dlclose` crashes)
    // and cache the probed metadata so repeated `doctor` calls incur zero loader overhead.
    static CACHE: OnceLock<(Option<ash::Entry>, Option<VulkanDeviceSummary>)> = OnceLock::new();
    CACHE
        .get_or_init(|| {
            // SAFETY: dynamically loads the system Vulkan loader (libvulkan.so / libvulkan.so.1 / vulkan-1.dll).
            let Ok(entry) = (unsafe { ash::Entry::load() }) else {
                return (None, None);
            };
            let app_name = c"oktin";
            let app_info = vk::ApplicationInfo::default()
                .application_name(app_name)
                .application_version(vk::make_api_version(0, 0, 1, 4))
                .api_version(vk::API_VERSION_1_3);
            let create_info = vk::InstanceCreateInfo::default().application_info(&app_info);
            let Ok(instance) = (unsafe { entry.create_instance(&create_info, None) }) else {
                return (Some(entry), None);
            };

            let pdevs = unsafe { instance.enumerate_physical_devices() }.ok();
            let mut best: Option<(u32, VulkanDeviceSummary)> = None;
            if let Some(pdevs) = pdevs {
                for pdev in pdevs {
                    let props = unsafe { instance.get_physical_device_properties(pdev) };
                    if props.device_type == vk::PhysicalDeviceType::CPU {
                        continue;
                    }
                    let device_name = props
                        .device_name_as_c_str()
                        .map(|c| c.to_string_lossy().to_string())
                        .unwrap_or_default();
                    let lower_name = device_name.to_ascii_lowercase();
                    if lower_name.contains("llvmpipe")
                        || lower_name.contains("lavapipe")
                        || lower_name.contains("swiftshader")
                    {
                        continue;
                    }
                    let qfams =
                        unsafe { instance.get_physical_device_queue_family_properties(pdev) };
                    if !qfams
                        .iter()
                        .any(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
                    {
                        continue;
                    }
                    let score = match props.device_type {
                        vk::PhysicalDeviceType::DISCRETE_GPU => 4,
                        vk::PhysicalDeviceType::INTEGRATED_GPU => 3,
                        vk::PhysicalDeviceType::VIRTUAL_GPU => 2,
                        vk::PhysicalDeviceType::OTHER => 1,
                        _ => 0,
                    };
                    if best.as_ref().is_some_and(|b| score <= b.0) {
                        continue;
                    }
                    let api_version = format!(
                        "{}.{}.{}",
                        vk::api_version_major(props.api_version),
                        vk::api_version_minor(props.api_version),
                        vk::api_version_patch(props.api_version),
                    );
                    let driver_version =
                        decode_driver_version(props.vendor_id, props.driver_version);
                    let mem_props = unsafe { instance.get_physical_device_memory_properties(pdev) };
                    let heap_count =
                        (mem_props.memory_heap_count as usize).min(mem_props.memory_heaps.len());
                    let heaps = &mem_props.memory_heaps[..heap_count];
                    let device_local_bytes = heaps
                        .iter()
                        .filter(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
                        .map(|h| h.size)
                        .max()
                        .unwrap_or(0);
                    let all_heaps_device_local = heap_count > 0
                        && heaps
                            .iter()
                            .all(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL));
                    let is_integrated = props.device_type == vk::PhysicalDeviceType::INTEGRATED_GPU;
                    // Discrete PCIe GPUs expose DEVICE_LOCAL|HOST_VISIBLE BAR1/ReBAR memory types
                    // alongside a separate host heap; never classify DISCRETE_GPU as unified.
                    let is_unified_memory = is_integrated
                        || (props.device_type != vk::PhysicalDeviceType::DISCRETE_GPU
                            && all_heaps_device_local);
                    best = Some((
                        score,
                        VulkanDeviceSummary {
                            device_name,
                            api_version,
                            driver_version,
                            device_local_mb: device_local_bytes / (1024 * 1024),
                            is_integrated,
                            is_unified_memory,
                        },
                    ));
                }
            }
            unsafe { instance.destroy_instance(None) };
            (Some(entry), best.map(|(_, s)| s))
        })
        .1
        .clone()
}

#[cfg(not(feature = "vulkan"))]
pub fn probe_device_summary() -> Option<VulkanDeviceSummary> {
    None
}

#[cfg(feature = "vulkan")]
mod pipeline_table;

#[cfg(feature = "vulkan")]
mod runtime {
    use super::VulkanError;
    use super::pipeline_table::{
        DeviceArena, PipelineTable, SubgroupCapabilities, cmd_compute_barrier, cmd_record_dispatch,
    };
    use ash::vk;
    use std::ffi::CStr;

    const Q4_GEMV_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/q4_gemv.spv"));
    const RMSNORM_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/rmsnorm.spv"));

    /// All 18 compiled Vulkan 1.3 FP64-free SPIR-V shader modules (canonical op parity).
    pub const ALL_SPIRV_MODULES: &[(&str, &[u8])] = &[
        ("q4_gemv", Q4_GEMV_SPV),
        ("rmsnorm", RMSNORM_SPV),
        (
            "embed_lookup",
            include_bytes!(concat!(env!("OUT_DIR"), "/embed_lookup.spv")),
        ),
        (
            "residual_add_rmsnorm",
            include_bytes!(concat!(env!("OUT_DIR"), "/residual_add_rmsnorm.spv")),
        ),
        (
            "quantize_act_q8",
            include_bytes!(concat!(env!("OUT_DIR"), "/quantize_act_q8.spv")),
        ),
        (
            "gemm_prefill",
            include_bytes!(concat!(env!("OUT_DIR"), "/gemm_prefill.spv")),
        ),
        (
            "qkv_proj_fused",
            include_bytes!(concat!(env!("OUT_DIR"), "/qkv_proj_fused.spv")),
        ),
        (
            "swiglu_fused",
            include_bytes!(concat!(env!("OUT_DIR"), "/swiglu_fused.spv")),
        ),
        (
            "rope_apply",
            include_bytes!(concat!(env!("OUT_DIR"), "/rope_apply.spv")),
        ),
        (
            "kv_append",
            include_bytes!(concat!(env!("OUT_DIR"), "/kv_append.spv")),
        ),
        (
            "attention_decode",
            include_bytes!(concat!(env!("OUT_DIR"), "/attention_decode.spv")),
        ),
        (
            "attention_prefill",
            include_bytes!(concat!(env!("OUT_DIR"), "/attention_prefill.spv")),
        ),
        (
            "mla_absorb_kv",
            include_bytes!(concat!(env!("OUT_DIR"), "/mla_absorb_kv.spv")),
        ),
        (
            "moe_route_gather",
            include_bytes!(concat!(env!("OUT_DIR"), "/moe_route_gather.spv")),
        ),
        (
            "logits_proj",
            include_bytes!(concat!(env!("OUT_DIR"), "/logits_proj.spv")),
        ),
        (
            "rep_penalty",
            include_bytes!(concat!(env!("OUT_DIR"), "/rep_penalty.spv")),
        ),
        (
            "argmax_sample",
            include_bytes!(concat!(env!("OUT_DIR"), "/argmax_sample.spv")),
        ),
        (
            "device_sync_and_mem",
            include_bytes!(concat!(env!("OUT_DIR"), "/device_sync_and_mem.spv")),
        ),
    ];

    /// Computes device-resident KV cache byte budget across all layers for a given [`oktin_protocol::KvMode`].
    pub fn kv_bytes_for_mode(
        n_layers: usize,
        seq_len: usize,
        num_kv_heads: usize,
        head_dim: usize,
        mode: oktin_protocol::KvMode,
    ) -> usize {
        let kv_dim = num_kv_heads * head_dim;
        let per_layer = match mode {
            oktin_protocol::KvMode::Bf16 => seq_len * kv_dim * 4,
            oktin_protocol::KvMode::Q8 | oktin_protocol::KvMode::Affine8 => {
                seq_len * kv_dim * 2 + seq_len * num_kv_heads * 8
            }
            oktin_protocol::KvMode::K8V4
            | oktin_protocol::KvMode::Turbo
            | oktin_protocol::KvMode::Affine4 => {
                seq_len * kv_dim + seq_len * (kv_dim / 2) + seq_len * num_kv_heads * 8
            }
        };
        n_layers * per_layer
    }

    fn bytes_to_words(bytes: &[u8]) -> Vec<u32> {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    struct PersistentHostBuf {
        buf: vk::Buffer,
        mem: vk::DeviceMemory,
        cap: usize,
        mapped: *mut u8,
    }

    // SAFETY: `PersistentHostBuf` is only ever stored inside `Mutex<VulkanScratch>` and never
    // aliased or dereferenced without holding that mutex.
    unsafe impl Send for PersistentHostBuf {}

    impl PersistentHostBuf {
        fn empty() -> Self {
            Self {
                buf: vk::Buffer::null(),
                mem: vk::DeviceMemory::null(),
                cap: 0,
                mapped: std::ptr::null_mut(),
            }
        }

        fn ensure_capacity(
            &mut self,
            device: &ash::Device,
            mem_props: &vk::PhysicalDeviceMemoryProperties,
            min_bytes: usize,
        ) -> Result<(), VulkanError> {
            let needed = min_bytes.max(16);
            if self.cap >= needed && !self.mapped.is_null() {
                return Ok(());
            }
            self.destroy(device);
            let new_cap = needed.next_power_of_two().max(4096);
            let ci = vk::BufferCreateInfo::default()
                .size(new_cap as u64)
                .usage(
                    vk::BufferUsageFlags::STORAGE_BUFFER
                        | vk::BufferUsageFlags::TRANSFER_SRC
                        | vk::BufferUsageFlags::TRANSFER_DST,
                )
                .sharing_mode(vk::SharingMode::EXCLUSIVE);
            let buf = unsafe { device.create_buffer(&ci, None) }
                .map_err(|e| VulkanError::DriverError(format!("create_scratch_buf: {e}")))?;
            let req = unsafe { device.get_buffer_memory_requirements(buf) };
            let flags =
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            let mem_idx = (0..mem_props.memory_type_count)
                .find(|&i| {
                    (req.memory_type_bits & (1 << i)) != 0
                        && mem_props.memory_types[i as usize]
                            .property_flags
                            .contains(flags)
                })
                .ok_or_else(|| {
                    unsafe { device.destroy_buffer(buf, None) };
                    VulkanError::DriverError("no HOST_VISIBLE|HOST_COHERENT memory type".into())
                })?;
            let ai = vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(mem_idx);
            let mem = match unsafe { device.allocate_memory(&ai, None) } {
                Ok(m) => m,
                Err(e) => {
                    unsafe { device.destroy_buffer(buf, None) };
                    return Err(VulkanError::DriverError(format!("alloc_scratch_mem: {e}")));
                }
            };
            if let Err(e) = unsafe { device.bind_buffer_memory(buf, mem, 0) } {
                unsafe {
                    device.destroy_buffer(buf, None);
                    device.free_memory(mem, None);
                }
                return Err(VulkanError::DriverError(format!("bind_scratch_mem: {e}")));
            }
            let mapped = match unsafe {
                device.map_memory(mem, 0, new_cap as u64, vk::MemoryMapFlags::empty())
            } {
                Ok(p) => p as *mut u8,
                Err(e) => {
                    unsafe {
                        device.destroy_buffer(buf, None);
                        device.free_memory(mem, None);
                    }
                    return Err(VulkanError::DriverError(format!("map_scratch_mem: {e}")));
                }
            };
            self.buf = buf;
            self.mem = mem;
            self.cap = new_cap;
            self.mapped = mapped;
            Ok(())
        }

        #[inline]
        fn write(&self, src: &[u8]) {
            debug_assert!(src.len() <= self.cap && !self.mapped.is_null());
            if !src.is_empty() {
                unsafe {
                    std::ptr::copy_nonoverlapping(src.as_ptr(), self.mapped, src.len());
                }
            }
        }

        #[inline]
        fn read_vec(&self, len: usize) -> Vec<u8> {
            debug_assert!(len <= self.cap && !self.mapped.is_null());
            let mut out = vec![0u8; len];
            if len > 0 {
                unsafe {
                    std::ptr::copy_nonoverlapping(self.mapped, out.as_mut_ptr(), len);
                }
            }
            out
        }

        fn destroy(&mut self, device: &ash::Device) {
            unsafe {
                if !self.mapped.is_null() {
                    device.unmap_memory(self.mem);
                    self.mapped = std::ptr::null_mut();
                }
                if self.buf != vk::Buffer::null() {
                    device.destroy_buffer(self.buf, None);
                    self.buf = vk::Buffer::null();
                }
                if self.mem != vk::DeviceMemory::null() {
                    device.free_memory(self.mem, None);
                    self.mem = vk::DeviceMemory::null();
                }
            }
            self.cap = 0;
        }
    }

    struct VulkanScratch {
        cmd_buf: vk::CommandBuffer,
        fence: vk::Fence,
        desc_pool: vk::DescriptorPool,
        in0: PersistentHostBuf,
        in1: PersistentHostBuf,
        in2: PersistentHostBuf,
        in3: PersistentHostBuf,
        out: PersistentHostBuf,
        out1: PersistentHostBuf,
    }

    impl VulkanScratch {
        fn new(device: &ash::Device, cmd_pool: vk::CommandPool) -> Result<Self, VulkanError> {
            let cb_ai = vk::CommandBufferAllocateInfo::default()
                .command_pool(cmd_pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1);
            let cmd_buf = unsafe { device.allocate_command_buffers(&cb_ai) }
                .map_err(|e| VulkanError::DriverError(format!("alloc_scratch_cmd: {e}")))?[0];
            let fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }
                .map_err(|e| VulkanError::DriverError(format!("create_scratch_fence: {e}")))?;
            let pool_sizes = [vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(256)];
            let dp_ci = vk::DescriptorPoolCreateInfo::default()
                .pool_sizes(&pool_sizes)
                .max_sets(64);
            let desc_pool = match unsafe { device.create_descriptor_pool(&dp_ci, None) } {
                Ok(p) => p,
                Err(e) => {
                    unsafe {
                        device.destroy_fence(fence, None);
                        device.free_command_buffers(cmd_pool, &[cmd_buf]);
                    }
                    return Err(VulkanError::DriverError(format!(
                        "create_scratch_dpool: {e}"
                    )));
                }
            };
            Ok(Self {
                cmd_buf,
                fence,
                desc_pool,
                in0: PersistentHostBuf::empty(),
                in1: PersistentHostBuf::empty(),
                in2: PersistentHostBuf::empty(),
                in3: PersistentHostBuf::empty(),
                out: PersistentHostBuf::empty(),
                out1: PersistentHostBuf::empty(),
            })
        }

        fn destroy(&mut self, device: &ash::Device, cmd_pool: vk::CommandPool) {
            self.in0.destroy(device);
            self.in1.destroy(device);
            self.in2.destroy(device);
            self.in3.destroy(device);
            self.out.destroy(device);
            self.out1.destroy(device);
            unsafe {
                device.destroy_descriptor_pool(self.desc_pool, None);
                device.destroy_fence(self.fence, None);
                device.free_command_buffers(cmd_pool, &[self.cmd_buf]);
            }
        }
    }

    pub struct VulkanComputeDevice {
        _entry: ash::Entry,
        instance: ash::Instance,
        device: ash::Device,
        queue: vk::Queue,
        queue_family_index: u32,
        dedicated_compute_queue: bool,
        device_local_vram_bytes: u64,
        subgroup_caps: SubgroupCapabilities,
        mem_props: vk::PhysicalDeviceMemoryProperties,
        cmd_pool: vk::CommandPool,
        scratch: std::sync::Mutex<VulkanScratch>,
        pipelines: PipelineTable,
        pub device_name: String,
    }

    struct DispatchSpec<'a> {
        pipe: &'a super::pipeline_table::CachedPipeline,
        bufs: &'a [(vk::Buffer, u64)],
        push_consts: &'a [u8],
        groups_x: u32,
        out_buf_mem: vk::DeviceMemory,
        out_len_bytes: usize,
    }

    impl VulkanComputeDevice {
        pub fn new() -> Result<Self, VulkanError> {
            // SAFETY: dynamically loads the system Vulkan loader (libvulkan.so.1 / vulkan-1.dll).
            let entry = unsafe { ash::Entry::load() }
                .map_err(|e| VulkanError::LoaderError(e.to_string()))?;
            let app_name = c"oktin";
            let app_info = vk::ApplicationInfo::default()
                .application_name(app_name)
                .application_version(vk::make_api_version(0, 0, 1, 2))
                .api_version(vk::API_VERSION_1_3);
            let create_info = vk::InstanceCreateInfo::default().application_info(&app_info);
            let instance = unsafe { entry.create_instance(&create_info, None) }
                .map_err(|e| VulkanError::DriverError(format!("create_instance: {e}")))?;

            let pdevs = unsafe { instance.enumerate_physical_devices() }.map_err(|e| {
                VulkanError::DriverError(format!("enumerate_physical_devices: {e}"))
            })?;
            if pdevs.is_empty() {
                unsafe { instance.destroy_instance(None) };
                return Err(VulkanError::NoDeviceFound);
            }

            // Pick best hardware GPU: discrete > integrated > other > CPU (llvmpipe/lavapipe).
            let mut best: Option<(u32, vk::PhysicalDevice, u32, bool, u32, String)> = None;
            for pdev in pdevs {
                let props = unsafe { instance.get_physical_device_properties(pdev) };
                let name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }
                    .to_string_lossy()
                    .to_string();
                let qfams = unsafe { instance.get_physical_device_queue_family_properties(pdev) };
                // Prefer a dedicated async COMPUTE queue family (no GRAPHICS bit) when exposed
                // (e.g. Intel Arc A750 qfam[1]); fall back to any COMPUTE-capable family.
                let dedicated_pos = qfams.iter().position(|q| {
                    q.queue_flags.contains(vk::QueueFlags::COMPUTE)
                        && !q.queue_flags.contains(vk::QueueFlags::GRAPHICS)
                });
                let (qfi, dedicated) = if let Some(idx) = dedicated_pos {
                    (idx, true)
                } else if let Some(idx) = qfams
                    .iter()
                    .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
                {
                    (idx, false)
                } else {
                    continue;
                };
                let score = match props.device_type {
                    vk::PhysicalDeviceType::DISCRETE_GPU => 4,
                    vk::PhysicalDeviceType::INTEGRATED_GPU => 3,
                    vk::PhysicalDeviceType::VIRTUAL_GPU => 2,
                    vk::PhysicalDeviceType::OTHER => 1,
                    _ => 0,
                };
                if best.as_ref().is_none_or(|b| score > b.0) {
                    best = Some((score, pdev, qfi as u32, dedicated, props.vendor_id, name));
                }
            }
            let Some((
                _,
                pdev,
                queue_family_index,
                dedicated_compute_queue,
                vendor_id,
                device_name,
            )) = best
            else {
                unsafe { instance.destroy_instance(None) };
                return Err(VulkanError::NoComputeQueue);
            };
            let subgroup_caps = SubgroupCapabilities::query(&instance, pdev, vendor_id);

            let priorities = [1.0f32];
            let qci = [vk::DeviceQueueCreateInfo::default()
                .queue_family_index(queue_family_index)
                .queue_priorities(&priorities)];
            let dci = vk::DeviceCreateInfo::default().queue_create_infos(&qci);
            let device = unsafe { instance.create_device(pdev, &dci, None) }
                .map_err(|e| VulkanError::DriverError(format!("create_device: {e}")))?;
            let queue = unsafe { device.get_device_queue(queue_family_index, 0) };
            let mem_props = unsafe { instance.get_physical_device_memory_properties(pdev) };
            let device_local_vram_bytes: u64 = (0..mem_props.memory_heap_count as usize)
                .filter(|&i| {
                    mem_props.memory_heaps[i]
                        .flags
                        .contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
                })
                .map(|i| mem_props.memory_heaps[i].size)
                .sum();

            let pool_ci = vk::CommandPoolCreateInfo::default()
                .queue_family_index(queue_family_index)
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
            let cmd_pool = unsafe { device.create_command_pool(&pool_ci, None) }
                .map_err(|e| VulkanError::DriverError(format!("create_command_pool: {e}")))?;

            let pipelines = PipelineTable::new(&device, ALL_SPIRV_MODULES)?;
            let scratch = VulkanScratch::new(&device, cmd_pool)?;

            Ok(Self {
                _entry: entry,
                instance,
                device,
                queue,
                queue_family_index,
                dedicated_compute_queue,
                device_local_vram_bytes,
                subgroup_caps,
                mem_props,
                cmd_pool,
                scratch: std::sync::Mutex::new(scratch),
                pipelines,
                device_name,
            })
        }

        fn find_host_coherent_mem(&self, type_bits: u32) -> Result<u32, VulkanError> {
            let required =
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            for i in 0..self.mem_props.memory_type_count {
                if (type_bits & (1 << i)) != 0
                    && self.mem_props.memory_types[i as usize]
                        .property_flags
                        .contains(required)
                {
                    return Ok(i);
                }
            }
            Err(VulkanError::NoMemoryType)
        }

        fn find_device_local_mem(&self, type_bits: u32) -> Result<u32, VulkanError> {
            let required = vk::MemoryPropertyFlags::DEVICE_LOCAL;
            for i in 0..self.mem_props.memory_type_count {
                if (type_bits & (1 << i)) != 0
                    && self.mem_props.memory_types[i as usize]
                        .property_flags
                        .contains(required)
                {
                    return Ok(i);
                }
            }
            Err(VulkanError::NoMemoryType)
        }

        fn create_buffer_with_mem(
            &self,
            size: usize,
            usage: vk::BufferUsageFlags,
            device_local: bool,
        ) -> Result<(vk::Buffer, vk::DeviceMemory), VulkanError> {
            let alloc_size = size.max(16) as u64;
            let bci = vk::BufferCreateInfo::default()
                .size(alloc_size)
                .usage(usage)
                .sharing_mode(vk::SharingMode::EXCLUSIVE);
            let buf = unsafe { self.device.create_buffer(&bci, None) }
                .map_err(|e| VulkanError::DriverError(format!("create_buffer: {e}")))?;
            let req = unsafe { self.device.get_buffer_memory_requirements(buf) };
            let mem_idx = if device_local {
                self.find_device_local_mem(req.memory_type_bits)
            } else {
                self.find_host_coherent_mem(req.memory_type_bits)
            };
            let mem_idx = match mem_idx {
                Ok(i) => i,
                Err(e) => {
                    unsafe { self.device.destroy_buffer(buf, None) };
                    return Err(e);
                }
            };
            let ai = vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(mem_idx);
            let mem = match unsafe { self.device.allocate_memory(&ai, None) } {
                Ok(m) => m,
                Err(e) => {
                    unsafe { self.device.destroy_buffer(buf, None) };
                    return Err(VulkanError::DriverError(format!("allocate_memory: {e}")));
                }
            };
            if let Err(e) = unsafe { self.device.bind_buffer_memory(buf, mem, 0) } {
                unsafe {
                    self.device.destroy_buffer(buf, None);
                    self.device.free_memory(mem, None);
                }
                return Err(VulkanError::DriverError(format!("bind_buffer_memory: {e}")));
            }
            Ok((buf, mem))
        }

        fn create_host_buffer(
            &self,
            size: usize,
            init: Option<&[u8]>,
        ) -> Result<(vk::Buffer, vk::DeviceMemory), VulkanError> {
            let alloc_size = size.max(16) as u64;
            let (buf, mem) = self.create_buffer_with_mem(
                size,
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
                false,
            )?;
            if let Some(src) = init {
                unsafe {
                    let ptr = self
                        .device
                        .map_memory(mem, 0, alloc_size, vk::MemoryMapFlags::empty())
                        .map_err(|e| VulkanError::DriverError(format!("map_memory: {e}")))?;
                    std::ptr::copy_nonoverlapping(src.as_ptr(), ptr as *mut u8, src.len());
                    self.device.unmap_memory(mem);
                }
            }
            Ok((buf, mem))
        }

        /// Stages immutable weights through a host-visible buffer into `DEVICE_LOCAL` VRAM
        /// so Q4 GEMV reads from GDDR6 instead of streaming over PCIe (works with ReBAR on or off).
        /// Falls back to host-coherent memory if no `DEVICE_LOCAL` heap is available.
        fn create_device_buffer_staged(
            &self,
            src: &[u8],
        ) -> Result<(vk::Buffer, vk::DeviceMemory), VulkanError> {
            let alloc_size = src.len().max(16) as u64;
            let Ok((dst_buf, dst_mem)) = self.create_buffer_with_mem(
                src.len(),
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
                true,
            ) else {
                return self.create_host_buffer(src.len(), Some(src));
            };
            let (stg_buf, stg_mem) = match self.create_buffer_with_mem(
                src.len(),
                vk::BufferUsageFlags::TRANSFER_SRC,
                false,
            ) {
                Ok(pair) => pair,
                Err(e) => {
                    unsafe {
                        self.device.destroy_buffer(dst_buf, None);
                        self.device.free_memory(dst_mem, None);
                    }
                    return Err(e);
                }
            };
            let copy_res = (|| -> Result<(), VulkanError> {
                unsafe {
                    let ptr = self
                        .device
                        .map_memory(stg_mem, 0, alloc_size, vk::MemoryMapFlags::empty())
                        .map_err(|e| VulkanError::DriverError(format!("map_staging: {e}")))?;
                    std::ptr::copy_nonoverlapping(src.as_ptr(), ptr as *mut u8, src.len());
                    self.device.unmap_memory(stg_mem);

                    let cb_ai = vk::CommandBufferAllocateInfo::default()
                        .command_pool(self.cmd_pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1);
                    let cb = self
                        .device
                        .allocate_command_buffers(&cb_ai)
                        .map_err(|e| VulkanError::DriverError(format!("alloc_copy_cmd: {e}")))?[0];
                    let bi = vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
                    self.device
                        .begin_command_buffer(cb, &bi)
                        .map_err(|e| VulkanError::DriverError(format!("begin_copy_cmd: {e}")))?;
                    let region = [vk::BufferCopy::default().size(alloc_size)];
                    self.device.cmd_copy_buffer(cb, stg_buf, dst_buf, &region);
                    self.device
                        .end_command_buffer(cb)
                        .map_err(|e| VulkanError::DriverError(format!("end_copy_cmd: {e}")))?;
                    let fence = self
                        .device
                        .create_fence(&vk::FenceCreateInfo::default(), None)
                        .map_err(|e| VulkanError::DriverError(format!("create_copy_fence: {e}")))?;
                    let submits =
                        [vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cb))];
                    let submit_res = self
                        .device
                        .queue_submit(self.queue, &submits, fence)
                        .and_then(|()| self.device.wait_for_fences(&[fence], true, u64::MAX));
                    self.device.destroy_fence(fence, None);
                    self.device.free_command_buffers(self.cmd_pool, &[cb]);
                    submit_res
                        .map_err(|e| VulkanError::DriverError(format!("stage_copy_submit: {e}")))?;
                }
                Ok(())
            })();
            unsafe {
                self.device.destroy_buffer(stg_buf, None);
                self.device.free_memory(stg_mem, None);
            }
            if let Err(e) = copy_res {
                unsafe {
                    self.device.destroy_buffer(dst_buf, None);
                    self.device.free_memory(dst_mem, None);
                }
                return Err(e);
            }
            Ok((dst_buf, dst_mem))
        }

        #[allow(clippy::too_many_arguments)]
        fn dispatch_with_scratch(
            &self,
            scratch: &mut VulkanScratch,
            pipe: &super::pipeline_table::CachedPipeline,
            bufs: &[(vk::Buffer, u64)],
            push_consts: &[u8],
            groups_x: u32,
            groups_y: u32,
        ) -> Result<(), VulkanError> {
            unsafe {
                self.device
                    .reset_descriptor_pool(scratch.desc_pool, vk::DescriptorPoolResetFlags::empty())
                    .map_err(|e| VulkanError::DriverError(format!("reset_dpool: {e}")))?;
                self.device
                    .reset_command_buffer(scratch.cmd_buf, vk::CommandBufferResetFlags::empty())
                    .map_err(|e| VulkanError::DriverError(format!("reset_cmd: {e}")))?;
                let bi = vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
                self.device
                    .begin_command_buffer(scratch.cmd_buf, &bi)
                    .map_err(|e| VulkanError::DriverError(format!("begin_cmd: {e}")))?;
                cmd_record_dispatch(
                    &self.device,
                    scratch.desc_pool,
                    scratch.cmd_buf,
                    pipe,
                    bufs,
                    push_consts,
                    groups_x,
                    groups_y,
                )?;
                self.device
                    .end_command_buffer(scratch.cmd_buf)
                    .map_err(|e| VulkanError::DriverError(format!("end_cmd: {e}")))?;

                self.device
                    .reset_fences(&[scratch.fence])
                    .map_err(|e| VulkanError::DriverError(format!("reset_fence: {e}")))?;
                let submits = [vk::SubmitInfo::default()
                    .command_buffers(std::slice::from_ref(&scratch.cmd_buf))];
                self.device
                    .queue_submit(self.queue, &submits, scratch.fence)
                    .map_err(|e| VulkanError::DriverError(format!("queue_submit: {e}")))?;
                self.device
                    .wait_for_fences(&[scratch.fence], true, u64::MAX)
                    .map_err(|e| VulkanError::DriverError(format!("wait_for_fences: {e}")))?;
            }
            Ok(())
        }

        fn dispatch_and_read(&self, spec: DispatchSpec<'_>) -> Result<Vec<u8>, VulkanError> {
            let DispatchSpec {
                pipe,
                bufs,
                push_consts,
                groups_x,
                out_buf_mem,
                out_len_bytes,
            } = spec;
            let mut scratch = self
                .scratch
                .lock()
                .map_err(|_| VulkanError::DriverError("scratch mutex poisoned".into()))?;
            self.dispatch_with_scratch(&mut scratch, pipe, bufs, push_consts, groups_x, 1)?;
            unsafe {
                let mut out = vec![0u8; out_len_bytes];
                let ptr = self
                    .device
                    .map_memory(
                        out_buf_mem,
                        0,
                        out_len_bytes.max(16) as u64,
                        vk::MemoryMapFlags::empty(),
                    )
                    .map_err(|e| VulkanError::DriverError(format!("map_out: {e}")))?;
                std::ptr::copy_nonoverlapping(ptr as *const u8, out.as_mut_ptr(), out_len_bytes);
                self.device.unmap_memory(out_buf_mem);
                Ok(out)
            }
        }

        pub fn q4_g64_gemv(
            &self,
            packed: &[u8],
            scales: &[f32],
            x: &[f32],
            out_dim: usize,
            in_dim: usize,
        ) -> Result<Vec<f32>, VulkanError> {
            let s_bytes = unsafe {
                std::slice::from_raw_parts(
                    scales.as_ptr() as *const u8,
                    std::mem::size_of_val(scales),
                )
            };
            let x_bytes = unsafe {
                std::slice::from_raw_parts(x.as_ptr() as *const u8, std::mem::size_of_val(x))
            };
            let y_len = out_dim * 4;
            let (bw, mw) = self.create_host_buffer(packed.len(), Some(packed))?;
            let (bs, ms) = self.create_host_buffer(s_bytes.len(), Some(s_bytes))?;
            let (bx, mx) = self.create_host_buffer(x_bytes.len(), Some(x_bytes))?;
            let (by, my) = self.create_host_buffer(y_len, None)?;

            let mut pc = [0u8; 8];
            pc[0..4].copy_from_slice(&(out_dim as u32).to_le_bytes());
            pc[4..8].copy_from_slice(&(in_dim as u32).to_le_bytes());
            let res = self.dispatch_and_read(DispatchSpec {
                pipe: &self.pipelines.q4_gemv,
                bufs: &[
                    (bw, packed.len().max(16) as u64),
                    (bs, s_bytes.len().max(16) as u64),
                    (bx, x_bytes.len().max(16) as u64),
                    (by, y_len.max(16) as u64),
                ],
                push_consts: &pc,
                groups_x: out_dim as u32,
                out_buf_mem: my,
                out_len_bytes: y_len,
            });
            unsafe {
                for (b, m) in [(bw, mw), (bs, ms), (bx, mx), (by, my)] {
                    self.device.destroy_buffer(b, None);
                    self.device.free_memory(m, None);
                }
            }
            let raw = res?;
            Ok(raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect())
        }

        pub fn rmsnorm_f32(&self, x: &[f32], w: &[f32], eps: f32) -> Result<Vec<f32>, VulkanError> {
            let n = x.len().min(w.len());
            let byte_len = n * 4;
            let x_bytes = unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, byte_len) };
            let w_bytes = unsafe { std::slice::from_raw_parts(w.as_ptr() as *const u8, byte_len) };

            let mut scratch = self
                .scratch
                .lock()
                .map_err(|_| VulkanError::DriverError("scratch mutex poisoned".into()))?;
            scratch
                .in0
                .ensure_capacity(&self.device, &self.mem_props, byte_len)?;
            scratch
                .in1
                .ensure_capacity(&self.device, &self.mem_props, byte_len)?;
            scratch
                .out
                .ensure_capacity(&self.device, &self.mem_props, byte_len)?;
            scratch.in0.write(x_bytes);
            scratch.in1.write(w_bytes);

            let mut pc = [0u8; 8];
            pc[0..4].copy_from_slice(&(n as u32).to_le_bytes());
            pc[4..8].copy_from_slice(&eps.to_le_bytes());
            let bufs = [
                (scratch.in0.buf, byte_len.max(16) as u64),
                (scratch.in1.buf, byte_len.max(16) as u64),
                (scratch.out.buf, byte_len.max(16) as u64),
            ];
            self.dispatch_with_scratch(&mut scratch, &self.pipelines.rmsnorm, &bufs, &pc, 1, 1)?;
            let raw = scratch.out.read_vec(byte_len);
            Ok(raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect())
        }

        /// Returns the cached 18-shader [`PipelineTable`].
        pub fn pipelines(&self) -> &PipelineTable {
            &self.pipelines
        }

        /// Returns probed hardware subgroup capabilities for this Vulkan device.
        pub fn subgroup_caps(&self) -> SubgroupCapabilities {
            self.subgroup_caps
        }

        /// Allocates a `DEVICE_LOCAL` arena buffer (with UMA `HOST_VISIBLE` fallback).
        pub fn alloc_arena(&self, size_bytes: u64) -> Result<DeviceArena, VulkanError> {
            DeviceArena::new(
                &self.device,
                &self.mem_props,
                size_bytes,
                vk::BufferUsageFlags::empty(),
            )
        }

        /// Destroys a [`DeviceArena`] previously allocated on this device.
        pub fn free_arena(&self, mut arena: DeviceArena) {
            arena.destroy(&self.device);
        }

        /// Zero-fills a [`DeviceArena`] via `vkCmdFillBuffer(0)` (`ZdrMode::Strict` wipe).
        pub fn zero_fill_arena(&self, arena: &DeviceArena) -> Result<(), VulkanError> {
            let scratch = self
                .scratch
                .lock()
                .map_err(|_| VulkanError::DriverError("scratch mutex poisoned".into()))?;
            unsafe {
                self.device
                    .reset_command_buffer(scratch.cmd_buf, vk::CommandBufferResetFlags::empty())
                    .map_err(|e| VulkanError::DriverError(format!("reset_cmd: {e}")))?;
                let bi = vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
                self.device
                    .begin_command_buffer(scratch.cmd_buf, &bi)
                    .map_err(|e| VulkanError::DriverError(format!("begin_cmd: {e}")))?;
                arena.cmd_zero_fill(&self.device, scratch.cmd_buf);
                cmd_compute_barrier(&self.device, scratch.cmd_buf);
                self.device
                    .end_command_buffer(scratch.cmd_buf)
                    .map_err(|e| VulkanError::DriverError(format!("end_cmd: {e}")))?;
                self.device
                    .reset_fences(&[scratch.fence])
                    .map_err(|e| VulkanError::DriverError(format!("reset_fence: {e}")))?;
                let submits = [vk::SubmitInfo::default()
                    .command_buffers(std::slice::from_ref(&scratch.cmd_buf))];
                self.device
                    .queue_submit(self.queue, &submits, scratch.fence)
                    .map_err(|e| VulkanError::DriverError(format!("queue_submit: {e}")))?;
                self.device
                    .wait_for_fences(&[scratch.fence], true, u64::MAX)
                    .map_err(|e| VulkanError::DriverError(format!("wait_for_fences: {e}")))?;
            }
            Ok(())
        }

        fn as_bytes<T>(slice: &[T]) -> &[u8] {
            unsafe {
                std::slice::from_raw_parts(
                    slice.as_ptr() as *const u8,
                    std::mem::size_of_val(slice),
                )
            }
        }

        fn bytes_to_f32(raw: &[u8]) -> Vec<f32> {
            raw.as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        }

        fn bytes_to_i32(raw: &[u8]) -> Vec<i32> {
            raw.as_chunks::<4>()
                .0
                .iter()
                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        }

        fn bytes_to_u32(raw: &[u8]) -> Vec<u32> {
            raw.as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        }

        /// Dispatches `embed_lookup` shader against `table [vocab, hidden]`.
        pub fn embed_lookup(
            &self,
            table: &[f32],
            vocab: usize,
            hidden: usize,
            token_id: u32,
        ) -> Result<Vec<f32>, VulkanError> {
            let t_bytes = Self::as_bytes(table);
            let out_bytes = hidden * 4;
            let mut scratch = self
                .scratch
                .lock()
                .map_err(|_| VulkanError::DriverError("scratch mutex poisoned".into()))?;
            scratch
                .in0
                .ensure_capacity(&self.device, &self.mem_props, t_bytes.len())?;
            scratch
                .out
                .ensure_capacity(&self.device, &self.mem_props, out_bytes)?;
            scratch.in0.write(t_bytes);
            let mut pc = [0u8; 12];
            pc[0..4].copy_from_slice(&token_id.to_le_bytes());
            pc[4..8].copy_from_slice(&(hidden as u32).to_le_bytes());
            pc[8..12].copy_from_slice(&(vocab as u32).to_le_bytes());
            let bufs = [
                (scratch.in0.buf, t_bytes.len().max(16) as u64),
                (scratch.out.buf, out_bytes.max(16) as u64),
            ];
            let groups_x = (hidden as u32).div_ceil(64).max(1);
            self.dispatch_with_scratch(
                &mut scratch,
                &self.pipelines.embed_lookup,
                &bufs,
                &pc,
                groups_x,
                1,
            )?;
            Ok(Self::bytes_to_f32(&scratch.out.read_vec(out_bytes)))
        }

        /// Dispatches fused `residual_add_rmsnorm` shader, updating `residual` in place.
        pub fn residual_add_rmsnorm(
            &self,
            residual: &mut [f32],
            delta: &[f32],
            w: &[f32],
            eps: f32,
        ) -> Result<Vec<f32>, VulkanError> {
            let n = residual.len().min(delta.len()).min(w.len());
            let byte_len = n * 4;
            let mut scratch = self
                .scratch
                .lock()
                .map_err(|_| VulkanError::DriverError("scratch mutex poisoned".into()))?;
            scratch
                .in0
                .ensure_capacity(&self.device, &self.mem_props, byte_len)?;
            scratch
                .in1
                .ensure_capacity(&self.device, &self.mem_props, byte_len)?;
            scratch
                .in2
                .ensure_capacity(&self.device, &self.mem_props, byte_len)?;
            scratch
                .out
                .ensure_capacity(&self.device, &self.mem_props, byte_len)?;
            scratch.in0.write(Self::as_bytes(&residual[..n]));
            scratch.in1.write(Self::as_bytes(&delta[..n]));
            scratch.in2.write(Self::as_bytes(&w[..n]));
            let mut pc = [0u8; 8];
            pc[0..4].copy_from_slice(&(n as u32).to_le_bytes());
            pc[4..8].copy_from_slice(&eps.to_le_bytes());
            let bufs = [
                (scratch.in0.buf, byte_len.max(16) as u64),
                (scratch.in1.buf, byte_len.max(16) as u64),
                (scratch.in2.buf, byte_len.max(16) as u64),
                (scratch.out.buf, byte_len.max(16) as u64),
            ];
            self.dispatch_with_scratch(
                &mut scratch,
                &self.pipelines.residual_add_rmsnorm,
                &bufs,
                &pc,
                1,
                1,
            )?;
            let updated = Self::bytes_to_f32(&scratch.in0.read_vec(byte_len));
            residual[..n].copy_from_slice(&updated);
            Ok(Self::bytes_to_f32(&scratch.out.read_vec(byte_len)))
        }

        /// Dispatches per-group (G=64) symmetric `quantize_act_q8` activation quantizer.
        pub fn quantize_act_q8(&self, x: &[f32]) -> Result<(Vec<i32>, Vec<f32>), VulkanError> {
            let n = x.len();
            let groups = n.div_ceil(64).max(1);
            let x_bytes = Self::as_bytes(x);
            let q_bytes = n * 4;
            let s_bytes = groups * 4;
            let mut scratch = self
                .scratch
                .lock()
                .map_err(|_| VulkanError::DriverError("scratch mutex poisoned".into()))?;
            scratch
                .in0
                .ensure_capacity(&self.device, &self.mem_props, x_bytes.len())?;
            scratch
                .out
                .ensure_capacity(&self.device, &self.mem_props, q_bytes)?;
            scratch
                .out1
                .ensure_capacity(&self.device, &self.mem_props, s_bytes)?;
            scratch.in0.write(x_bytes);
            let pc = (n as u32).to_le_bytes();
            let bufs = [
                (scratch.in0.buf, x_bytes.len().max(16) as u64),
                (scratch.out.buf, q_bytes.max(16) as u64),
                (scratch.out1.buf, s_bytes.max(16) as u64),
            ];
            self.dispatch_with_scratch(
                &mut scratch,
                &self.pipelines.quantize_act_q8,
                &bufs,
                &pc,
                groups as u32,
                1,
            )?;
            let q = Self::bytes_to_i32(&scratch.out.read_vec(q_bytes));
            let s = Self::bytes_to_f32(&scratch.out1.read_vec(s_bytes));
            Ok((q, s))
        }

        /// Dispatches batched `gemm_prefill` Q4_G64 GEMM for prompt prefill.
        pub fn gemm_prefill(
            &self,
            packed: &[u8],
            scales: &[f32],
            x: &[f32],
            batch_m: usize,
            out_dim: usize,
            in_dim: usize,
        ) -> Result<Vec<f32>, VulkanError> {
            let s_bytes = Self::as_bytes(scales);
            let x_bytes = Self::as_bytes(x);
            let y_bytes = batch_m * out_dim * 4;
            let mut scratch = self
                .scratch
                .lock()
                .map_err(|_| VulkanError::DriverError("scratch mutex poisoned".into()))?;
            scratch
                .in0
                .ensure_capacity(&self.device, &self.mem_props, packed.len())?;
            scratch
                .in1
                .ensure_capacity(&self.device, &self.mem_props, s_bytes.len())?;
            scratch
                .in2
                .ensure_capacity(&self.device, &self.mem_props, x_bytes.len())?;
            scratch
                .out
                .ensure_capacity(&self.device, &self.mem_props, y_bytes)?;
            scratch.in0.write(packed);
            scratch.in1.write(s_bytes);
            scratch.in2.write(x_bytes);
            let mut pc = [0u8; 12];
            pc[0..4].copy_from_slice(&(batch_m as u32).to_le_bytes());
            pc[4..8].copy_from_slice(&(out_dim as u32).to_le_bytes());
            pc[8..12].copy_from_slice(&(in_dim as u32).to_le_bytes());
            let bufs = [
                (scratch.in0.buf, packed.len().max(16) as u64),
                (scratch.in1.buf, s_bytes.len().max(16) as u64),
                (scratch.in2.buf, x_bytes.len().max(16) as u64),
                (scratch.out.buf, y_bytes.max(16) as u64),
            ];
            self.dispatch_with_scratch(
                &mut scratch,
                &self.pipelines.gemm_prefill,
                &bufs,
                &pc,
                out_dim as u32,
                batch_m as u32,
            )?;
            Ok(Self::bytes_to_f32(&scratch.out.read_vec(y_bytes)))
        }

        /// Dispatches fused `qkv_proj_fused` Q4_G64 projection into `(q, k, v)`.
        #[allow(clippy::too_many_arguments, clippy::type_complexity)]
        pub fn qkv_proj_fused(
            &self,
            packed: &[u8],
            scales: &[f32],
            x: &[f32],
            q_dim: usize,
            k_dim: usize,
            v_dim: usize,
            in_dim: usize,
        ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), VulkanError> {
            let s_bytes = Self::as_bytes(scales);
            let x_bytes = Self::as_bytes(x);
            let q_bytes = q_dim * 4;
            let k_bytes = k_dim * 4;
            let v_bytes = v_dim * 4;
            let mut scratch = self
                .scratch
                .lock()
                .map_err(|_| VulkanError::DriverError("scratch mutex poisoned".into()))?;
            scratch
                .in0
                .ensure_capacity(&self.device, &self.mem_props, packed.len())?;
            scratch
                .in1
                .ensure_capacity(&self.device, &self.mem_props, s_bytes.len())?;
            scratch
                .in2
                .ensure_capacity(&self.device, &self.mem_props, x_bytes.len())?;
            scratch
                .in3
                .ensure_capacity(&self.device, &self.mem_props, v_bytes)?;
            scratch
                .out
                .ensure_capacity(&self.device, &self.mem_props, q_bytes)?;
            scratch
                .out1
                .ensure_capacity(&self.device, &self.mem_props, k_bytes)?;
            scratch.in0.write(packed);
            scratch.in1.write(s_bytes);
            scratch.in2.write(x_bytes);
            let mut pc = [0u8; 16];
            pc[0..4].copy_from_slice(&(q_dim as u32).to_le_bytes());
            pc[4..8].copy_from_slice(&(k_dim as u32).to_le_bytes());
            pc[8..12].copy_from_slice(&(v_dim as u32).to_le_bytes());
            pc[12..16].copy_from_slice(&(in_dim as u32).to_le_bytes());
            let bufs = [
                (scratch.in0.buf, packed.len().max(16) as u64),
                (scratch.in1.buf, s_bytes.len().max(16) as u64),
                (scratch.in2.buf, x_bytes.len().max(16) as u64),
                (scratch.out.buf, q_bytes.max(16) as u64),
                (scratch.out1.buf, k_bytes.max(16) as u64),
                (scratch.in3.buf, v_bytes.max(16) as u64),
            ];
            let groups_x = (q_dim + k_dim + v_dim) as u32;
            self.dispatch_with_scratch(
                &mut scratch,
                &self.pipelines.qkv_proj_fused,
                &bufs,
                &pc,
                groups_x,
                1,
            )?;
            let q = Self::bytes_to_f32(&scratch.out.read_vec(q_bytes));
            let k = Self::bytes_to_f32(&scratch.out1.read_vec(k_bytes));
            let v = Self::bytes_to_f32(&scratch.in3.read_vec(v_bytes));
            Ok((q, k, v))
        }

        /// Dispatches fused `swiglu_fused` activation (`silu(gate) * up`).
        pub fn swiglu_fused(&self, gate: &[f32], up: &[f32]) -> Result<Vec<f32>, VulkanError> {
            let n = gate.len().min(up.len());
            let byte_len = n * 4;
            let mut scratch = self
                .scratch
                .lock()
                .map_err(|_| VulkanError::DriverError("scratch mutex poisoned".into()))?;
            scratch
                .in0
                .ensure_capacity(&self.device, &self.mem_props, byte_len)?;
            scratch
                .in1
                .ensure_capacity(&self.device, &self.mem_props, byte_len)?;
            scratch
                .out
                .ensure_capacity(&self.device, &self.mem_props, byte_len)?;
            scratch.in0.write(Self::as_bytes(&gate[..n]));
            scratch.in1.write(Self::as_bytes(&up[..n]));
            let pc = (n as u32).to_le_bytes();
            let bufs = [
                (scratch.in0.buf, byte_len.max(16) as u64),
                (scratch.in1.buf, byte_len.max(16) as u64),
                (scratch.out.buf, byte_len.max(16) as u64),
            ];
            let groups_x = (n as u32).div_ceil(256).max(1);
            self.dispatch_with_scratch(
                &mut scratch,
                &self.pipelines.swiglu_fused,
                &bufs,
                &pc,
                groups_x,
                1,
            )?;
            Ok(Self::bytes_to_f32(&scratch.out.read_vec(byte_len)))
        }

        /// Dispatches in-place half-split `rope_apply` shader.
        pub fn rope_apply(
            &self,
            qk: &mut [f32],
            num_heads: usize,
            head_dim: usize,
            pos: usize,
            theta: f32,
        ) -> Result<(), VulkanError> {
            let byte_len = num_heads * head_dim * 4;
            let mut scratch = self
                .scratch
                .lock()
                .map_err(|_| VulkanError::DriverError("scratch mutex poisoned".into()))?;
            scratch
                .in0
                .ensure_capacity(&self.device, &self.mem_props, byte_len)?;
            scratch
                .in0
                .write(Self::as_bytes(&qk[..num_heads * head_dim]));
            let mut pc = [0u8; 16];
            pc[0..4].copy_from_slice(&(num_heads as u32).to_le_bytes());
            pc[4..8].copy_from_slice(&(head_dim as u32).to_le_bytes());
            pc[8..12].copy_from_slice(&(pos as u32).to_le_bytes());
            pc[12..16].copy_from_slice(&theta.to_le_bytes());
            let bufs = [(scratch.in0.buf, byte_len.max(16) as u64)];
            self.dispatch_with_scratch(
                &mut scratch,
                &self.pipelines.rope_apply,
                &bufs,
                &pc,
                num_heads as u32,
                1,
            )?;
            let out = Self::bytes_to_f32(&scratch.in0.read_vec(byte_len));
            qk[..num_heads * head_dim].copy_from_slice(&out);
            Ok(())
        }

        /// Dispatches `kv_append` shader into host-supplied KV slices.
        pub fn kv_append(
            &self,
            k_cache: &mut [f32],
            v_cache: &mut [f32],
            k_src: &[f32],
            v_src: &[f32],
            pos: usize,
        ) -> Result<(), VulkanError> {
            let kv_dim = k_src.len().min(v_src.len());
            let cache_bytes = k_cache.len().min(v_cache.len()) * 4;
            let src_bytes = kv_dim * 4;
            let mut scratch = self
                .scratch
                .lock()
                .map_err(|_| VulkanError::DriverError("scratch mutex poisoned".into()))?;
            scratch
                .in0
                .ensure_capacity(&self.device, &self.mem_props, cache_bytes)?;
            scratch
                .in1
                .ensure_capacity(&self.device, &self.mem_props, cache_bytes)?;
            scratch
                .in2
                .ensure_capacity(&self.device, &self.mem_props, src_bytes)?;
            scratch
                .in3
                .ensure_capacity(&self.device, &self.mem_props, src_bytes)?;
            scratch.in0.write(Self::as_bytes(k_cache));
            scratch.in1.write(Self::as_bytes(v_cache));
            scratch.in2.write(Self::as_bytes(&k_src[..kv_dim]));
            scratch.in3.write(Self::as_bytes(&v_src[..kv_dim]));
            let mut pc = [0u8; 8];
            pc[0..4].copy_from_slice(&(pos as u32).to_le_bytes());
            pc[4..8].copy_from_slice(&(kv_dim as u32).to_le_bytes());
            let bufs = [
                (scratch.in0.buf, cache_bytes.max(16) as u64),
                (scratch.in1.buf, cache_bytes.max(16) as u64),
                (scratch.in2.buf, src_bytes.max(16) as u64),
                (scratch.in3.buf, src_bytes.max(16) as u64),
            ];
            let groups_x = (kv_dim as u32).div_ceil(128).max(1);
            self.dispatch_with_scratch(
                &mut scratch,
                &self.pipelines.kv_append,
                &bufs,
                &pc,
                groups_x,
                1,
            )?;
            let k_out = Self::bytes_to_f32(&scratch.in0.read_vec(cache_bytes));
            let v_out = Self::bytes_to_f32(&scratch.in1.read_vec(cache_bytes));
            k_cache[..k_out.len()].copy_from_slice(&k_out);
            v_cache[..v_out.len()].copy_from_slice(&v_out);
            Ok(())
        }

        /// Dispatches online-softmax GQA `attention_decode` shader.
        #[allow(clippy::too_many_arguments)]
        pub fn attention_decode(
            &self,
            q: &[f32],
            k_cache: &[f32],
            v_cache: &[f32],
            num_heads: usize,
            num_kv_heads: usize,
            head_dim: usize,
            seq_len: usize,
            scale: f32,
        ) -> Result<Vec<f32>, VulkanError> {
            let q_bytes = Self::as_bytes(q);
            let k_bytes = Self::as_bytes(k_cache);
            let v_bytes = Self::as_bytes(v_cache);
            let out_bytes = num_heads * head_dim * 4;
            let mut scratch = self
                .scratch
                .lock()
                .map_err(|_| VulkanError::DriverError("scratch mutex poisoned".into()))?;
            scratch
                .in0
                .ensure_capacity(&self.device, &self.mem_props, q_bytes.len())?;
            scratch
                .in1
                .ensure_capacity(&self.device, &self.mem_props, k_bytes.len())?;
            scratch
                .in2
                .ensure_capacity(&self.device, &self.mem_props, v_bytes.len())?;
            scratch
                .out
                .ensure_capacity(&self.device, &self.mem_props, out_bytes)?;
            scratch.in0.write(q_bytes);
            scratch.in1.write(k_bytes);
            scratch.in2.write(v_bytes);
            let mut pc = [0u8; 20];
            pc[0..4].copy_from_slice(&(num_heads as u32).to_le_bytes());
            pc[4..8].copy_from_slice(&(num_kv_heads as u32).to_le_bytes());
            pc[8..12].copy_from_slice(&(head_dim as u32).to_le_bytes());
            pc[12..16].copy_from_slice(&(seq_len as u32).to_le_bytes());
            pc[16..20].copy_from_slice(&scale.to_le_bytes());
            let bufs = [
                (scratch.in0.buf, q_bytes.len().max(16) as u64),
                (scratch.in1.buf, k_bytes.len().max(16) as u64),
                (scratch.in2.buf, v_bytes.len().max(16) as u64),
                (scratch.out.buf, out_bytes.max(16) as u64),
            ];
            self.dispatch_with_scratch(
                &mut scratch,
                &self.pipelines.attention_decode,
                &bufs,
                &pc,
                num_heads as u32,
                1,
            )?;
            Ok(Self::bytes_to_f32(&scratch.out.read_vec(out_bytes)))
        }

        /// Dispatches causal batched GQA `attention_prefill` shader.
        #[allow(clippy::too_many_arguments)]
        pub fn attention_prefill(
            &self,
            q: &[f32],
            k_cache: &[f32],
            v_cache: &[f32],
            batch_m: usize,
            start_pos: usize,
            num_heads: usize,
            num_kv_heads: usize,
            head_dim: usize,
            scale: f32,
        ) -> Result<Vec<f32>, VulkanError> {
            let q_bytes = Self::as_bytes(q);
            let k_bytes = Self::as_bytes(k_cache);
            let v_bytes = Self::as_bytes(v_cache);
            let out_bytes = batch_m * num_heads * head_dim * 4;
            let mut scratch = self
                .scratch
                .lock()
                .map_err(|_| VulkanError::DriverError("scratch mutex poisoned".into()))?;
            scratch
                .in0
                .ensure_capacity(&self.device, &self.mem_props, q_bytes.len())?;
            scratch
                .in1
                .ensure_capacity(&self.device, &self.mem_props, k_bytes.len())?;
            scratch
                .in2
                .ensure_capacity(&self.device, &self.mem_props, v_bytes.len())?;
            scratch
                .out
                .ensure_capacity(&self.device, &self.mem_props, out_bytes)?;
            scratch.in0.write(q_bytes);
            scratch.in1.write(k_bytes);
            scratch.in2.write(v_bytes);
            let mut pc = [0u8; 24];
            pc[0..4].copy_from_slice(&(batch_m as u32).to_le_bytes());
            pc[4..8].copy_from_slice(&(start_pos as u32).to_le_bytes());
            pc[8..12].copy_from_slice(&(num_heads as u32).to_le_bytes());
            pc[12..16].copy_from_slice(&(num_kv_heads as u32).to_le_bytes());
            pc[16..20].copy_from_slice(&(head_dim as u32).to_le_bytes());
            pc[20..24].copy_from_slice(&scale.to_le_bytes());
            let bufs = [
                (scratch.in0.buf, q_bytes.len().max(16) as u64),
                (scratch.in1.buf, k_bytes.len().max(16) as u64),
                (scratch.in2.buf, v_bytes.len().max(16) as u64),
                (scratch.out.buf, out_bytes.max(16) as u64),
            ];
            self.dispatch_with_scratch(
                &mut scratch,
                &self.pipelines.attention_prefill,
                &bufs,
                &pc,
                num_heads as u32,
                batch_m as u32,
            )?;
            Ok(Self::bytes_to_f32(&scratch.out.read_vec(out_bytes)))
        }

        /// Dispatches `mla_absorb_kv` latent projection absorption shader.
        pub fn mla_absorb_kv(
            &self,
            latent: &[f32],
            w: &[f32],
            latent_dim: usize,
            out_dim: usize,
        ) -> Result<Vec<f32>, VulkanError> {
            let l_bytes = Self::as_bytes(latent);
            let w_bytes = Self::as_bytes(w);
            let out_bytes = out_dim * 4;
            let mut scratch = self
                .scratch
                .lock()
                .map_err(|_| VulkanError::DriverError("scratch mutex poisoned".into()))?;
            scratch
                .in0
                .ensure_capacity(&self.device, &self.mem_props, l_bytes.len())?;
            scratch
                .in1
                .ensure_capacity(&self.device, &self.mem_props, w_bytes.len())?;
            scratch
                .out
                .ensure_capacity(&self.device, &self.mem_props, out_bytes)?;
            scratch.in0.write(l_bytes);
            scratch.in1.write(w_bytes);
            let mut pc = [0u8; 8];
            pc[0..4].copy_from_slice(&(latent_dim as u32).to_le_bytes());
            pc[4..8].copy_from_slice(&(out_dim as u32).to_le_bytes());
            let bufs = [
                (scratch.in0.buf, l_bytes.len().max(16) as u64),
                (scratch.in1.buf, w_bytes.len().max(16) as u64),
                (scratch.out.buf, out_bytes.max(16) as u64),
            ];
            let groups_x = (out_dim as u32).div_ceil(64).max(1);
            self.dispatch_with_scratch(
                &mut scratch,
                &self.pipelines.mla_absorb_kv,
                &bufs,
                &pc,
                groups_x,
                1,
            )?;
            Ok(Self::bytes_to_f32(&scratch.out.read_vec(out_bytes)))
        }

        /// Dispatches sparse `moe_route_gather` weighted expert combine shader.
        pub fn moe_route_gather(
            &self,
            experts: &[f32],
            weights: &[f32],
            top_k: usize,
            hidden: usize,
        ) -> Result<Vec<f32>, VulkanError> {
            let e_bytes = Self::as_bytes(experts);
            let w_bytes = Self::as_bytes(weights);
            let out_bytes = hidden * 4;
            let mut scratch = self
                .scratch
                .lock()
                .map_err(|_| VulkanError::DriverError("scratch mutex poisoned".into()))?;
            scratch
                .in0
                .ensure_capacity(&self.device, &self.mem_props, e_bytes.len())?;
            scratch
                .in1
                .ensure_capacity(&self.device, &self.mem_props, w_bytes.len())?;
            scratch
                .out
                .ensure_capacity(&self.device, &self.mem_props, out_bytes)?;
            scratch.in0.write(e_bytes);
            scratch.in1.write(w_bytes);
            let mut pc = [0u8; 8];
            pc[0..4].copy_from_slice(&(top_k as u32).to_le_bytes());
            pc[4..8].copy_from_slice(&(hidden as u32).to_le_bytes());
            let bufs = [
                (scratch.in0.buf, e_bytes.len().max(16) as u64),
                (scratch.in1.buf, w_bytes.len().max(16) as u64),
                (scratch.out.buf, out_bytes.max(16) as u64),
            ];
            let groups_x = (hidden as u32).div_ceil(64).max(1);
            self.dispatch_with_scratch(
                &mut scratch,
                &self.pipelines.moe_route_gather,
                &bufs,
                &pc,
                groups_x,
                1,
            )?;
            Ok(Self::bytes_to_f32(&scratch.out.read_vec(out_bytes)))
        }

        /// Dispatches `logits_proj` LM-head projection over Q4_G64 weights.
        pub fn logits_proj(
            &self,
            packed: &[u8],
            scales: &[f32],
            h: &[f32],
            vocab_size: usize,
            hidden_dim: usize,
        ) -> Result<Vec<f32>, VulkanError> {
            let s_bytes = Self::as_bytes(scales);
            let h_bytes = Self::as_bytes(h);
            let out_bytes = vocab_size * 4;
            let mut scratch = self
                .scratch
                .lock()
                .map_err(|_| VulkanError::DriverError("scratch mutex poisoned".into()))?;
            scratch
                .in0
                .ensure_capacity(&self.device, &self.mem_props, packed.len())?;
            scratch
                .in1
                .ensure_capacity(&self.device, &self.mem_props, s_bytes.len())?;
            scratch
                .in2
                .ensure_capacity(&self.device, &self.mem_props, h_bytes.len())?;
            scratch
                .out
                .ensure_capacity(&self.device, &self.mem_props, out_bytes)?;
            scratch.in0.write(packed);
            scratch.in1.write(s_bytes);
            scratch.in2.write(h_bytes);
            let mut pc = [0u8; 8];
            pc[0..4].copy_from_slice(&(vocab_size as u32).to_le_bytes());
            pc[4..8].copy_from_slice(&(hidden_dim as u32).to_le_bytes());
            let bufs = [
                (scratch.in0.buf, packed.len().max(16) as u64),
                (scratch.in1.buf, s_bytes.len().max(16) as u64),
                (scratch.in2.buf, h_bytes.len().max(16) as u64),
                (scratch.out.buf, out_bytes.max(16) as u64),
            ];
            self.dispatch_with_scratch(
                &mut scratch,
                &self.pipelines.logits_proj,
                &bufs,
                &pc,
                vocab_size as u32,
                1,
            )?;
            Ok(Self::bytes_to_f32(&scratch.out.read_vec(out_bytes)))
        }

        /// Dispatches in-place `rep_penalty` shader over recent token IDs.
        pub fn rep_penalty(
            &self,
            logits: &mut [f32],
            recent_tokens: &[u32],
            penalty: f32,
        ) -> Result<(), VulkanError> {
            if recent_tokens.is_empty() {
                return Ok(());
            }
            let l_bytes = Self::as_bytes(logits);
            let t_bytes = Self::as_bytes(recent_tokens);
            let mut scratch = self
                .scratch
                .lock()
                .map_err(|_| VulkanError::DriverError("scratch mutex poisoned".into()))?;
            scratch
                .in0
                .ensure_capacity(&self.device, &self.mem_props, l_bytes.len())?;
            scratch
                .in1
                .ensure_capacity(&self.device, &self.mem_props, t_bytes.len())?;
            scratch.in0.write(l_bytes);
            scratch.in1.write(t_bytes);
            let mut pc = [0u8; 12];
            pc[0..4].copy_from_slice(&(recent_tokens.len() as u32).to_le_bytes());
            pc[4..8].copy_from_slice(&(logits.len() as u32).to_le_bytes());
            pc[8..12].copy_from_slice(&penalty.to_le_bytes());
            let bufs = [
                (scratch.in0.buf, l_bytes.len().max(16) as u64),
                (scratch.in1.buf, t_bytes.len().max(16) as u64),
            ];
            let groups_x = (recent_tokens.len() as u32).div_ceil(64).max(1);
            self.dispatch_with_scratch(
                &mut scratch,
                &self.pipelines.rep_penalty,
                &bufs,
                &pc,
                groups_x,
                1,
            )?;
            let out = Self::bytes_to_f32(&scratch.in0.read_vec(l_bytes.len()));
            logits.copy_from_slice(&out);
            Ok(())
        }

        /// Dispatches on-device greedy `argmax_sample`, reading back only 4 bytes (`token_id`).
        pub fn argmax_sample(&self, logits: &[f32]) -> Result<u32, VulkanError> {
            let l_bytes = Self::as_bytes(logits);
            let mut scratch = self
                .scratch
                .lock()
                .map_err(|_| VulkanError::DriverError("scratch mutex poisoned".into()))?;
            scratch
                .in0
                .ensure_capacity(&self.device, &self.mem_props, l_bytes.len())?;
            scratch
                .out
                .ensure_capacity(&self.device, &self.mem_props, 16)?;
            scratch.in0.write(l_bytes);
            let pc = (logits.len() as u32).to_le_bytes();
            let bufs = [
                (scratch.in0.buf, l_bytes.len().max(16) as u64),
                (scratch.out.buf, 16),
            ];
            self.dispatch_with_scratch(
                &mut scratch,
                &self.pipelines.argmax_sample,
                &bufs,
                &pc,
                1,
                1,
            )?;
            let raw = scratch.out.read_vec(4);
            Ok(u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]))
        }

        /// Dispatches `device_sync_and_mem` fill shader and returns the filled `u32` buffer.
        pub fn device_sync_and_mem(
            &self,
            count: usize,
            value_bits: u32,
        ) -> Result<Vec<u32>, VulkanError> {
            let byte_len = count * 4;
            let mut scratch = self
                .scratch
                .lock()
                .map_err(|_| VulkanError::DriverError("scratch mutex poisoned".into()))?;
            scratch
                .out
                .ensure_capacity(&self.device, &self.mem_props, byte_len)?;
            let mut pc = [0u8; 8];
            pc[0..4].copy_from_slice(&(count as u32).to_le_bytes());
            pc[4..8].copy_from_slice(&value_bits.to_le_bytes());
            let bufs = [(scratch.out.buf, byte_len.max(16) as u64)];
            let groups_x = (count as u32).div_ceil(256).max(1);
            self.dispatch_with_scratch(
                &mut scratch,
                &self.pipelines.device_sync_and_mem,
                &bufs,
                &pc,
                groups_x,
                1,
            )?;
            Ok(Self::bytes_to_u32(&scratch.out.read_vec(byte_len)))
        }

        /// Records `rmsnorm -> barrier -> logits_proj -> barrier -> [rep_penalty -> barrier] -> argmax_sample`
        /// into a single `vkQueueSubmit` and transfers only **4 bytes** (`next_token_id`) D2H.
        #[allow(clippy::too_many_arguments)]
        pub fn logits_rep_penalty_argmax_batched(
            &self,
            hidden: &[f32],
            final_norm: &[f32],
            rms_eps: f32,
            lm_head: &VulkanResidentWeight,
            recent_tokens: &[u32],
            penalty: f32,
        ) -> Result<u32, VulkanError> {
            let h_dim = hidden.len().min(final_norm.len());
            let h_bytes = h_dim * 4;
            let vocab = lm_head.out_dim;
            let l_bytes = vocab * 4;
            let t_bytes = recent_tokens.len() * 4;

            let mut scratch = self
                .scratch
                .lock()
                .map_err(|_| VulkanError::DriverError("scratch mutex poisoned".into()))?;
            scratch
                .in0
                .ensure_capacity(&self.device, &self.mem_props, h_bytes)?;
            scratch
                .in1
                .ensure_capacity(&self.device, &self.mem_props, h_bytes)?;
            scratch
                .in2
                .ensure_capacity(&self.device, &self.mem_props, h_bytes)?;
            scratch
                .in3
                .ensure_capacity(&self.device, &self.mem_props, t_bytes.max(16))?;
            scratch
                .out
                .ensure_capacity(&self.device, &self.mem_props, l_bytes)?;
            scratch
                .out1
                .ensure_capacity(&self.device, &self.mem_props, 16)?;

            scratch.in0.write(Self::as_bytes(&hidden[..h_dim]));
            scratch.in1.write(Self::as_bytes(&final_norm[..h_dim]));
            if !recent_tokens.is_empty() {
                scratch.in3.write(Self::as_bytes(recent_tokens));
            }

            let mut pc_rms = [0u8; 8];
            pc_rms[0..4].copy_from_slice(&(h_dim as u32).to_le_bytes());
            pc_rms[4..8].copy_from_slice(&rms_eps.to_le_bytes());
            let mut pc_logits = [0u8; 8];
            pc_logits[0..4].copy_from_slice(&(vocab as u32).to_le_bytes());
            pc_logits[4..8].copy_from_slice(&(lm_head.in_dim as u32).to_le_bytes());
            let pc_arg = (vocab as u32).to_le_bytes();

            unsafe {
                self.device
                    .reset_descriptor_pool(scratch.desc_pool, vk::DescriptorPoolResetFlags::empty())
                    .map_err(|e| VulkanError::DriverError(format!("reset_dpool: {e}")))?;
                self.device
                    .reset_command_buffer(scratch.cmd_buf, vk::CommandBufferResetFlags::empty())
                    .map_err(|e| VulkanError::DriverError(format!("reset_cmd: {e}")))?;
                let bi = vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
                self.device
                    .begin_command_buffer(scratch.cmd_buf, &bi)
                    .map_err(|e| VulkanError::DriverError(format!("begin_cmd: {e}")))?;

                // 1) Final RMSNorm -> scratch.in2
                cmd_record_dispatch(
                    &self.device,
                    scratch.desc_pool,
                    scratch.cmd_buf,
                    &self.pipelines.rmsnorm,
                    &[
                        (scratch.in0.buf, h_bytes.max(16) as u64),
                        (scratch.in1.buf, h_bytes.max(16) as u64),
                        (scratch.in2.buf, h_bytes.max(16) as u64),
                    ],
                    &pc_rms,
                    1,
                    1,
                )?;
                cmd_compute_barrier(&self.device, scratch.cmd_buf);

                // 2) LM-head logits_proj -> scratch.out
                cmd_record_dispatch(
                    &self.device,
                    scratch.desc_pool,
                    scratch.cmd_buf,
                    &self.pipelines.logits_proj,
                    &[
                        (lm_head.buf_w, lm_head.w_bytes),
                        (lm_head.buf_s, lm_head.s_bytes),
                        (scratch.in2.buf, h_bytes.max(16) as u64),
                        (scratch.out.buf, l_bytes.max(16) as u64),
                    ],
                    &pc_logits,
                    vocab as u32,
                    1,
                )?;
                cmd_compute_barrier(&self.device, scratch.cmd_buf);

                // 3) Optional repetition penalty in place on scratch.out
                if !recent_tokens.is_empty() {
                    let mut pc_rep = [0u8; 12];
                    pc_rep[0..4].copy_from_slice(&(recent_tokens.len() as u32).to_le_bytes());
                    pc_rep[4..8].copy_from_slice(&(vocab as u32).to_le_bytes());
                    pc_rep[8..12].copy_from_slice(&penalty.to_le_bytes());
                    cmd_record_dispatch(
                        &self.device,
                        scratch.desc_pool,
                        scratch.cmd_buf,
                        &self.pipelines.rep_penalty,
                        &[
                            (scratch.out.buf, l_bytes.max(16) as u64),
                            (scratch.in3.buf, t_bytes.max(16) as u64),
                        ],
                        &pc_rep,
                        (recent_tokens.len() as u32).div_ceil(64).max(1),
                        1,
                    )?;
                    cmd_compute_barrier(&self.device, scratch.cmd_buf);
                }

                // 4) On-device greedy argmax -> 4 bytes in scratch.out1
                cmd_record_dispatch(
                    &self.device,
                    scratch.desc_pool,
                    scratch.cmd_buf,
                    &self.pipelines.argmax_sample,
                    &[
                        (scratch.out.buf, l_bytes.max(16) as u64),
                        (scratch.out1.buf, 16),
                    ],
                    &pc_arg,
                    1,
                    1,
                )?;

                self.device
                    .end_command_buffer(scratch.cmd_buf)
                    .map_err(|e| VulkanError::DriverError(format!("end_cmd: {e}")))?;
                self.device
                    .reset_fences(&[scratch.fence])
                    .map_err(|e| VulkanError::DriverError(format!("reset_fence: {e}")))?;
                let submits = [vk::SubmitInfo::default()
                    .command_buffers(std::slice::from_ref(&scratch.cmd_buf))];
                self.device
                    .queue_submit(self.queue, &submits, scratch.fence)
                    .map_err(|e| VulkanError::DriverError(format!("queue_submit: {e}")))?;
                self.device
                    .wait_for_fences(&[scratch.fence], true, u64::MAX)
                    .map_err(|e| VulkanError::DriverError(format!("wait_for_fences: {e}")))?;
            }
            let raw = scratch.out1.read_vec(4);
            Ok(u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]))
        }

        pub fn queue_family_index(&self) -> u32 {
            self.queue_family_index
        }

        pub fn is_dedicated_compute_queue(&self) -> bool {
            self.dedicated_compute_queue
        }

        pub fn device_local_vram_bytes(&self) -> u64 {
            self.device_local_vram_bytes
        }

        /// Verifies all 18 embedded SPIR-V modules load cleanly as `VkShaderModule`s on the live driver.
        pub fn verify_all_18_shader_modules(&self) -> Result<usize, VulkanError> {
            let mut count = 0usize;
            for (name, spv_bytes) in ALL_SPIRV_MODULES {
                let words = bytes_to_words(spv_bytes);
                let ci = vk::ShaderModuleCreateInfo::default().code(&words);
                let sm = unsafe { self.device.create_shader_module(&ci, None) }
                    .map_err(|e| VulkanError::DriverError(format!("shader '{name}': {e}")))?;
                unsafe { self.device.destroy_shader_module(sm, None) };
                count += 1;
            }
            Ok(count)
        }

        /// Uploads a Q4_G64 weight matrix once and stages it into `DEVICE_LOCAL` Vulkan VRAM
        /// (falling back to host-coherent memory if no `DEVICE_LOCAL` heap is exposed).
        pub fn upload_q4_weight(
            &self,
            packed: &[u8],
            scales: &[f32],
            out_dim: usize,
            in_dim: usize,
        ) -> Result<VulkanResidentWeight, VulkanError> {
            let s_bytes = unsafe {
                std::slice::from_raw_parts(
                    scales.as_ptr() as *const u8,
                    std::mem::size_of_val(scales),
                )
            };
            let (bw, mw) = self.create_device_buffer_staged(packed)?;
            let (bs, ms) = match self.create_device_buffer_staged(s_bytes) {
                Ok(pair) => pair,
                Err(e) => {
                    unsafe {
                        self.device.destroy_buffer(bw, None);
                        self.device.free_memory(mw, None);
                    }
                    return Err(e);
                }
            };
            Ok(VulkanResidentWeight {
                buf_w: bw,
                mem_w: mw,
                w_bytes: packed.len().max(16) as u64,
                buf_s: bs,
                mem_s: ms,
                s_bytes: s_bytes.len().max(16) as u64,
                out_dim,
                in_dim,
            })
        }

        /// Executes Q4_G64 GEMV directly against a resident Vulkan weight using persistent scratch buffers.
        pub fn q4_g64_gemv_resident(
            &self,
            w: &VulkanResidentWeight,
            x: &[f32],
        ) -> Result<Vec<f32>, VulkanError> {
            let x_bytes = unsafe {
                std::slice::from_raw_parts(x.as_ptr() as *const u8, std::mem::size_of_val(x))
            };
            let y_len = w.out_dim * 4;
            let mut scratch = self
                .scratch
                .lock()
                .map_err(|_| VulkanError::DriverError("scratch mutex poisoned".into()))?;
            scratch
                .in0
                .ensure_capacity(&self.device, &self.mem_props, x_bytes.len())?;
            scratch
                .out
                .ensure_capacity(&self.device, &self.mem_props, y_len)?;
            scratch.in0.write(x_bytes);

            let mut pc = [0u8; 8];
            pc[0..4].copy_from_slice(&(w.out_dim as u32).to_le_bytes());
            pc[4..8].copy_from_slice(&(w.in_dim as u32).to_le_bytes());
            let bufs = [
                (w.buf_w, w.w_bytes),
                (w.buf_s, w.s_bytes),
                (scratch.in0.buf, x_bytes.len().max(16) as u64),
                (scratch.out.buf, y_len.max(16) as u64),
            ];
            self.dispatch_with_scratch(
                &mut scratch,
                &self.pipelines.q4_gemv,
                &bufs,
                &pc,
                w.out_dim as u32,
                1,
            )?;
            let raw = scratch.out.read_vec(y_len);
            Ok(raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect())
        }

        /// Releases a resident weight buffer explicitly (call before dropping `VulkanComputeDevice`).
        pub fn free_resident_weight(&self, w: VulkanResidentWeight) {
            unsafe {
                self.device.destroy_buffer(w.buf_w, None);
                self.device.free_memory(w.mem_w, None);
                self.device.destroy_buffer(w.buf_s, None);
                self.device.free_memory(w.mem_s, None);
            }
        }
    }

    /// Persistent Q4_G64 weight matrix kept resident across decode steps in Vulkan memory.
    pub struct VulkanResidentWeight {
        buf_w: vk::Buffer,
        mem_w: vk::DeviceMemory,
        w_bytes: u64,
        buf_s: vk::Buffer,
        mem_s: vk::DeviceMemory,
        s_bytes: u64,
        pub out_dim: usize,
        pub in_dim: usize,
    }

    /// Minimal resident layer holding input RMSNorm + SwiGLU projection weights on Vulkan.
    pub struct VulkanResidentLayer {
        pub attn_norm: Vec<f32>,
        pub proj: VulkanResidentWeight,
    }

    /// Multi-layer resident decoder container for Vulkan compute.
    pub struct VulkanResidentModel {
        pub device: VulkanComputeDevice,
        pub layers: Vec<VulkanResidentLayer>,
        pub eps: f32,
    }

    impl VulkanResidentModel {
        /// Runs multi-layer `RMSNorm -> Q4_G64 GEMV -> residual` strictly on the Vulkan GPU.
        pub fn forward_residual(&self, hidden: &[f32]) -> Result<Vec<f32>, VulkanError> {
            let mut h = hidden.to_vec();
            for layer in &self.layers {
                let normed = self.device.rmsnorm_f32(&h, &layer.attn_norm, self.eps)?;
                let delta = self.device.q4_g64_gemv_resident(&layer.proj, &normed)?;
                for (dst, d) in h.iter_mut().zip(delta.iter()) {
                    *dst += *d;
                }
            }
            Ok(h)
        }
    }

    impl Drop for VulkanResidentModel {
        fn drop(&mut self) {
            for layer in self.layers.drain(..) {
                self.device.free_resident_weight(layer.proj);
            }
        }
    }

    /// Full transformer layer weights resident on Vulkan GPU memory.
    pub struct VulkanTransformerLayer {
        pub attn_norm: Vec<f32>,
        pub q_w: VulkanResidentWeight,
        pub k_w: VulkanResidentWeight,
        pub v_w: VulkanResidentWeight,
        pub o_w: VulkanResidentWeight,
        pub q_norm: Option<Vec<f32>>,
        pub k_norm: Option<Vec<f32>>,
        pub ffn_norm: Vec<f32>,
        pub gate_w: VulkanResidentWeight,
        pub up_w: VulkanResidentWeight,
        pub down_w: VulkanResidentWeight,
    }

    /// Full autoregressive transformer decoder on Vulkan 1.3 compute implementing `ComputeBackend`.
    pub struct VulkanTransformerModel {
        pub device: VulkanComputeDevice,
        pub embed_table: Vec<Vec<f32>>,
        pub layers: Vec<VulkanTransformerLayer>,
        pub final_norm: Vec<f32>,
        pub lm_head: Option<VulkanResidentWeight>,
        pub num_heads: usize,
        pub num_kv_heads: usize,
        pub head_dim: usize,
        pub rms_eps: f32,
        pub rope_theta: f32,
        pub max_seq: usize,
        pub k_caches: Vec<Vec<f32>>,
        pub v_caches: Vec<Vec<f32>>,
        pub seq_pos: usize,
    }

    impl VulkanTransformerModel {
        fn kv_geometry(&self) -> Result<oktin_backend::host_kv::KvGeometry, String> {
            oktin_backend::host_kv::KvGeometry::new(
                self.layers.len(),
                self.num_heads,
                self.num_kv_heads,
                self.head_dim,
            )
        }

        fn synchronize_kv(&self) -> Result<(), String> {
            // SAFETY: the model exclusively owns this live Vulkan device; all
            // dispatches have returned before a mutable snapshot is requested.
            unsafe { self.device.device.device_wait_idle() }
                .map_err(|e| format!("Vulkan KV synchronization failed: {e}"))
        }

        /// Runs a single decode step and returns only the greedy next token ID (`4 B` D2H)
        /// by batching `rmsnorm -> logits_proj -> [rep_penalty] -> argmax_sample` into one submit.
        pub fn forward_token_greedy(
            &mut self,
            token_id: u32,
            pos: usize,
            recent_tokens: &[u32],
            penalty: f32,
        ) -> Result<u32, VulkanError> {
            let mut h = self
                .embed_table
                .get(token_id as usize)
                .cloned()
                .ok_or_else(|| VulkanError::DriverError(format!("token_id {token_id} OOB")))?;
            let kv_dim = self.num_kv_heads * self.head_dim;
            let seq_len = pos + 1;
            if self.k_caches.len() != self.layers.len() {
                self.k_caches = vec![Vec::new(); self.layers.len()];
                self.v_caches = vec![Vec::new(); self.layers.len()];
            }
            for (li, layer) in self.layers.iter().enumerate() {
                let normed = self
                    .device
                    .rmsnorm_f32(&h, &layer.attn_norm, self.rms_eps)?;
                let mut q = self.device.q4_g64_gemv_resident(&layer.q_w, &normed)?;
                let mut k = self.device.q4_g64_gemv_resident(&layer.k_w, &normed)?;
                let v = self.device.q4_g64_gemv_resident(&layer.v_w, &normed)?;
                if let Some(qn) = &layer.q_norm {
                    for head in q.chunks_exact_mut(self.head_dim) {
                        let normed_h = self.device.rmsnorm_f32(head, qn, self.rms_eps)?;
                        head.copy_from_slice(&normed_h);
                    }
                }
                if let Some(kn) = &layer.k_norm {
                    for head in k.chunks_exact_mut(self.head_dim) {
                        let normed_h = self.device.rmsnorm_f32(head, kn, self.rms_eps)?;
                        head.copy_from_slice(&normed_h);
                    }
                }
                self.device.rope_apply(
                    &mut q,
                    self.num_heads,
                    self.head_dim,
                    pos,
                    self.rope_theta,
                )?;
                self.device.rope_apply(
                    &mut k,
                    self.num_kv_heads,
                    self.head_dim,
                    pos,
                    self.rope_theta,
                )?;

                let needed = seq_len * kv_dim;
                if self.k_caches[li].len() < needed {
                    self.k_caches[li].resize(needed, 0.0);
                    self.v_caches[li].resize(needed, 0.0);
                }
                self.device.kv_append(
                    &mut self.k_caches[li],
                    &mut self.v_caches[li],
                    &k,
                    &v,
                    pos,
                )?;
                let scale = 1.0f32 / (self.head_dim as f32).sqrt();
                let attn = self.device.attention_decode(
                    &q,
                    &self.k_caches[li],
                    &self.v_caches[li],
                    self.num_heads,
                    self.num_kv_heads,
                    self.head_dim,
                    seq_len,
                    scale,
                )?;
                let o_out = self.device.q4_g64_gemv_resident(&layer.o_w, &attn)?;
                let ffn_in = self.device.residual_add_rmsnorm(
                    &mut h,
                    &o_out,
                    &layer.ffn_norm,
                    self.rms_eps,
                )?;
                let gate = self.device.q4_g64_gemv_resident(&layer.gate_w, &ffn_in)?;
                let up = self.device.q4_g64_gemv_resident(&layer.up_w, &ffn_in)?;
                let swi = self.device.swiglu_fused(&gate, &up)?;
                let down = self.device.q4_g64_gemv_resident(&layer.down_w, &swi)?;
                for (dst, d) in h.iter_mut().zip(down.iter()) {
                    *dst += *d;
                }
            }
            self.seq_pos = seq_len;
            let lm_head = self
                .lm_head
                .as_ref()
                .ok_or_else(|| VulkanError::DriverError("lm_head freed".to_string()))?;
            self.device.logits_rep_penalty_argmax_batched(
                &h,
                &self.final_norm,
                self.rms_eps,
                lm_head,
                recent_tokens,
                penalty,
            )
        }

        pub fn forward_token(
            &mut self,
            token_id: u32,
            pos: usize,
        ) -> Result<Vec<f32>, VulkanError> {
            let mut h = self
                .embed_table
                .get(token_id as usize)
                .cloned()
                .ok_or_else(|| VulkanError::DriverError(format!("token_id {token_id} OOB")))?;
            let kv_dim = self.num_kv_heads * self.head_dim;
            let seq_len = pos + 1;
            if self.k_caches.len() != self.layers.len() {
                self.k_caches = vec![Vec::new(); self.layers.len()];
                self.v_caches = vec![Vec::new(); self.layers.len()];
            }
            for (li, layer) in self.layers.iter().enumerate() {
                let normed = self
                    .device
                    .rmsnorm_f32(&h, &layer.attn_norm, self.rms_eps)?;
                let mut q = self.device.q4_g64_gemv_resident(&layer.q_w, &normed)?;
                let mut k = self.device.q4_g64_gemv_resident(&layer.k_w, &normed)?;
                let v = self.device.q4_g64_gemv_resident(&layer.v_w, &normed)?;
                if let Some(qn) = &layer.q_norm {
                    for head in q.chunks_exact_mut(self.head_dim) {
                        let normed_h = self.device.rmsnorm_f32(head, qn, self.rms_eps)?;
                        head.copy_from_slice(&normed_h);
                    }
                }
                if let Some(kn) = &layer.k_norm {
                    for head in k.chunks_exact_mut(self.head_dim) {
                        let normed_h = self.device.rmsnorm_f32(head, kn, self.rms_eps)?;
                        head.copy_from_slice(&normed_h);
                    }
                }
                oktin_backend::math::rope_apply(
                    &mut q,
                    self.num_heads,
                    self.head_dim,
                    pos,
                    self.rope_theta,
                );
                oktin_backend::math::rope_apply(
                    &mut k,
                    self.num_kv_heads,
                    self.head_dim,
                    pos,
                    self.rope_theta,
                );

                let needed = seq_len * kv_dim;
                if self.k_caches[li].len() < needed {
                    self.k_caches[li].resize(needed, 0.0);
                    self.v_caches[li].resize(needed, 0.0);
                }
                self.k_caches[li][pos * kv_dim..pos * kv_dim + kv_dim].copy_from_slice(&k);
                self.v_caches[li][pos * kv_dim..pos * kv_dim + kv_dim].copy_from_slice(&v);

                let attn = oktin_backend::math::gqa_attention(
                    &q,
                    &self.k_caches[li],
                    &self.v_caches[li],
                    self.num_heads,
                    self.num_kv_heads,
                    self.head_dim,
                    seq_len,
                );
                let o_out = self.device.q4_g64_gemv_resident(&layer.o_w, &attn)?;
                for (dst, d) in h.iter_mut().zip(o_out.iter()) {
                    *dst += *d;
                }

                let ffn_in = self.device.rmsnorm_f32(&h, &layer.ffn_norm, self.rms_eps)?;
                let gate = self.device.q4_g64_gemv_resident(&layer.gate_w, &ffn_in)?;
                let up = self.device.q4_g64_gemv_resident(&layer.up_w, &ffn_in)?;
                let swi = oktin_backend::math::swiglu_mul(&gate, &up);
                let down = self.device.q4_g64_gemv_resident(&layer.down_w, &swi)?;
                for (dst, d) in h.iter_mut().zip(down.iter()) {
                    *dst += *d;
                }
            }
            let final_h = self
                .device
                .rmsnorm_f32(&h, &self.final_norm, self.rms_eps)?;
            self.seq_pos = seq_len;
            let lm_head = self
                .lm_head
                .as_ref()
                .ok_or_else(|| VulkanError::DriverError("lm_head freed".to_string()))?;
            self.device.q4_g64_gemv_resident(lm_head, &final_h)
        }
    }

    impl oktin_backend::ComputeBackend for VulkanTransformerModel {
        fn backend_name(&self) -> &'static str {
            "vulkan"
        }

        fn traits(&self) -> oktin_backend::BackendTraits {
            oktin_backend::BackendTraits {
                supports_paged_kv: false,
                supports_resident_decode: true,
                supports_graphs: false,
                preferred_kv_layout: "head_major",
            }
        }

        fn kv_transfer(&mut self) -> Option<&mut dyn oktin_backend::KvTransfer> {
            Some(self)
        }

        fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>, oktin_protocol::EngineError> {
            let mut last = Vec::new();
            for &tok in tokens {
                let pos = self.seq_pos;
                last = self
                    .forward_token(tok, pos)
                    .map_err(|e| oktin_protocol::EngineError::new("vulkan", e.to_string()))?;
            }
            Ok(last)
        }

        fn decode_step(
            &mut self,
            token_id: u32,
            pos: usize,
        ) -> Result<Vec<f32>, oktin_protocol::EngineError> {
            self.forward_token(token_id, pos)
                .map_err(|e| oktin_protocol::EngineError::new("vulkan", e.to_string()))
        }

        fn kv_alloc(&mut self, seq_len: usize) -> Result<usize, oktin_protocol::EngineError> {
            let kv_dim = self.num_kv_heads * self.head_dim;
            let elems = seq_len * kv_dim;
            self.k_caches = vec![vec![0.0; elems]; self.layers.len()];
            self.v_caches = vec![vec![0.0; elems]; self.layers.len()];
            Ok(self.layers.len() * elems * 8)
        }

        fn trim(&mut self) -> usize {
            let freed: usize = self
                .k_caches
                .iter()
                .chain(self.v_caches.iter())
                .map(|v| v.capacity() * 4)
                .sum();
            self.k_caches.clear();
            self.v_caches.clear();
            self.seq_pos = 0;
            freed
        }

        fn stats(&self) -> oktin_backend::BackendStats {
            let active_kv_bytes: u64 = self
                .k_caches
                .iter()
                .chain(self.v_caches.iter())
                .map(|v| (v.len() * 4) as u64)
                .sum();
            let weights_bytes: u64 = self
                .layers
                .iter()
                .flat_map(|l| {
                    [
                        &l.q_w, &l.k_w, &l.v_w, &l.o_w, &l.gate_w, &l.up_w, &l.down_w,
                    ]
                })
                .chain(self.lm_head.iter())
                .map(|w| w.w_bytes + w.s_bytes)
                .sum();
            oktin_backend::BackendStats {
                active_kv_bytes,
                weights_bytes,
                gpu_layers: self.layers.len(),
                cpu_layers: 0,
            }
        }
    }

    impl oktin_backend::KvTransfer for VulkanTransformerModel {
        fn kv_layout(&self) -> Result<String, String> {
            let norms: String = self
                .layers
                .iter()
                .map(|l| {
                    format!(
                        "{}{}",
                        u8::from(l.q_norm.is_some()),
                        u8::from(l.k_norm.is_some())
                    )
                })
                .collect();
            Ok(self.kv_geometry()?.layout(
                "vulkan",
                &format!(
                    "rope={:08x}:eps={:08x}:qk_norm={norms}",
                    self.rope_theta.to_bits(),
                    self.rms_eps.to_bits()
                ),
            ))
        }

        fn kv_block_bytes(&self, block_size: usize) -> Result<usize, String> {
            if block_size > self.max_seq {
                return Err("KV block exceeds model sequence limit".into());
            }
            self.kv_geometry()?.block_bytes(block_size)
        }

        fn export_kv(&mut self, block_size: usize, blocks: &[usize]) -> Result<Vec<u8>, String> {
            self.synchronize_kv()?;
            self.kv_geometry()?.export_host(
                block_size,
                blocks,
                self.seq_pos,
                &self.k_caches,
                &self.v_caches,
                Some(self.max_seq),
            )
        }

        fn import_kv(
            &mut self,
            block_size: usize,
            blocks: &[usize],
            bytes: &[u8],
        ) -> Result<(), String> {
            let (keys, values, position) =
                self.kv_geometry()?
                    .import_host(block_size, blocks, bytes, Some(self.max_seq))?;
            self.synchronize_kv()?;
            self.k_caches = keys;
            self.v_caches = values;
            self.seq_pos = position;
            Ok(())
        }
    }

    impl Drop for VulkanTransformerModel {
        fn drop(&mut self) {
            if let Some(lm) = self.lm_head.take() {
                self.device.free_resident_weight(lm);
            }
            for layer in self.layers.drain(..) {
                self.device.free_resident_weight(layer.q_w);
                self.device.free_resident_weight(layer.k_w);
                self.device.free_resident_weight(layer.v_w);
                self.device.free_resident_weight(layer.o_w);
                self.device.free_resident_weight(layer.gate_w);
                self.device.free_resident_weight(layer.up_w);
                self.device.free_resident_weight(layer.down_w);
            }
        }
    }

    impl Drop for VulkanComputeDevice {
        fn drop(&mut self) {
            unsafe {
                let _ = self.device.device_wait_idle();
                if let Ok(mut scratch) = self.scratch.lock() {
                    scratch.destroy(&self.device, self.cmd_pool);
                }
                self.pipelines.destroy(&self.device);
                self.device.destroy_command_pool(self.cmd_pool, None);
                self.device.destroy_device(None);
                self.instance.destroy_instance(None);
            }
        }
    }
}

#[cfg(feature = "vulkan")]
pub fn run_live_vulkan_parity() -> Result<Vec<(&'static str, f32)>, VulkanError> {
    let dev = VulkanComputeDevice::new()?;
    let (out_dim, in_dim) = (8usize, 128usize);
    let groups = in_dim / 64;
    let packed: Vec<u8> = (0..(out_dim * (in_dim / 2)))
        .map(|i| {
            let q0 = ((i * 7 + 3) % 15) as u8;
            let q1 = ((i * 5 + 11) % 15) as u8;
            q0 | (q1 << 4)
        })
        .collect();
    let scales: Vec<f32> = (0..(out_dim * groups))
        .map(|i| 0.01 + ((i as f32) * 0.17).sin().abs() * 0.05)
        .collect();
    let x: Vec<f32> = (0..in_dim).map(|i| ((i as f32) * 0.11).cos()).collect();
    let mut cpu_y = vec![0.0f32; out_dim];
    for (r, out) in cpu_y.iter_mut().enumerate() {
        let mut acc = 0.0f32;
        for g in 0..groups {
            let sc = scales[r * groups + g];
            let p_base = r * (in_dim / 2) + g * 32;
            let x_base = g * 64;
            let mut gsum = 0.0f32;
            for p in 0..32 {
                let b = packed[p_base + p];
                let q0 = ((b & 0x0F) as i32 - 8) as f32;
                let q1 = (((b >> 4) & 0x0F) as i32 - 8) as f32;
                gsum += q0 * x[x_base + p * 2] + q1 * x[x_base + p * 2 + 1];
            }
            acc += gsum * sc;
        }
        *out = acc;
    }
    let res_w = dev.upload_q4_weight(&packed, &scales, out_dim, in_dim)?;
    let gpu_y = dev.q4_g64_gemv_resident(&res_w, &x);
    dev.free_resident_weight(res_w);
    let gpu_y = gpu_y?;
    let q4_err = cpu_y
        .iter()
        .zip(gpu_y.iter())
        .map(|(&c, &g)| (c - g).abs())
        .fold(0.0f32, f32::max);
    if !q4_err.is_finite() || q4_err >= 1e-3 {
        return Err(VulkanError::DriverError(format!(
            "q4_g64_gemv_resident parity failed: max_abs={q4_err:.2e}"
        )));
    }

    let hidden = 128usize;
    let xr: Vec<f32> = (0..hidden).map(|i| ((i as f32) * 0.07).sin()).collect();
    let wr: Vec<f32> = (0..hidden)
        .map(|i| 0.5 + ((i as f32) * 0.05).cos() * 0.3)
        .collect();
    let mean_sq = xr.iter().map(|v| v * v).sum::<f32>() / (hidden as f32);
    let inv_rms = 1.0f32 / (mean_sq + 1e-6).sqrt();
    let gpu_rms = dev.rmsnorm_f32(&xr, &wr, 1e-6)?;
    let rms_err = gpu_rms
        .iter()
        .zip(xr.iter().zip(wr.iter()))
        .map(|(&g, (&av, &wv))| (g - av * inv_rms * wv).abs())
        .fold(0.0f32, f32::max);
    if !rms_err.is_finite() || rms_err >= 1e-4 {
        return Err(VulkanError::DriverError(format!(
            "rmsnorm_f32 parity failed: max_abs={rms_err:.2e}"
        )));
    }
    let swi = dev.swiglu_fused(&xr, &wr)?;
    let swi_err = swi
        .iter()
        .zip(xr.iter().zip(wr.iter()))
        .map(|(&g, (&a, &b))| (g - (a / (1.0 + (-a).exp())) * b).abs())
        .fold(0.0f32, f32::max);
    if !swi_err.is_finite() || swi_err >= 1e-4 {
        return Err(VulkanError::DriverError(format!(
            "swiglu_fused parity failed: max_abs={swi_err:.2e}"
        )));
    }
    let arena = dev.alloc_arena(1024)?;
    dev.zero_fill_arena(&arena)?;
    dev.free_arena(arena);
    let active_pipes = dev.pipelines().count();
    if active_pipes != 18 {
        return Err(VulkanError::DriverError(format!(
            "expected 18 compiled pipelines, got {active_pipes}"
        )));
    }
    dev.verify_all_18_shader_modules()?;
    Ok(vec![
        ("vulkan_q4_g64_gemv", q4_err),
        ("vulkan_rmsnorm_f32", rms_err),
        ("vulkan_swiglu_fused", swi_err),
        ("vulkan_18_spirv_modules", 0.0),
    ])
}

#[cfg(not(feature = "vulkan"))]
pub fn run_live_vulkan_parity() -> Result<Vec<(&'static str, f32)>, VulkanError> {
    Err(VulkanError::NotCompiledWithVulkan)
}

#[cfg(feature = "vulkan")]
pub use pipeline_table::{
    CachedPipeline, DeviceArena, PipelineTable, SHADER_LAYOUT_SPECS, ShaderLayoutSpec,
    SubgroupCapabilities, cmd_compute_barrier, cmd_record_dispatch,
};
#[cfg(feature = "vulkan")]
pub use runtime::{
    ALL_SPIRV_MODULES, VulkanComputeDevice, VulkanResidentLayer, VulkanResidentModel,
    VulkanResidentWeight, VulkanTransformerLayer, VulkanTransformerModel, kv_bytes_for_mode,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_decode_vulkan_driver_version_vendors() {
        // ARM Mali 38.1.0 (real Galaxy A54 Mali-G68 hardware value: 0x09801000, Khronos 10/10/12)
        assert_eq!(decode_driver_version(0x13B5, 0x0980_1000), "38.1.0");
        // NVIDIA 560.35.03.00
        let nv = (560u32 << 22) | (35u32 << 14) | (3u32 << 6);
        assert_eq!(decode_driver_version(0x10DE, nv), "560.35.3.0");
        // Khronos standard (AMD/Mesa 24.2.1)
        let mesa = (24u32 << 22) | (2u32 << 12) | 1u32;
        assert_eq!(decode_driver_version(0x1002, mesa), "24.2.1");
    }

    #[test]
    fn test_vulkan_feature_gate_and_live_parity() {
        #[cfg(not(feature = "vulkan"))]
        assert!(!is_compiled());

        #[cfg(feature = "vulkan")]
        {
            assert!(is_compiled());
            let Ok(dev) = VulkanComputeDevice::new() else {
                oktin_protocol::oktin_log!(
                    oktin_protocol::LogLevel::Warn,
                    "oktin-vulkan",
                    "no_device",
                    "No Vulkan 1.3 compute GPU present on this runner; skipping live parity."
                );
                return;
            };
            oktin_protocol::oktin_log!(
                oktin_protocol::LogLevel::Info,
                "oktin-vulkan",
                "device_detected",
                "Testing live Vulkan 1.3 compute on: {} (queue_family={})",
                dev.device_name,
                dev.queue_family_index()
            );

            // Q4_G64 GEMV parity against CPU reference
            let (out_dim, in_dim) = (8usize, 128usize);
            let mut raw_bf16 = Vec::with_capacity(out_dim * in_dim * 2);
            for i in 0..(out_dim * in_dim) {
                let v = ((i as f32) * 0.09).sin() * 0.7;
                let bf = (v.to_bits() >> 16) as u16;
                raw_bf16.extend_from_slice(&bf.to_le_bytes());
            }
            let mat = oktin_quant::quant::Q4Matrix::from_bf16_bytes(&raw_bf16, out_dim, in_dim)
                .expect("Q4Matrix");
            let x: Vec<f32> = (0..in_dim).map(|i| ((i as f32) * 0.11).cos()).collect();
            // Compare Vulkan FP32 Q4_G64 GEMV against exact FP32 dequant reference
            // (`mat.matvec(&x)` quantizes activations to Q8 on ARM64 `dotprod`).
            let ref_q4_g64_matvec = |m: &oktin_quant::quant::Q4Matrix, inp: &[f32]| -> Vec<f32> {
                assert!(
                    !m.tiled_4row,
                    "Vulkan shader and FP32 reference expect row-major Q4Matrix"
                );
                let groups = m.in_dim / 64;
                let row_bytes = m.in_dim / 2;
                let mut out = vec![0.0f32; m.out_dim];
                for (r, dst) in out.iter_mut().enumerate() {
                    let mut acc = 0.0f32;
                    for g in 0..groups {
                        let sc = m.scales[r * groups + g];
                        let p_base = r * row_bytes + g * 32;
                        let x_base = g * 64;
                        let mut gsum = 0.0f32;
                        for p in 0..32 {
                            let b = m.packed[p_base + p];
                            let q0 = ((b & 0x0F) as i32 - 8) as f32;
                            let q1 = (((b >> 4) & 0x0F) as i32 - 8) as f32;
                            gsum += q0 * inp[x_base + p * 2] + q1 * inp[x_base + p * 2 + 1];
                        }
                        acc += gsum * sc;
                    }
                    *dst = acc;
                }
                out
            };
            let ref_y = ref_q4_g64_matvec(&mat, &x);
            let cpu_y = mat.matvec(&x);
            let gpu_y = dev
                .q4_g64_gemv(&mat.packed, &mat.scales, &x, out_dim, in_dim)
                .expect("vulkan q4_g64_gemv");
            for (r, (&ref_v, &g)) in ref_y.iter().zip(gpu_y.iter()).enumerate() {
                assert!(
                    (ref_v - g).abs() < 1e-3,
                    "q4_g64_gemv row {r} FP32 mismatch: ref={ref_v} gpu={g}"
                );
                assert!(
                    (cpu_y[r] - g).abs() < 5e-2,
                    "q4_g64_gemv row {r} Q8 matvec mismatch: cpu={} gpu={g}",
                    cpu_y[r]
                );
            }

            // RMSNorm parity against CPU reference
            let hidden = 128usize;
            let xr: Vec<f32> = (0..hidden).map(|i| ((i as f32) * 0.07).sin()).collect();
            let wr: Vec<f32> = (0..hidden)
                .map(|i| 0.5 + ((i as f32) * 0.05).cos() * 0.3)
                .collect();
            let cpu_rms = oktin_core::rms_norm_weighted(&xr, &wr, 1e-6);
            let gpu_rms = dev.rmsnorm_f32(&xr, &wr, 1e-6).expect("vulkan rmsnorm");
            for (i, (&c, &g)) in cpu_rms.iter().zip(gpu_rms.iter()).enumerate() {
                assert!(
                    (c - g).abs() < 1e-4,
                    "rmsnorm[{i}] mismatch: cpu={c} gpu={g}"
                );
            }

            // Multi-layer resident decode parity on Vulkan device
            let mut layers = Vec::new();
            let mut cpu_layers = Vec::new();
            for li in 0..2usize {
                let mut layer_bf16 = Vec::with_capacity(hidden * hidden * 2);
                for i in 0..(hidden * hidden) {
                    let v = (((i + li * 17) as f32) * 0.03).sin() * 0.1;
                    let bf = (v.to_bits() >> 16) as u16;
                    layer_bf16.extend_from_slice(&bf.to_le_bytes());
                }
                let lmat =
                    oktin_quant::quant::Q4Matrix::from_bf16_bytes(&layer_bf16, hidden, hidden)
                        .expect("layer Q4Matrix");
                let lnorm: Vec<f32> = (0..hidden)
                    .map(|i| 0.8 + ((i + li) as f32 * 0.04).cos() * 0.15)
                    .collect();
                let res_w = dev
                    .upload_q4_weight(&lmat.packed, &lmat.scales, hidden, hidden)
                    .expect("upload_q4_weight");
                layers.push(VulkanResidentLayer {
                    attn_norm: lnorm.clone(),
                    proj: res_w,
                });
                cpu_layers.push((lnorm, lmat));
            }
            let model = VulkanResidentModel {
                device: dev,
                layers,
                eps: 1e-6,
            };
            let vk_out = model.forward_residual(&xr).expect("vulkan multi-layer");
            let mut ref_out = xr.clone();
            let mut cpu_out = xr.clone();
            for (lnorm, lmat) in &cpu_layers {
                let ref_normed = oktin_core::rms_norm_weighted(&ref_out, lnorm, 1e-6);
                let ref_delta = ref_q4_g64_matvec(lmat, &ref_normed);
                for (dst, d) in ref_out.iter_mut().zip(ref_delta.iter()) {
                    *dst += *d;
                }
                let cpu_normed = oktin_core::rms_norm_weighted(&cpu_out, lnorm, 1e-6);
                let cpu_delta = lmat.matvec(&cpu_normed);
                for (dst, d) in cpu_out.iter_mut().zip(cpu_delta.iter()) {
                    *dst += *d;
                }
            }
            for (i, (&r, &g)) in ref_out.iter().zip(vk_out.iter()).enumerate() {
                assert!(
                    (r - g).abs() < 1e-3,
                    "vulkan resident multi-layer[{i}] FP32 mismatch: ref={r} gpu={g}"
                );
                assert!(
                    (cpu_out[i] - g).abs() < 5e-2,
                    "vulkan resident multi-layer[{i}] Q8 matvec mismatch: cpu={} gpu={g}",
                    cpu_out[i]
                );
            }
        }
    }

    #[test]
    fn test_vulkan_18op_parity_oracle() {
        let reports = oktin_backend::parity::run_reference_18op_oracle();
        assert_eq!(reports.len(), 18);
        assert!(reports.iter().all(|r| r.passed));
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn test_vulkan_all_18_spirv_shaders_valid() {
        assert_eq!(ALL_SPIRV_MODULES.len(), 18);
        for (name, bytes) in ALL_SPIRV_MODULES {
            assert!(bytes.len() >= 20, "SPIR-V shader '{name}' too small");
            let magic = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            assert_eq!(
                magic, 0x0723_0203,
                "SPIR-V shader '{name}' invalid magic: {magic:#x}"
            );
        }
        let bf16 = kv_bytes_for_mode(4, 128, 2, 64, oktin_protocol::KvMode::Bf16);
        let q8 = kv_bytes_for_mode(4, 128, 2, 64, oktin_protocol::KvMode::Q8);
        let k8v4 = kv_bytes_for_mode(4, 128, 2, 64, oktin_protocol::KvMode::K8V4);
        let turbo = kv_bytes_for_mode(4, 128, 2, 64, oktin_protocol::KvMode::Turbo);
        assert!(q8 < bf16);
        assert!(k8v4 < q8);
        assert_eq!(turbo, k8v4);
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn test_vulkan_persistent_scratch_growing_sizes_parity() {
        let Ok(dev) = VulkanComputeDevice::new() else {
            return;
        };
        // Exercise persistent buffer reuse and growth across 64 -> 256 -> 1024 -> 4096.
        for &n in &[64usize, 256, 1024, 4096] {
            let x: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.017).sin()).collect();
            let w: Vec<f32> = (0..n)
                .map(|i| 1.0 + 0.1 * ((i as f32) * 0.03).cos())
                .collect();
            let gpu = dev.rmsnorm_f32(&x, &w, 1e-5).unwrap();
            let cpu = oktin_core::rms_norm_weighted(&x, &w, 1e-5);
            let max_abs = gpu
                .iter()
                .zip(cpu.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_abs < 1e-5,
                "persistent scratch rmsnorm mismatch n={n}: max_abs={max_abs:.2e}"
            );
        }
        assert_eq!(dev.verify_all_18_shader_modules().unwrap(), 18);
        assert!(dev.device_local_vram_bytes() > 0);
        let _ = dev.is_dedicated_compute_queue();
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn test_vulkan_all_18_pipelines_live_parity() {
        let Ok(dev) = VulkanComputeDevice::new() else {
            return;
        };
        // T1: All 18 pipelines compiled and non-null
        assert_eq!(dev.pipelines().count(), 18);
        for (name, p) in dev.pipelines().all() {
            assert_ne!(
                p.pipeline,
                ash::vk::Pipeline::null(),
                "pipeline '{name}' is null"
            );
        }
        // T7: Subgroup capabilities queried
        let sg = dev.subgroup_caps();
        assert!(
            sg.is_standard_width(),
            "unexpected subgroup_size={}",
            sg.subgroup_size
        );
        let _ = sg.vendor_label();

        // T2: DeviceArena allocate + ZDR vkCmdFillBuffer(0) + destroy
        let arena = dev.alloc_arena(4096).expect("alloc_arena");
        assert!(arena.size >= 4096);
        dev.zero_fill_arena(&arena).expect("zero_fill_arena");
        dev.free_arena(arena);

        // T3: Per-op numerical parity for all 16 newly wired shaders
        // 1. embed_lookup
        let vocab = 8usize;
        let hidden = 64usize;
        let table: Vec<f32> = (0..(vocab * hidden)).map(|i| (i as f32) * 0.01).collect();
        let emb = dev
            .embed_lookup(&table, vocab, hidden, 3)
            .expect("embed_lookup");
        for (i, &v) in emb.iter().enumerate() {
            assert!((v - table[3 * hidden + i]).abs() < 1e-6);
        }
        let emb_oob = dev
            .embed_lookup(&table, vocab, hidden, 99)
            .expect("embed_lookup oob");
        assert!(emb_oob.iter().all(|&v| v == 0.0));

        // 2. residual_add_rmsnorm
        let mut res: Vec<f32> = (0..hidden).map(|i| ((i as f32) * 0.1).sin()).collect();
        let delta: Vec<f32> = (0..hidden).map(|i| ((i as f32) * 0.2).cos()).collect();
        let nw: Vec<f32> = (0..hidden).map(|i| 0.5 + (i as f32) * 0.01).collect();
        let mut cpu_res = res.clone();
        for (a, b) in cpu_res.iter_mut().zip(delta.iter()) {
            *a += *b;
        }
        let cpu_normed = oktin_core::rms_norm_weighted(&cpu_res, &nw, 1e-5);
        let gpu_normed = dev
            .residual_add_rmsnorm(&mut res, &delta, &nw, 1e-5)
            .expect("residual_add_rmsnorm");
        for (i, (&c, &g)) in cpu_res.iter().zip(res.iter()).enumerate() {
            assert!((c - g).abs() < 1e-5, "residual[{i}] mismatch");
        }
        for (i, (&c, &g)) in cpu_normed.iter().zip(gpu_normed.iter()).enumerate() {
            assert!((c - g).abs() < 1e-4, "residual_normed[{i}] mismatch");
        }

        // 3. quantize_act_q8
        let qx: Vec<f32> = (0..128).map(|i| ((i as f32) * 0.13).sin() * 2.5).collect();
        let (q_vals, q_scales) = dev.quantize_act_q8(&qx).expect("quantize_act_q8");
        assert_eq!(q_vals.len(), 128);
        assert_eq!(q_scales.len(), 2);
        for (i, (&x_i, &q_i)) in qx.iter().zip(q_vals.iter()).enumerate() {
            let deq = (q_i as f32) * q_scales[i / 64];
            assert!((x_i - deq).abs() < q_scales[i / 64] + 1e-5);
        }

        // 4. gemm_prefill (batch_m=3, out_dim=8, in_dim=128)
        let (batch_m, out_dim, in_dim) = (3usize, 8usize, 128usize);
        let mut raw_bf16 = Vec::with_capacity(out_dim * in_dim * 2);
        for i in 0..(out_dim * in_dim) {
            let v = ((i as f32) * 0.05).sin() * 0.5;
            raw_bf16.extend_from_slice(&((v.to_bits() >> 16) as u16).to_le_bytes());
        }
        let mat =
            oktin_quant::quant::Q4Matrix::from_bf16_bytes(&raw_bf16, out_dim, in_dim).unwrap();
        let xb: Vec<f32> = (0..(batch_m * in_dim))
            .map(|i| ((i as f32) * 0.07).cos())
            .collect();
        let gp = dev
            .gemm_prefill(&mat.packed, &mat.scales, &xb, batch_m, out_dim, in_dim)
            .expect("gemm_prefill");
        for m in 0..batch_m {
            let cpu_row = mat.matvec(&xb[m * in_dim..(m + 1) * in_dim]);
            for r in 0..out_dim {
                assert!(
                    (cpu_row[r] - gp[m * out_dim + r]).abs() < 1e-3,
                    "gemm_prefill m={m} r={r} mismatch"
                );
            }
        }

        // 5. qkv_proj_fused
        let (q_dim, k_dim, v_dim) = (4usize, 2usize, 2usize);
        let x1 = &xb[..in_dim];
        let (qf, kf, vf) = dev
            .qkv_proj_fused(&mat.packed, &mat.scales, x1, q_dim, k_dim, v_dim, in_dim)
            .expect("qkv_proj_fused");
        let full = mat.matvec(x1);
        for i in 0..q_dim {
            assert!((qf[i] - full[i]).abs() < 1e-3);
        }
        for i in 0..k_dim {
            assert!((kf[i] - full[q_dim + i]).abs() < 1e-3);
        }
        for i in 0..v_dim {
            assert!((vf[i] - full[q_dim + k_dim + i]).abs() < 1e-3);
        }

        // 6. swiglu_fused
        let gate: Vec<f32> = (0..hidden).map(|i| ((i as f32) * 0.1).sin()).collect();
        let up: Vec<f32> = (0..hidden).map(|i| ((i as f32) * 0.2).cos()).collect();
        let swi_cpu = oktin_backend::math::swiglu_mul(&gate, &up);
        let swi_gpu = dev.swiglu_fused(&gate, &up).expect("swiglu_fused");
        for (i, (&c, &g)) in swi_cpu.iter().zip(swi_gpu.iter()).enumerate() {
            assert!((c - g).abs() < 1e-5, "swiglu[{i}] mismatch");
        }

        // 7. rope_apply
        let (nh, nkh, hd) = (4usize, 2usize, 16usize);
        let mut qk_gpu: Vec<f32> = (0..(nh * hd)).map(|i| ((i as f32) * 0.11).sin()).collect();
        let mut qk_cpu = qk_gpu.clone();
        oktin_backend::math::rope_apply(&mut qk_cpu, nh, hd, 5, 10000.0);
        dev.rope_apply(&mut qk_gpu, nh, hd, 5, 10000.0)
            .expect("rope_apply");
        for (i, (&c, &g)) in qk_cpu.iter().zip(qk_gpu.iter()).enumerate() {
            assert!((c - g).abs() < 1e-4, "rope[{i}] mismatch");
        }

        // 8. kv_append
        let kv_dim = nkh * hd;
        let max_seq = 4usize;
        let mut kc = vec![0.0f32; max_seq * kv_dim];
        let mut vc = vec![0.0f32; max_seq * kv_dim];
        let ks: Vec<f32> = (0..kv_dim).map(|i| (i as f32) * 0.5).collect();
        let vs: Vec<f32> = (0..kv_dim).map(|i| -(i as f32) * 0.25).collect();
        dev.kv_append(&mut kc, &mut vc, &ks, &vs, 2)
            .expect("kv_append");
        assert_eq!(&kc[2 * kv_dim..3 * kv_dim], &ks[..]);
        assert_eq!(&vc[2 * kv_dim..3 * kv_dim], &vs[..]);

        // 9. attention_decode
        let q_vec: Vec<f32> = (0..(nh * hd)).map(|i| ((i as f32) * 0.09).sin()).collect();
        let k_all: Vec<f32> = (0..(3 * kv_dim))
            .map(|i| ((i as f32) * 0.07).cos())
            .collect();
        let v_all: Vec<f32> = (0..(3 * kv_dim))
            .map(|i| ((i as f32) * 0.05).sin())
            .collect();
        let attn_cpu = oktin_backend::math::gqa_attention(&q_vec, &k_all, &v_all, nh, nkh, hd, 3);
        let scale = 1.0f32 / (hd as f32).sqrt();
        let attn_gpu = dev
            .attention_decode(&q_vec, &k_all, &v_all, nh, nkh, hd, 3, scale)
            .expect("attention_decode");
        for (i, (&c, &g)) in attn_cpu.iter().zip(attn_gpu.iter()).enumerate() {
            assert!((c - g).abs() < 1e-4, "attention_decode[{i}] mismatch");
        }

        // 10. attention_prefill (causal, batch_m=3, start_pos=0)
        let q_batch: Vec<f32> = (0..(3 * nh * hd))
            .map(|i| ((i as f32) * 0.08).sin())
            .collect();
        let ap_gpu = dev
            .attention_prefill(&q_batch, &k_all, &v_all, 3, 0, nh, nkh, hd, scale)
            .expect("attention_prefill");
        for m in 0..3 {
            let qm = &q_batch[m * nh * hd..(m + 1) * nh * hd];
            let cm = oktin_backend::math::gqa_attention(qm, &k_all, &v_all, nh, nkh, hd, m + 1);
            for (d, &c) in cm.iter().enumerate() {
                assert!(
                    (c - ap_gpu[m * nh * hd + d]).abs() < 1e-4,
                    "attention_prefill m={m} d={d} mismatch"
                );
            }
        }

        // 11. mla_absorb_kv
        let (ld, od) = (16usize, 8usize);
        let lat: Vec<f32> = (0..ld).map(|i| (i as f32) * 0.1).collect();
        let mw: Vec<f32> = (0..(od * ld)).map(|i| ((i as f32) * 0.03).cos()).collect();
        let mla_gpu = dev.mla_absorb_kv(&lat, &mw, ld, od).expect("mla_absorb_kv");
        for r in 0..od {
            let cpu: f32 = (0..ld).map(|i| lat[i] * mw[r * ld + i]).sum();
            assert!((cpu - mla_gpu[r]).abs() < 1e-4);
        }

        // 12. moe_route_gather
        let (top_k, mh) = (3usize, 16usize);
        let experts: Vec<f32> = (0..(top_k * mh)).map(|i| (i as f32) * 0.05).collect();
        let gw = [0.5f32, 0.3, 0.2];
        let moe_gpu = dev
            .moe_route_gather(&experts, &gw, top_k, mh)
            .expect("moe_route_gather");
        for d in 0..mh {
            let cpu: f32 = (0..top_k).map(|k| gw[k] * experts[k * mh + d]).sum();
            assert!((cpu - moe_gpu[d]).abs() < 1e-5);
        }

        // 13. logits_proj
        let lg_gpu = dev
            .logits_proj(&mat.packed, &mat.scales, x1, out_dim, in_dim)
            .expect("logits_proj");
        for r in 0..out_dim {
            assert!((full[r] - lg_gpu[r]).abs() < 1e-3);
        }

        // 14. rep_penalty
        let mut logits = vec![2.0f32, -1.0, 5.0, 0.5];
        let expected = [1.0f32, -2.0, 5.0, 0.5];
        dev.rep_penalty(&mut logits, &[0, 1, 0], 2.0)
            .expect("rep_penalty");
        for (i, (&c, &g)) in expected.iter().zip(logits.iter()).enumerate() {
            assert!((c - g).abs() < 1e-5, "rep_penalty[{i}] mismatch");
        }

        // 15. argmax_sample (with NaN/Inf filtering)
        let noisy = [
            1.0f32,
            f32::NAN,
            f32::INFINITY,
            42.0,
            7.0,
            f32::NEG_INFINITY,
        ];
        assert_eq!(dev.argmax_sample(&noisy).expect("argmax_sample"), 3);

        // 16. device_sync_and_mem
        let filled = dev
            .device_sync_and_mem(300, 0xDEAD_BEEF)
            .expect("device_sync_and_mem");
        assert_eq!(filled.len(), 300);
        assert!(filled.iter().all(|&w| w == 0xDEAD_BEEF));

        // T4/T5: Batched single-submit rmsnorm -> logits_proj -> rep_penalty -> argmax_sample (4 B D2H)
        let lm_head = dev
            .upload_q4_weight(&mat.packed, &mat.scales, out_dim, in_dim)
            .expect("upload lm_head");
        let h_in: Vec<f32> = (0..in_dim).map(|i| ((i as f32) * 0.19).sin()).collect();
        let fn_w: Vec<f32> = vec![1.0; in_dim];
        let h_norm = oktin_core::rms_norm_weighted(&h_in, &fn_w, 1e-5);
        let mut cpu_logits = mat.matvec(&h_norm);
        // Penalize CPU argmax token to verify rep_penalty executes inside the batched submit
        let top0 = cpu_logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u32;
        if cpu_logits[top0 as usize] > 0.0 {
            cpu_logits[top0 as usize] /= 5.0;
        } else {
            cpu_logits[top0 as usize] *= 5.0;
        }
        let expected_tok = cpu_logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u32;
        let gpu_tok = dev
            .logits_rep_penalty_argmax_batched(&h_in, &fn_w, 1e-5, &lm_head, &[top0], 5.0)
            .expect("logits_rep_penalty_argmax_batched");
        dev.free_resident_weight(lm_head);
        assert_eq!(gpu_tok, expected_tok, "batched greedy argmax mismatch");
    }
}
