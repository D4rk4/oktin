//! Cached 18-shader Vulkan 1.3 compute pipeline table, `DEVICE_LOCAL` arena,
//! subgroup capability probing, and single-command-buffer batched dispatch helpers.

use super::VulkanError;
use ash::vk;

/// Binding count and push-constant byte size for each embedded SPIR-V module.
#[derive(Debug, Clone, Copy)]
pub struct ShaderLayoutSpec {
    pub name: &'static str,
    pub num_bindings: u32,
    pub push_constant_bytes: u32,
}

/// Canonical layout specifications matching all 18 `backends/vulkan/*.comp` shaders.
pub const SHADER_LAYOUT_SPECS: [ShaderLayoutSpec; 18] = [
    ShaderLayoutSpec {
        name: "q4_gemv",
        num_bindings: 4,
        push_constant_bytes: 8,
    },
    ShaderLayoutSpec {
        name: "rmsnorm",
        num_bindings: 3,
        push_constant_bytes: 8,
    },
    ShaderLayoutSpec {
        name: "embed_lookup",
        num_bindings: 2,
        push_constant_bytes: 12,
    },
    ShaderLayoutSpec {
        name: "residual_add_rmsnorm",
        num_bindings: 4,
        push_constant_bytes: 8,
    },
    ShaderLayoutSpec {
        name: "quantize_act_q8",
        num_bindings: 3,
        push_constant_bytes: 4,
    },
    ShaderLayoutSpec {
        name: "gemm_prefill",
        num_bindings: 4,
        push_constant_bytes: 12,
    },
    ShaderLayoutSpec {
        name: "qkv_proj_fused",
        num_bindings: 6,
        push_constant_bytes: 16,
    },
    ShaderLayoutSpec {
        name: "swiglu_fused",
        num_bindings: 3,
        push_constant_bytes: 4,
    },
    ShaderLayoutSpec {
        name: "rope_apply",
        num_bindings: 1,
        push_constant_bytes: 16,
    },
    ShaderLayoutSpec {
        name: "kv_append",
        num_bindings: 4,
        push_constant_bytes: 8,
    },
    ShaderLayoutSpec {
        name: "attention_decode",
        num_bindings: 4,
        push_constant_bytes: 20,
    },
    ShaderLayoutSpec {
        name: "attention_prefill",
        num_bindings: 4,
        push_constant_bytes: 24,
    },
    ShaderLayoutSpec {
        name: "mla_absorb_kv",
        num_bindings: 3,
        push_constant_bytes: 8,
    },
    ShaderLayoutSpec {
        name: "moe_route_gather",
        num_bindings: 3,
        push_constant_bytes: 8,
    },
    ShaderLayoutSpec {
        name: "logits_proj",
        num_bindings: 4,
        push_constant_bytes: 8,
    },
    ShaderLayoutSpec {
        name: "rep_penalty",
        num_bindings: 2,
        push_constant_bytes: 12,
    },
    ShaderLayoutSpec {
        name: "argmax_sample",
        num_bindings: 2,
        push_constant_bytes: 4,
    },
    ShaderLayoutSpec {
        name: "device_sync_and_mem",
        num_bindings: 1,
        push_constant_bytes: 8,
    },
];

/// Compiled Vulkan compute pipeline and its descriptor/push-constant layouts.
pub struct CachedPipeline {
    pub dsl: vk::DescriptorSetLayout,
    pub layout: vk::PipelineLayout,
    pub pipeline: vk::Pipeline,
    pub num_bindings: u32,
    pub push_constant_bytes: u32,
}

impl CachedPipeline {
    /// Builds a compute pipeline from raw SPIR-V bytes.
    pub fn build(
        device: &ash::Device,
        name: &str,
        spv_bytes: &[u8],
        num_bindings: u32,
        push_constant_bytes: u32,
    ) -> Result<Self, VulkanError> {
        let words: Vec<u32> = spv_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let sm_ci = vk::ShaderModuleCreateInfo::default().code(&words);
        let sm = unsafe { device.create_shader_module(&sm_ci, None) }
            .map_err(|e| VulkanError::DriverError(format!("create_shader_module({name}): {e}")))?;

        let bindings: Vec<vk::DescriptorSetLayoutBinding<'_>> = (0..num_bindings)
            .map(|b| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(b)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let dsl_ci = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        let dsl = match unsafe { device.create_descriptor_set_layout(&dsl_ci, None) } {
            Ok(d) => d,
            Err(e) => {
                unsafe { device.destroy_shader_module(sm, None) };
                return Err(VulkanError::DriverError(format!("create_dsl({name}): {e}")));
            }
        };

        let pc_ranges = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(push_constant_bytes)];
        let set_layouts = [dsl];
        let pl_ci = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&set_layouts)
            .push_constant_ranges(&pc_ranges);
        let layout = match unsafe { device.create_pipeline_layout(&pl_ci, None) } {
            Ok(l) => l,
            Err(e) => {
                unsafe {
                    device.destroy_descriptor_set_layout(dsl, None);
                    device.destroy_shader_module(sm, None);
                }
                return Err(VulkanError::DriverError(format!(
                    "create_pipeline_layout({name}): {e}"
                )));
            }
        };

        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(sm)
            .name(c"main");
        let cp_ci = [vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(layout)];
        let pipeline = match unsafe {
            device.create_compute_pipelines(vk::PipelineCache::null(), &cp_ci, None)
        } {
            Ok(pipes) => pipes[0],
            Err((_, e)) => {
                unsafe {
                    device.destroy_pipeline_layout(layout, None);
                    device.destroy_descriptor_set_layout(dsl, None);
                    device.destroy_shader_module(sm, None);
                }
                return Err(VulkanError::DriverError(format!(
                    "create_compute_pipeline({name}): {e}"
                )));
            }
        };
        unsafe { device.destroy_shader_module(sm, None) };

        Ok(Self {
            dsl,
            layout,
            pipeline,
            num_bindings,
            push_constant_bytes,
        })
    }

    /// Destroys the pipeline and its layouts.
    pub fn destroy(&mut self, device: &ash::Device) {
        unsafe {
            if self.pipeline != vk::Pipeline::null() {
                device.destroy_pipeline(self.pipeline, None);
                self.pipeline = vk::Pipeline::null();
            }
            if self.layout != vk::PipelineLayout::null() {
                device.destroy_pipeline_layout(self.layout, None);
                self.layout = vk::PipelineLayout::null();
            }
            if self.dsl != vk::DescriptorSetLayout::null() {
                device.destroy_descriptor_set_layout(self.dsl, None);
                self.dsl = vk::DescriptorSetLayout::null();
            }
        }
    }
}

/// Complete table of all 18 compiled Vulkan 1.3 compute pipelines.
pub struct PipelineTable {
    pub q4_gemv: CachedPipeline,
    pub rmsnorm: CachedPipeline,
    pub embed_lookup: CachedPipeline,
    pub residual_add_rmsnorm: CachedPipeline,
    pub quantize_act_q8: CachedPipeline,
    pub gemm_prefill: CachedPipeline,
    pub qkv_proj_fused: CachedPipeline,
    pub swiglu_fused: CachedPipeline,
    pub rope_apply: CachedPipeline,
    pub kv_append: CachedPipeline,
    pub attention_decode: CachedPipeline,
    pub attention_prefill: CachedPipeline,
    pub mla_absorb_kv: CachedPipeline,
    pub moe_route_gather: CachedPipeline,
    pub logits_proj: CachedPipeline,
    pub rep_penalty: CachedPipeline,
    pub argmax_sample: CachedPipeline,
    pub device_sync_and_mem: CachedPipeline,
}

impl PipelineTable {
    /// Compiles all 18 embedded SPIR-V modules into cached `VkPipeline` objects.
    /// Cleans up already-created pipelines on failure so no Vulkan handles leak.
    pub fn new(device: &ash::Device, modules: &[(&str, &[u8])]) -> Result<Self, VulkanError> {
        let mut built: Vec<CachedPipeline> = Vec::with_capacity(SHADER_LAYOUT_SPECS.len());
        for spec in SHADER_LAYOUT_SPECS {
            let Some((_, spv)) = modules.iter().find(|(n, _)| *n == spec.name) else {
                for p in &mut built {
                    p.destroy(device);
                }
                return Err(VulkanError::DriverError(format!(
                    "missing embedded SPIR-V module '{}'",
                    spec.name
                )));
            };
            match CachedPipeline::build(
                device,
                spec.name,
                spv,
                spec.num_bindings,
                spec.push_constant_bytes,
            ) {
                Ok(p) => built.push(p),
                Err(e) => {
                    for p in &mut built {
                        p.destroy(device);
                    }
                    return Err(e);
                }
            }
        }
        let mut it = built.into_iter();
        let mut next = || it.next().expect("18 shader layout specs built");
        Ok(Self {
            q4_gemv: next(),
            rmsnorm: next(),
            embed_lookup: next(),
            residual_add_rmsnorm: next(),
            quantize_act_q8: next(),
            gemm_prefill: next(),
            qkv_proj_fused: next(),
            swiglu_fused: next(),
            rope_apply: next(),
            kv_append: next(),
            attention_decode: next(),
            attention_prefill: next(),
            mla_absorb_kv: next(),
            moe_route_gather: next(),
            logits_proj: next(),
            rep_penalty: next(),
            argmax_sample: next(),
            device_sync_and_mem: next(),
        })
    }

    /// Returns all 18 pipelines paired with their canonical module name.
    pub fn all(&self) -> [(&'static str, &CachedPipeline); 18] {
        [
            ("q4_gemv", &self.q4_gemv),
            ("rmsnorm", &self.rmsnorm),
            ("embed_lookup", &self.embed_lookup),
            ("residual_add_rmsnorm", &self.residual_add_rmsnorm),
            ("quantize_act_q8", &self.quantize_act_q8),
            ("gemm_prefill", &self.gemm_prefill),
            ("qkv_proj_fused", &self.qkv_proj_fused),
            ("swiglu_fused", &self.swiglu_fused),
            ("rope_apply", &self.rope_apply),
            ("kv_append", &self.kv_append),
            ("attention_decode", &self.attention_decode),
            ("attention_prefill", &self.attention_prefill),
            ("mla_absorb_kv", &self.mla_absorb_kv),
            ("moe_route_gather", &self.moe_route_gather),
            ("logits_proj", &self.logits_proj),
            ("rep_penalty", &self.rep_penalty),
            ("argmax_sample", &self.argmax_sample),
            ("device_sync_and_mem", &self.device_sync_and_mem),
        ]
    }

    /// Number of active compiled compute pipelines (always 18).
    pub const fn count(&self) -> usize {
        18
    }

    /// Destroys all 18 pipelines and their layouts in reverse order.
    pub fn destroy(&mut self, device: &ash::Device) {
        self.device_sync_and_mem.destroy(device);
        self.argmax_sample.destroy(device);
        self.rep_penalty.destroy(device);
        self.logits_proj.destroy(device);
        self.moe_route_gather.destroy(device);
        self.mla_absorb_kv.destroy(device);
        self.attention_prefill.destroy(device);
        self.attention_decode.destroy(device);
        self.kv_append.destroy(device);
        self.rope_apply.destroy(device);
        self.swiglu_fused.destroy(device);
        self.qkv_proj_fused.destroy(device);
        self.gemm_prefill.destroy(device);
        self.quantize_act_q8.destroy(device);
        self.residual_add_rmsnorm.destroy(device);
        self.embed_lookup.destroy(device);
        self.rmsnorm.destroy(device);
        self.q4_gemv.destroy(device);
    }
}

/// Hardware subgroup capability snapshot queried via `VkPhysicalDeviceSubgroupProperties`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SubgroupCapabilities {
    pub vendor_id: u32,
    pub subgroup_size: u32,
    pub supported_stages_raw: u32,
    pub supported_operations_raw: u32,
    pub quad_operations_in_all_stages: bool,
}

impl SubgroupCapabilities {
    /// Queries subgroup properties for the selected Vulkan 1.3 physical device.
    pub fn query(instance: &ash::Instance, pdev: vk::PhysicalDevice, vendor_id: u32) -> Self {
        let mut subgroup = vk::PhysicalDeviceSubgroupProperties::default();
        let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut subgroup);
        unsafe {
            instance.get_physical_device_properties2(pdev, &mut props2);
        }
        Self {
            vendor_id,
            subgroup_size: subgroup.subgroup_size,
            supported_stages_raw: subgroup.supported_stages.as_raw(),
            supported_operations_raw: subgroup.supported_operations.as_raw(),
            quad_operations_in_all_stages: subgroup.quad_operations_in_all_stages != 0,
        }
    }

    /// Returns true if the device exposes a standard SIMD/wave width supported by Oktin kernels.
    pub fn is_standard_width(&self) -> bool {
        matches!(self.subgroup_size, 8 | 16 | 32 | 64)
    }

    /// Short vendor label for diagnostics (Intel ANV, AMD RADV, NVIDIA, Mesa lavapipe, etc.).
    pub fn vendor_label(&self) -> &'static str {
        match self.vendor_id {
            0x10DE => "nvidia",
            0x1002 => "amd",
            0x8086 => "intel",
            0x5143 => "qualcomm",
            0x10005 => "lavapipe",
            _ => "other",
        }
    }
}

/// `DEVICE_LOCAL` Vulkan buffer arena with automatic `HOST_VISIBLE | HOST_COHERENT` UMA fallback
/// and explicit `vkCmdFillBuffer(0)` support for `ZdrMode::Strict` buffer sanitization.
pub struct DeviceArena {
    pub buffer: vk::Buffer,
    pub memory: vk::DeviceMemory,
    pub size: vk::DeviceSize,
    pub is_device_local: bool,
}

impl DeviceArena {
    /// Allocates a buffer of at least `size_bytes` (aligned up to 16 bytes for `vkCmdFillBuffer`).
    /// Prefers `DEVICE_LOCAL` memory; falls back to `HOST_VISIBLE | HOST_COHERENT` on UMA iGPUs.
    pub fn new(
        device: &ash::Device,
        mem_props: &vk::PhysicalDeviceMemoryProperties,
        size_bytes: u64,
        extra_usage: vk::BufferUsageFlags,
    ) -> Result<Self, VulkanError> {
        let aligned = size_bytes.max(16).div_ceil(4) * 4;
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST
            | extra_usage;
        let bci = vk::BufferCreateInfo::default()
            .size(aligned)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { device.create_buffer(&bci, None) }
            .map_err(|e| VulkanError::DriverError(format!("create_arena_buffer: {e}")))?;
        let req = unsafe { device.get_buffer_memory_requirements(buffer) };

        let find_mem = |flags: vk::MemoryPropertyFlags| {
            (0..mem_props.memory_type_count).find(|&i| {
                (req.memory_type_bits & (1 << i)) != 0
                    && mem_props.memory_types[i as usize]
                        .property_flags
                        .contains(flags)
            })
        };
        let (mem_idx, is_device_local) =
            if let Some(idx) = find_mem(vk::MemoryPropertyFlags::DEVICE_LOCAL) {
                (idx, true)
            } else if let Some(idx) = find_mem(
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            ) {
                (idx, false)
            } else {
                unsafe { device.destroy_buffer(buffer, None) };
                return Err(VulkanError::NoMemoryType);
            };

        let ai = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_idx);
        let memory = match unsafe { device.allocate_memory(&ai, None) } {
            Ok(m) => m,
            Err(e) => {
                unsafe { device.destroy_buffer(buffer, None) };
                return Err(VulkanError::DriverError(format!("alloc_arena_memory: {e}")));
            }
        };
        if let Err(e) = unsafe { device.bind_buffer_memory(buffer, memory, 0) } {
            unsafe {
                device.destroy_buffer(buffer, None);
                device.free_memory(memory, None);
            }
            return Err(VulkanError::DriverError(format!("bind_arena_memory: {e}")));
        }

        Ok(Self {
            buffer,
            memory,
            size: aligned,
            is_device_local,
        })
    }

    /// Records a zero-fill of the entire arena into `cmd_buf` (`ZdrMode::Strict` wipe).
    pub fn cmd_zero_fill(&self, device: &ash::Device, cmd_buf: vk::CommandBuffer) {
        unsafe {
            device.cmd_fill_buffer(cmd_buf, self.buffer, 0, self.size, 0);
        }
    }

    /// Releases the underlying `VkBuffer` and `VkDeviceMemory`.
    pub fn destroy(&mut self, device: &ash::Device) {
        unsafe {
            if self.buffer != vk::Buffer::null() {
                device.destroy_buffer(self.buffer, None);
                self.buffer = vk::Buffer::null();
            }
            if self.memory != vk::DeviceMemory::null() {
                device.free_memory(self.memory, None);
                self.memory = vk::DeviceMemory::null();
            }
        }
        self.size = 0;
    }
}

/// Inserts a full compute-to-compute memory barrier into `cmd_buf`.
#[inline]
pub fn cmd_compute_barrier(device: &ash::Device, cmd_buf: vk::CommandBuffer) {
    let barrier = [vk::MemoryBarrier::default()
        .src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE)
        .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
    unsafe {
        device.cmd_pipeline_barrier(
            cmd_buf,
            vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &barrier,
            &[],
            &[],
        );
    }
}

/// Records a single compute dispatch into an already-begun command buffer using a descriptor set
/// allocated from `desc_pool`.
#[allow(clippy::too_many_arguments)]
pub fn cmd_record_dispatch(
    device: &ash::Device,
    desc_pool: vk::DescriptorPool,
    cmd_buf: vk::CommandBuffer,
    pipe: &CachedPipeline,
    bufs: &[(vk::Buffer, u64)],
    push_consts: &[u8],
    groups_x: u32,
    groups_y: u32,
) -> Result<(), VulkanError> {
    if bufs.len() != pipe.num_bindings as usize {
        return Err(VulkanError::DriverError(format!(
            "binding count mismatch: got {}, expected {}",
            bufs.len(),
            pipe.num_bindings
        )));
    }
    if push_consts.len() != pipe.push_constant_bytes as usize {
        return Err(VulkanError::DriverError(format!(
            "push constant size mismatch: got {} B, expected {} B",
            push_consts.len(),
            pipe.push_constant_bytes
        )));
    }
    unsafe {
        let set_layouts = [pipe.dsl];
        let ds_ai = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(desc_pool)
            .set_layouts(&set_layouts);
        let dset = device
            .allocate_descriptor_sets(&ds_ai)
            .map_err(|e| VulkanError::DriverError(format!("alloc_dset: {e}")))?[0];

        let infos: Vec<vk::DescriptorBufferInfo> = bufs
            .iter()
            .map(|&(b, r)| {
                vk::DescriptorBufferInfo::default()
                    .buffer(b)
                    .offset(0)
                    .range(r)
            })
            .collect();
        let writes: Vec<vk::WriteDescriptorSet<'_>> = infos
            .iter()
            .enumerate()
            .map(|(i, info)| {
                vk::WriteDescriptorSet::default()
                    .dst_set(dset)
                    .dst_binding(i as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(std::slice::from_ref(info))
            })
            .collect();
        device.update_descriptor_sets(&writes, &[]);

        device.cmd_bind_pipeline(cmd_buf, vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
        device.cmd_bind_descriptor_sets(
            cmd_buf,
            vk::PipelineBindPoint::COMPUTE,
            pipe.layout,
            0,
            &[dset],
            &[],
        );
        device.cmd_push_constants(
            cmd_buf,
            pipe.layout,
            vk::ShaderStageFlags::COMPUTE,
            0,
            push_consts,
        );
        device.cmd_dispatch(cmd_buf, groups_x, groups_y, 1);
    }
    Ok(())
}
