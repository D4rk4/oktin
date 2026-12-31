use oktin_bge::{H, Kind, Result, batches};
use oktin_loader::{AdviceHint, ModelFormatLoader, SafeTensorsLoader, TensorDtype};
use std::{ffi::c_void, path::Path, ptr::NonNull};
unsafe extern "C" {
    fn bge_create(handle: *mut *mut c_void, rank: i32) -> i32;
    fn bge_upload(handle: *mut c_void, index: i32, bytes: *const u8, size: usize) -> i32;
    fn bge_destroy(handle: *mut c_void);
    fn bge_infer(
        handle: *mut c_void,
        ids: *const u32,
        lengths: *const i32,
        batch: i32,
        all: i32,
        out: *mut f32,
    ) -> i32;
}

pub struct Encoder {
    handle: NonNull<c_void>,
    kind: Kind,
}
impl Drop for Encoder {
    fn drop(&mut self) {
        // SAFETY: the single worker owns this handle, including on partial loads.
        unsafe { bge_destroy(self.handle.as_ptr()) }
    }
}

fn check(rc: i32) -> Result<()> {
    if rc != 0 {
        return Err(format!("CUDA encoder error {rc}").into());
    }
    Ok(())
}
impl Encoder {
    pub fn load(root: &Path, kind: Kind) -> Result<Self> {
        let loader = SafeTensorsLoader::open(root.join("model.safetensors"))?;
        let weights = kind.weights();
        let mut raw = std::ptr::null_mut();
        // SAFETY: create initializes raw only upon success.
        check(unsafe { bge_create(&mut raw, i32::from(kind == Kind::Rank)) })?;
        let model = Self {
            handle: NonNull::new(raw).ok_or("missing encoder")?,
            kind,
        };
        for (i, (key, shape)) in weights.iter().enumerate() {
            let entry = loader
                .tensor_entries()
                .iter()
                .find(|t| t.name == *key)
                .ok_or_else(|| format!("missing {key}"))?;
            if entry.dtype != TensorDtype::F32 || &entry.shape != shape {
                return Err(format!("expected F32 {key} with shape {shape:?}").into());
            }
            let bytes = loader.weights_slice(key)?;
            // SAFETY: an immutable validated byte slice remains mapped through the synchronous upload.
            check(unsafe { bge_upload(raw, i as i32, bytes.as_ptr(), bytes.len()) })?;
            let _ = loader.advise_tensor(key, AdviceHint::DontNeed);
        }
        Ok(model)
    }
    pub fn run(&mut self, inputs: &[Vec<u32>], all: bool) -> Result<Vec<f32>> {
        if inputs.is_empty() || inputs.len() > self.kind.limit() || (all && self.kind == Kind::Rank)
        {
            return Err("invalid batch".into());
        }
        let lens: Vec<_> = inputs.iter().map(Vec::len).collect();
        let stride = if self.kind == Kind::Embed { H } else { 1 };
        let mut out = Vec::new();
        for span in batches(&lens, self.kind.length())? {
            let lengths: Vec<_> = lens[span.clone()].iter().map(|&n| n as i32).collect();
            let ids: Vec<u32> = inputs[span].iter().flatten().copied().collect();
            let start = out.len();
            let rows = if all { ids.len() } else { lengths.len() };
            out.resize(start + rows * stride, 0.);
            // SAFETY: lengths partition ids. Output is exactly one row per sequence
            // or per token for embed_all. The stream is joined before returning.
            check(unsafe {
                bge_infer(
                    self.handle.as_ptr(),
                    ids.as_ptr(),
                    lengths.as_ptr(),
                    lengths.len() as i32,
                    i32::from(all),
                    out[start..].as_mut_ptr(),
                )
            })?;
        }
        if out.iter().any(|v| !v.is_finite()) {
            return Err("non-finite encoder output".into());
        }
        Ok(out)
    }
}
