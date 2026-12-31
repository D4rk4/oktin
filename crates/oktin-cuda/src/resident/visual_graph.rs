use super::{VisualGraphKey, ffi::*, graphs::CaptureAbortGuard};
use crate::CudaError;
use std::ffi::c_void;

struct Entry {
    key: VisualGraphKey,
    graph: *mut c_void,
    exec: *mut c_void,
}

impl Drop for Entry {
    fn drop(&mut self) {
        // No host buffer is captured. Device allocations belong to this engine.
        unsafe {
            oktin_cuda_graph_destroy(self.graph, self.exec);
        }
    }
}

#[derive(Default)]
pub(super) struct VisualGraphs {
    entries: Vec<Entry>,
    pub(super) captures: usize,
    pub(super) hits: usize,
}
impl VisualGraphs {
    pub(super) fn clear(&mut self) {
        self.entries.clear()
    }

    pub(super) fn begin(
        &mut self,
        key: Option<VisualGraphKey>,
        stream: *mut c_void,
    ) -> Result<Launch, CudaError> {
        let Some(key) = key else {
            return Ok(Launch::Direct);
        };
        if let Some(i) = self.entries.iter().position(|e| e.key == key) {
            let entry = self.entries.remove(i);
            let rc = unsafe { oktin_cuda_graph_launch(entry.exec, stream) };
            if rc != 0 {
                return Err(CudaError::KernelError(rc));
            }
            self.entries.push(entry);
            self.hits += 1;
            return Ok(Launch::Replayed);
        }
        let rc = unsafe { oktin_cuda_graph_begin_capture(stream) };
        if rc != 0 {
            return Err(CudaError::KernelError(rc));
        }
        Ok(Launch::Recording(key, CaptureAbortGuard::new(stream)))
    }

    pub(super) fn finish(&mut self, launch: Launch, stream: *mut c_void) -> Result<(), CudaError> {
        let Launch::Recording(key, mut guard) = launch else {
            return Ok(());
        };
        let mut graph = std::ptr::null_mut();
        let mut exec = std::ptr::null_mut();
        guard.disarm();
        let rc = unsafe { oktin_cuda_graph_end_and_instantiate(stream, &mut graph, &mut exec) };
        if rc != 0 {
            return Err(CudaError::KernelError(rc));
        }
        let entry = Entry { key, graph, exec };
        let rc = unsafe { oktin_cuda_graph_launch(exec, stream) };
        if rc != 0 {
            return Err(CudaError::KernelError(rc));
        }
        if self.entries.len() >= 8 {
            self.entries.remove(0);
        }
        self.entries.push(entry);
        self.captures += 1;
        Ok(())
    }
}
pub(super) enum Launch {
    Direct,
    Recording(VisualGraphKey, CaptureAbortGuard),
    Replayed,
}
