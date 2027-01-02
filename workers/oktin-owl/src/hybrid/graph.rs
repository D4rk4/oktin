//! Decoder graphs own no model data. Capture uses a private nonblocking
//! stream; replay, ID/position updates and cache transfers use stream zero.
use super::{Raw, Result, check, ptr};
use oktin_owl::qwen35::GraphKey;

const LIMIT: usize = 12;

unsafe extern "C" {
    fn owl35_loop_begin(stream: Raw, graph: *mut Raw, handle: *mut u64) -> i32;
    fn owl35_loop_step(
        stream: Raw,
        handle: u64,
        input: Raw,
        token: Raw,
        position: Raw,
        more: Raw,
        output: Raw,
    ) -> i32;
    fn owl35_loop_end(stream: Raw, graph: Raw, exec: *mut Raw) -> i32;
    fn oktin_cuda_stream_create_detached(stream: *mut Raw) -> i32;
    fn oktin_cuda_stream_destroy(stream: Raw) -> i32;
    fn oktin_cuda_get_active_stream() -> Raw;
    fn oktin_cuda_set_active_stream(stream: Raw);
    fn oktin_cuda_graph_begin_capture(stream: Raw) -> i32;
    fn oktin_cuda_graph_abort_capture(stream: Raw) -> i32;
    fn oktin_cuda_graph_end_and_instantiate(stream: Raw, graph: *mut Raw, exec: *mut Raw) -> i32;
    fn oktin_cuda_graph_launch(exec: Raw, stream: Raw) -> i32;
    fn oktin_cuda_graph_destroy(graph: Raw, exec: Raw) -> i32;
}

struct Entry {
    key: GraphKey,
    looped: bool,
    graph: Raw,
    exec: Raw,
}

impl Entry {
    fn launch(&self) -> Result<()> {
        // SAFETY: the owner keeps all captured allocations alive and serializes
        // launches with the input uploads and synchronous token download.
        unsafe { check(oktin_cuda_graph_launch(self.exec, ptr::null_mut())) }
    }
}

impl Drop for Entry {
    fn drop(&mut self) {
        unsafe {
            oktin_cuda_graph_destroy(self.graph, self.exec);
        }
    }
}

struct Recording {
    stream: Raw,
    parent: Raw,
    previous: Raw,
    active: bool,
}

impl Drop for Recording {
    fn drop(&mut self) {
        // Always restore the per-thread stream, even on a failed kernel launch.
        unsafe {
            if self.active {
                if self.parent.is_null() {
                    oktin_cuda_graph_abort_capture(self.stream);
                } else {
                    owl35_loop_end(self.stream, self.parent, ptr::null_mut());
                }
            }
            oktin_cuda_set_active_stream(self.previous);
        }
    }
}

#[derive(Default)]
pub(super) struct Graphs {
    stream: Raw,
    entries: Vec<Entry>,
    pub captures: usize,
    pub replays: usize,
}

impl Graphs {
    pub fn run(
        &mut self,
        key: GraphKey,
        repeat: Option<(&super::Scratch, &super::PointLoop)>,
        enqueue: impl FnOnce(Raw) -> Result<()>,
    ) -> Result<()> {
        let looped = repeat.is_some();
        if let Some(i) = self
            .entries
            .iter()
            .position(|g| g.key == key && g.looped == looped)
        {
            let entry = self.entries.remove(i);
            entry.launch()?;
            self.entries.push(entry);
            self.replays += 1;
            return Ok(());
        }
        let mut entry = Entry {
            key,
            looped,
            graph: ptr::null_mut(),
            exec: ptr::null_mut(),
        };
        // SAFETY: no host transfers or allocations are captured. The guard
        // brackets every launch, including DeviceWeight's implicit stream.
        unsafe {
            if self.stream.is_null() {
                check(oktin_cuda_stream_create_detached(&mut self.stream))?;
            }
            let previous = oktin_cuda_get_active_stream();
            let mut handle = 0u64;
            if looped {
                check(owl35_loop_begin(self.stream, &mut entry.graph, &mut handle))?;
            } else {
                check(oktin_cuda_graph_begin_capture(self.stream))?;
            }
            let mut recording = Recording {
                stream: self.stream,
                parent: entry.graph,
                previous,
                active: true,
            };
            oktin_cuda_set_active_stream(self.stream);
            enqueue(self.stream)?;
            if let Some((t, p)) = repeat {
                check(owl35_loop_step(
                    self.stream,
                    handle,
                    t.ids.as_ptr(),
                    t.token.as_ptr(),
                    t.position.as_ptr(),
                    p.more.as_ptr(),
                    p.output.as_ptr(),
                ))?;
            }
            recording.active = false;
            if looped {
                check(owl35_loop_end(self.stream, entry.graph, &mut entry.exec))?;
            } else {
                check(oktin_cuda_graph_end_and_instantiate(
                    self.stream,
                    &mut entry.graph,
                    &mut entry.exec,
                ))?;
            }
        }
        entry.launch()?;
        if self.entries.len() >= LIMIT {
            self.entries.remove(0);
        }
        self.entries.push(entry);
        self.captures += 1;
        Ok(())
    }
}

impl Drop for Graphs {
    fn drop(&mut self) {
        self.entries.clear();
        if !self.stream.is_null() {
            unsafe {
                oktin_cuda_stream_destroy(self.stream);
            }
        }
    }
}
