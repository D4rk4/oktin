//! Synchronous JSON workers on the normal private Oktin IPC transport.
//! Each connection carries a single Request, zero or more delta events,
//! then a worker.done event with status and token counts.
use crate::{
    IpcError, IpcServer, IpcStream, MAX_IPC_FRAME_BYTES, Request, escape_json, format_delta_into,
    read_bounded_ipc_line,
};
use std::io::{BufReader, Write};
use std::time::Duration;

pub struct Reply {
    status: u16,
    body: Vec<u8>,
    usage: [u64; 3],
}
impl Reply {
    pub fn json(status: u16, body: impl Into<Vec<u8>>) -> Self {
        Self {
            status,
            body: body.into(),
            usage: [0; 3],
        }
    }
    pub fn usage(mut self, prompt: u64, cached: u64, output: u64) -> Self {
        self.usage = [prompt, cached, output];
        self
    }
    pub fn unsupported() -> Self {
        Self::json(404, r#"{"error":"unsupported worker method"}"#)
    }
}

/// Keep the model on the calling thread, including all CUDA operations.
pub fn serve(mut handle: impl FnMut(Request) -> Reply) -> Result<(), IpcError> {
    let path = std::env::var_os("OKTIN_WORKER_SOCKET")
        .ok_or_else(|| IpcError::InvalidJson("OKTIN_WORKER_SOCKET is required".into()))?;
    let server = IpcServer::bind_at(path)?;
    loop {
        let stream = server.accept()?;
        // A disconnected client must not stop subsequent requests.
        let _ = respond(stream, &mut handle);
    }
}

pub fn respond(
    mut stream: IpcStream,
    handle: impl FnOnce(Request) -> Reply,
) -> Result<(), IpcError> {
    let timeout = Some(Duration::from_secs(30));
    stream.set_read_timeout(timeout)?;
    stream.set_write_timeout(timeout)?;
    let Some(line) = read_bounded_ipc_line(&mut BufReader::new(&stream), MAX_IPC_FRAME_BYTES)?
    else {
        return Ok(());
    };
    let req = Request::parse_ndjson_line(&line)?;
    drop(line);
    if req.id.len() > 128 {
        return Err(IpcError::InvalidJson("worker id too long".into()));
    }
    let id = req.id.clone();
    let reply = handle(req);
    let mut body = std::str::from_utf8(&reply.body)
        .map_err(|_| IpcError::InvalidJson("invalid worker output".into()))?;
    let mut frame = Vec::new();
    while !body.is_empty() {
        let n = body.floor_char_boundary(body.len().min(1024 * 1024));
        format_delta_into(&mut frame, &id, &body[..n]);
        stream.write_all(&frame)?;
        stream.write_all(b"\n")?;
        body = &body[n..];
    }
    let [p, c, o] = reply.usage;
    writeln!(
        stream,
        r#"{{"id":"{}","event":"worker.done","status":{},"prompt_tokens":{p},"cached_tokens":{c},"output_tokens":{o}}}"#,
        escape_json(&id),
        reply.status
    )?;
    Ok(())
}
