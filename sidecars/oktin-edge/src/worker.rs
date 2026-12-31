//! Dedicated worker dispatch. The ordinary daemon's text and streaming routes
//! remain unchanged. Preserve complete JSON for images and paired text inputs.
use super::*;

fn route(verb: &str, path: &str) -> Option<Method> {
    Some(match (verb, path) {
        ("GET", "/health" | "/healthz" | "/ping") => Method::Ping,
        ("GET", "/info") => Method::parse("info"),
        ("GET", "/v1/models") => Method::ModelsList,
        ("POST", "/v1/point") => Method::Point,
        ("POST", "/v1/chat/completions") => Method::InferStream,
        ("POST", "/v1/embeddings") => Method::Embed,
        ("POST", "/embed") => Method::parse("embed.dense"),
        ("POST", "/embed_all") => Method::parse("embed.all"),
        ("POST", "/similarity") => Method::parse("similarity"),
        ("POST", "/predict") => Method::parse("predict"),
        ("POST", "/tokenize") => Method::Tokenize,
        ("POST", "/decode" | "/detokenize") => Method::Detokenize,
        ("POST", "/rerank") => Method::Rerank,
        ("POST", "/v1/rerank") => Method::parse("rerank.documents"),
        _ => return None,
    })
}

struct Output {
    status: u16,
    body: String,
    usage: (u64, u64, u64),
}
fn exchange(gw: &CommercialGateway, req: &Request) -> Result<Output, oktin_ipc::IpcError> {
    use oktin_ipc::IpcError;
    let invalid = || IpcError::InvalidJson("invalid worker reply".into());
    let mut ipc = IpcClient::connect_at(gw.oktin_socket())?;
    ipc.send_request(req)?;
    let mut body = String::new();
    let limit = if req.method.as_str() == "embed.all" {
        512 * 1024 * 1024
    } else {
        oktin_ipc::MAX_IPC_FRAME_BYTES
    };
    for _ in 0..=512 {
        let line = ipc.read_line()?.ok_or_else(invalid)?;
        if extract_json_string(&line, "id").as_deref() != Some(&req.id) {
            return Err(invalid());
        }
        match extract_json_string(&line, "event").as_deref() {
            Some("delta") => {
                let delta = extract_json_string(&line, "text").ok_or_else(invalid)?;
                if delta.len() > limit - body.len() {
                    return Err(invalid());
                }
                body.push_str(&delta)
            }
            Some("worker.done") if !body.is_empty() => {
                let status = parse_u64_field(&line, "status")
                    .filter(|x| (200..=599).contains(x))
                    .ok_or_else(invalid)? as u16;
                return Ok(Output {
                    status,
                    body,
                    usage: parse_done_usage(&line),
                });
            }
            _ => return Err(invalid()),
        }
    }
    Err(invalid())
}

fn send(stream: &mut TcpStream, result: Output, start: Instant) -> io::Result<()> {
    let status = result.status;
    let text = match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        413 => "Payload Too Large",
        415 => "Unsupported Media Type",
        424 => "Failed Dependency",
        429 => "Too Many Requests",
        502 => "Bad Gateway",
        503 => "Service Unavailable",
        _ => "Worker Response",
    };
    let ms = start.elapsed().as_millis();
    write!(
        stream,
        "HTTP/1.1 {status} {text}\r\nContent-Type: application/json\r\nCache-Control: no-store\r\nContent-Length: {}\r\nx-compute-tokens: {}\r\nx-total-time: {ms}\r\nConnection: close\r\n\r\n",
        result.body.len(),
        result.usage.0
    )?;
    stream.write_all(result.body.as_bytes())
}

pub(super) struct Input<'a> {
    pub verb: &'a str,
    pub path: &'a str,
    pub length: usize,
    pub json: bool,
}
impl Input<'_> {
    pub(super) fn dispatch(
        self,
        stream: &mut TcpStream,
        reader: &mut impl Read,
        gw: &CommercialGateway,
        tenant: Option<&TenantProfile>,
    ) -> io::Result<()> {
        let start = Instant::now();
        let Some(method) = route(self.verb, self.path) else {
            return write_http_response(
                stream,
                404,
                "Not Found",
                "application/json",
                br#"{"error":"unsupported worker route"}"#,
            );
        };
        let limit = match method {
            Method::Point | Method::InferStream => MAX_BODY_BYTES,
            _ => 2 * 1024 * 1024,
        };
        if self.length > limit {
            return write_http_response(
                stream,
                413,
                "Payload Too Large",
                "application/json",
                br#"{"error":"request too large"}"#,
            );
        }
        if method == Method::Point && !self.json {
            return write_http_response(
                stream,
                415,
                "Unsupported Media Type",
                "application/json",
                br#"{"error":"expected application/json"}"#,
            );
        }
        // Avoid queueing a stale frame while another proposal is in flight.
        let _slot = if method == Method::Point {
            let Ok(slot) = gw.point_slot.try_lock() else {
                return write_http_response(
                    stream,
                    429,
                    "Too Many Requests",
                    "application/json",
                    br#"{"error":"busy"}"#,
                );
            };
            Some(slot)
        } else {
            None
        };
        let prompt = if self.verb == "POST" {
            let mut buf = ZeroizeBuf::new(self.length);
            reader.read_exact(&mut buf)?;
            let Ok(s) = std::str::from_utf8(&buf) else {
                return write_http_response(
                    stream,
                    400,
                    "Bad Request",
                    "application/json",
                    br#"{"error":"invalid UTF-8"}"#,
                );
            };
            Some(s.to_owned())
        } else {
            None
        };
        let req = Request {
            id: next_req_id("worker"),
            method,
            model: None,
            prompt,
            system: tenant.map(|t| t.tenant_id.clone()),
            target_id: None,
        };
        let Ok(result) = exchange(gw, &req) else {
            let code = if tenant.is_none() { 503 } else { 502 };
            return write_http_response(
                stream,
                code,
                if code == 503 {
                    "Service Unavailable"
                } else {
                    "Bad Gateway"
                },
                "application/json",
                br#"{"error":"worker unavailable"}"#,
            );
        };
        if let Some(t) = tenant
            && result.status == 200
            && self.verb == "POST"
        {
            let (p, c, o) = result.usage;
            gw.record_tokens(t, p, c, o);
        }
        send(stream, result, start)
    }
}
