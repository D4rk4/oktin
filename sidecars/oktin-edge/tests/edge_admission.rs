use oktin_edge::{CommercialGateway, EdgeServer};
use oktin_ipc::{
    IpcServer, IpcStream, Method, Request, TokenUsage, format_delta, format_done, format_error,
    format_pong, format_progress,
};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;
use std::sync::{
    Arc, Barrier, Mutex,
    atomic::{AtomicUsize, Ordering},
    mpsc,
};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

fn start_edge<F>(handler: F) -> (SocketAddr, PathBuf)
where
    F: Fn(Request, &mut IpcStream) + Send + Sync + 'static,
{
    static NEXT_SOCKET: AtomicUsize = AtomicUsize::new(0);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let seq = NEXT_SOCKET.fetch_add(1, Ordering::Relaxed);
    let sock = std::env::temp_dir().join(format!(
        "oktin-edge-admission-{}-{nanos}-{seq}.sock",
        std::process::id()
    ));
    let server = IpcServer::bind_at(&sock).unwrap();
    let handler = Arc::new(handler);
    thread::spawn(move || {
        while let Ok(mut stream) = server.accept() {
            let handler = Arc::clone(&handler);
            thread::spawn(move || {
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut line = String::new();
                while reader.read_line(&mut line).unwrap_or(0) > 0 {
                    let req = Request::parse_ndjson_line(&line).unwrap();
                    handler(req, &mut stream);
                    let _ = stream.flush();
                    line.clear();
                }
            });
        }
    });
    let mut gw = CommercialGateway::new(&sock);
    gw.set_loopback_no_auth(true);
    let edge = EdgeServer::bind("127.0.0.1:0".parse().unwrap(), Arc::new(gw)).unwrap();
    let addr = edge.local_addr().unwrap();
    thread::spawn(move || {
        let _ = edge.serve();
    });
    (addr, sock)
}

fn open_post(addr: SocketAddr, path: &str, body: &str) -> TcpStream {
    let mut stream = TcpStream::connect(addr).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(4)))
        .unwrap();
    write!(stream, "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
    stream
}

fn post(addr: SocketAddr, path: &str, body: &str) -> String {
    let mut stream = open_post(addr, path, body);
    let mut response = String::new();
    stream.read_to_string(&mut response).unwrap();
    response
}

fn request_body(path: &str, stream: bool) -> String {
    match path {
        "/v1/messages" | "/v1/chat/completions" => format!(
            r#"{{"model":"test","stream":{stream},"messages":[{{"role":"user","content":"hello"}}]}}"#
        ),
        "/v1/completions" => format!(r#"{{"model":"test","stream":{stream},"prompt":"hello"}}"#),
        "/v1/responses" => format!(r#"{{"model":"test","stream":{stream},"input":"hello"}}"#),
        _ => unreachable!(),
    }
}

fn usage() -> TokenUsage {
    TokenUsage {
        prompt_tokens: 3,
        cached_tokens: 0,
        output_tokens: 1,
        ttft_ms: 1,
    }
}

#[test]
fn admission_errors_return_http_status_for_all_inference_routes() {
    for (code, status) in [
        ("context_length_exceeded", 400),
        ("duplicate_request", 400),
        ("busy", 503),
        ("engine_failure", 502),
    ] {
        let (addr, sock) = start_edge(move |req, stream| {
            let frame = if req.method == Method::InferStream {
                format_error(&req.id, code, "admission \"rejected\"")
            } else {
                format_pong(&req.id)
            };
            writeln!(stream, "{frame}").unwrap();
        });
        for path in [
            "/v1/chat/completions",
            "/v1/messages",
            "/v1/completions",
            "/v1/responses",
        ] {
            for streaming in [false, true] {
                let resp = post(addr, path, &request_body(path, streaming));
                assert!(
                    resp.starts_with(&format!("HTTP/1.1 {status} ")),
                    "{path} stream={streaming}: {resp}"
                );
                assert!(resp.contains(code), "missing daemon code: {resp}");
                assert!(
                    resp.contains("admission \\\"rejected\\\""),
                    "missing escaped message: {resp}"
                );
                assert!(
                    !resp.contains("text/event-stream"),
                    "rejection sent as SSE: {resp}"
                );
            }
        }
        let _ = std::fs::remove_file(sock);
    }
}

#[test]
fn admitted_and_legacy_first_delta_are_delivered_on_all_routes() {
    for admitted in [false, true] {
        let (addr, sock) = start_edge(move |req, stream| {
            if req.method == Method::InferStream {
                if admitted {
                    writeln!(
                        stream,
                        "{}",
                        format_progress(&req.id, "admitted", 0, "accepted")
                    )
                    .unwrap();
                }
                writeln!(stream, "{}", format_delta(&req.id, "hello-result")).unwrap();
                writeln!(stream, "{}", format_done(&req.id, usage())).unwrap();
            } else {
                writeln!(stream, "{}", format_pong(&req.id)).unwrap();
            }
        });
        for path in [
            "/v1/chat/completions",
            "/v1/messages",
            "/v1/completions",
            "/v1/responses",
        ] {
            for streaming in [false, true] {
                let resp = post(addr, path, &request_body(path, streaming));
                assert!(
                    resp.starts_with("HTTP/1.1 200 OK"),
                    "{path} admitted={admitted}: {resp}"
                );
                assert!(resp.contains("hello-result"), "missing first delta: {resp}");
                if streaming && matches!(path, "/v1/chat/completions" | "/v1/messages") {
                    assert!(resp.contains("text/event-stream"), "{resp}");
                }
            }
        }
        let _ = std::fs::remove_file(sock);
    }
}

#[test]
fn streaming_admission_flushes_headers_and_disconnect_sends_targeted_cancel() {
    for (path, admitted) in [
        ("/v1/chat/completions", false),
        ("/v1/chat/completions", true),
        ("/v1/messages", false),
        ("/v1/messages", true),
    ] {
        let (infer_tx, infer_rx) = mpsc::channel();
        let (cancel_tx, cancel_rx) = mpsc::channel();
        let (addr, sock) = start_edge(move |req, stream| match req.method {
            Method::InferStream => {
                if admitted {
                    writeln!(
                        stream,
                        "{}",
                        format_progress(&req.id, "admitted", 0, "accepted")
                    )
                    .unwrap();
                    stream.flush().unwrap();
                }
                infer_tx.send(req.id).unwrap();
            }
            Method::InferCancel => {
                cancel_tx.send(req.target_id.unwrap()).unwrap();
            }
            _ => {
                writeln!(stream, "{}", format_pong(&req.id)).unwrap();
            }
        });
        let stream = open_post(addr, path, &request_body(path, true));
        let infer_id = infer_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        if admitted {
            let mut reader = BufReader::new(stream);
            let mut status = String::new();
            reader.read_line(&mut status).unwrap();
            assert!(status.starts_with("HTTP/1.1 200 OK"), "{status}");
            drop(reader);
        } else {
            drop(stream);
        }
        let cancelled = cancel_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("client disconnect must cancel the submitted inference");
        assert_eq!(cancelled, infer_id);
        let _ = std::fs::remove_file(sock);
    }
}

#[test]
fn disconnect_before_registration_retries_cancel_after_admission() {
    let (infer_tx, infer_rx) = mpsc::channel();
    let (cancel_tx, cancel_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let release_rx = Mutex::new(release_rx);
    let (addr, sock) = start_edge(move |req, stream| match req.method {
        Method::InferStream => {
            infer_tx.send(req.id.clone()).unwrap();
            release_rx
                .lock()
                .unwrap()
                .recv_timeout(Duration::from_secs(3))
                .unwrap();
            writeln!(
                stream,
                "{}",
                format_progress(&req.id, "admitted", 0, "accepted")
            )
            .unwrap();
        }
        Method::InferCancel => {
            let _ = cancel_tx.send(req.target_id.unwrap());
        }
        _ => {
            writeln!(stream, "{}", format_pong(&req.id)).unwrap();
        }
    });
    let stream = open_post(
        addr,
        "/v1/chat/completions",
        &request_body("/v1/chat/completions", true),
    );
    let infer_id = infer_rx.recv_timeout(Duration::from_secs(2)).unwrap();
    drop(stream);
    assert_eq!(
        cancel_rx.recv_timeout(Duration::from_secs(2)).unwrap(),
        infer_id
    );
    release_tx.send(()).unwrap();
    assert_eq!(
        cancel_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("retry cancellation after registration"),
        infer_id
    );
    let _ = std::fs::remove_file(sock);
}

#[test]
fn rejected_sampling_config_never_starts_inference() {
    let inference_count = Arc::new(AtomicUsize::new(0));
    let (addr, sock) = start_edge({
        let inference_count = Arc::clone(&inference_count);
        move |req, stream| match req.method {
            Method::SessionConfig => {
                writeln!(
                    stream,
                    "{}",
                    format_error(&req.id, "invalid_config", "bad sampling config")
                )
                .unwrap();
            }
            Method::InferStream => {
                inference_count.fetch_add(1, Ordering::SeqCst);
            }
            _ => {
                writeln!(stream, "{}", format_pong(&req.id)).unwrap();
            }
        }
    });
    for path in [
        "/v1/chat/completions",
        "/v1/messages",
        "/v1/completions",
        "/v1/responses",
    ] {
        let resp = post(addr, path, &request_body(path, true));
        assert!(
            resp.starts_with("HTTP/1.1 502 ") && resp.contains("invalid_config"),
            "{resp}"
        );
    }
    assert_eq!(inference_count.load(Ordering::SeqCst), 0);
    let _ = std::fs::remove_file(sock);
}

#[test]
fn omitted_max_tokens_uses_daemon_default_and_explicit_limit_is_forwarded() {
    let (configs_tx, configs_rx) = mpsc::channel();
    let (addr, sock) = start_edge(move |req, stream| match req.method {
        Method::SessionConfig => {
            configs_tx.send(req.prompt.unwrap()).unwrap();
            writeln!(stream, "{}", format_pong(&req.id)).unwrap();
        }
        Method::InferStream => {
            writeln!(
                stream,
                "{}",
                format_progress(&req.id, "admitted", 0, "accepted")
            )
            .unwrap();
            writeln!(stream, "{}", format_delta(&req.id, "hello-result")).unwrap();
            writeln!(stream, "{}", format_done(&req.id, usage())).unwrap();
        }
        _ => {
            writeln!(stream, "{}", format_pong(&req.id)).unwrap();
        }
    });
    for path in [
        "/v1/chat/completions",
        "/v1/messages",
        "/v1/completions",
        "/v1/responses",
    ] {
        let body = request_body(path, false);
        assert!(post(addr, path, &body).starts_with("HTTP/1.1 200 "));
        let config = configs_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        assert!(
            !config.contains("max_tokens="),
            "omitted max_tokens became explicit: {config}"
        );
        let explicit = body.replacen('{', "{\"max_tokens\":7,", 1);
        assert!(post(addr, path, &explicit).starts_with("HTTP/1.1 200 "));
        let config = configs_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        assert!(
            config.contains("max_tokens=7"),
            "explicit max_tokens was dropped: {config}"
        );
    }
    let _ = std::fs::remove_file(sock);
}

#[test]
fn error_after_admission_is_reported_in_the_response() {
    let (addr, sock) = start_edge(move |req, stream| {
        if req.method == Method::InferStream {
            writeln!(
                stream,
                "{}",
                format_progress(&req.id, "admitted", 0, "accepted")
            )
            .unwrap();
            writeln!(
                stream,
                "{}",
                format_error(&req.id, "engine_failure", "generation failed")
            )
            .unwrap();
        } else {
            writeln!(stream, "{}", format_pong(&req.id)).unwrap();
        }
    });
    for path in [
        "/v1/chat/completions",
        "/v1/messages",
        "/v1/completions",
        "/v1/responses",
    ] {
        for streaming in [false, true] {
            let resp = post(addr, path, &request_body(path, streaming));
            let is_sse = streaming && matches!(path, "/v1/chat/completions" | "/v1/messages");
            let status = if is_sse { 200 } else { 502 };
            assert!(
                resp.starts_with(&format!("HTTP/1.1 {status} "))
                    && resp.contains("generation failed"),
                "{resp}"
            );
        }
    }
    let _ = std::fs::remove_file(sock);
}

#[test]
fn concurrent_requests_keep_unique_ids_and_targeted_sampling() {
    let barrier = Arc::new(Barrier::new(2));
    let configs = Arc::new(Mutex::new(HashMap::<String, String>::new()));
    let observed = Arc::new(Mutex::new(Vec::new()));
    let (addr, sock) = start_edge({
        let barrier = Arc::clone(&barrier);
        let configs = Arc::clone(&configs);
        let observed = Arc::clone(&observed);
        move |req, stream| match req.method {
            Method::SessionConfig => {
                configs
                    .lock()
                    .unwrap()
                    .insert(req.target_id.unwrap(), req.prompt.unwrap());
                writeln!(stream, "{}", format_pong(&req.id)).unwrap();
            }
            Method::InferStream => {
                barrier.wait();
                let cfg = configs
                    .lock()
                    .unwrap()
                    .remove(&req.id)
                    .expect("sampling must target this request ID");
                observed
                    .lock()
                    .unwrap()
                    .push((req.id.clone(), cfg, req.prompt.clone().unwrap()));
                writeln!(
                    stream,
                    "{}",
                    format_progress(&req.id, "admitted", 0, "accepted")
                )
                .unwrap();
                writeln!(
                    stream,
                    "{}",
                    format_delta(&req.id, req.prompt.as_deref().unwrap())
                )
                .unwrap();
                writeln!(stream, "{}", format_done(&req.id, usage())).unwrap();
            }
            _ => {
                writeln!(stream, "{}", format_pong(&req.id)).unwrap();
            }
        }
    });
    let threads: Vec<_> = [("first", 7), ("second", 11)].into_iter().map(|(prompt, max_tokens)| thread::spawn(move || {
        let body = format!(r#"{{"model":"test","max_tokens":{max_tokens},"messages":[{{"role":"user","content":"{prompt}"}}]}}"#);
        let resp = post(addr, "/v1/chat/completions", &body);
        assert!(resp.starts_with("HTTP/1.1 200 OK") && resp.contains(prompt), "{resp}");
    })).collect();
    for thread in threads {
        thread.join().unwrap();
    }
    let records = observed.lock().unwrap();
    assert_eq!(records.len(), 2);
    assert_ne!(records[0].0, records[1].0);
    for (_, config, prompt) in records.iter() {
        let expected = if prompt.contains("first") {
            "max_tokens=7"
        } else {
            "max_tokens=11"
        };
        assert!(config.contains(expected), "{prompt}: {config}");
    }
    let _ = std::fs::remove_file(sock);
}
