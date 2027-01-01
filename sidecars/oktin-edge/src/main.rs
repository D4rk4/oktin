use oktin_edge::{CommercialGateway, DEFAULT_MAX_ACTIVE_CONNECTIONS, EdgeServer, TenantProfile};
use oktin_ipc::default_socket_path;
use oktin_protocol::{LogLevel, SpeculativeMode, oktin_log};
use std::env;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::process;
use std::sync::Arc;

fn print_usage() {
    println!(
        "Oktin Edge v{} — Commercial IaaS API Gateway Sidecar\n\n\
         USAGE:\n\
           oktin-edge [--bind <ip:port>] [--socket <path>] [--worker | --worker-bin <program>] [--speculative <mode>] [--model-alias <alias=target>] [--key <token:tenant_id:rps:price>] [--max-connections <N>] [--no-auth-loopback]\n\n\
         OPTIONS:\n\
           --bind              HTTP listen address (default: 127.0.0.1:8080)\n\
           --socket            Path to Oktin Unix Domain Socket (default: $XDG_RUNTIME_DIR/oktin/oktin.sock)\n\
           --worker            Serve a dedicated JSON worker using --socket (including POST /v1/point)\n\
           --worker-bin        Start the worker executable and pass --socket via OKTIN_WORKER_SOCKET\n\
           --speculative       Set OKTIN_SPECULATIVE for --worker-bin (off | ngram | draft | mtp | dflash2)\n\
           --check             Check the health of the local listener at --bind and exit\n\
           --model-alias       Map a public name to a daemon model ID (alias=target, repeatable)\n\
           --key               Register API key in format 'TOKEN:TENANT_ID:RPS:PRICE_PER_1M'\n\
                               Example: --key sk-demo-123:tenant-demo:20:1.50\n\
           --max-connections   Maximum concurrent active HTTP connections (default: {})\n\
           --no-auth-loopback  Allow unauthenticated requests from 127.0.0.1 / ::1 (ideal for OpenCode)\n",
        env!("CARGO_PKG_VERSION"),
        DEFAULT_MAX_ACTIVE_CONNECTIONS
    );
}

fn parse_flag(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

fn worker_command(
    args: &[String],
    bin: Option<&str>,
    socket: &std::path::Path,
    env: Option<&str>,
) -> Result<Option<process::Command>, &'static str> {
    let mode = SpeculativeMode::resolve(
        args,
        bin.and(env),
        &[
            "--bind",
            "--socket",
            "--worker-bin",
            "--model-alias",
            "--key",
            "--max-connections",
        ],
    )?;
    let Some(bin) = bin else {
        return if mode.is_some() {
            Err("--speculative requires --worker-bin to start a new worker")
        } else {
            Ok(None)
        };
    };
    let mut cmd = process::Command::new(bin);
    cmd.env("OKTIN_WORKER_SOCKET", socket);
    if let Some(mode) = mode {
        cmd.env(SpeculativeMode::ENV, mode.as_str())
            .env_remove("OKTIN_SPECULATIVE_NGRAM");
    }
    Ok(Some(cmd))
}

fn configure_aliases(
    gateway: &mut CommercialGateway,
    args: &[String],
    worker: bool,
) -> Result<(), &'static str> {
    for (i, flag) in args.iter().enumerate() {
        if flag != "--model-alias" {
            continue;
        }
        if worker {
            return Err("requires daemon mode");
        }
        let (alias, target) = args
            .get(i + 1)
            .and_then(|s| s.split_once('='))
            .ok_or("expected alias=target")?;
        gateway.register_model_alias(alias, target)?;
    }
    Ok(())
}

fn check(addr: SocketAddr) -> std::io::Result<()> {
    use std::io::{Read, Write};
    let timeout = std::time::Duration::from_secs(4);
    let mut local = addr;
    local.set_ip(if addr.is_ipv4() {
        std::net::Ipv4Addr::LOCALHOST.into()
    } else {
        std::net::Ipv6Addr::LOCALHOST.into()
    });
    let mut s = std::net::TcpStream::connect_timeout(&local, timeout)?;
    s.set_read_timeout(Some(timeout))?;
    s.write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")?;
    let mut r = String::new();
    s.take(4096).read_to_string(&mut r)?;
    if r.starts_with("HTTP/1.1 200 ") {
        Ok(())
    } else {
        Err(std::io::Error::other("service unavailable"))
    }
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args
        .iter()
        .any(|a| a == "--help" || a == "-h" || a == "help")
    {
        print_usage();
        return;
    }

    let bind_str = parse_flag(&args, "--bind").unwrap_or_else(|| "127.0.0.1:8080".to_string());
    let socket_path = parse_flag(&args, "--socket")
        .map(PathBuf::from)
        .unwrap_or_else(default_socket_path);
    let max_connections = match parse_flag(&args, "--max-connections") {
        Some(raw) => match raw.parse::<usize>() {
            Ok(n) if n > 0 => n,
            _ => {
                oktin_log!(
                    LogLevel::Error,
                    "oktin-edge",
                    "invalid_max_connections",
                    "Invalid --max-connections value '{raw}': must be a positive integer"
                );
                process::exit(1);
            }
        },
        None => DEFAULT_MAX_ACTIVE_CONNECTIONS,
    };

    let bind_addr: SocketAddr = match bind_str.parse() {
        Ok(addr) => addr,
        Err(err) => {
            oktin_log!(
                LogLevel::Error,
                "oktin-edge",
                "invalid_bind_addr",
                "Invalid bind address '{bind_str}': {err}"
            );
            process::exit(1);
        }
    };

    if args.iter().any(|a| a == "--check") {
        process::exit(i32::from(check(bind_addr).is_err()));
    }
    let worker_bin = parse_flag(&args, "--worker-bin");
    let worker = worker_bin.is_some() || args.iter().any(|a| a == "--worker");
    if (args.iter().any(|a| a == "--worker-bin") && worker_bin.is_none())
        || (worker && parse_flag(&args, "--socket").is_none())
    {
        eprintln!(
            "Specify --socket <private-worker-socket> and either --worker or --worker-bin <program>"
        );
        process::exit(1)
    }
    let worker_cmd = worker_command(
        &args,
        worker_bin.as_deref(),
        &socket_path,
        env::var(SpeculativeMode::ENV).ok().as_deref(),
    )
    .unwrap_or_else(|message| {
        eprintln!("{message}");
        process::exit(1)
    });
    let mut gateway = CommercialGateway::new(&socket_path);
    gateway.set_worker(worker);
    if let Err(message) = configure_aliases(&mut gateway, &args, worker) {
        eprintln!("Invalid --model-alias argument ({message})");
        process::exit(1);
    }
    let no_auth_loopback = args.iter().any(|a| a == "--no-auth-loopback");
    if no_auth_loopback {
        gateway.set_loopback_no_auth(true);
        println!(
            "Loopback no-auth mode enabled (127.0.0.1 / ::1 requests accepted without Bearer key)"
        );
    }

    // Register API keys from --key arguments
    let mut key_count = 0;
    for (i, arg) in args.iter().enumerate() {
        if arg == "--key"
            && let Some(spec) = args.get(i + 1)
        {
            let parts: Vec<&str> = spec.split(':').collect();
            if parts.len() == 4 {
                let key = parts[0];
                let tenant_id = parts[1].to_string();
                let rps: f64 = parts[2].parse().unwrap_or(10.0);
                let price: f64 = parts[3].parse().unwrap_or(2.0);
                gateway.register_key(
                    key,
                    TenantProfile {
                        tenant_id,
                        rps_limit: rps,
                        price_per_1m_tokens: price,
                    },
                );
                key_count += 1;
            }
        }
    }

    if key_count == 0 && !no_auth_loopback {
        oktin_log!(
            LogLevel::Error,
            "oktin-edge",
            "missing_auth_config",
            "No API keys configured. Pass --key <token:tenant_id:rps:price> or --no-auth-loopback for local-only access."
        );
        process::exit(1);
    }

    let edge_server = match EdgeServer::bind(bind_addr, Arc::new(gateway)) {
        Ok(s) => s.with_max_connections(max_connections),
        Err(err) => {
            oktin_log!(
                LogLevel::Error,
                "oktin-edge",
                "bind_failed",
                "Failed to bind HTTP server on {bind_addr}: {err}"
            );
            process::exit(1);
        }
    };

    if let Some(mut cmd) = worker_cmd {
        if socket_path.exists() {
            eprintln!("Refusing to replace an existing worker socket");
            process::exit(1);
        }
        let mut child = cmd.spawn().unwrap_or_else(|e| {
            eprintln!("Cannot start worker: {e}");
            process::exit(1)
        });
        std::thread::spawn(move || {
            let _ = child.wait();
            eprintln!("Worker exited, stopping gateway");
            process::exit(1);
        });
    }
    println!("Oktin Edge sidecar running on http://{bind_addr}");
    println!("Connecting to Oktin UDS: {}", socket_path.display());
    println!("Endpoints available:");
    println!("  GET  /health (and /healthz)");
    if worker {
        println!("  JSON routes depend on worker capabilities, including POST /v1/point");
    } else {
        println!("  GET  /v1/models");
        println!("  POST /v1/trim");
        println!("  POST /v1/chat/completions (JSON or SSE stream)");
    }
    println!("  GET  /v1/metering");

    if let Err(err) = edge_server.serve() {
        oktin_log!(
            LogLevel::Error,
            "oktin-edge",
            "server_stopped",
            "Edge server stopped: {err}"
        );
        process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speculative_mode_is_forwarded_only_to_workers_we_start() {
        let socket = std::path::Path::new("worker.sock");
        let args = ["--speculative", "off"].map(String::from);
        assert!(worker_command(&args, None, socket, None).is_err());
        assert!(
            worker_command(&[], None, socket, Some("mtp"))
                .unwrap()
                .is_none()
        );
        assert!(worker_command(&[], Some("worker"), socket, Some("bad")).is_err());
        for (flags, inherited, expected) in [
            (&args[..], Some("mtp"), Some("off")),
            (&[][..], Some("dflash2"), Some("dflash2")),
            (&[][..], None, None),
        ] {
            let cmd = worker_command(flags, Some("worker"), socket, inherited)
                .unwrap()
                .unwrap();
            let setting = |key: &str| {
                cmd.get_envs()
                    .find(|(k, _)| *k == key)
                    .and_then(|(_, v)| v)
                    .and_then(|s| s.to_str())
            };
            assert_eq!(setting("OKTIN_WORKER_SOCKET"), Some("worker.sock"));
            assert_eq!(setting("OKTIN_SPECULATIVE"), expected);
            if expected.is_some() {
                assert!(
                    cmd.get_envs()
                        .any(|(k, v)| k == "OKTIN_SPECULATIVE_NGRAM" && v.is_none())
                );
            }
        }
    }

    #[test]
    fn aliases_require_daemon_mode_and_explicit_targets() {
        let mut gw = CommercialGateway::new("unused");
        let args = [
            "--model-alias",
            "org/name=local",
            "--model-alias",
            "legacy=local",
        ]
        .map(String::from);
        assert!(configure_aliases(&mut gw, &args, true).is_err());
        assert!(configure_aliases(&mut gw, &args[..1], false).is_err());
        assert!(
            configure_aliases(&mut gw, &["--model-alias".into(), "bad".into()], false).is_err()
        );
        configure_aliases(&mut gw, &args, false).unwrap();
        assert!(gw.register_model_alias("org/name", "other").is_err());
        assert!(gw.register_model_alias("legacy", "other").is_err());
    }
}
