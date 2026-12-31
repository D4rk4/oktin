use super::*;
use base64::{Engine, engine::general_purpose::STANDARD};
use oktin_edge::{CommercialGateway, EdgeServer};
use oktin_ipc::IpcServer;
use std::{sync::Arc, thread};

fn gateway(name: &str) -> Result<(String, IpcServer)> {
    let path = std::env::temp_dir().join(format!("oktin-{name}-{}.sock", std::process::id()));
    let ipc = IpcServer::bind_at(&path)?;
    let mut gw = CommercialGateway::new(&path);
    gw.set_loopback_no_auth(true);
    gw.set_worker(true);
    let server = EdgeServer::bind("127.0.0.1:0".parse()?, Arc::new(gw))?;
    let url = format!("http://{}", server.local_addr()?);
    thread::spawn(move || server.serve().unwrap());
    Ok((url, ipc))
}

#[test]
fn http_validates_the_frame_and_rejects_an_incomplete_answer() -> Result<()> {
    let (vision, mock) = gateway("vision")?;
    let (point, frontend) = gateway("point")?;
    let url = format!("{point}/v1/point");
    let agent: Agent = Agent::config_builder()
        .proxy(None)
        .timeout_global(Some(Duration::from_secs(5)))
        .http_status_as_error(false)
        .build()
        .into();
    let backend = Backend {
        agent: agent.clone(),
        url: vision,
        model: "local-vision".into(),
    };
    let mut image = Vec::new();
    png::Encoder::new(&mut image, 32, 32)
        .write_header()?
        .write_image_data(&[0; 32 * 32])?;
    let body = serde_json::to_vec(&json!({"target":"Save","png":STANDARD.encode(&image)}))?;
    let upstream = thread::spawn(move || -> Result<()> {
        worker::respond(mock.accept()?, |req| {
            assert_eq!(req.method, Method::Ping);
            Response::json(200, r#"{"status":"ok"}"#)
        })?;
        for why in ["stop", "length"] {
            worker::respond(mock.accept()?, |req| {
                assert_eq!(req.method, Method::InferStream);
                let payload: Value = serde_json::from_str(req.prompt.as_deref().unwrap()).unwrap();
                assert_eq!(payload["model"], "local-vision");
                assert_eq!(payload["temperature"], 0);
                let data = &payload["messages"][0]["content"][0]["image_url"]["url"];
                assert_eq!(
                    data,
                    &format!("data:image/png;base64,{}", STANDARD.encode(&image))
                );
                Response::json(200,json!({"choices":[{"finish_reason":why,"message":{"content":r#"{"point_2d":[500,250]}"#}}],"timings":{"cache_n":15}}).to_string())
            })?;
        }
        Ok(())
    });
    let worker = thread::spawn(move || -> Result<()> {
        for _ in 0..4 {
            worker::respond(frontend.accept()?, |req| handle(req, &backend))?;
        }
        Ok(())
    });
    assert_eq!(agent.get(format!("{point}/health")).call()?.status(), 200);
    for (payload, expected) in [(&b"{}"[..], 400), (&body, 200), (&body, 502)] {
        let mut r = agent
            .post(&url)
            .header("Content-Type", "application/json")
            .send(payload)?;
        assert_eq!(r.status(), expected);
        assert_eq!(r.headers()["Cache-Control"], "no-store");
        let value: Value = serde_json::from_slice(&r.body_mut().read_to_vec()?)?;
        if expected == 200 {
            assert_eq!(value["xy"], json!([16., 8.]));
            assert_eq!(value["requires_review"], true);
            assert_eq!(value["cache_n"], 15);
        } else {
            assert!(value["error"].is_string());
            assert!(value.get("xy").is_none());
        }
    }
    upstream.join().unwrap()?;
    worker.join().unwrap()?;
    Ok(())
}
