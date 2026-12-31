use oktin_ipc::{
    Method, Request,
    worker::{self, Reply as Response},
};
use owl_point::{Job, Reply, Result};
use serde_json::{Value, json};
use std::{env, time::Duration};
use ureq::Agent;
struct Backend {
    agent: Agent,
    url: String,
    model: String,
}
impl Backend {
    fn new() -> Result<Self> {
        let url = env::var("OWL_BACKEND").unwrap_or_else(|_| "http://127.0.0.1:8080".into());
        if !url.starts_with("http://") {
            return Err("expected a local HTTP backend".into());
        }
        let config = Agent::config_builder()
            .proxy(None)
            .max_redirects(0)
            .timeout_global(Some(Duration::from_secs(45)))
            .build();
        Ok(Self {
            agent: config.into(),
            url: url.trim_end_matches('/').into(),
            model: env::var("OWL_MODEL").unwrap_or_else(|_| "gui-owl-1.5-8b".into()),
        })
    }
    fn health(&self) -> Result<bool> {
        let mut r = self
            .agent
            .get(format!("{}/health", self.url))
            .config()
            .timeout_global(Some(Duration::from_secs(2)))
            .build()
            .call()?;
        let json: Value =
            serde_json::from_slice(&r.body_mut().with_config().limit(16384).read_to_vec()?)?;
        Ok(r.status().is_success() && json["status"] == "ok")
    }
    fn ask(&self, png: &str, prompt: &str, grammar: &str, limit: u32) -> Result<Reply> {
        let body = json!({"model":self.model,"temperature":0,"max_tokens":limit,"cache_prompt":true,"grammar":grammar,
 "messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":format!("data:image/png;base64,{png}")}},{"type":"text","text":prompt}]}]});
        let mut r = self
            .agent
            .post(format!("{}/v1/chat/completions", self.url))
            .header("Content-Type", "application/json")
            .send(serde_json::to_vec(&body)?)?;
        if !r.status().is_success() {
            return Err("backend failure".into());
        }
        let response: Value = serde_json::from_slice(
            &r.body_mut()
                .with_config()
                .limit(1024 * 1024)
                .read_to_vec()?,
        )?;
        let choice = &response["choices"][0];
        if choice["finish_reason"] != "stop" {
            return Err("incomplete response".into());
        }
        Ok((
            choice["message"]["content"]
                .as_str()
                .ok_or("missing answer")?
                .into(),
            response["timings"]["cache_n"].as_u64(),
        ))
    }
}
fn handle(request: Request, backend: &Backend) -> Response {
    match request.method {
        Method::Ping => {
            if backend.health().unwrap_or(false) {
                Response::json(
                    200,
                    r#"{"status":"ok","service":"oktin-edge","engine":"owl-point"}"#,
                )
            } else {
                Response::json(503, r#"{"status":"unavailable"}"#)
            }
        }
        Method::Point => {
            let Ok(job) = Job::parse(request.prompt.as_deref().unwrap_or_default().as_bytes())
            else {
                return Response::json(400, r#"{"error":"invalid screenshot, target or plan"}"#);
            };
            match job.propose(|s, g, n| backend.ask(&job.png, s, g, n)) {
                Ok(value) => Response::json(200, value.to_string()),
                Err(_) => Response::json(502, r#"{"error":"invalid backend response"}"#),
            }
        }
        _ => Response::unsupported(),
    }
}
fn main() -> Result<()> {
    let backend = Backend::new()?;
    worker::serve(|request| handle(request, &backend))?;
    Ok(())
}

#[cfg(test)]
mod http_tests;
