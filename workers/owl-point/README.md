# owl-point

A standalone CPU service for proposing a point on a screenshot. It sends a PNG and a short prompt to a configured local vision server. It returns coordinates for review and has no mouse, keyboard, browser or desktop driver.

## Run locally

Use Rust 1.101 or newer and a running local HTTP vision backend. The backend must support GET /health with a JSON status of ok and non-streaming POST /v1/chat/completions with an inline PNG. Point responses must be a JSON object with exactly one point_2d field holding a pair of integers from 0 to 1000, or null. The backend is responsible for image inference. The service validates its response.

Run from the repository root with a local vision backend available on 127.0.0.1:8080.

```sh
cargo build --release --locked -p oktin-edge
cargo build --release --locked --manifest-path workers/owl-point/Cargo.toml
OWL_BACKEND=http://127.0.0.1:8080 target/release/oktin-edge --bind 127.0.0.1:8081 --no-auth-loopback \
  --socket /tmp/oktin-point/point.sock --worker-bin workers/owl-point/target/release/owl-point
```

Only `oktin-edge` accepts HTTP. It starts the CPU worker on the private Unix socket specified by `--socket`. The worker sends screenshots to the trusted `OWL_BACKEND` URL without a /v1 suffix. `OWL_MODEL` selects the backend model. Keep the listener private and consider the backend's caching and retention policy.

## Use a container

This Linux example shares the host network for loopback access. The only listener is 127.0.0.1:8081. The Unix socket is private to the container.

```sh
docker build -f workers/owl-point/Containerfile -t owl-point .
docker run --rm --init --network host --read-only --tmpfs /tmp:size=64m \
  -e OWL_BACKEND=http://127.0.0.1:8080 owl-point
```

## Request a proposal

```sh
printf '{"png":"%s","target":"Save button","verify":true}' "$(base64 <screen.png | tr -d '\n')" |
  curl -fsS -H 'Content-Type: application/json' --data-binary @- http://127.0.0.1:8081/v1/point
```

Supply one target selector with the base64 PNG.

| Fields | Meaning |
| --- | --- |
| target | A named element on the current screen |
| control, row | Locate a control and an independent row label, combining the control column and label row |
| steps, confirmed | Select the next item after an exact confirmed prefix of an explicit ordered list |

The response includes point_2d, pixel coordinates xy, image dimensions, elapsed ms, cache_n when supplied by the backend, and requires_review=true. With verify=true an additional visibility question can reject a proposed point. A null result means no proposal. A valid coordinate or positive visibility answer is no guarantee of presence.

For checkboxes a unique nearby square can refine the point. In a repeated two-column form, a target ending in “value” that lands in the gap requires a second label lookup. The service can return raw_point_2d and refinement for inspection. These are geometric heuristics. Review them on your own layouts, especially dark themes and dense tables.

GET /health checks the backend. The service accepts a single active request, a maximum 16 MiB JSON body, and a single non-animated PNG up to 16,777,216 pixels. Busy requests receive 429. Invalid inputs receive 400, invalid backend responses 502.

## Tests

```sh
cd workers/owl-point
cargo test --locked
cargo clippy --locked --all-targets -- -D warnings
```

Fixtures are synthetic. Tests require no running model. This optional example is isolated from the Rust workspace and distributed under the accompanying MIT license.
