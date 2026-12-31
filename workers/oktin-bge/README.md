# BGE dense embeddings and cross-encoder reranking

Run one model per process. This standalone Rust service uses the Oktin SafeTensors loader and CUDA kernels in this directory. The regular workspace build is unchanged. The service targets the following two XLM-R large checkpoints.

| Checkpoint | Output | Input tokens per sequence | Sequences per request |
| --- | --- | ---: | ---: |
| BAAI/bge-m3 | 1024-dimensional CLS vector, L2 normalized by default | 8192 | 4 |
| BAAI/bge-reranker-v2-m3 | Cross-encoder relevance score per query and document | 1024 | 32 |

The limits include special tokens. Text truncation defaults to the right. Set `"truncate": false` to reject oversized text inputs. Raw ID arrays must already include the desired special tokens. Each GPU batch fits the token limit in the table. Larger requests are split between sequences without cutting an individual sequence across GPU batches.

## Prepare weights

Supply a trusted local directory for each checkpoint containing the original Hugging Face `config.json`, `tokenizer.json` and a single `model.safetensors` with FP32 weights. Preserve the original tensor names and shapes. For the encoder, keys start with `embeddings.` and `encoder.`. For the classifier, the encoder keys start with `roberta.` and the classification head uses `classifier.dense` and `classifier.out_proj`. If a checkpoint ships in a different format, convert it offline before starting the service. There is no model download or pickle loader in the container.

The architecture check expects 24 layers, 16 heads of width 64, hidden size 1024, GELU, intermediate size 4096 and vocabulary size 250002. The tokenizer reads the checkpoint's Unigram model and pair post-processor directly. The configured architecture selects the task and advertised model ID. Use the corresponding checkpoint for each service.

## Build and run

The build uses Rust 1.101 and CUDA 12.8 with an SM 8.6 target. Tests ran on an RTX A4000. Run the following from the repository root with Docker and NVIDIA Container Toolkit. Set `BGE_DIR` and `RANK_DIR` to absolute paths readable by UID 10001.

```sh
docker build -f workers/oktin-bge/Containerfile -t oktin-bge .
docker run -d --name bge-dense --network host --init --gpus all --read-only --tmpfs /tmp:size=64m \
    --health-cmd "oktin-edge --check --bind 127.0.0.1:8081" -v "$BGE_DIR:/models:ro" oktin-bge --bind 127.0.0.1:8081 --no-auth-loopback
docker run -d --name bge-rank --network host --init --gpus all --read-only --tmpfs /tmp:size=64m \
    --health-cmd "oktin-edge --check --bind 127.0.0.1:8082" -v "$RANK_DIR:/models:ro" oktin-bge --bind 127.0.0.1:8082 --no-auth-loopback
```

Only oktin-edge accepts HTTP. Each container runs a dedicated GPU worker on its own private Unix socket under /tmp/oktin. The example uses Linux host networking and binds loopback only. Non-loopback hosts require a gateway API key. The worker serves one request at a time with a 2 MiB request body limit. Token-level output can be large.

## Try both models

```sh
curl -fsS http://127.0.0.1:8081/health
curl -fsS http://127.0.0.1:8082/health
curl -fsS -H 'Content-Type: application/json' http://127.0.0.1:8081/v1/embeddings \
    -d '{"model":"BAAI/bge-m3","input":["printer setup","東京の天気"],"encoding_format":"float"}'
curl -fsS -H 'Content-Type: application/json' http://127.0.0.1:8082/rerank \
    -d '{"query":"printer setup","texts":["apple pie","install a printer driver"],"return_text":true}'
```

- Embeddings use `input` on `/v1/embeddings` and `inputs` on `/embed` and `/embed_all`. The OpenAI-style response supports float arrays and base64-encoded little-endian float32. The optional `dimensions` parameter takes a prefix before normalization. `/embed_all` returns the last hidden state for every token, including special tokens. `/similarity` accepts `inputs.source_sentence` and `inputs.sentences`.
- `/rerank` with `texts` returns an array ordered by descending logit, with the original index and sigmoid score. Use `raw_scores` for logits. `/v1/rerank` accepts `documents` and an optional `top_n`, and returns a `results` object with `relevance_score`. `/predict` accepts a pair or a batch of pairs in `inputs`.
- Both models support POST `/tokenize` and `/decode`, together with GET `/health`, `/info`, `/v1/models` and `/metrics`. The gateway provides its standard local metrics and per-tenant usage. This subset omits dynamic request batching, sparse embeddings, ColBERT projection and the full TEI metrics surface.

## Execution and validation

The loader converts FP32 tensors to FP16 on the GPU in bounded chunks. Matrix multiplication and reductions accumulate in FP32. Sequence offsets restrict the non-causal attention kernel to the matching keys and values. The encoder reuses work buffers and caches up to eight CUDA graphs keyed by padded row count. The first request for a new shape can include graph capture. The runtime starts from a compiled executable.

Run the CPU contract tests without a GPU or weights.

```sh
cd workers/oktin-bge
cargo test --locked --lib
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
```

For a deployment check, compare token IDs, normalized vector cosine and retrieval order against the original model on the same inputs. Include a short sequence alone and next to a much longer one to check isolation. Compare reranker scores by original document index and distinguish tied reference scores from true ordering changes. Half precision can move near-ties. Measure on your own corpus before changing an existing vector index.
