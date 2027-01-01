use super::*;

#[derive(Default)]
struct Probe {
    seen: Vec<Vec<u32>>,
    cleared: Vec<usize>,
    fail: bool,
    free_during_forward: Option<(Arc<Inbox>, Arc<AtomicUsize>)>,
}
impl PagedBackend for Probe {
    fn prepare_paged(&mut self, _: usize, _: usize) -> Result<(), String> {
        Ok(())
    }
    fn forward_batch(&mut self, batch: &PagedBatch) -> Result<Vec<Vec<f32>>, String> {
        batch.validate(512, 16)?;
        self.seen.push(batch.tokens.clone());
        if let Some((inbox, observed)) = &self.free_during_forward {
            observed.store(inbox.free.load(Ordering::Relaxed), Ordering::Relaxed);
        }
        if self.fail {
            return Err("probe error".into());
        }
        Ok(batch
            .logits_rows
            .iter()
            .map(|&r| {
                let mut logits = vec![-1.; 16];
                logits[(batch.tokens[r] as usize + 1) % 16] = 1.;
                logits
            })
            .collect())
    }
    fn trim_paged_scratch(&mut self) -> usize {
        777
    }
    fn clear_pages(&mut self, _: usize, pages: &[usize]) -> Result<(), String> {
        self.cleared.extend_from_slice(pages);
        Ok(())
    }
}
fn config() -> BatchConfig {
    BatchConfig {
        max_model_len: 12,
        scheduler: oktin_scheduler::continuous::ContinuousSchedulerConfig {
            max_num_seqs: 2,
            max_num_batched_tokens: 3,
            max_queue_depth: 2,
            block_size: 2,
            total_kv_blocks: 12,
        },
    }
}
fn submit(svc: &BatchService, prompt: &[u32], count: usize) -> Stream {
    svc.submit(
        prompt,
        SamplingConfig {
            max_tokens: count,
            ..Default::default()
        },
        None,
        Arc::new(AtomicBool::new(false)),
    )
    .unwrap()
}
fn collect(stream: Stream) -> Vec<u32> {
    let mut out = Vec::new();
    loop {
        match stream.output.recv() {
            Ok(t) => out.push(t),
            Err(End::Done) => return out,
            Err(e) => panic!("unexpected terminal event: {e:?}"),
        }
    }
}
#[test]
fn continuous_refill_mixed_prompt_decode_and_independent_logits() {
    let (service, mut runner) = BatchService::pair(config(), Probe::default()).unwrap();
    let a = submit(&service, &[1, 2], 5);
    runner.step().unwrap();
    let b = submit(&service, &[7, 8, 9], 1);
    let c = submit(&service, &[11], 2);
    runner.step().unwrap();
    assert_eq!(runner.backend.seen[1], [3, 7, 8]);
    runner.step().unwrap();
    assert_eq!(runner.backend.seen[2], [4, 9]);
    runner.step().unwrap();
    assert_eq!(runner.backend.seen[3], [5, 11]);
    runner.step().unwrap();
    assert_eq!(collect(a), [3, 4, 5, 6, 7]);
    assert_eq!(collect(b), [10]);
    assert_eq!(collect(c), [12, 13]);
    assert_eq!(runner.pages.free_count(), 12);
    assert_eq!(runner.backend.cleared.len(), 6);
}
#[test]
fn cancellation_during_prefill_reclaims_pages_and_queue_is_bounded() {
    let (service, mut runner) = BatchService::pair(config(), Probe::default()).unwrap();
    let a = submit(&service, &[1; 8], 4);
    let b = submit(&service, &[2; 4], 3);
    assert_eq!(
        service
            .submit(
                &[1],
                SamplingConfig {
                    max_tokens: 2,
                    ..Default::default()
                },
                None,
                Arc::default()
            )
            .err()
            .unwrap()
            .0,
        "busy"
    );
    runner.step().unwrap();
    a.cancel.store(true, Ordering::Release);
    b.cancel.store(true, Ordering::Release);
    runner.step().unwrap();
    assert_eq!(a.output.recv().unwrap_err(), End::Cancelled);
    assert_eq!(b.output.recv().unwrap_err(), End::Cancelled);
    assert_eq!(runner.pages.free_count(), 12);
    assert_eq!(runner.backend.seen.len(), 1);
}
#[test]
fn context_includes_output_and_prevents_overflow() {
    let (service, _runner) = BatchService::pair(config(), Probe::default()).unwrap();
    for max_tokens in [4, usize::MAX] {
        assert_eq!(
            service
                .submit(
                    &[1; 9],
                    SamplingConfig {
                        max_tokens,
                        ..Default::default()
                    },
                    None,
                    Arc::default()
                )
                .err()
                .unwrap()
                .0,
            "context_length_exceeded"
        );
    }
}

#[test]
fn trim_and_reservations_cannot_invalidate_running_pages() {
    let mut limits = config();
    limits.scheduler.total_kv_blocks = 6;
    let (service, mut runner) = BatchService::pair(limits, Probe::default()).unwrap();
    let a = submit(&service, &[1; 7], 3);
    let b = submit(&service, &[2; 4], 1);
    runner.step().unwrap();
    let ack = service.request_trim();
    runner.step().unwrap();
    assert_eq!(*ack.wait(), 777);
    assert_eq!(runner.active.len(), 1);
    for _ in 0..5 {
        runner.step().unwrap();
    }
    assert_eq!(collect(a), [2, 3, 4]);
    assert_eq!(collect(b), [3]);
    assert_eq!(runner.pages.free_count(), 6);
}

#[test]
fn full_output_channel_cannot_stall_a_peer() {
    let mut cfg = config();
    cfg.max_model_len = 256;
    cfg.scheduler.total_kv_blocks = 256;
    let (service, mut runner) = BatchService::pair(cfg, Probe::default()).unwrap();
    let stalled = submit(&service, &[2], 200);
    for _ in 0..128 {
        runner.step().unwrap();
    }
    let b = submit(&service, &[9], 1);
    runner.step().unwrap();
    assert_eq!(collect(b), [10]);
    assert!(matches!(
        stalled
            .output
            .state
            .lock()
            .unwrap()
            .terminal
            .as_ref()
            .unwrap(),
        End::Failed(_)
    ));
    assert_eq!(runner.pages.free_count(), 256);
}

#[test]
fn failed_kernel_fails_closed_and_notifies_waiting_clients() {
    let mut cfg = config();
    cfg.scheduler.max_num_seqs = 1;
    let (service, mut runner) = BatchService::pair(
        cfg,
        Probe {
            fail: true,
            ..Probe::default()
        },
    )
    .unwrap();
    let a = submit(&service, &[1], 1);
    let b = submit(&service, &[2], 1);
    runner.run();
    for stream in [a, b] {
        assert_eq!(
            stream.output.recv().unwrap_err(),
            End::Failed("probe error".into())
        );
    }
    assert_eq!(runner.backend.cleared.len(), 1);
    assert!(
        service
            .submit(
                &[1],
                SamplingConfig {
                    max_tokens: 1,
                    ..Default::default()
                },
                None,
                Arc::default()
            )
            .is_err()
    );
}

#[test]
fn independent_rng_matches_solo_and_eos_is_not_emitted() {
    fn sample(service: &BatchService, seed: u64) -> Stream {
        service
            .submit(
                &[1, 2],
                SamplingConfig {
                    max_tokens: 9,
                    temperature: 2.0,
                    seed,
                    ..Default::default()
                },
                None,
                Arc::default(),
            )
            .unwrap()
    }
    let (service, mut runner) = BatchService::pair(config(), Probe::default()).unwrap();
    let a = sample(&service, 42);
    let b = sample(&service, 41);
    for _ in 0..11 {
        runner.step().unwrap();
    }
    let expected = collect(a);
    assert_ne!(expected, collect(b));
    let solo = sample(&service, 42);
    for _ in 0..9 {
        runner.step().unwrap();
    }
    assert_eq!(expected, collect(solo));
    let eos = service
        .submit(
            &[6],
            SamplingConfig {
                max_tokens: 4,
                ..Default::default()
            },
            Some(7),
            Arc::default(),
        )
        .unwrap();
    runner.step().unwrap();
    assert!(collect(eos).is_empty());
}

#[test]
fn occupancy_is_published_before_forward_and_cleared_on_shutdown() {
    let (service, mut runner) = BatchService::pair(config(), Probe::default()).unwrap();
    let observed = Arc::new(AtomicUsize::new(usize::MAX));
    runner.backend.free_during_forward = Some((Arc::clone(&service.inbox), Arc::clone(&observed)));
    let _stream = submit(&service, &[1; 8], 4);
    runner.step().unwrap();
    assert!(
        observed.load(Ordering::Relaxed) < 12,
        "newly allocated pages must be visible during forward"
    );
    assert!(oktin_ipc::extract_json_f64(&service.metrics(), "occupied_kv_blocks").unwrap() > 0.0);
    runner.backend.fail = true;
    runner.run();
    let metrics = service.metrics();
    assert_eq!(oktin_ipc::extract_json_f64(&metrics, "running"), Some(0.0));
    assert_eq!(
        oktin_ipc::extract_json_f64(&metrics, "occupied_kv_blocks"),
        Some(0.0)
    );
}

#[test]
fn metrics_report_live_queue_and_physically_occupied_pages() {
    let (service, mut runner) = BatchService::pair(config(), Probe::default()).unwrap();
    let _a = submit(&service, &[1; 8], 4);
    let _b = submit(&service, &[2; 8], 4);
    runner.step().unwrap();
    let _c = submit(&service, &[3], 1);
    let json = service.metrics();
    assert_eq!(oktin_ipc::extract_json_f64(&json, "running"), Some(2.0));
    assert_eq!(oktin_ipc::extract_json_f64(&json, "waiting"), Some(1.0));
    let occupied = oktin_ipc::extract_json_f64(&json, "occupied_kv_blocks").unwrap();
    let free = oktin_ipc::extract_json_f64(&json, "free_kv_blocks").unwrap();
    assert!(occupied > 0.0);
    assert_eq!(occupied + free, 12.0);
}

#[test]
fn owner_wakes_when_idle_for_trim_and_new_requests() {
    let service = BatchService::start(config(), Probe::default(), |_| [10, 20, 30, 40]).unwrap();

    assert_eq!(*service.request_trim().wait(), 777);
    assert_eq!(service.memory(), [10, 20, 30, 40]);
    let response = submit(&service, &[4], 2);
    assert_eq!(collect(response), [5, 6]);
    assert!(service.metrics().contains("\"peak_batch_sequences\":1"));
}

#[test]
fn cancelled_waiter_does_not_consume_a_slot() {
    let (service, mut runner) = BatchService::pair(config(), Probe::default()).unwrap();
    let waiting = submit(&service, &[8], 2);
    waiting.cancel.store(true, Ordering::Release);
    let b = submit(&service, &[1], 1);
    runner.step().unwrap();
    assert_eq!(waiting.output.recv().unwrap_err(), End::Cancelled);
    assert_eq!(collect(b), [2]);
    assert_eq!(runner.backend.seen, vec![vec![1]]);
}

#[test]
#[cfg(unix)]
fn stream_frames_match_the_request_id_and_terminal_status() {
    use std::io::Read;
    let state = crate::DaemonState::new(oktin_hw::HardwareProfile::detect(), None, "probe".into());
    assert!(state.start_batching(config()).is_err());
    let (service, mut runner) = BatchService::pair(config(), Probe::default()).unwrap();
    let emit = |stream: Stream| {
        let (mut client, server) = oktin_ipc::IpcStream::pair().unwrap();
        let writer = Arc::new(Mutex::new(server));
        stream.emit(
            &state,
            &writer,
            "demo",
            crate::StreamEmitter::new(None),
            1,
            std::time::Instant::now(),
        );
        drop(writer);
        let mut lines = String::new();
        client.read_to_string(&mut lines).unwrap();
        assert!(
            lines
                .lines()
                .all(|l| oktin_ipc::extract_json_string(l, "id").as_deref() == Some("demo"))
        );
        assert!(
            lines
                .lines()
                .next()
                .unwrap()
                .contains("\"stage\":\"admitted\"")
        );
        lines
    };
    let a = submit(&service, &[1], 1);
    let b = submit(&service, &[3], 1);
    b.cancel.store(true, Ordering::Release);
    runner.step().unwrap();
    let done = emit(a);
    assert!(done.contains("\"event\":\"delta\""));
    assert!(done.contains("\"output_tokens\":1"));
    assert!(emit(b).contains("\"event\":\"cancelled\""));
    let c = submit(&service, &[4], 1);
    runner.backend.fail = true;
    runner.run();
    assert!(emit(c).contains("inference_failed"));
}

#[test]
fn sixteen_ragged_prompts_and_decode_use_two_packed_steps() {
    let limits = BatchOptions::parse(
        &[
            "--max-num-seqs=16".to_string(),
            "--max-model-len=32".to_string(),
        ],
        None,
    )
    .unwrap()
    .resolve(32)
    .unwrap();
    let (service, mut runner) = BatchService::pair(limits, Probe::default()).unwrap();
    let requests: Vec<_> = (0..16)
        .map(|id| submit(&service, &vec![id; id as usize + 1], 2))
        .collect();
    runner.step().unwrap();
    assert_eq!(runner.backend.seen.len(), 1);
    assert_eq!(runner.backend.seen[0].len(), 136);
    runner.step().unwrap();
    assert_eq!(runner.backend.seen.len(), 2);
    assert_eq!(runner.backend.seen[1].len(), 16);
    for (id, stream) in requests.into_iter().enumerate() {
        let next = (id as u32 + 1) % 16;
        assert_eq!(collect(stream), [next, (next + 1) % 16]);
    }
    assert_eq!(runner.pages.free_count(), 32);
}

#[test]
fn losing_the_owner_rejects_new_work_and_flushes_waiters() {
    let (service, runner) = BatchService::pair(config(), Probe::default()).unwrap();
    let pending = submit(&service, &[1, 2], 2);
    let trim = service.request_trim();
    drop(runner);
    assert_eq!(trim.get(), Some(&0));
    assert!(matches!(pending.output.recv(), Err(End::Failed(_))));
    assert!(
        service
            .submit(
                &[1],
                SamplingConfig {
                    max_tokens: 1,
                    ..Default::default()
                },
                None,
                Arc::default()
            )
            .is_err()
    );
}
