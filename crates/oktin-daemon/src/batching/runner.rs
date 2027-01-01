use super::*;
use oktin_scheduler::continuous::ContinuousSchedulerConfig;

pub(super) struct Runner<B> {
    pub(super) config: ContinuousSchedulerConfig,
    pub(super) inbox: Arc<Inbox>,
    pub(super) backend: B,
    pub(super) measure: fn(&B) -> [usize; 4],
    pub(super) active: Vec<Job>,
    pub(super) pages: PagedKvAllocator,
}

impl<B: PagedBackend> Runner<B> {
    pub(super) fn update_memory(&self) {
        let values = (self.measure)(&self.backend);
        *self.inbox.memory.lock().unwrap_or_else(|e| e.into_inner()) = values;
    }

    pub(super) fn run(&mut self) {
        while self.wait_for_work() {
            if let Err(e) = self.step() {
                self.shutdown(&e);
                return;
            }
        }
        self.shutdown("model shutting down");
    }

    fn wait_for_work(&self) -> bool {
        let q = self.inbox.queue.lock().unwrap_or_else(|e| e.into_inner());
        let q = self
            .inbox
            .wake
            .wait_while(q, |q| {
                !q.stopped && self.active.is_empty() && q.pending.is_empty() && q.trim.is_empty()
            })
            .unwrap_or_else(|e| e.into_inner());
        !q.stopped
    }

    // Reserve room for each accepted continuation, but materialize only the
    // pages actually written. A decode can never be stranded with a full pool.
    fn admit(&mut self) {
        let mut q = self.inbox.queue.lock().unwrap_or_else(|e| e.into_inner());
        q.pending.retain_mut(|job| {
            if job.cancel.load(Ordering::Acquire) {
                job.finished = Some(End::Cancelled);
                return false;
            }
            true
        });
        let size = self.config.block_size;
        let reserved: usize = self.active.iter().map(|j| j.reservation(size)).sum();
        let mut remaining = self.config.total_kv_blocks - reserved;
        while self.active.len() < self.config.max_num_seqs {
            let Some(job) = q.pending.front() else {
                break;
            };
            let needed = job.reservation(size);
            if needed > remaining {
                break;
            }
            remaining -= needed;
            self.active.push(q.pending.pop_front().unwrap());
        }
        let trims = std::mem::take(&mut q.trim);
        drop(q);
        if !trims.is_empty() {
            let freed = self.backend.trim_paged_scratch();
            self.update_memory();
            for reply in trims {
                let _ = reply.0.set(freed);
            }
        }
        self.inbox
            .running
            .store(self.active.len(), Ordering::Relaxed);
    }

    fn pack(&mut self) -> Result<PagedBatch, String> {
        let mut batch = PagedBatch {
            block_size: self.config.block_size,
            ..Default::default()
        };
        let counts: Vec<_> = self
            .active
            .iter()
            .map(|j| (j.table.total_tokens, j.prompt_len))
            .collect();
        let plan = self.config.plan_packed(&counts);
        for (i, (job, rows)) in self.active.iter_mut().zip(plan).enumerate() {
            let start = job.table.total_tokens;
            let end = start + rows;
            for _ in start..end {
                self.pages.append_token(&mut job.table)?;
            }
            batch.tokens.extend_from_slice(&job.tokens[start..end]);
            batch.positions.extend(start..end);
            batch.seq_indices.extend(std::iter::repeat_n(i, rows));
            batch.block_tables.push(job.table.block_ids.clone());
            if end == job.tokens.len() && rows > 0 {
                batch.logits_rows.push(batch.tokens.len() - 1);
            }
        }
        Ok(batch)
    }

    pub(super) fn step(&mut self) -> Result<(), String> {
        self.retire()?;
        self.admit();
        if self.active.is_empty() {
            return Ok(());
        }
        let mut batch = self.pack()?;
        self.inbox
            .free
            .store(self.pages.free_count(), Ordering::Relaxed);
        self.inbox
            .peak
            .fetch_max(batch.block_tables.len(), Ordering::Relaxed);
        let result = self.backend.forward_batch(&batch);
        oktin_protocol::zeroize_u32(&mut batch.tokens);
        self.sample_rows(&batch, result?)?;
        self.retire()?;
        self.update_memory();
        Ok(())
    }

    fn sample_rows(&mut self, batch: &PagedBatch, mut logits: Vec<Vec<f32>>) -> Result<(), String> {
        let valid = logits.len() == batch.logits_rows.len() && logits.iter().all(|l| !l.is_empty());
        for (i, row) in logits.iter_mut().enumerate() {
            if valid {
                let seq = batch.seq_indices[batch.logits_rows[i]];
                self.active[seq].sample(row);
            }
            oktin_protocol::zeroize_f32(row);
        }
        if !valid {
            return Err("incorrect number or shape of logits rows".into());
        }
        Ok(())
    }

    fn retire(&mut self) -> Result<(), String> {
        for i in (0..self.active.len()).rev() {
            let job = &mut self.active[i];
            if job.cancel.load(Ordering::Acquire) {
                job.finished = Some(End::Cancelled);
            }
            if job.finished.is_none() {
                continue;
            }
            if !job.table.block_ids.is_empty() {
                self.backend
                    .clear_pages(self.config.block_size, &job.table.block_ids)?;
            }
            self.pages.deallocate(&mut job.table, true);
            self.active.remove(i);
        }
        self.inbox
            .running
            .store(self.active.len(), Ordering::Relaxed);
        self.inbox
            .free
            .store(self.pages.free_count(), Ordering::Relaxed);
        Ok(())
    }

    // After any failed device operation do not recycle potentially dirty pages.
    fn shutdown(&mut self, reason: &str) {
        let mut q = self.inbox.queue.lock().unwrap_or_else(|e| e.into_inner());
        q.stopped = true;
        q.trim.clear();
        let pending = std::mem::take(&mut q.pending);
        drop(q);
        for mut job in self.active.drain(..).chain(pending) {
            if !job.table.block_ids.is_empty() {
                let _ = self
                    .backend
                    .clear_pages(self.config.block_size, &job.table.block_ids);
            }
            job.finished = Some(End::Failed(reason.into()));
        }
        self.inbox.running.store(0, Ordering::Relaxed);
        // No jobs own pages after shutdown; the stopped service cannot reuse them.
        self.inbox
            .free
            .store(self.config.total_kv_blocks, Ordering::Relaxed);
    }
}

impl<B> Drop for Runner<B> {
    fn drop(&mut self) {
        // The inbox is also held by the service. An unexpected owner exit
        // must close it and wake queued clients even if run() did not return.
        let mut queue = self.inbox.queue.lock().unwrap_or_else(|e| e.into_inner());
        queue.stopped = true;
        queue.trim.clear();
        queue.pending.clear();
        self.inbox.running.store(0, Ordering::Relaxed);
        self.inbox
            .free
            .store(self.config.total_kv_blocks, Ordering::Relaxed);
    }
}
