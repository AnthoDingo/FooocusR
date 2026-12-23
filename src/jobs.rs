//! Generation job queue.
//!
//! A bounded FIFO of pending jobs consumed by `max_concurrent_jobs` workers.
//! Each generation runs on a blocking thread (`spawn_blocking`). Finished jobs
//! are kept in memory for `job_ttl_secs` (and at most `max_finished_jobs`).
//! The generation itself is abstracted behind [`Generator`] so the queue can be
//! tested without model weights.

use crate::api::{GenerationResponse, ImageData};
use crate::core::config::Config;
use crate::pipeline::{Cancelled, DiffusionPipeline, GenerationParams};
use base64::Engine as _;
use serde::Serialize;
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::{watch, Notify};

/// A validated generation request (all defaults resolved except steps/cfg/scheduler,
/// which the pipeline resolves from its config).
#[derive(Debug, Clone, Default)]
pub struct GenerationJob {
    pub prompt: String,
    pub negative_prompt: String,
    pub steps: Option<u32>,
    pub cfg: Option<f32>,
    pub width: u32,
    pub height: u32,
    /// Seed of the first image; image i uses `base_seed + i`.
    pub base_seed: u64,
    pub n: u32,
    pub scheduler: Option<String>,
    /// Styles appliqués (pour les métadonnées PNG).
    pub styles: Vec<String>,
}

/// Progress callback: `(done, total)` ; returns `false` to request cancellation.
pub type Progress<'a> = &'a (dyn Fn(usize, usize) -> bool + Sync);

/// Runs a job synchronously (called on a blocking thread).
pub trait Generator: Send + Sync + 'static {
    fn generate(&self, job: &GenerationJob, progress: Progress<'_>) -> anyhow::Result<GenerationResponse>;
}

/// Pipelines chargés (un par appareil) ; chaque génération en emprunte un.
pub struct PipelinePool {
    pipelines: Vec<Arc<DiffusionPipeline>>,
    free: Mutex<Vec<usize>>,
    available: Condvar,
}

impl PipelinePool {
    pub fn new(pipelines: Vec<Arc<DiffusionPipeline>>) -> Self {
        assert!(!pipelines.is_empty(), "au moins un pipeline");
        // Ordre inverse : `pop` rend d'abord le premier appareil.
        let free = (0..pipelines.len()).rev().collect();
        Self { pipelines, free: Mutex::new(free), available: Condvar::new() }
    }

    pub fn len(&self) -> usize {
        self.pipelines.len()
    }

    pub fn first(&self) -> &Arc<DiffusionPipeline> {
        &self.pipelines[0]
    }

    /// Un pipeline libre tout de suite, sans attendre.
    fn try_checkout(&self) -> Option<PoolGuard<'_>> {
        let i = self.free.lock().unwrap().pop()?;
        Some(PoolGuard { pool: self, index: i })
    }

    /// Attend un pipeline libre ; `None` si `cancelled()` devient vrai entre-temps.
    fn checkout(&self, cancelled: &dyn Fn() -> bool) -> Option<PoolGuard<'_>> {
        let mut free = self.free.lock().unwrap();
        loop {
            if cancelled() {
                return None;
            }
            if let Some(i) = free.pop() {
                return Some(PoolGuard { pool: self, index: i });
            }
            free = self.available.wait_timeout(free, Duration::from_millis(200)).unwrap().0;
        }
    }
}

struct PoolGuard<'a> {
    pool: &'a PipelinePool,
    index: usize,
}

impl PoolGuard<'_> {
    fn pipeline(&self) -> &DiffusionPipeline {
        &self.pool.pipelines[self.index]
    }
}

impl Drop for PoolGuard<'_> {
    fn drop(&mut self) {
        self.pool.free.lock().unwrap().push(self.index);
        self.pool.available.notify_one();
    }
}

/// Generator backed by the real diffusion pipelines: the `n` images of a job
/// are spread over the free devices and generated in parallel.
pub struct PipelineGenerator(pub Arc<PipelinePool>);

impl PipelineGenerator {
    fn one_image(
        &self,
        p: &DiffusionPipeline,
        helper: Option<&DiffusionPipeline>,
        job: &GenerationJob,
        i: usize,
        cb: &dyn Fn(usize, usize) -> bool,
    ) -> anyhow::Result<ImageData> {
        let params = GenerationParams {
            prompt: job.prompt.clone(),
            negative_prompt: job.negative_prompt.clone(),
            steps: job.steps,
            cfg: job.cfg,
            width: Some(job.width),
            height: Some(job.height),
            seed: Some(job.base_seed.wrapping_add(i as u64)),
            scheduler: job.scheduler.clone(),
        };
        let (image, seed) = p.generate_with_helper(&params, cb, helper)?;
        let conf = &p.config;
        let meta = crate::storage::ImageMetadata {
            prompt: job.prompt.clone(),
            negative_prompt: job.negative_prompt.clone(),
            styles: job.styles.clone(),
            seed,
            steps: job.steps.unwrap_or(conf.default_steps).max(1),
            cfg: job.cfg.unwrap_or(conf.default_cfg_scale),
            scheduler: job.scheduler.clone().unwrap_or_else(|| conf.scheduler.clone()),
            width: job.width,
            height: job.height,
            sd_version: conf.sd_version.clone(),
        };
        let png = crate::utils::tensor_to_png_with_metadata(&image, &meta.to_pairs())?;
        let mut file = None;
        if conf.save_outputs {
            // Un échec d'écriture ne fait pas échouer la génération.
            match crate::storage::save_png(&conf.output_dir, seed, &png) {
                Ok(path) => {
                    log::info!("Saved {}", path.display());
                    file = crate::storage::relative_name(&conf.output_dir, &path);
                }
                Err(e) => log::error!("Could not save image to {:?}: {:#}", conf.output_dir, e),
            }
        }
        Ok(ImageData {
            b64_json: base64::engine::general_purpose::STANDARD.encode(png),
            revised_prompt: Some(job.prompt.clone()),
            seed,
            file,
        })
    }
}

impl Generator for PipelineGenerator {
    fn generate(&self, job: &GenerationJob, progress: Progress<'_>) -> anyhow::Result<GenerationResponse> {
        let n = job.n.max(1) as usize;
        // Avancement global : somme des étapes de chaque image.
        let steps: Mutex<Vec<(usize, usize)>> = Mutex::new(vec![(0, 1); n]);
        let cancelled = AtomicBool::new(false);
        let report = |i: Option<usize>, step: usize, total: usize| -> bool {
            let (done, all) = {
                let mut v = steps.lock().unwrap();
                if let Some(i) = i {
                    v[i] = (step, total.max(1));
                }
                let per = v.iter().map(|x| x.1).max().unwrap_or(1);
                (v.iter().map(|x| x.0).sum::<usize>(), per * n)
            };
            let keep = progress(done, all) && !cancelled.load(Ordering::SeqCst);
            if !keep {
                cancelled.store(true, Ordering::SeqCst);
            }
            keep
        };
        let next = AtomicUsize::new(0);
        let results: Mutex<Vec<Option<anyhow::Result<ImageData>>>> = Mutex::new((0..n).map(|_| None).collect());
        let workers = n.min(self.0.len());
        std::thread::scope(|scope| {
            for _ in 0..workers {
                scope.spawn(|| {
                    // Relit l'état d'annulation du job sans changer l'avancement.
                    let is_cancelled = || !report(None, 0, 0);
                    let Some(guard) = self.0.checkout(&is_cancelled) else { return };
                    // Moins d'images que de GPU : un GPU libre aide (passe négative du CFG).
                    let helper = if n < self.0.len() { self.0.try_checkout() } else { None };
                    loop {
                        let i = next.fetch_add(1, Ordering::SeqCst);
                        if i >= n || cancelled.load(Ordering::SeqCst) {
                            break;
                        }
                        let cb = |step: usize, total: usize| report(Some(i), step, total);
                        let r = self.one_image(guard.pipeline(), helper.as_ref().map(|h| h.pipeline()), job, i, &cb);
                        if r.is_err() {
                            cancelled.store(true, Ordering::SeqCst);
                        }
                        results.lock().unwrap()[i] = Some(r);
                    }
                });
            }
        });
        let mut data = Vec::with_capacity(n);
        let mut first_err = None;
        for r in results.into_inner().unwrap() {
            match r {
                Some(Ok(img)) => data.push(img),
                // Préfère une vraie erreur à l'annulation qu'elle a provoquée chez les autres.
                Some(Err(e)) => {
                    if first_err.as_ref().map_or(true, |f: &anyhow::Error| f.is::<Cancelled>()) {
                        first_err = Some(e);
                    }
                }
                None => {}
            }
        }
        if let Some(e) = first_err {
            return Err(e);
        }
        if data.len() < n {
            return Err(Cancelled.into());
        }
        Ok(GenerationResponse { data, created: unix_now() })
    }
}

fn unix_now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum JobStatus {
    Queued,
    Running,
    Succeeded,
    Failed,
    Cancelled,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct JobProgress {
    pub step: usize,
    pub total: usize,
}

/// Public view of a job (JSON body of `GET /v1/jobs/{id}`).
#[derive(Clone, Serialize)]
pub struct JobView {
    pub id: String,
    pub status: JobStatus,
    /// 1-based position in the queue (queued jobs only).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub position: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub progress: Option<JobProgress>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result: Option<GenerationResponse>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// Unix timestamps (seconds).
    pub created_at: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finished_at: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SubmitError {
    QueueFull { capacity: usize },
}

impl std::fmt::Display for SubmitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::QueueFull { capacity } => write!(
                f,
                "Job queue is full ({} jobs waiting); retry later",
                capacity
            ),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CancelError {
    NotFound,
    /// The job already succeeded or failed.
    AlreadyFinished(JobStatus),
}

struct JobRecord {
    job: Option<GenerationJob>,
    status: JobStatus,
    progress: Option<JobProgress>,
    result: Option<GenerationResponse>,
    error: Option<String>,
    created_at: u64,
    finished_at: Option<u64>,
    finished_instant: Option<Instant>,
    cancel: Arc<AtomicBool>,
    done: watch::Sender<bool>,
    /// Steps already counted in the metrics.
    counted_steps: usize,
    /// Running jobs: end of the time already counted in the metrics.
    counted_until: Option<Instant>,
}

/// Cumulative counters since startup (`GET /metrics`).
#[derive(Debug, Clone, Default)]
pub struct JobMetrics {
    pub succeeded: u64,
    pub failed: u64,
    pub cancelled: u64,
    /// Submissions refused because the queue was full.
    pub rejected: u64,
    pub images: u64,
    pub steps: u64,
    pub generation_seconds: f64,
}

impl JobMetrics {
    /// Counts the time elapsed since the last call, and the steps completed since then.
    fn advance(&mut self, r: &mut JobRecord, step: usize) {
        // Images generated in parallel may report out of order: never count backwards.
        self.steps += step.saturating_sub(r.counted_steps) as u64;
        r.counted_steps = r.counted_steps.max(step);
        if let Some(t) = r.counted_until.as_mut() {
            let now = Instant::now();
            self.generation_seconds += now.duration_since(*t).as_secs_f64();
            *t = now;
        }
    }
}

#[derive(Default)]
struct Inner {
    metrics: JobMetrics,
    jobs: HashMap<String, JobRecord>,
    pending: VecDeque<String>,
    /// Finished job ids, oldest first.
    finished: VecDeque<String>,
}

#[derive(Debug, Clone)]
pub struct QueueLimits {
    pub max_concurrent: usize,
    pub max_queue_size: usize,
    pub ttl: Duration,
    pub max_finished: usize,
}

impl QueueLimits {
    pub fn from_config(config: &Config) -> Self {
        Self {
            max_concurrent: config.max_concurrent_jobs.max(1),
            max_queue_size: config.max_queue_size,
            ttl: Duration::from_secs(config.job_ttl_secs),
            max_finished: config.max_finished_jobs,
        }
    }
}

pub struct JobQueue {
    inner: Mutex<Inner>,
    notify: Notify,
    limits: QueueLimits,
    generator: Arc<dyn Generator>,
    next_id: AtomicU64,
    running: AtomicUsize,
}

impl JobQueue {
    /// Creates the queue and spawns its workers plus a periodic purge task
    /// (must be called within a tokio runtime).
    pub fn start(generator: Arc<dyn Generator>, limits: QueueLimits) -> Arc<Self> {
        let q = Arc::new(Self {
            inner: Mutex::new(Inner::default()),
            notify: Notify::new(),
            limits,
            generator,
            next_id: AtomicU64::new(1),
            running: AtomicUsize::new(0),
        });
        for _ in 0..q.limits.max_concurrent.max(1) {
            tokio::spawn(Arc::clone(&q).worker());
        }
        let weak = Arc::downgrade(&q);
        tokio::spawn(async move {
            let mut tick = tokio::time::interval(Duration::from_secs(30));
            loop {
                tick.tick().await;
                match weak.upgrade() {
                    Some(q) => q.purge_expired_at(Instant::now()),
                    None => break,
                }
            }
        });
        q
    }

    /// Enqueues a job; returns `(id, 1-based queue position)`.
    pub fn submit(&self, job: GenerationJob) -> Result<(String, usize), SubmitError> {
        self.purge_expired_at(Instant::now());
        let mut inner = self.inner.lock().unwrap();
        if inner.pending.len() >= self.limits.max_queue_size {
            inner.metrics.rejected += 1;
            return Err(SubmitError::QueueFull { capacity: self.limits.max_queue_size });
        }
        let seq = self.next_id.fetch_add(1, Ordering::Relaxed);
        let id = format!("job_{:x}{:08x}", unix_now(), seq);
        let (done, _) = watch::channel(false);
        inner.jobs.insert(
            id.clone(),
            JobRecord {
                job: Some(job),
                status: JobStatus::Queued,
                progress: None,
                result: None,
                error: None,
                created_at: unix_now(),
                finished_at: None,
                finished_instant: None,
                cancel: Arc::new(AtomicBool::new(false)),
                done,
                counted_steps: 0,
                counted_until: None,
            },
        );
        inner.pending.push_back(id.clone());
        let position = inner.pending.len();
        drop(inner);
        self.notify.notify_one();
        Ok((id, position))
    }

    pub fn get(&self, id: &str) -> Option<JobView> {
        let inner = self.inner.lock().unwrap();
        let r = inner.jobs.get(id)?;
        let position = (r.status == JobStatus::Queued)
            .then(|| inner.pending.iter().position(|p| p == id).map(|i| i + 1))
            .flatten();
        Some(JobView {
            id: id.to_string(),
            status: r.status,
            position,
            progress: r.progress,
            result: r.result.clone(),
            error: r.error.clone(),
            created_at: r.created_at,
            finished_at: r.finished_at,
        })
    }

    /// Cancels a queued job immediately, or flags a running job (it stops at its next step).
    pub fn cancel(&self, id: &str) -> Result<JobView, CancelError> {
        {
            let mut inner = self.inner.lock().unwrap();
            let r = inner.jobs.get_mut(id).ok_or(CancelError::NotFound)?;
            match r.status {
                JobStatus::Queued => {
                    r.cancel.store(true, Ordering::SeqCst);
                    inner.pending.retain(|p| p != id);
                    Self::finish(&mut inner, id, JobStatus::Cancelled, None, Some("cancelled".into()));
                }
                JobStatus::Running => r.cancel.store(true, Ordering::SeqCst),
                JobStatus::Cancelled => {}
                s @ (JobStatus::Succeeded | JobStatus::Failed) => return Err(CancelError::AlreadyFinished(s)),
            }
        }
        self.enforce_cap();
        self.get(id).ok_or(CancelError::NotFound)
    }

    /// Waits until the job is finished and returns its final view (`None` if unknown/purged).
    pub async fn wait(&self, id: &str) -> Option<JobView> {
        let mut rx = {
            let inner = self.inner.lock().unwrap();
            inner.jobs.get(id)?.done.subscribe()
        };
        // An error means the record (and its sender) was dropped: fall through to get().
        let _ = rx.wait_for(|d| *d).await;
        self.get(id)
    }

    /// Number of jobs waiting / running.
    pub fn stats(&self) -> (usize, usize) {
        (self.inner.lock().unwrap().pending.len(), self.running.load(Ordering::Relaxed))
    }

    /// Counters accumulated since startup.
    pub fn metrics(&self) -> JobMetrics {
        self.inner.lock().unwrap().metrics.clone()
    }

    /// Removes finished jobs older than the TTL (relative to `now`) and enforces the cap.
    pub fn purge_expired_at(&self, now: Instant) {
        {
            let mut inner = self.inner.lock().unwrap();
            while let Some(id) = inner.finished.front().cloned() {
                let expired = inner
                    .jobs
                    .get(&id)
                    .and_then(|r| r.finished_instant)
                    .map_or(true, |t| now.saturating_duration_since(t) >= self.limits.ttl);
                if !expired {
                    break;
                }
                inner.finished.pop_front();
                inner.jobs.remove(&id);
            }
        }
        self.enforce_cap();
    }

    fn enforce_cap(&self) {
        let mut inner = self.inner.lock().unwrap();
        while inner.finished.len() > self.limits.max_finished {
            if let Some(id) = inner.finished.pop_front() {
                inner.jobs.remove(&id);
            }
        }
    }

    fn finish(inner: &mut Inner, id: &str, status: JobStatus, result: Option<GenerationResponse>, error: Option<String>) {
        let Inner { jobs, metrics, .. } = &mut *inner;
        if let Some(r) = jobs.get_mut(id) {
            metrics.advance(r, 0);
            match status {
                JobStatus::Succeeded => metrics.succeeded += 1,
                JobStatus::Failed => metrics.failed += 1,
                JobStatus::Cancelled => metrics.cancelled += 1,
                JobStatus::Queued | JobStatus::Running => {}
            }
            metrics.images += result.as_ref().map_or(0, |r| r.data.len() as u64);
            r.status = status;
            r.result = result;
            r.error = error;
            r.job = None;
            r.finished_at = Some(unix_now());
            r.finished_instant = Some(Instant::now());
            r.done.send_replace(true);
            inner.finished.push_back(id.to_string());
        }
    }

    async fn worker(self: Arc<Self>) {
        loop {
            let next = {
                let mut inner = self.inner.lock().unwrap();
                let mut found = None;
                while let Some(id) = inner.pending.pop_front() {
                    if let Some(r) = inner.jobs.get_mut(&id) {
                        if r.status == JobStatus::Queued {
                            if let Some(job) = r.job.take() {
                                r.status = JobStatus::Running;
                                r.counted_until = Some(Instant::now());
                                found = Some((id, job, Arc::clone(&r.cancel)));
                                break;
                            }
                        }
                    }
                }
                found
            };
            let Some((id, job, cancel)) = next else {
                self.notify.notified().await;
                continue;
            };
            self.running.fetch_add(1, Ordering::Relaxed);
            let q = Arc::clone(&self);
            let gen = Arc::clone(&self.generator);
            let job_id = id.clone();
            let flag = Arc::clone(&cancel);
            let outcome = tokio::task::spawn_blocking(move || {
                let progress = |step: usize, total: usize| {
                    let mut inner = q.inner.lock().unwrap();
                    let Inner { jobs, metrics, .. } = &mut *inner;
                    if let Some(r) = jobs.get_mut(&job_id) {
                        metrics.advance(r, step);
                        r.progress = Some(JobProgress { step, total });
                    }
                    !flag.load(Ordering::SeqCst)
                };
                gen.generate(&job, &progress)
            })
            .await;
            self.running.fetch_sub(1, Ordering::Relaxed);
            {
                let mut inner = self.inner.lock().unwrap();
                match outcome {
                    Ok(Ok(resp)) => Self::finish(&mut inner, &id, JobStatus::Succeeded, Some(resp), None),
                    Ok(Err(e)) if cancel.load(Ordering::SeqCst) || e.is::<Cancelled>() => {
                        Self::finish(&mut inner, &id, JobStatus::Cancelled, None, Some("cancelled".into()))
                    }
                    Ok(Err(e)) => {
                        log::error!("job {} failed: {:?}", id, e);
                        Self::finish(&mut inner, &id, JobStatus::Failed, None, Some(e.to_string()))
                    }
                    Err(e) => Self::finish(&mut inner, &id, JobStatus::Failed, None, Some(format!("task panicked: {}", e))),
                }
            }
            self.enforce_cap();
        }
    }
}

/// Cancels the job when dropped unless disarmed (used by the synchronous endpoint
/// so that a client disconnect does not leave an orphan generation).
pub struct CancelOnDrop<'a> {
    pub queue: &'a JobQueue,
    pub id: Option<String>,
}

impl Drop for CancelOnDrop<'_> {
    fn drop(&mut self) {
        if let Some(id) = self.id.take() {
            let _ = self.queue.cancel(&id);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;

    /// Fake generator: records the order of prompts, `steps` steps each, and
    /// blocks on a gate channel per step when `gated`.
    struct Fake {
        order: Mutex<Vec<String>>,
        gate: Option<Mutex<mpsc::Receiver<()>>>,
    }

    impl Generator for Fake {
        fn generate(&self, job: &GenerationJob, progress: Progress<'_>) -> anyhow::Result<GenerationResponse> {
            self.order.lock().unwrap().push(job.prompt.clone());
            if job.prompt == "fail" {
                anyhow::bail!("boom");
            }
            let total = job.steps.unwrap_or(2) as usize;
            for i in 0..total {
                if !progress(i, total) {
                    return Err(Cancelled.into());
                }
                if let Some(g) = &self.gate {
                    g.lock().unwrap().recv().ok();
                }
            }
            progress(total, total);
            Ok(GenerationResponse {
                data: vec![ImageData { b64_json: String::new(), revised_prompt: Some(job.prompt.clone()), seed: job.base_seed, file: None }],
                created: 0,
            })
        }
    }

    fn limits(queue: usize) -> QueueLimits {
        QueueLimits { max_concurrent: 1, max_queue_size: queue, ttl: Duration::from_secs(60), max_finished: 100 }
    }

    fn job(p: &str) -> GenerationJob {
        GenerationJob { prompt: p.into(), n: 1, ..Default::default() }
    }

    async fn wait_status(q: &JobQueue, id: &str, s: JobStatus) {
        for _ in 0..500 {
            if q.get(id).map(|v| v.status) == Some(s) {
                return;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        panic!("job {} never reached {:?}", id, s);
    }

    #[tokio::test]
    async fn runs_jobs_in_fifo_order() {
        let fake = Arc::new(Fake { order: Mutex::new(vec![]), gate: None });
        let q = JobQueue::start(fake.clone(), limits(16));
        let ids: Vec<_> = ["a", "b", "c", "fail"].iter().map(|p| q.submit(job(p)).unwrap().0).collect();
        for id in &ids {
            q.wait(id).await.unwrap();
        }
        assert_eq!(*fake.order.lock().unwrap(), vec!["a", "b", "c", "fail"]);
        let a = q.get(&ids[0]).unwrap();
        assert_eq!(a.status, JobStatus::Succeeded);
        assert_eq!(a.progress, Some(JobProgress { step: 2, total: 2 }));
        assert_eq!(a.result.unwrap().data[0].revised_prompt.as_deref(), Some("a"));
        let f = q.get(&ids[3]).unwrap();
        assert_eq!(f.status, JobStatus::Failed);
        assert!(f.error.unwrap().contains("boom"));
    }

    #[tokio::test]
    async fn full_queue_is_rejected_and_positions_reported() {
        let (tx, rx) = mpsc::channel();
        let fake = Arc::new(Fake { order: Mutex::new(vec![]), gate: Some(Mutex::new(rx)) });
        let q = JobQueue::start(fake, limits(2));
        let (running, _) = q.submit(job("r")).unwrap();
        wait_status(&q, &running, JobStatus::Running).await;
        let (a, pa) = q.submit(job("a")).unwrap();
        let (_b, pb) = q.submit(job("b")).unwrap();
        assert_eq!((pa, pb), (1, 2));
        assert_eq!(q.get(&a).unwrap().position, Some(1));
        assert_eq!(q.submit(job("c")), Err(SubmitError::QueueFull { capacity: 2 }));
        assert_eq!(q.stats(), (2, 1));
        // Free a slot: running job completes, "a" starts, a new job fits.
        for _ in 0..2 {
            tx.send(()).unwrap();
        }
        wait_status(&q, &a, JobStatus::Running).await;
        assert!(q.submit(job("c")).is_ok());
        drop(tx);
    }

    #[tokio::test]
    async fn cancels_queued_and_running_jobs() {
        let (tx, rx) = mpsc::channel();
        let fake = Arc::new(Fake { order: Mutex::new(vec![]), gate: Some(Mutex::new(rx)) });
        let q = JobQueue::start(fake.clone(), limits(4));
        let (running, _) = q.submit(GenerationJob { steps: Some(5), ..job("r") }).unwrap();
        wait_status(&q, &running, JobStatus::Running).await;
        let (queued, _) = q.submit(job("q")).unwrap();
        let (next, _) = q.submit(job("n")).unwrap();

        assert_eq!(q.cancel(&queued).unwrap().status, JobStatus::Cancelled);
        assert_eq!(q.get(&next).unwrap().position, Some(1));
        assert_eq!(q.cancel(&running).unwrap().status, JobStatus::Running);
        tx.send(()).unwrap(); // let the running job reach its next step
        let v = q.wait(&running).await.unwrap();
        assert_eq!(v.status, JobStatus::Cancelled);
        assert_eq!(v.progress, Some(JobProgress { step: 1, total: 5 }));

        drop(tx); // gate closed: remaining jobs run without blocking
        assert_eq!(q.wait(&next).await.unwrap().status, JobStatus::Succeeded);
        assert_eq!(*fake.order.lock().unwrap(), vec!["r", "n"]);
        assert_eq!(q.cancel(&next).err(), Some(CancelError::AlreadyFinished(JobStatus::Succeeded)));
        assert_eq!(q.cancel("nope").err(), Some(CancelError::NotFound));
    }

    #[tokio::test]
    async fn metrics_count_outcomes_steps_and_images() {
        let (tx, rx) = mpsc::channel();
        let fake = Arc::new(Fake { order: Mutex::new(vec![]), gate: Some(Mutex::new(rx)) });
        // max_finished = 0: counters must survive the purge of finished jobs.
        let q = JobQueue::start(fake, QueueLimits { max_finished: 0, ..limits(2) });
        let (ok, _) = q.submit(GenerationJob { steps: Some(3), ..job("ok") }).unwrap();
        wait_status(&q, &ok, JobStatus::Running).await;
        let (queued, _) = q.submit(job("q")).unwrap();
        let (fail, _) = q.submit(job("fail")).unwrap();
        assert!(q.submit(job("rejected")).is_err());
        let _ = q.cancel(&queued);
        // Steps are visible while the job is still running.
        tx.send(()).unwrap();
        for _ in 0..500 {
            if q.metrics().steps == 1 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert_eq!((q.metrics().steps, q.metrics().succeeded), (1, 0));
        drop(tx);
        q.wait(&fail).await;
        let m = q.metrics();
        assert_eq!((m.succeeded, m.failed, m.cancelled, m.rejected), (1, 1, 1, 1));
        assert_eq!((m.images, m.steps), (1, 3));
        assert!(m.generation_seconds > 0.0);
    }

    #[test]
    fn metrics_ignore_out_of_order_progress() {
        let mut m = JobMetrics::default();
        let mut r = JobRecord {
            job: None,
            status: JobStatus::Running,
            progress: None,
            result: None,
            error: None,
            created_at: 0,
            finished_at: None,
            finished_instant: None,
            cancel: Arc::default(),
            done: watch::channel(false).0,
            counted_steps: 0,
            counted_until: None,
        };
        for step in [1, 3, 2, 4] {
            m.advance(&mut r, step);
        }
        assert_eq!(m.steps, 4);
    }

    #[tokio::test]
    async fn purges_after_ttl_and_caps_finished_jobs() {
        let fake = Arc::new(Fake { order: Mutex::new(vec![]), gate: None });
        let q = JobQueue::start(fake, QueueLimits { max_finished: 2, ..limits(16) });
        let ids: Vec<_> = ["a", "b", "c"].iter().map(|p| q.submit(job(p)).unwrap().0).collect();
        for id in &ids {
            q.wait(id).await;
        }
        // Cap: only the 2 most recent finished jobs are kept.
        assert!(q.get(&ids[0]).is_none());
        assert!(q.get(&ids[1]).is_some());
        q.purge_expired_at(Instant::now());
        assert!(q.get(&ids[2]).is_some(), "not expired yet");
        q.purge_expired_at(Instant::now() + Duration::from_secs(61));
        assert!(q.get(&ids[1]).is_none() && q.get(&ids[2]).is_none());
    }
}
