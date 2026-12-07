//! Zero-dependency hybrid spin-then-park thread pool for sub-millisecond MatMul dispatch.
//!
//! - Spins briefly (~30us) between back-to-back layer dispatches for ~1us barrier latency.
//! - Parks on a `Condvar` when idle so resident IME processes consume 0% CPU.
//! - Sound under concurrent `run()` calls, caller panics, and worker panics.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

struct Job {
    trampoline: fn(*const (), usize, usize),
    data: *const (),
}
unsafe impl Send for Job {}
unsafe impl Sync for Job {}

struct PoolInner {
    n_threads: usize,
    epoch: AtomicUsize,
    done: AtomicUsize,
    stop: AtomicBool,
    worker_panicked: AtomicBool,
    job_ptr: AtomicUsize, // *const Job (0 = none)
    parked: AtomicUsize,
    park_mu: Mutex<()>,
    park_cv: Condvar,
}

struct WaitGuard<'a> {
    inner: &'a PoolInner,
}

impl Drop for WaitGuard<'_> {
    fn drop(&mut self) {
        let workers = self.inner.n_threads.saturating_sub(1);
        while self.inner.done.load(Ordering::Acquire) < workers {
            std::hint::spin_loop();
        }
        self.inner.job_ptr.store(0, Ordering::Release);
    }
}

pub struct SpinPool {
    inner: Arc<PoolInner>,
    run_lock: Mutex<()>,
    handles: Vec<JoinHandle<()>>,
}

impl SpinPool {
    pub fn new(n_threads: usize) -> Self {
        let n_threads = n_threads.max(1);
        let inner = Arc::new(PoolInner {
            n_threads,
            epoch: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
            stop: AtomicBool::new(false),
            worker_panicked: AtomicBool::new(false),
            job_ptr: AtomicUsize::new(0),
            parked: AtomicUsize::new(0),
            park_mu: Mutex::new(()),
            park_cv: Condvar::new(),
        });
        let mut handles = Vec::with_capacity(n_threads.saturating_sub(1));
        for tid in 1..n_threads {
            let shared = Arc::clone(&inner);
            handles.push(thread::spawn(move || {
                let mut last_epoch = 0usize;
                loop {
                    let mut spins = 0u32;
                    let ep = loop {
                        let cur = shared.epoch.load(Ordering::Acquire);
                        if cur != last_epoch {
                            break cur;
                        }
                        if shared.stop.load(Ordering::Acquire) {
                            return;
                        }
                        spins += 1;
                        if spins < 4000 {
                            std::hint::spin_loop();
                        } else {
                            let mut guard = shared.park_mu.lock().unwrap_or_else(|e| e.into_inner());
                            shared.parked.fetch_add(1, Ordering::Release);
                            while shared.epoch.load(Ordering::Acquire) == last_epoch
                                && !shared.stop.load(Ordering::Acquire)
                            {
                                guard = shared.park_cv.wait(guard).unwrap_or_else(|e| e.into_inner());
                            }
                            shared.parked.fetch_sub(1, Ordering::Release);
                            drop(guard);
                            spins = 0;
                        }
                    };
                    last_epoch = ep;
                    let ptr = shared.job_ptr.load(Ordering::Acquire) as *const Job;
                    if !ptr.is_null() {
                        let res = catch_unwind(AssertUnwindSafe(|| unsafe {
                            let j = &*ptr;
                            (j.trampoline)(j.data, tid, shared.n_threads);
                        }));
                        if res.is_err() {
                            shared.worker_panicked.store(true, Ordering::Release);
                        }
                    }
                    shared.done.fetch_add(1, Ordering::Release);
                }
            }));
        }
        Self {
            inner,
            run_lock: Mutex::new(()),
            handles,
        }
    }

    /// Execute `f(thread_id, n_threads)` across all `n_threads` (including caller as tid=0).
    #[inline]
    pub fn run<F: Fn(usize, usize) + Sync>(&self, f: F) {
        let n = self.inner.n_threads;
        if n <= 1 {
            f(0, 1);
            return;
        }
        let _serial = self.run_lock.lock().unwrap_or_else(|e| e.into_inner());

        fn call_fn<F: Fn(usize, usize) + Sync>(data: *const (), tid: usize, n: usize) {
            unsafe { (&*(data as *const F))(tid, n) }
        }
        let job = Job {
            trampoline: call_fn::<F>,
            data: (&f as *const F) as *const (),
        };
        self.inner.done.store(0, Ordering::Relaxed);
        self.inner.worker_panicked.store(false, Ordering::Relaxed);
        self.inner.job_ptr.store(&job as *const Job as usize, Ordering::Release);
        self.inner.epoch.fetch_add(1, Ordering::Release);

        // Wake any parked workers (zero-syscall fast path when workers are already warm)
        if self.inner.parked.load(Ordering::Acquire) > 0 {
            let _g = self.inner.park_mu.lock().unwrap_or_else(|e| e.into_inner());
            self.inner.park_cv.notify_all();
        }

        // RAII guard ensures all workers finish before `job` / `f` are dropped, even if `f(0, n)` panics.
        let wait_guard = WaitGuard { inner: &self.inner };
        f(0, n);
        drop(wait_guard);

        if self.inner.worker_panicked.load(Ordering::Acquire) {
            panic!("dashi::SpinPool worker thread panicked");
        }
    }
}

impl Drop for SpinPool {
    fn drop(&mut self) {
        {
            let _g = self.inner.park_mu.lock().unwrap_or_else(|e| e.into_inner());
            self.inner.stop.store(true, Ordering::Release);
            self.inner.epoch.fetch_add(1, Ordering::Release);
            self.inner.park_cv.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}
