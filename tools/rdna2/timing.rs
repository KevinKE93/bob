//! Optional phase times on stderr. Durations measure host wall time, including
//! waits. A background warmup may overlap work; only its join is timed.
use std::time::Instant;

pub(crate) struct Timer(Option<Instant>);

impl Timer {
    pub(crate) fn start() -> Self {
        Self(std::env::var_os("BOB_GPU_TIMES").is_some().then(Instant::now))
    }

    pub(crate) fn enabled(&self) -> bool { self.0.is_some() }

    pub(crate) fn lap(&mut self, phase: &str) {
        if let Some(t) = self.0 {
            eprintln!("gpu-time {phase} {:.6}", t.elapsed().as_secs_f64() * 1000.);
            self.0 = Some(Instant::now());
        }
    }
}
