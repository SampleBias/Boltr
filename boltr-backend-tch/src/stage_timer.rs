//! Opt-in, synchronized wall times for profiling a single worker process.

use std::time::Instant;
use tch::{Cuda, Device};

pub struct StageTimer {
    device: Device,
    started: Option<Instant>,
}

impl StageTimer {
    pub fn new(device: Device) -> Self {
        let mut timer = Self {
            device,
            started: None,
        };
        if std::env::var_os("BOLTR_PROFILE_STAGES").as_deref() == Some(std::ffi::OsStr::new("1")) {
            timer.synchronize();
            timer.started = Some(Instant::now());
        }
        timer
    }

    pub fn finish(&mut self, stage: &str) {
        if let Some(started) = self.started {
            self.synchronize();
            let end = Instant::now();
            eprintln!(
                "boltr_stage_ms\t{stage}\t{:.3}",
                (end - started).as_secs_f64() * 1000.
            );
            self.started = Some(end);
        }
    }

    fn synchronize(&self) {
        if let Device::Cuda(index) = self.device {
            Cuda::synchronize(index as i64);
        }
    }
}
