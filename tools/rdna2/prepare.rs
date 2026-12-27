// Start the context on the first frame, concurrently with evaluation.
// The CLI owns the worker, including on early exits (e.g. invalid input).
pub(crate) struct Warmup(Option<std::thread::JoinHandle<Result<(), String>>>);

impl Warmup {
    pub(crate) fn new(gpu: bool) -> Self {
        Self(gpu.then(|| std::thread::spawn(gpu::prepare)))
    }

    fn wait(&mut self) -> Result<(), String> {
        if let Some(worker) = self.0.take() {
            worker.join().map_err(|_| "HIP initialization thread failed")??;
        }
        Ok(())
    }
}

impl Drop for Warmup {
    fn drop(&mut self) {
        let _ = self.wait();
    }
}

// Feed the existing emitter in scene order: material slots, edges and
// light CDFs must not depend on the order in which workers finish.
// A rendezvous bounds queued data to one Shaded per worker, even for a
// scene containing thousands of parts. Dropping the receivers on an error
// wakes any blocked senders before the scope joins them.
fn shade_parts(
    parts: &[&Mesh], triangles: usize, gpu: bool,
    mut emit: impl FnMut(&Mesh, crate::export::Shaded) -> Result<(), String>,
) -> Result<(), String> {
    let workers = if gpu && triangles >= 32768 && parts.len() > 1 {
        std::thread::available_parallelism().map_or(1, usize::from).min(8).min(parts.len())
    } else { 1 };
    if workers < 2 {
        for m in parts { emit(m, shade(m))?; }
        return Ok(());
    }
    std::thread::scope(|scope| {
        let mut slots = Vec::with_capacity(workers);
        for first in 0..workers {
            let (tx,rx) = std::sync::mpsc::sync_channel(0);
            slots.push(rx);
            scope.spawn(move || {
                for part in parts[first..].iter().step_by(workers) {
                    if tx.send(shade(part)).is_err() { break; }
                }
            });
        }
        for (i,m) in parts.iter().enumerate() {
            let shaded = slots[i%workers].recv().map_err(|_| "Shading worker stopped")?;
            emit(m, shaded)?;
        }
        Ok(())
    })
}
