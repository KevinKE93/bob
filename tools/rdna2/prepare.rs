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
