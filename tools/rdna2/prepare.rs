// Start the context on the first frame, concurrently with evaluation.
// The CLI owns the worker, including on early exits (e.g. invalid input).
pub(crate) struct Session {
    worker: Option<std::thread::JoinHandle<Result<(), String>>>,
    pub(crate) sequence: bool,
    saved: Option<Prepared>,
    device: Option<gpu::Resident>,
}

struct Prepared {
    key: Vec<u8>,
    bvh: Bvh,
    edges: Vec<V3>,
    tex: Vec<(V3, Real)>,
    lo: V3,
    hi: V3,
}

fn frame_material(m: &Mesh, round: Real) -> Material {
    let mut mt = (*m.mat).clone();
    if mt.fx.x <= rl(0.0) { mt.fx.x = round; }
    mt
}

// Compare the exact inputs of shade(), bbox() and the rounded-edge pass.
// Prefix every variable-length array so reordering parts or changing face
// boundaries cannot alias. All other material and light data is per frame.
fn geometry_key(parts:&[&Mesh], round:Real) -> Option<Vec<u8>> {
    const LIMIT: usize = 64 << 20;
    let mut bytes = 0usize;
    for m in parts {
        bytes = bytes.checked_add(32 + 24*m.verts.len())?;
        for f in &m.faces { bytes = bytes.checked_add(8 + 4*f.len())?; }
        if bytes > LIMIT { return None; }
    }
    let mut key = Vec::new();
    key.try_reserve_exact(bytes).ok()?;
    for m in parts {
        let radius = if m.mat.fx.x <= rl(0.) { round } else { m.mat.fx.x };
        key.extend_from_slice(&(m.verts.len() as u64).to_ne_bytes());
        key.extend_from_slice(&(m.faces.len() as u64).to_ne_bytes());
        key.extend_from_slice(&m.smooth.get().to_ne_bytes());
        key.extend_from_slice(&radius.get().to_ne_bytes());
        for p in &m.verts {
            for a in [p.x,p.y,p.z] { key.extend_from_slice(&a.get().to_ne_bytes()); }
        }
        for f in &m.faces {
            key.extend_from_slice(&(f.len() as u64).to_ne_bytes());
            for v in f { key.extend_from_slice(&v.to_ne_bytes()); }
        }
    }
    Some(key)
}

impl Session {
    pub(crate) fn new(gpu: bool) -> Self {
        Self { worker:gpu.then(|| std::thread::spawn(gpu::prepare)),
               sequence:false, saved:None, device:None }
    }

    fn wait(&mut self) -> Result<(), String> {
        if let Some(worker) = self.worker.take() {
            worker.join().map_err(|_| "HIP initialization thread failed")??;
        }
        Ok(())
    }
}

impl Drop for Session {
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
