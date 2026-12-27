type Triple = [F4; 3];

// Write vertices and attributes directly in leaf order, with no intermediate
// permutation of the larger double-precision arrays. Each worker owns slices
// in the final upload buffers. The triangle ID is the *sorted* index.
fn pack_ordered<V: Default + Clone + Send>(
    bvh: &super::Bvh, encode: fn(usize, Triple) -> V,
) -> Result<(Vec<V>, Vec<Triple>),String> {
    let n = bvh.order.len();
    let mut vertices = vec![V::default(); n];
    let mut attrs = vec![[[0.;4];3]; n];
    let workers = if n >= 65536 {
        std::thread::available_parallelism().map_or(1, usize::from).min(6)
    } else { 1 };
    let pack = |start:usize, dst:&mut [V], attr:&mut [Triple]| -> Result<(),String> {
        for (j,(v,a)) in dst.iter_mut().zip(attr).enumerate() {
            let k = bvh.order[start+j];
            let t = &bvh.tris[k];
            let p = [t.p0, t.p0.add(t.e1), t.p0.add(t.e2)].map(|p| xyz(p,0.0));
            if !p.iter().flatten().all(|x| x.is_finite()) {
                return Err("ROCm requires finite single-precision coordinates".to_owned());
            }
            *v = encode(start+j,p);
            let at = &bvh.attrs[k];
            *a = [xyz(at.n0, f32::from_bits(at.mat)), xyz(at.n1, f32::from_bits(at.edge)), xyz(at.n2,0.)];
        }
        Ok(())
    };
    if workers == 1 {
        pack(0,&mut vertices,&mut attrs)?;
    } else {
        let step = n.div_ceil(workers);
        std::thread::scope(|scope| -> Result<(),String> {
            let mut jobs = Vec::new();
            for (i,(v,a)) in vertices.chunks_mut(step).zip(attrs.chunks_mut(step)).enumerate() {
                jobs.push(scope.spawn(move || pack(i*step,v,a)));
            }
            for job in jobs {
                job.join().map_err(|_| "Scene packing worker failed")??;
            }
            Ok(())
        })?;
    }
    Ok((vertices,attrs))
}
