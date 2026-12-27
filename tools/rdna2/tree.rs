// Keep sibling nodes adjacent. The roots occupy slots 1 and 2 and
// descendants are copied in pairs. The GPU uses leaf starts directly.
fn join_nodes(mut out:Vec<Node>, mut left:Vec<Node>, mut right:Vec<Node>, mid:usize)->Vec<Node> {
    out[0].start=1;
    let right_offset=left.len()+1;
    for (nodes,internal,leaf) in [(&mut left,2,0),(&mut right,right_offset,mid)] {
        for node in nodes {
            node.start+=if node.count==0 {internal as u32} else {leaf as u32};
        }
    }
    out.push(left[0]);
    out.push(right[0]);
    out.extend_from_slice(&left[1..]);
    out.extend_from_slice(&right[1..]);
    out
}

// Fetch each primitive once for all three axes. Keep the original double
// precision, insertion order and X/Y/Z split tie-breaks.
fn sah_bins<const B:usize>(boxes:&[(V3,V3)], ids:&[usize], lo:V3, hi:V3)
    -> [([usize;B], [V3;B], [V3;B]);3] {
    let mut bins = [([0;B], [V3::splat(rl(1e300));B], [V3::splat(rl(-1e300));B]);3];
    let scale = [0,1,2].map(|a| {
        let d = hi.axis(a) - lo.axis(a);
        if d > rl(1e-12) { B as f64 / d } else { rl(0.) }
    });
    for &i in ids {
        let (l,h) = boxes[i];
        let c = l.add(h).mul(rl(0.5));
        for a in 0..3 {
            if scale[a] == rl(0.) { continue; }
            let b = ((c.axis(a) - lo.axis(a)) * scale[a]).to_usize().min(B-1);
            let (counts,lower,upper) = &mut bins[a];
            counts[b] += 1;
            lower[b] = lower[b].min(l);
            upper[b] = upper[b].max(h);
        }
    }
    bins
}
