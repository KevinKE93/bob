// The zlib stream is unchanged: same greedy matches, fixed codes, and
// nearest-distance tie breaking. Only recently inserted hash links can be
// visited. At distance 32768 the old slot is read before it is overwritten.
const WINDOW: usize = 32768;

#[inline]
fn triplet(data: &[u8], k: usize) -> usize {
    ((data[k] as usize) << 10 ^ (data[k+1] as usize) << 5 ^ data[k+2] as usize) & (WINDOW-1)
}

// A match across a cut must include one of the two three-byte strings
// straddling it. If neither hash occurs in the previous window, this is a
// token boundary regardless of preceding greedy choices. A collision only
// suppresses a possible cut. Flat runs can simply stay in one segment.
fn find_cut(data: &[u8], from: usize, last: &mut [usize]) -> Option<usize> {
    last.fill(0);
    let mut absent = false;
    let begin = from.saturating_sub(WINDOW+2);
    let end = (from+WINDOW).min(data.len()-2);
    for i in begin..end {
        let key = triplet(data,i);
        let fresh = last[key] == 0 || i+1-last[key] > WINDOW;
        if i+1 >= from && fresh && absent { return Some(i+1); }
        absent = fresh;
        last[key] = i+1;
    }
    None
}

pub fn deflate(data: &[u8]) -> Vec<u8> {
    let n = data.len();
    let jobs = if n >= 1<<20 {
        std::thread::available_parallelism().map_or(1,usize::from).min(8).min(n >> 19)
    } else { 1 };
    let mut cuts = vec![0];
    if jobs > 1 {
        let mut last = vec![0usize;WINDOW];
        for i in 1..jobs {
            if let Some(cut) = find_cut(data,(n/jobs)*i,&mut last) {
                cuts.push(cut);
            }
        }
    }
    cuts.push(n);
    // Keep a single fixed-Huffman block. Workers return the unpadded
    // bits so the output does not depend on worker count or cut positions.
    let mut w = if cuts.len()==2 {
        encode_segment(data,0,n)
    } else {
        std::thread::scope(|scope| {
            let mut rest = Vec::new();
            for p in cuts[1..].windows(2) {
                rest.push(scope.spawn(move || encode_segment(data,p[0],p[1])));
            }
            let mut first = encode_segment(data,0,cuts[1]);
            for handle in rest {
                let tail = handle.join().expect("PNG worker failed");
                first.out.reserve(tail.out.len()+1);
                if first.n == 0 {
                    first.out.extend_from_slice(&tail.out);
                } else {
                    for b in tail.out { first.put(b as u32,8); }
                }
                first.put(tail.acc as u32,tail.n);
            }
            first
        })
    };
    lit(&mut w,256);
    w.flush();
    w.out
}

#[inline]
fn match_length(data: &[u8], a: usize, b: usize, best: usize) -> usize {
    let limit = (data.len()-b).min(258);
    if data[a+best] != data[b+best] || data[a..a+3] != data[b..b+3] {
        return 0;
    }
    let mut n = 3;
    while n+8 <= limit {
        let word = |i| u64::from_le_bytes(data[i..i+8].try_into().unwrap());
        let changed = word(a+n) ^ word(b+n);
        if changed != 0 {
            return n + (changed.trailing_zeros()/8) as usize;
        }
        n += 8;
    }
    while n < limit && data[a+n] == data[b+n] { n += 1; }
    n
}

fn adler(data: &[u8]) -> u32 {
    let mut a = 1u32;
    let mut b = 0u32;
    // 5552 worst-case bytes fit before the next reduction in u32.
    for block in data.chunks(5552) {
        for &v in block {
            a += v as u32;
            b += a;
        }
        a %= 65521;
        b %= 65521;
    }
    (b << 16) | a
}
