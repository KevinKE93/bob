// The zlib stream is unchanged: same greedy matches, fixed codes, and
// nearest-distance tie breaking. Only recently inserted hash links can be
// visited. At distance 32768 the old slot is read before it is overwritten.
const WINDOW: usize = 32768;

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
