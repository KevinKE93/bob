// Put one camera sample in each cell of a near-square grid, and one
// sample in each of the N marginal strata on both axes. Independent cyclic
// shifts randomize cell order and each row/column. If a suitable rectangle
// does not exist, keep the scrambled Sobol pair.
BOB_DEV u32 shift_cell(u32 i, u32 n, u32 salt) {
    u32 v = i + u32((u64(hash32(salt))*n) >> 32);
    return v >= n ? v-n : v;
}

BOB_DEV F2 film_sample(Rng& rng, u32 n) {
    F2 uv = rng.pair();
    u32 w = max(1u,u32(sqrtf(float(n))));
    if (w*w != n && n%w != 0u) {
        // Include rectangular powers of two such as 8 x 16.
        for (u32 k = 1; k <= 3 && k < w; ++k) {
            if (n%(w-k) == 0u) { w -= k; break; }
        }
    }
    u32 h = n/w;
    if (w*h != n || w < 2 || h > 2*w) return uv;
    u32 key = hash32(rng.key ^ 0x52dce729u);
    u32 x = shift_cell(rng.idx%w,w,key);
    u32 y = shift_cell(rng.idx/w,h,key^0x327a09adu);
    u32 a = shift_cell(y,h,key^0xbb67ae85u^x);
    u32 b = shift_cell(x,w,key^0x3c6ef372u^y);
    const float r = 1.0f/float(n);
    return F2(fminf((float(x*h+a)+uv.x)*r,0x1.fffffep-1f),
              fminf((float(y*w+b)+uv.y)*r,0x1.fffffep-1f));
}
