// The centre is always a sample of itself. Compare differences between
// mean normals instead of raising their dot product to a high power:
// adjacent glass pixels can agree even if both means are shorter than one.
extern "C" __global__ void denoise_atrous(const Config* cfg, const Output* pixels,
                                          const float4* src, float4* dst, u32 spacing) {
    const u32 x = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 y = blockIdx.y * blockDim.y + threadIdx.y;
    const u32 w = cfg->frame.x, h = cfg->frame.y;
    if (x >= w || y >= h) return;
    const u32 i = y*w+x;
    const float inv = 1.0f / float(cfg->frame.z);
    const float4 p = src[i];
    const F3 pn = xyz(pixels[i].normal)*inv;
    const F3 pa = xyz(pixels[i].albedo)*inv;
    const float pl = lum(xyz(p));
    const float taps[5] = {1.0f,4.0f,6.0f,4.0f,1.0f};
    // The sign records support from at least four noisy samples of
    // the same surface in the initial 3x3 neighbourhood. Use the larger
    // stencil only at the first two scales.
    const bool noisy = p.w < 0.0f;
    const int radius = spacing <= 2u && noisy ? 2 : 1;
    float weight = radius == 1 ? 4.0f : 36.0f;
    F3 sum = xyz(p)*weight;
    for (int dy = -radius; dy <= radius; ++dy) {
        int qy = int(y) + dy*int(spacing);
        if (qy < 0 || qy >= int(h)) continue;
        for (int dx = -radius; dx <= radius; ++dx) {
            int qx = int(x) + dx*int(spacing);
            if (qx < 0 || qx >= int(w) || (dx == 0 && dy == 0)) continue;
            const u32 j = u32(qy)*w+u32(qx);
            const float4 sample = src[j];
            const F3 q = xyz(sample);
            const F3 qn = xyz(pixels[j].normal)*inv;
            const F3 dn = pn-qn;
            const float confidence = saturate(0.25f+dot(pn,qn));
            const F3 da = pa - xyz(pixels[j].albedo)*inv;
            // Both deviations contribute. A ceiling limits bleeding
            // from a bright neighbour into a dark silhouette.
            const float ql = lum(q);
            const float bound = radius == 2 ? 1.8f : 0.60f;
            const float s = fminf(1.5f*(fabsf(p.w)+fabsf(sample.w)),bound*(pl+ql)+0.005f);
            const float dl = fabsf(pl-ql)/(s + 0.005f*(pl+ql) + 1e-5f);
            const float offset = radius == 2 ? taps[dx+2]*taps[dy+2]
                                             : float((dx ? 1 : 2)*(dy ? 1 : 2));
            const float t = offset*confidence
                          * expf(-20.0f*dot(dn,dn)-80.0f*dot(da,da)-dl);
            sum += q*t;
            weight += t;
        }
    }
    const F3 v = sum/weight;
    if (spacing != 8u) {
        dst[i] = f4(v,p.w*0.50f);
        return;
    }
    // A dark pixel can miss the only light path in a short run. Its own
    // variance is then zero. The first three passes each halved the
    // demodulated neighbourhood deviation stored by denoise_prepare.
    const float4 moment = pixels[i].color;
    const F3 raw = xyz(moment)*inv;
    const F3 smooth = v*vmax(pa,0.01f);
    const float l = lum(raw);
    const float se = sqrtf(fmaxf(0.0f,moment.w*inv-l*l)*inv);
    const float local = 8.0f*fabsf(p.w)*fmaxf(lum(pa),0.01f);
    const float nearby = fminf(local,0.25f*l+0.025f);
    const float limit = noisy ? 3.0f*(se+nearby) : fmaxf(1.5f*se,0.65f*nearby);
    const float strength = saturate((limit+0.0002f)/(fabsf(l-lum(smooth))+1e-8f));
    dst[i] = f4(mix(raw,smooth,strength),1.0f);
}
