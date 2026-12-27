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
    const float taps[3] = {1.0f,2.0f,1.0f};
    float weight = 4.0f;
    F3 sum = xyz(p)*weight;
    for (int dy = -1; dy <= 1; ++dy) {
        int qy = int(y) + dy*int(spacing);
        if (qy < 0 || qy >= int(h)) continue;
        for (int dx = -1; dx <= 1; ++dx) {
            int qx = int(x) + dx*int(spacing);
            if (qx < 0 || qx >= int(w) || (dx == 0 && dy == 0)) continue;
            const u32 j = u32(qy)*w+u32(qx);
            const float4 sample = src[j];
            const F3 q = xyz(sample);
            const F3 qn = xyz(pixels[j].normal)*inv;
            const F3 dn = pn-qn;
            const float confidence = saturate(0.25f+dot(pn,qn));
            const F3 da = pa - xyz(pixels[j].albedo)*inv;
            // A bright outlier and its darker neighbour see the same
            // range kernel. A ceiling keeps noise near silhouettes local.
            const float ql = lum(q);
            const float s = fminf(1.5f*(p.w+sample.w),0.60f*(pl+ql)+0.005f);
            const float dl = fabsf(pl-ql)/(s + 0.005f*(pl+ql) + 1e-5f);
            const float t = taps[dx+1]*taps[dy+1]*confidence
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
    // Limit corrections at stable high-contrast features by the measured
    // standard error of this pixel, not by that of its neighbours.
    const float4 moment = pixels[i].color;
    const F3 raw = xyz(moment)*inv;
    const F3 smooth = v*vmax(pa,0.01f);
    const float l = lum(raw);
    const float se = sqrtf(fmaxf(0.0f,moment.w*inv-l*l)*inv);
    const float strength = saturate((1.5f*se+0.0002f)/(fabsf(l-lum(smooth))+1e-8f));
    dst[i] = f4(mix(raw,smooth,strength),1.0f);
}
