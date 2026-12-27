// Only the nine coordinate words cross the bus. Expand in device memory
// before tracing, without a floating point conversion or quantization.
// A grid is 256 pixels wide; the last row and the last slab may be short.
extern "C" __global__ void expand_rt(const u32* src, u32* dst, u32 first, u32 count) {
    const u32 x = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 y = blockIdx.y * blockDim.y + threadIdx.y;
    const u32 t = 256u * y + x;
    if (t >= count) return;
    const u32 i = first + t;
    src += 9u * t;
    dst += 16u * i;
    for (u32 k = 0; k < 9; ++k) dst[k] = src[k];
    for (u32 k = 0; k < 3; ++k) dst[9+k] = src[6+k];
    dst[12] = 0; dst[13] = i; dst[14] = i; dst[15] = 9;
}
