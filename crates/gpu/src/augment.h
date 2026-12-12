// One thread per output pixel. Both backends use packed NCHW or NHWC.
#ifdef __METAL_VERSION__
#define AUG_DEVICE device
#define AUG_PARAMS constant
#define AUG_INLINE inline
#else
#define AUG_DEVICE
#define AUG_PARAMS
#define AUG_INLINE __device__ __forceinline__
#endif

template <typename T>
AUG_INLINE void augment_pixel(AUG_DEVICE const T *src, AUG_DEVICE float *dst, AUG_PARAMS const uint *p, AUG_DEVICE const float *values, uint i) {
    uint width = p[0], height = p[1], channels = p[2], dw = p[3], dh = p[4];
    uint plane = dw * dh, n = i / plane;
    if (n >= p[5])
        return;
    uint pixel = i % plane;
    float x = float(pixel % dw) + 0.5f, y = float(pixel / dw) + 0.5f;
    // Mean/std pairs, then crop and affine records. Zero stride shares defaults.
    AUG_DEVICE const float *box = values + 2 * channels + p[8] * n;
    AUG_DEVICE const float *a = box + 4;
    float u = a[0] * x + a[1] * y + a[2];
    float v = a[3] * x + a[4] * y + a[5];
    float w = box[2] - box[0], h = box[3] - box[1];
    float sx = clamp(u * (w / float(dw)) - 0.5f, 0.0f, w - 1.0f);
    float sy = clamp(v * (h / float(dh)) - 0.5f, 0.0f, h - 1.0f);
    uint left = uint(box[0]) + uint(sx), top = uint(box[1]) + uint(sy);
    uint right = min(left + 1, uint(box[2]) - 1), bottom = min(top + 1, uint(box[3]) - 1);
    float fx = sx - float(uint(sx)), fy = sy - float(uint(sy));
    uint step = p[6] ? 1 : channels;
    uint dx = (right - left) * step, dy = (bottom - top) * width * step;
    uint area = width * height;
    uint base = n * area * channels + (top * width + left) * step;
    for (uint c = 0; c < channels; ++c) {
        uint k = base + (p[6] ? c * area : c);
        float row0 = mix(float(src[k]), float(src[k + dx]), fx);
        float row1 = mix(float(src[k + dy]), float(src[k + dy + dx]), fx);
        float sample = mix(row0, row1, fy);
        if (is_same_v<T, uchar>)
            sample *= 1.0f / 255.0f;
        uint out = p[7] ? (n * channels + c) * plane + pixel : i * channels + c;
        dst[out] = (sample - values[2 * c]) / values[2 * c + 1];
    }
}

#ifdef __METAL_VERSION__
#define AUG_KERNEL(name, T)                                                                                                                          \
    kernel void name(device const T *s [[buffer(0)]],                                                                                                \
                     device float *d [[buffer(1)]],                                                                                                  \
                     constant uint *p [[buffer(2)]],                                                                                                 \
                     device const float *v [[buffer(3)]],                                                                                            \
                     uint i [[thread_position_in_grid]]) {                                                                                           \
        augment_pixel(s, d, p, v, i);                                                                                                                \
    }
#else
#define AUG_KERNEL(name, T)                                                                                                                          \
    extern "C" __global__ void name(const T *s, float *d, const uint *p, const float *v) {                                                           \
        augment_pixel(s, d, p, v, blockIdx.x * blockDim.x + threadIdx.x);                                                                            \
    }
#endif
AUG_KERNEL(augment_u8, uchar)
AUG_KERNEL(augment_f32, float)
#if defined(__METAL_VERSION__) || defined(__CUDACC__)
AUG_KERNEL(augment_f16, half)
#endif
#undef AUG_KERNEL
#undef AUG_DEVICE
#undef AUG_PARAMS
#undef AUG_INLINE
