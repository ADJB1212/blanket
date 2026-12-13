// Staged automatic enhancement shared by Metal and CUDA. Stages and controls
// follow blanket_gpu::protocol::auto; constants match crates/enhance/src/auto.
// Working images are RGBA float: sRGB colors in 0..1, gray replicated, and
// coverage in alpha. One thread writes one output pixel unless noted.
#ifdef __METAL_VERSION__
#define AUTO_DEVICE device
#define AUTO_PARAMS constant
#define AUTO_INLINE inline
#define AUTO_CONSTANT constant
#else
#define AUTO_DEVICE
#define AUTO_PARAMS
#define AUTO_INLINE __device__ __forceinline__
#define AUTO_CONSTANT constexpr
#endif

AUTO_CONSTANT uint AUTO_PREPARE = 0, AUTO_CONTINUITY = 1, AUTO_HISTOGRAM = 2, AUTO_MERGE = 3, AUTO_THUMBNAIL = 4, AUTO_APPLY = 5;
AUTO_CONSTANT uint AUTO_FILL_DOWN = 6, AUTO_FILL_UP = 7, AUTO_NOISE = 8, AUTO_DENOISE = 9, AUTO_STATS = 10, AUTO_TONES = 11;
AUTO_CONSTANT uint AUTO_LAPLACIAN = 12, AUTO_DOWNSAMPLE = 13, AUTO_ACCUMULATE = 14, AUTO_COLLAPSE = 15, AUTO_EXCESS = 16;
AUTO_CONSTANT uint AUTO_TARGET = 17, AUTO_COMPOSE = 18;
AUTO_CONSTANT uint AUTO_BINS = 4096, AUTO_KNOTS = 256, AUTO_BLOCK = 8, AUTO_BANDS = 5;
AUTO_CONSTANT int AUTO_SEARCH = 10;
AUTO_CONSTANT float AUTO_LUMA_R = 0.299f, AUTO_LUMA_G = 0.587f, AUTO_LUMA_B = 0.114f;
AUTO_CONSTANT float AUTO_RATIO_FLOOR = 0.02f, AUTO_LOG_FLOOR = 0.05f, AUTO_CLARITY = 0.3f, AUTO_DETAIL = 0.3f;
AUTO_CONSTANT float AUTO_STEP = AUTO_DETAIL / 3.0f, AUTO_KNEE = 0.8f;
AUTO_CONSTANT float AUTO_DETAIL_FLOOR = 0.02f, AUTO_DETAIL_CEILING = 0.2f;
AUTO_CONSTANT float AUTO_FALLOFF = 1.0f / (8.0f * 0.55f * 0.55f), AUTO_REMOVED = 0.92f;
// Mean absolute Laplacian-difference response to deviation, per 8x8 block.
AUTO_CONSTANT float AUTO_NOISE_SCALE = 1.2533141f / 6.0f / 64.0f;
// Finite markers survive relaxed math: hidden pixels and empty luma extrema.
AUTO_CONSTANT float AUTO_HIDDEN = -1e30f, AUTO_FAR = 1e6f;

#ifdef __METAL_VERSION__
AUTO_INLINE float auto_exp(float x) {
    return exp(x);
}
AUTO_INLINE float auto_log(float x) {
    return log(x);
}
AUTO_INLINE float auto_sqrt(float x) {
    return sqrt(x);
}
AUTO_INLINE float auto_abs(float x) {
    return fabs(x);
}
AUTO_INLINE float auto_round(float x) {
    return round(x);
}
#else
AUTO_INLINE float auto_exp(float x) {
    return expf(x);
}
AUTO_INLINE float auto_log(float x) {
    return logf(x);
}
AUTO_INLINE float auto_sqrt(float x) {
    return sqrtf(x);
}
AUTO_INLINE float auto_abs(float x) {
    return fabsf(x);
}
AUTO_INLINE float auto_round(float x) {
    return roundf(x);
}
#endif

AUTO_INLINE uint auto_clamp(int value, uint size) {
    return uint(clamp(value, 0, int(size) - 1));
}

AUTO_INLINE float auto_luma(AUTO_DEVICE const float *pixel, uint colors) {
    return colors == 3 ? AUTO_LUMA_R * pixel[0] + AUTO_LUMA_G * pixel[1] + AUTO_LUMA_B * pixel[2] : pixel[0];
}

// Levels controls: black, white, offset, slope, toe, shoulder.
AUTO_INLINE float auto_levels(AUTO_DEVICE const float *levels, float value) {
    float anchor = clamp(value, levels[0], levels[1]);
    float base = levels[2] + levels[3] * (anchor - levels[0]);
    float tail = value - anchor;
    float bend = tail < 0.0f ? levels[4] : levels[5];
    return tail == 0.0f ? base : base + levels[3] * tail / (1.0f + bend * auto_abs(tail));
}

AUTO_INLINE float auto_curve(AUTO_DEVICE const float *knots, float value) {
    float position = clamp(value, 0.0f, 1.0f) * float(AUTO_KNOTS);
    uint index = min(uint(position), AUTO_KNOTS - 1);
    return knots[index] + (position - float(index)) * (knots[index + 1] - knots[index]);
}

// Remapped log-tone difference of the local Laplacian filter.
AUTO_INLINE float auto_shape(float d, float restore, float core) {
    float squared = d * d;
    float limited = AUTO_DETAIL * d / auto_sqrt(AUTO_DETAIL * AUTO_DETAIL + squared);
    float bump = 1.0f + squared / (AUTO_DETAIL * AUTO_DETAIL);
    float texture = d * squared / ((squared + core * core) * bump * bump);
    return restore * limited + AUTO_CLARITY * texture;
}

AUTO_INLINE float auto_noise(AUTO_DEVICE const float *bands, float luma) {
    float position = clamp(luma * float(AUTO_BANDS) - 0.5f, 0.0f, float(AUTO_BANDS - 1));
    uint index = uint(position);
    float low = bands[index], high = bands[min(index + 1, AUTO_BANDS - 1)];
    return low + (position - float(index)) * (high - low);
}

// Level-zero samples come from the guide and base; higher levels store them.
AUTO_INLINE float auto_current(AUTO_DEVICE const float *image, uint pixel, bool first, AUTO_DEVICE const float *v) {
    AUTO_DEVICE const float *sample = image + 4 * pixel;
    return first ? sample[3] + auto_shape(sample[0] - v[0], v[1], v[2]) : sample[2];
}

// 5-tap binomial halving with replicated borders, rows before columns.
AUTO_INLINE float auto_down(AUTO_DEVICE const float *image, uint width, uint height, uint channel, bool first, AUTO_DEVICE const float *v, uint x,
                            uint y) {
    float rows[5];
    for (int r = 0; r < 5; ++r) {
        uint row = auto_clamp(int(2 * y) + r - 2, height) * width;
        float taps[5];
        for (int t = 0; t < 5; ++t) {
            uint pixel = row + auto_clamp(int(2 * x) + t - 2, width);
            taps[t] = first ? auto_current(image, pixel, true, v) : image[4 * pixel + channel];
        }
        rows[r] = (taps[0] + taps[4] + 4.0f * (taps[1] + taps[3]) + 6.0f * taps[2]) / 16.0f;
    }
    return (rows[0] + rows[4] + 4.0f * (rows[1] + rows[3]) + 6.0f * rows[2]) / 16.0f;
}

// Doubling that matches auto_down, rows before columns.
AUTO_INLINE float auto_up_row(AUTO_DEVICE const float *image, uint width, uint row, uint channel, uint x) {
    int i = int(x / 2);
    float b = image[4 * (row * width + uint(i)) + channel];
    float c = image[4 * (row * width + auto_clamp(i + 1, width)) + channel];
    if (x % 2 == 1)
        return (b + c) / 2.0f;
    float a = image[4 * (row * width + auto_clamp(i - 1, width)) + channel];
    return (a + 6.0f * b + c) / 8.0f;
}

AUTO_INLINE float auto_up(AUTO_DEVICE const float *image, uint width, uint height, uint channel, uint x, uint y) {
    int i = int(y / 2);
    float b = auto_up_row(image, width, uint(i), channel, x);
    float c = auto_up_row(image, width, auto_clamp(i + 1, height), channel, x);
    if (y % 2 == 1)
        return (b + c) / 2.0f;
    float a = auto_up_row(image, width, auto_clamp(i - 1, height), channel, x);
    return (a + 6.0f * b + c) / 8.0f;
}

AUTO_INLINE void auto_store(AUTO_DEVICE float *dst, uint pixel, float r, float g, float b, float a) {
    dst[4 * pixel] = r;
    dst[4 * pixel + 1] = g;
    dst[4 * pixel + 2] = b;
    dst[4 * pixel + 3] = a;
}

// Non-local means at one pixel. Patch distances use replicated borders and
// are scaled by the noise expected at the pixel's brightness.
AUTO_INLINE void auto_denoise(AUTO_DEVICE const float *src, AUTO_DEVICE float *dst, uint width, uint height, AUTO_DEVICE const float *v, uint x,
                              uint y) {
    uint colors = uint(v[6]);
    int patch = int(v[5]), taps = 2 * patch + 1;
    AUTO_DEVICE const float *center = src + 4 * (y * width + x);
    float luma = 0.0f;
    for (uint c = 0; c < colors; ++c)
        luma += center[c];
    float sigma = max(auto_noise(v, luma / float(colors)), 1e-6f);
    float inverse = 1.0f / (sigma * sigma * float(colors * uint(taps * taps)));
    float sum[3] = {0.0f, 0.0f, 0.0f};
    float total = 0.0f, best = 0.0f;
    for (int dy = -AUTO_SEARCH; dy <= AUTO_SEARCH; ++dy) {
        for (int dx = -AUTO_SEARCH; dx <= AUTO_SEARCH; ++dx) {
            if (dx == 0 && dy == 0)
                continue;
            float distance = 0.0f;
            for (int ty = -patch; ty <= patch; ++ty) {
                uint a_row = auto_clamp(int(y) + ty, height) * width;
                uint b_row = auto_clamp(int(y) + dy + ty, height) * width;
                for (int tx = -patch; tx <= patch; ++tx) {
                    AUTO_DEVICE const float *a = src + 4 * (a_row + auto_clamp(int(x) + tx, width));
                    AUTO_DEVICE const float *b = src + 4 * (b_row + auto_clamp(int(x) + dx + tx, width));
                    for (uint c = 0; c < colors; ++c) {
                        float difference = a[c] - b[c];
                        distance += difference * difference;
                    }
                }
            }
            // Two noisy copies of one patch differ by twice the variance.
            float ramp = max(1.0f - max(distance * inverse - 2.0f, 0.0f) * AUTO_FALLOFF, 0.0f);
            ramp *= ramp;
            ramp *= ramp;
            float weight = ramp * ramp;
            AUTO_DEVICE const float *match = src + 4 * (auto_clamp(int(y) + dy, height) * width + auto_clamp(int(x) + dx, width));
            for (uint c = 0; c < colors; ++c)
                sum[c] += weight * match[c];
            total += weight;
            best = max(best, weight);
        }
    }
    // The center counts as much as its best match.
    float own = max(best, 1e-6f), result[3];
    for (uint c = 0; c < 3; ++c) {
        uint k = min(c, colors - 1);
        result[c] = center[k] + AUTO_REMOVED * ((sum[k] + own * center[k]) / (total + own) - center[k]);
    }
    auto_store(dst, y * width + x, result[0], result[1], result[2], center[3]);
}

// Immerkaer noise response of one 8x8 block: (mean, variance), or a negative
// mean when the block or its border touches hidden pixels.
AUTO_INLINE void auto_block(AUTO_DEVICE const float *src, AUTO_DEVICE float *dst, uint width, uint colors, uint block, uint blocks) {
    uint left = 1 + AUTO_BLOCK * (block % blocks), top = 1 + AUTO_BLOCK * (block / blocks);
    for (uint y = top - 1; y < top + AUTO_BLOCK + 1; ++y)
        for (uint x = left - 1; x < left + AUTO_BLOCK + 1; ++x)
            if (!(src[4 * (y * width + x) + 3] > 0.0f)) {
                dst[2 * block] = -1.0f;
                dst[2 * block + 1] = 0.0f;
                return;
            }
    float variance = 0.0f, mean = 0.0f;
    for (uint c = 0; c < colors; ++c) {
        float response = 0.0f;
        for (uint y = top; y < top + AUTO_BLOCK; ++y) {
            for (uint x = left; x < left + AUTO_BLOCK; ++x) {
                AUTO_DEVICE const float *a = src + 4 * ((y - 1) * width + x) + c;
                AUTO_DEVICE const float *b = src + 4 * (y * width + x) + c;
                AUTO_DEVICE const float *d = src + 4 * ((y + 1) * width + x) + c;
                float cross = a[0] + d[0] + b[-4] + b[4];
                float corners = a[-4] + a[4] + d[-4] + d[4];
                response += auto_abs(corners - 2.0f * cross + 4.0f * b[0]);
                mean += b[0];
            }
        }
        response *= AUTO_NOISE_SCALE;
        variance += response * response;
    }
    dst[2 * block] = mean / float(colors * AUTO_BLOCK * AUTO_BLOCK);
    dst[2 * block + 1] = variance / float(colors);
}

// Weighted histograms of `channels` values, one row of bins per thread.
AUTO_INLINE void auto_histogram(AUTO_DEVICE const float *src, AUTO_DEVICE float *dst, uint count, uint channels, uint row, uint rows) {
    AUTO_DEVICE float *bins = dst + row * AUTO_BINS * channels;
    for (uint bin = 0; bin < AUTO_BINS * channels; ++bin)
        bins[bin] = 0.0f;
    uint chunk = (count + rows - 1) / rows, start = row * chunk, end = min(start + chunk, count);
    for (uint pixel = start; pixel < end; ++pixel) {
        float weight = src[4 * pixel + 3];
        if (weight > 0.0f)
            for (uint c = 0; c < channels; ++c)
                bins[c * AUTO_BINS + uint(auto_round(clamp(src[4 * pixel + c], 0.0f, 1.0f) * float(AUTO_BINS - 1)))] += weight;
    }
}

AUTO_INLINE float auto_excess(float excess) {
    return excess > 0.0f ? 0.5f + 0.5f * excess / (1.0f + excess) : 0.0f;
}

// Compress tones beyond the knees; controls hold (active, bend) per side.
AUTO_INLINE float auto_contain(float tone, AUTO_DEVICE const float *v) {
    float excess = tone - AUTO_KNEE;
    if (v[0] > 0.0f && excess > 0.0f)
        tone = AUTO_KNEE + excess / (1.0f + v[1] * excess);
    excess = 1.0f - tone - AUTO_KNEE;
    if (v[2] > 0.0f && excess > 0.0f)
        tone = 1.0f - (AUTO_KNEE + excess / (1.0f + v[3] * excess));
    return tone;
}

// Blend original samples toward the target and restore the source layout.
// Controls: strength, maximum, colors, six levels, vibrance, key count, keys.
template <typename T>
AUTO_INLINE void auto_compose(AUTO_DEVICE const T *src, AUTO_DEVICE T *dst, AUTO_DEVICE const float *other, AUTO_PARAMS const uint *p,
                              AUTO_DEVICE const float *v, uint i) {
    if (i >= p[3] * p[4])
        return;
    uint channels = p[2], colors = uint(v[2]), keys = uint(v[10]);
    float strength = v[0], maximum = v[1];
    float original[4], output[4];
    for (uint c = 0; c < channels; ++c) {
        float sample = float(src[i * channels + c]);
        original[c] = is_same_v<T, float> ? auto_round(sample * maximum) : sample;
        output[c] = original[c];
    }
    AUTO_DEVICE const float *planes = other + 4 * i;
    if (planes[3] > AUTO_HIDDEN) {
        float target = clamp(planes[3], 0.0f, 1.0f);
        float values[3] = {target, target, target};
        if (colors == 3) {
            float gray = auto_luma(planes, 3), lowest = 0.0f, highest = 0.0f;
            for (uint c = 0; c < 3; ++c) {
                lowest = min(lowest, planes[c] - gray);
                highest = max(highest, planes[c] - gray);
            }
            // Stretching scales color with luma. Later tone changes act as
            // exposure changes, which keep color ratios.
            float exposure = (target + AUTO_RATIO_FLOOR) / (auto_levels(v + 3, gray) + AUTO_RATIO_FLOOR);
            float spread = 1.0f - (highest - lowest);
            float scale = v[6] * exposure * (1.0f + v[9] * spread * spread);
            // Keep hue by shrinking all three offsets together at gamut limits.
            if (lowest < 0.0f)
                scale = min(scale, target / -lowest);
            if (highest > 0.0f)
                scale = min(scale, (1.0f - target) / highest);
            for (uint c = 0; c < 3; ++c)
                values[c] = target + scale * (planes[c] - gray);
        }
        for (uint c = 0; c < colors; ++c)
            output[c] = clamp(auto_round(original[c] + strength * (values[c] * maximum - original[c])), 0.0f, maximum);
        // A visible pixel must not round onto the transparency key.
        bool keyed = keys > 0;
        for (uint c = 0; c < keys; ++c)
            keyed = keyed && output[c] == v[11 + c];
        for (uint c = 0; keyed && c < keys; ++c) {
            float key = v[11 + c];
            if (original[c] != key) {
                output[c] = original[c] < key ? key - 1.0f : key + 1.0f;
                keyed = false;
            }
        }
    }
    for (uint c = 0; c < channels; ++c)
        dst[i * channels + c] = T(is_same_v<T, float> ? output[c] / maximum : output[c]);
}

AUTO_INLINE void auto_stage(AUTO_DEVICE const float *src, AUTO_DEVICE float *dst, AUTO_DEVICE const float *other, AUTO_PARAMS const uint *p,
                            AUTO_DEVICE const float *v, uint i) {
    uint width = p[0], height = p[1], dw = p[3], dh = p[4], stage = p[6], option = p[7];
    if (stage == AUTO_COMPOSE) {
        auto_compose(src, dst, other, p, v, i);
        return;
    }
    if (stage == AUTO_HISTOGRAM) {
        if (i < dh)
            auto_histogram(src, dst, width * height, option, i, dh);
        return;
    }
    if (stage == AUTO_NOISE) {
        if (i < dw / 2 * dh)
            auto_block(src, dst, width, uint(v[0]), i, dw / 2);
        return;
    }
    if (i >= dw * dh)
        return;
    uint x = i % dw, y = i / dw;
    AUTO_DEVICE const float *pixel = src + 4 * i;
    switch (stage) {
    case AUTO_PREPARE: {
        uint channels = p[2], keys = uint(v[1]);
        AUTO_DEVICE const float *sample = src + i * channels;
        float r = sample[0], g = channels >= 3 ? sample[1] : r, b = channels >= 3 ? sample[2] : r;
        float weight = channels == 4 ? sample[3] : 1.0f;
        bool keyed = keys > 0;
        for (uint c = 0; c < keys; ++c)
            keyed = keyed && auto_round(sample[c] * v[0]) == v[2 + c];
        auto_store(dst, i, r, g, b, keyed ? 0.0f : weight);
        return;
    }
    case AUTO_CONTINUITY: {
        // Flat fills repeat samples exactly; clipped pixels count half.
        float weight = pixel[3], flat = 0.0f, total = 0.0f;
        if (weight > 0.0f && x + 1 < width) {
            float tolerance = 0.5f / v[0];
            bool black = max(max(pixel[0], pixel[1]), pixel[2]) <= tolerance;
            bool white = min(min(pixel[0], pixel[1]), pixel[2]) >= 1.0f - tolerance;
            total = black || white ? 1.0f : 2.0f;
            bool same = true;
            for (uint n = 0; n < 2; ++n) {
                if (n == 1 && y + 1 == height)
                    break;
                AUTO_DEVICE const float *next = pixel + 4 * (n == 0 ? 1 : width);
                same = same && (!(next[3] > 0.0f) || (next[0] == pixel[0] && next[1] == pixel[1] && next[2] == pixel[2] && next[3] == pixel[3]));
            }
            flat = same ? total : 0.0f;
        }
        auto_store(dst, i, flat, total, weight > 0.0f ? 0.0f : 1.0f, weight);
        return;
    }
    case AUTO_MERGE: {
        float sum = 0.0f;
        for (uint row = 0; row < height; ++row)
            sum += src[row * width + i];
        dst[i] = sum;
        return;
    }
    case AUTO_THUMBNAIL: {
        float sum[3] = {0.0f, 0.0f, 0.0f}, count = 0.0f;
        for (uint row = y * option; row < (y + 1) * option; ++row) {
            for (uint col = x * option; col < (x + 1) * option; ++col) {
                AUTO_DEVICE const float *sample = src + 4 * (row * width + col);
                if (sample[3] > 0.0f) {
                    count += 1.0f;
                    for (uint c = 0; c < 3; ++c)
                        sum[c] += sample[c];
                }
            }
        }
        float scale = count > 0.0f ? count : 1.0f;
        auto_store(dst, i, sum[0] / scale, sum[1] / scale, sum[2] / scale, count);
        return;
    }
    case AUTO_APPLY:
        auto_store(dst, i, max(pixel[0] - v[0], 0.0f) * v[3], max(pixel[1] - v[1], 0.0f) * v[4], max(pixel[2] - v[2], 0.0f) * v[5], pixel[3]);
        return;
    case AUTO_FILL_DOWN: {
        float sum[3] = {0.0f, 0.0f, 0.0f}, count = 0.0f;
        for (uint row = 2 * y; row < min(2 * y + 2, height); ++row) {
            for (uint col = 2 * x; col < min(2 * x + 2, width); ++col) {
                AUTO_DEVICE const float *sample = src + 4 * (row * width + col);
                if (sample[3] > 0.0f) {
                    count += 1.0f;
                    for (uint c = 0; c < 3; ++c)
                        sum[c] += sample[c];
                }
            }
        }
        if (count > 0.0f)
            auto_store(dst, i, sum[0] / count, sum[1] / count, sum[2] / count, 1.0f);
        else
            auto_store(dst, i, 0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }
    case AUTO_FILL_UP: {
        AUTO_DEVICE const float *fill = pixel[3] > 0.0f ? pixel : other + 4 * ((y / 2) * ((width + 1) / 2) + x / 2);
        auto_store(dst, i, fill[0], fill[1], fill[2], pixel[3]);
        return;
    }
    case AUTO_DENOISE:
        if (y >= option && float(y) < v[7])
            auto_denoise(src, dst, width, height, v, x, y);
        else
            auto_store(dst, i, other[4 * i], other[4 * i + 1], other[4 * i + 2], other[4 * i + 3]);
        return;
    case AUTO_STATS: {
        uint colors = uint(v[0]);
        float weight = pixel[3];
        if (option == 1) {
            float luma = auto_luma(pixel, colors);
            auto_store(dst, i, weight > 0.0f ? luma : AUTO_FAR, weight > 0.0f ? luma : -AUTO_FAR, 0.0f, 0.0f);
            return;
        }
        float darkest = pixel[0], brightest = pixel[0];
        for (uint c = 1; c < colors; ++c) {
            darkest = min(darkest, pixel[c]);
            brightest = max(brightest, pixel[c]);
        }
        auto_store(dst, i, darkest, brightest, weight * (brightest - darkest), weight);
        return;
    }
    case AUTO_TONES: {
        // Detail weights tones toward the textured subject.
        uint colors = uint(v[6]);
        float tone = auto_levels(v, auto_luma(pixel, colors)), detail = 0.0f;
        if (option == 1) {
            uint cx = clamp(x, 1u, width - 2), cy = clamp(y, 1u, height - 2), center = cy * width + cx;
            float right = auto_levels(v, auto_luma(src + 4 * (center + 1), colors));
            float left = auto_levels(v, auto_luma(src + 4 * (center - 1), colors));
            float down = auto_levels(v, auto_luma(src + 4 * (center + width), colors));
            float up = auto_levels(v, auto_luma(src + 4 * (center - width), colors));
            detail = auto_abs(right - left) + auto_abs(down - up);
        }
        float weight = pixel[3] > 0.0f ? pixel[3] * (AUTO_DETAIL_FLOOR + min(detail, AUTO_DETAIL_CEILING)) : 0.0f;
        auto_store(dst, i, tone, 0.0f, 0.0f, weight);
        return;
    }
    case AUTO_LAPLACIAN: {
        float log_tone = auto_log(max(pixel[0], 0.0f) + AUTO_LOG_FLOOR);
        float base = auto_log(auto_curve(v, auto_exp(log_tone) - AUTO_LOG_FLOOR) + AUTO_LOG_FLOOR);
        auto_store(dst, i, log_tone, 0.0f, 0.0f, base);
        return;
    }
    case AUTO_DOWNSAMPLE: {
        if (option == 0) {
            auto_store(dst, i, auto_down(src, width, height, 0, false, v, x, y), 0.0f, 0.0f, 0.0f);
            return;
        }
        AUTO_DEVICE const float *keep = other + 4 * i;
        auto_store(dst, i, keep[0], keep[1], auto_down(src, width, height, 2, option == 2, v, x, y), keep[3]);
        return;
    }
    case AUTO_ACCUMULATE: {
        // Interpolate between neighboring references by the guide.
        float weight = max(1.0f - auto_abs(pixel[0] - v[0]) / AUTO_STEP, 0.0f), detail = 0.0f;
        if (weight > 0.0f) {
            float current = auto_current(src, i, (option & 2) != 0, v);
            float smooth = (option & 1) != 0 ? 0.0f : auto_up(other, (width + 1) / 2, (height + 1) / 2, 2, x, y);
            detail = weight * (current - smooth);
        }
        auto_store(dst, i, pixel[0], pixel[1] + detail, pixel[2], pixel[3]);
        return;
    }
    case AUTO_COLLAPSE:
        auto_store(dst, i, pixel[0], pixel[1] + auto_up(other, (width + 1) / 2, (height + 1) / 2, 1, x, y), pixel[2], pixel[3]);
        return;
    case AUTO_EXCESS: {
        float tone = auto_exp(pixel[1]) - AUTO_LOG_FLOOR;
        auto_store(dst, i, auto_excess(tone - 1.0f), auto_excess(-tone), 0.0f, 1.0f);
        return;
    }
    case AUTO_TARGET: {
        AUTO_DEVICE const float *tone = other + 4 * i;
        float target = option == 0 ? auto_curve(v, tone[0]) : auto_contain(auto_exp(tone[1]) - AUTO_LOG_FLOOR, v);
        auto_store(dst, i, pixel[0], pixel[1], pixel[2], pixel[3] > 0.0f ? target : AUTO_HIDDEN);
        return;
    }
    default:
        return;
    }
}

#ifdef __METAL_VERSION__
kernel void auto_u8(device const uchar *s [[buffer(0)]], device uchar *d [[buffer(1)]], device const float *o [[buffer(2)]],
                    constant uint *p [[buffer(3)]], device const float *v [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    auto_compose(s, d, o, p, v, i);
}
kernel void auto_f32(device const float *s [[buffer(0)]], device float *d [[buffer(1)]], device const float *o [[buffer(2)]],
                     constant uint *p [[buffer(3)]], device const float *v [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    auto_stage(s, d, o, p, v, i);
}
#else
extern "C" __global__ void auto_u8(const uchar *src, uchar *dst, const float *other, const uint *p, const float *v) {
    auto_compose(src, dst, other, p, v, blockIdx.x * blockDim.x + threadIdx.x);
}
extern "C" __global__ void auto_f32(const float *src, float *dst, const float *other, const uint *p, const float *v) {
    auto_stage(src, dst, other, p, v, blockIdx.x * blockDim.x + threadIdx.x);
}
#endif
#undef AUTO_DEVICE
#undef AUTO_PARAMS
#undef AUTO_INLINE
#undef AUTO_CONSTANT
