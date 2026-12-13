#include <initializer_list>
#include <vector>

#define __device__
#define __global__
#define __forceinline__ inline __attribute__((always_inline))
struct Dim {
    unsigned x;
};
Dim blockIdx{0}, blockDim{1}, threadIdx{0};

#include "../src/kernels.cu"

template <typename T> bool statistics_match_serial() {
    for (uint channels = 1; channels <= 4; channels++) {
        for (uint pixels : {1u, 37u, 1031u}) {
            std::vector<T> source(pixels * channels + 2);
            for (uint i = 0; i < source.size(); i++)
                source[i] = T((i * 37 + i / 11) % 16);
            for (uint kind : {0u, 1u}) {
                if (kind == 1 && !is_same_v<T, uchar>)
                    continue;
                uint fields = kind == 1 ? HISTOGRAM_BINS : STATISTICS_FIELDS;
                uint p[8] = {pixels, 1, channels, fields, channels, 29, kind, 0};
                float controls[1] = {0};
                std::vector<float> expected(fields * channels);
                for (uint i = 0; i < channels; i++)
                    process(source.data() + 1, reinterpret_cast<T *>(expected.data()), source.data() + 1, p, controls, i);
                for (uint blocks : {1u, 2u, 7u}) {
                    p[7] = blocks;
                    std::vector<float> partials(fields * channels * blocks + 2, -123);
                    std::vector<float> output(fields * channels + 2, -123);
                    for (uint i = 0; i <= channels * blocks; i++)
                        process(source.data() + 1, reinterpret_cast<T *>(partials.data() + 1), source.data() + 1, p, controls, i);
                    for (uint i = 0; i <= fields * channels; i++) {
                        blockIdx.x = i;
                        finish_statistics(partials.data() + 1, output.data() + 1, p);
                    }
                    if (partials.front() != -123 || partials.back() != -123 || output.front() != -123 || output.back() != -123)
                        return false;
                    for (uint i = 0; i < expected.size(); i++) {
                        if (kind == 1 || i % fields == fields - 1) {
                            if (as_type<uint>(output[i + 1]) != as_type<uint>(expected[i]))
                                return false;
                        } else if (abs(output[i + 1] - expected[i]) > max(0.001f, abs(expected[i]) * 1e-5f))
                            return false;
                    }
                }
            }
        }
    }
    return true;
}

void run_auto(const float *src, float *dst, const float *other, const uint *p, const float *v, uint threads) {
    for (uint i = 0; i < threads; i++) {
        blockIdx.x = i;
        auto_f32(src, dst, other, p, v);
    }
}

int auto_stages_match_reference() {
    {
        // Row partials merge into the serial weighted histogram.
        uint pixels = 37, rows = 4;
        std::vector<float> source(pixels * 4);
        std::vector<double> expected(2 * AUTO_BINS);
        for (uint j = 0; j < pixels; j++) {
            float *pixel = source.data() + 4 * j;
            pixel[0] = float(j % 11) / 10.0f;
            pixel[1] = 1.5f - float(j % 7) / 4.0f;
            pixel[3] = float(j % 3) / 2.0f;
            for (uint c = 0; c < 2; c++)
                expected[c * AUTO_BINS + uint(roundf(clamp(pixel[c], 0.0f, 1.0f) * 4095.0f))] += pixel[3];
        }
        std::vector<float> partials(2 * AUTO_BINS * rows + 1, -123), merged(2 * AUTO_BINS + 1, -123);
        uint histogram[8] = {pixels, 1, 4, 2 * AUTO_BINS, rows, 31, AUTO_HISTOGRAM, 2};
        float controls[1] = {0};
        run_auto(source.data(), partials.data(), source.data(), histogram, controls, rows + 1);
        uint merge[8] = {2 * AUTO_BINS, rows, 1, 2 * AUTO_BINS, 1, 31, AUTO_MERGE, 0};
        run_auto(partials.data(), merged.data(), partials.data(), merge, controls, 2 * AUTO_BINS + 1);
        if (partials.back() != -123 || merged.back() != -123)
            return 20;
        for (uint bin = 0; bin < 2 * AUTO_BINS; bin++)
            if (abs(double(merged[bin]) - expected[bin]) > 1e-5)
                return 21;
    }
    {
        // Pyramid steps reproduce constants at odd sizes.
        uint width = 9, height = 7, cw = 5, ch = 4;
        std::vector<float> fine(width * height * 4, 0.37f), coarse(cw * ch * 4, 0.37f), down(cw * ch * 4), up(width * height * 4);
        float controls[3] = {0, 1, 0.01f};
        uint p[8] = {width, height, 4, cw, ch, 31, AUTO_DOWNSAMPLE, 0};
        run_auto(fine.data(), down.data(), fine.data(), p, controls, cw * ch);
        uint q[8] = {width, height, 4, width, height, 31, AUTO_COLLAPSE, 0};
        run_auto(fine.data(), up.data(), coarse.data(), q, controls, width * height);
        for (uint j = 0; j < cw * ch; j++)
            if (abs(down[4 * j] - 0.37f) > 1e-6f)
                return 22;
        for (uint j = 0; j < width * height; j++)
            if (abs(up[4 * j + 1] - 0.74f) > 1e-6f || up[4 * j] != 0.37f)
                return 23;
    }
    {
        // Hidden pixels take the mean of the nearest visible region.
        float fine[16] = {0.2f, 0.4f, 0.6f, 1, 9, 9, 9, 0, 9, 9, 9, 0, 0.4f, 0.6f, 0.8f, 0.5f}, coarse[4], filled[16];
        float controls[1] = {0};
        uint down[8] = {2, 2, 4, 1, 1, 31, AUTO_FILL_DOWN, 0}, up[8] = {2, 2, 4, 2, 2, 31, AUTO_FILL_UP, 0};
        run_auto(fine, coarse, fine, down, controls, 1);
        run_auto(fine, filled, coarse, up, controls, 4);
        if (abs(filled[4] - 0.3f) > 1e-6f || abs(filled[10] - 0.7f) > 1e-6f || filled[7] != 0 || filled[0] != 0.2f || filled[15] != 0.5f)
            return 24;
    }
    {
        // The transparency key hides matching pixels.
        float samples[6] = {0.5f, 0.25f, 1.0f, 0.5f, 0.25f, 0.0f}, working[8];
        float controls[5] = {4, 3, 2, 1, 4};
        uint p[8] = {2, 1, 3, 2, 1, 31, AUTO_PREPARE, 0};
        run_auto(samples, working, samples, p, controls, 2);
        if (working[3] != 0.0f || working[7] != 1.0f || working[4] != 0.5f)
            return 25;
    }
    {
        // Visible pixels step off the key; hidden pixels keep their samples.
        uchar source[3] = {100, 128, 7}, output[3] = {};
        float target[12] = {0.5f, 0.5f, 0.5f, 128.0f / 255.0f, 0.5f, 0.5f, 0.5f, 1.0f, 0, 0, 0, AUTO_HIDDEN};
        float controls[14] = {1, 255, 1, 0, 1, 0, 1, 0, 0, 0, 1, 128, 0, 0};
        uint p[8] = {3, 1, 1, 3, 1, 31, AUTO_COMPOSE, 0};
        for (uint i = 0; i < 4; i++) {
            blockIdx.x = i;
            auto_u8(source, output, target, p, controls);
        }
        if (output[0] != 127 || output[1] != 255 || output[2] != 7)
            return 26;
    }
    return 0;
}

int main() {
    if (int failure = auto_stages_match_reference())
        return failure;
    {
        uchar source[] = {0, 255, 255, 0};
        float output[] = {-1, -1, -1, -1, -1};
        uint parameters[] = {2, 1, 1, 2, 1, 2, 0, 1, 10};
        float controls[] = {0.25f, 0.5f, 0, 0, 2, 1, 1, 0, 0.5f, 0, 1, 0, 1, 0, 2, 1, 1, 0, 0, 0, 1, 0};
        for (uint i = 0; i < 5; ++i)
            augment_pixel(source, output, parameters, controls, i);
        if (output[0] != 0.5f || output[1] != 1.5f || output[2] != -0.5f || output[3] != -0.5f || output[4] != -1)
            return 17;
    }
    {
        uchar source[18] = {20, 10, 20, 10, 20, 10, 20, 10, 150, 173, 20, 10, 20, 10, 20, 10, 20, 10};
        uchar output[18] = {};
        uint p[8] = {3, 3, 2, 3, 3, 10, 0, 0};
        float factor[1] = {0};
        for (uint i = 0; i < 18; i++)
            process(source, output, source, p, factor, i);
        for (uint i = 0; i < 18; i++)
            if (output[i] != (i % 2 ? source[i] : 0))
                return 15;
        p[5] = 22;
        p[6] = 2;
        for (uint i = 0; i < 18; i++)
            process(source, output, source, p, factor, i);
        for (uint i = 0; i < 18; i++)
            if (output[i] != (i == 8 ? 70 : source[i]))
                return 16;
    }
    for (uint channels : {3u, 4u}) {
        for (uint count : {1u, 15u, 16u, 17u, 33u}) {
            std::vector<uchar> source(count * channels + 2, 173);
            std::vector<float> output(count + 2, -123);
            for (uint i = 0; i < count * channels; i++)
                source[i + 1] = uchar((i * 37 + i / 11) % 256);
            uint p[8] = {count, 1, channels, count, 1, 14, 4, 0};
            float controls[1] = {0};
            for (uint i = 0; i <= count; i++)
                convert_image(source.data() + 1, output.data() + 1, p, controls, i);
            for (uint i = 0; i < count; i++) {
                uint base = 1 + i * channels;
                float expected = float(uint(source[base]) * 299 + uint(source[base + 1]) * 587 + uint(source[base + 2]) * 114) / 1000.0f;
                if (output[i + 1] != expected)
                    return 13;
            }
            if (output.front() != -123 || output.back() != -123 || source.front() != 173 || source.back() != 173)
                return 14;
        }
    }
    for (uint channels : {2u, 4u}) {
        uchar background[4] = {40, 50, 60, 0}, source[4] = {90, 100, 110, 0}, output[6] = {173, 173, 173, 173, 173, 173};
        background[channels - 1] = source[channels - 1] = 0;
        uint p[8] = {1, 1, channels, 1, 1, 3, 0, 0};
        float controls[1] = {0};
        for (uint i = 0; i <= channels; i++)
            process(background, output + 1, source, p, controls, i);
        for (uint i = 0; i < channels; i++)
            if (output[i + 1] != background[i])
                return 9;
        if (output[0] != 173 || output[channels + 1] != 173)
            return 10;
    }
    for (float alpha : {1.0f, 2.0f, INFINITY}) {
        float background[4] = {NAN, INFINITY, -INFINITY, 1}, source[4] = {0.2f, 0.3f, 0.4f, alpha};
        float output[6] = {-123, 0, 0, 0, 0, -123}, controls[1] = {0};
        uint p[8] = {1, 1, 4, 1, 1, 3, 0, 0};
        for (uint i = 0; i <= 4; i++)
            process(background, output + 1, source, p, controls, i);
        for (uint i = 0; i < 4; i++)
            if (output[i + 1] != (i == 3 ? 1.0f : source[i]))
                return 11;
        if (output[0] != -123 || output[5] != -123)
            return 12;
    }
    if (!statistics_match_serial<uchar>() || !statistics_match_serial<float>())
        return 7;
    {
        float samples[3] = {1, NAN, INFINITY}, partials[21], output[7];
        uint p[8] = {3, 1, 1, 7, 1, 29, 0, 3};
        float controls[1] = {0};
        for (uint i = 0; i < 3; i++)
            process(samples, partials, samples, p, controls, i);
        blockIdx.x = 0;
        finish_statistics(partials, output, p);
        if (!isnan(output[0]) || !isnan(output[1]) || !isnan(output[2]) || as_type<uint>(output[6]) != 3)
            return 8;
    }
    uchar source[4] = {0, 1, 127, 255}, output[4] = {};
    uint parameters[8] = {4, 1, 1, 4, 1, 11, 0, 0};
    float controls[1] = {0};
    for (uint i = 0; i < 4; i++) {
        blockIdx.x = i;
        image_u8(source, output, source, parameters, controls);
        if (output[i] != 255 - source[i])
            return 1;
    }
    float floating[4] = {};
    parameters[5] = 14;
    parameters[6] = 4;
    for (uint i = 0; i < 4; i++) {
        blockIdx.x = i;
        convert_u8_f32(source, floating, source, parameters, controls);
        if (floating[i] != float(source[i]))
            return 2;
    }
    uint tile[11] = {4, 1, 1, 4, 1, 1, 0, 2, 0, 2, 1};
    float tile_output[4] = {-1, -1, -1, -1};
    for (uint i = 0; i < 3; i++) {
        blockIdx.x = i;
        tile_u8(source, output, tile);
        tile_f32(floating, tile_output, tile);
    }
    if (output[0] != 255 || output[1] != 254 || output[2] != 1 || output[3] != 127)
        return 3;
    if (tile_output[0] != -1 || tile_output[1] != -1 || tile_output[2] != 1 || tile_output[3] != 127)
        return 4;
    for (uint channels = 1; channels <= 4; channels++) {
        for (uint width : {1u, 15u, 16u, 17u, 31u, 32u, 33u}) {
            uint height = 17, count = width * height * channels;
            uchar input[2246], result[2246];
            for (uint j = 0; j < count + 2; j++)
                input[j] = uchar(j * 37 + j / 11);
            for (uint axis = 0; axis < 2; axis++) {
                for (uint radius : {32u, 128u, 10000000u}) {
                    uint scale = BOX_SCALE / (2 * radius + 2);
                    float weights[2] = {float(scale), float((BOX_SCALE - (2 * radius + 1) * scale) / 2)};
                    uint p[8] = {width, height, channels, width, height, 18, radius, axis};
                    for (uint j = 0; j < count + 2; j++)
                        result[j] = 173;
                    for (uint j = 0; j <= count; j++) {
                        blockIdx.x = j;
                        image_u8(input + 1, result + 1, input + 1, p, weights);
                    }
                    if (result[0] != 173 || result[count + 1] != 173)
                        return 5;
                    for (uint j = 0; j < count; j++) {
                        uint band = j % channels, x = (j / channels) % width, y = j / (channels * width);
                        int64 pos = axis == 0 ? x : y, last = (axis == 0 ? width : height) - 1;
                        uint base = axis == 0 ? y * width * channels + band : x * channels + band;
                        uint stride = axis == 0 ? channels : width * channels, sum = 0;
                        for (int64 t = max(0ll, pos - radius); t <= min(last, pos + radius); t++)
                            sum += input[1 + base + uint(t) * stride];
                        sum += input[1 + base] * uint(max(0ll, int64(radius) - pos));
                        sum += input[1 + base + uint(last) * stride] * uint(max(0ll, pos + radius - last));
                        uint left = base + uint(clamp(pos - radius - 1, 0ll, last)) * stride;
                        uint right = base + uint(clamp(pos + radius + 1, 0ll, last)) * stride;
                        uint fixed = sum * uint(weights[0]) + (uint(input[1 + left]) + uint(input[1 + right])) * uint(weights[1]) + BOX_ROUND;
                        if (result[1 + j] != uchar(fixed >> BOX_BITS))
                            return 6;
                    }
                }
            }
        }
    }
    return 0;
}
