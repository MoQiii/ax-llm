#include "image_processor.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <vector>

#if defined(_OPENMP)
#include <omp.h>
#endif

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "files.hpp"

namespace {

// Sanity limits for sizes that come from images or model config.json: keep every byte count
// and index well inside 32-bit/size_t arithmetic and reject nonsense instead of allocating it.
constexpr int kMaxImageSide = 32768;
constexpr int kMaxPatchSize = 1024;
constexpr int kMaxPatchGroup = 64;  // merge_size / temporal_patch_size

inline bool image_dims_ok(int w, int h) { return w > 0 && h > 0 && w <= kMaxImageSide && h <= kMaxImageSide; }


// A minimal Pillow-compatible bicubic resizer for uint8 RGB images.
// Matches Pillow's `Image.resize(..., Image.Resampling.BICUBIC)` implementation (Pillow 12.x)
// based on src/libImaging/Resample.c.
//
// This exists because OpenCV's INTER_CUBIC differs from Pillow's bicubic kernel/rounding,
// and Qwen3-VL embedding alignment is sensitive to those small pixel-level differences.
struct PillowAxisCoeffs
{
    int ksize = 0;
    std::vector<int> bounds;         // [outSize * 2] => xmin, count
    std::vector<int32_t> coeffs_int; // [outSize * ksize], fixed-point normalized
};

constexpr int kPillowPrecisionBits = 22; // 32 - 8 - 2

static inline double pillow_bicubic_filter(double x)
{
    // https://en.wikipedia.org//wiki/Bicubic_interpolation#Bicubic_convolution_algorithm
    constexpr double a = -0.5;
    if (x < 0.0) x = -x;
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    if (x < 2.0) return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
    return 0.0;
}

static inline uint8_t pillow_clip8(int in)
{
    // Equivalent to Pillow's lookup-table clip8(in >> PRECISION_BITS).
    const int v = in >> kPillowPrecisionBits;
    if (v < 0) return 0;
    if (v > 255) return 255;
    return (uint8_t)v;
}

static bool pillow_precompute_axis_coeffs(int inSize, int outSize, PillowAxisCoeffs& out)
{
    if (inSize <= 0 || outSize <= 0) return false;

    const double in0 = 0.0;
    const double in1 = (double)inSize;
    double filterscale = (in1 - in0) / (double)outSize;
    const double scale = filterscale;
    if (filterscale < 1.0) filterscale = 1.0;

    const double support = 2.0 * filterscale; // bicubic support is 2.0
    const int ksize = (int)std::ceil(support) * 2 + 1;
    if (ksize <= 0) return false;

    out.ksize = ksize;
    out.bounds.assign((size_t)outSize * 2, 0);
    out.coeffs_int.assign((size_t)outSize * (size_t)ksize, 0);

    const double ss = 1.0 / filterscale;
    const double fixed_scale = (double)(1u << kPillowPrecisionBits);

    std::vector<double> tmp((size_t)ksize, 0.0);

    for (int xx = 0; xx < outSize; ++xx)
    {
        const double center = in0 + (xx + 0.5) * scale;
        double ww = 0.0;

        // Round the value (matches Pillow's (int)(... + 0.5) cast behavior).
        int xmin = (int)(center - support + 0.5);
        if (xmin < 0) xmin = 0;

        int xmax = (int)(center + support + 0.5);
        if (xmax > inSize) xmax = inSize;
        xmax -= xmin; // convert to count
        if (xmax < 0) xmax = 0;
        if (xmax > ksize) xmax = ksize;

        std::fill(tmp.begin(), tmp.end(), 0.0);
        for (int x = 0; x < xmax; ++x)
        {
            const double w = pillow_bicubic_filter((x + xmin - center + 0.5) * ss);
            tmp[(size_t)x] = w;
            ww += w;
        }

        if (ww != 0.0)
        {
            for (int x = 0; x < xmax; ++x) tmp[(size_t)x] /= ww;
        }

        out.bounds[(size_t)xx * 2 + 0] = xmin;
        out.bounds[(size_t)xx * 2 + 1] = xmax;

        int32_t* dst = out.coeffs_int.data() + (size_t)xx * (size_t)ksize;
        for (int x = 0; x < ksize; ++x)
        {
            const double v = tmp[(size_t)x] * fixed_scale;
            if (tmp[(size_t)x] < 0.0) dst[x] = (int32_t)(-0.5 + v);
            else dst[x] = (int32_t)(0.5 + v);
        }
    }

    return true;
}

#if defined(__ARM_NEON) || defined(__aarch64__)
static inline int32_t neon_hsum_s32(int32x4_t v)
{
#if defined(__aarch64__)
    return vaddvq_s32(v);
#else
    int32x2_t sum2 = vadd_s32(vget_low_s32(v), vget_high_s32(v));
    sum2 = vpadd_s32(sum2, sum2);
    return vget_lane_s32(sum2, 0);
#endif
}
#endif

// Core bit-exact Pillow bicubic resampler operating directly on 3/4-channel BGR or RGB rows
// without allocating an intermediate full-resolution RGBX copy buffer.
static bool pillow_resize_raw_to_rgb_u8(const uint8_t* src_base,
                                        size_t src_row_stride,
                                        int src_w,
                                        int src_h,
                                        int src_channels,
                                        bool swap_rb,
                                        std::vector<unsigned char>& output_rgb,
                                        int dst_w,
                                        int dst_h)
{
    if (!src_base || !image_dims_ok(src_w, src_h) || !image_dims_ok(dst_w, dst_h) || src_channels < 3) {
        return false;
    }

    const int c0_idx = swap_rb ? 2 : 0;
    const int c2_idx = swap_rb ? 0 : 2;

    // Fast path: identity geometry.
    if (src_w == dst_w && src_h == dst_h)
    {
        output_rgb.resize((size_t)dst_w * (size_t)dst_h * 3);
        const int nt = axcv::vision_effective_threads((size_t)src_w * (size_t)src_h, 32768);
        if (src_channels == 3 && !swap_rb && src_row_stride == (size_t)src_w * 3) {
            std::memcpy(output_rgb.data(), src_base, output_rgb.size());
            return true;
        }
#if defined(_OPENMP)
        #pragma omp parallel for schedule(static) num_threads(nt) if(nt > 1)
#endif
        for (int y = 0; y < src_h; ++y)
        {
            const uint8_t* sp = src_base + (size_t)y * src_row_stride;
            uint8_t* dp = output_rgb.data() + (size_t)y * (size_t)dst_w * 3;
            if (src_channels == 3 && swap_rb) {
                axcv::detail::swap_rb_row_3ch(sp, dp, dst_w);
            } else if (src_channels == 3) {
                std::memcpy(dp, sp, (size_t)dst_w * 3);
            } else {
                for (int x = 0; x < dst_w; ++x)
                {
                    const uint8_t* px = sp + (size_t)x * (size_t)src_channels;
                    dp[3 * x + 0] = px[c0_idx];
                    dp[3 * x + 1] = px[1];
                    dp[3 * x + 2] = px[c2_idx];
                }
            }
        }
        return true;
    }

    PillowAxisCoeffs xcoeff, ycoeff;
    if (!pillow_precompute_axis_coeffs(src_w, dst_w, xcoeff)) return false;
    if (!pillow_precompute_axis_coeffs(src_h, dst_h, ycoeff)) return false;

    // Horizontal pass -> contiguous RGB rows padded to 16-byte stride so the vertical
    // NEON pass can load 16 bytes per iteration cleanly.
    const size_t dst_row_bytes = (size_t)dst_w * 3;
    const size_t tmp_stride = (dst_row_bytes + 15u) & ~size_t(15u);
    std::vector<uint8_t> tmp_rgb((size_t)src_h * tmp_stride, 0);

    const size_t h_ops = (size_t)src_h * (size_t)dst_w * (size_t)std::max(1, xcoeff.ksize);
    const int nt_h = axcv::vision_effective_threads(h_ops, 131072);

#if defined(_OPENMP)
    #pragma omp parallel for schedule(static) num_threads(nt_h) if(nt_h > 1)
#endif
    for (int yy = 0; yy < src_h; ++yy)
    {
        const uint8_t* row = src_base + (size_t)yy * src_row_stride;
        uint8_t* out_row = tmp_rgb.data() + (size_t)yy * tmp_stride;
        for (int xx = 0; xx < dst_w; ++xx)
        {
            const int xmin = xcoeff.bounds[(size_t)xx * 2 + 0];
            const int xmax = xcoeff.bounds[(size_t)xx * 2 + 1];
            const int32_t* k = xcoeff.coeffs_int.data() + (size_t)xx * (size_t)xcoeff.ksize;

            int32_t ss0 = 1 << (kPillowPrecisionBits - 1);
            int32_t ss1 = 1 << (kPillowPrecisionBits - 1);
            int32_t ss2 = 1 << (kPillowPrecisionBits - 1);
            int x = 0;

#if defined(__ARM_NEON) || defined(__aarch64__)
            if (src_channels == 3 && xmax >= 8) {
                int32x4_t acc0 = vdupq_n_s32(0);
                int32x4_t acc1 = vdupq_n_s32(0);
                int32x4_t acc2 = vdupq_n_s32(0);
                for (; x + 8 <= xmax; x += 8) {
                    const uint8x8x3_t px = vld3_u8(row + (size_t)(xmin + x) * 3);
                    const uint8x8_t r8 = swap_rb ? px.val[2] : px.val[0];
                    const uint8x8_t g8 = px.val[1];
                    const uint8x8_t b8 = swap_rb ? px.val[0] : px.val[2];

                    const int32x4_t k_lo = vld1q_s32(k + x);
                    const int32x4_t k_hi = vld1q_s32(k + x + 4);

                    const uint16x8_t r16 = vmovl_u8(r8);
                    const uint16x8_t g16 = vmovl_u8(g8);
                    const uint16x8_t b16 = vmovl_u8(b8);

                    acc0 = vmlaq_s32(acc0, vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(r16))), k_lo);
                    acc0 = vmlaq_s32(acc0, vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(r16))), k_hi);

                    acc1 = vmlaq_s32(acc1, vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(g16))), k_lo);
                    acc1 = vmlaq_s32(acc1, vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(g16))), k_hi);

                    acc2 = vmlaq_s32(acc2, vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(b16))), k_lo);
                    acc2 = vmlaq_s32(acc2, vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(b16))), k_hi);
                }
                ss0 += neon_hsum_s32(acc0);
                ss1 += neon_hsum_s32(acc1);
                ss2 += neon_hsum_s32(acc2);
            }
#endif
            for (; x < xmax; ++x)
            {
                const uint8_t* px = row + (size_t)(x + xmin) * (size_t)src_channels;
                const int32_t kw = k[x];
                ss0 += (int32_t)px[c0_idx] * kw;
                ss1 += (int32_t)px[1] * kw;
                ss2 += (int32_t)px[c2_idx] * kw;
            }
            out_row[3 * xx + 0] = pillow_clip8(ss0);
            out_row[3 * xx + 1] = pillow_clip8(ss1);
            out_row[3 * xx + 2] = pillow_clip8(ss2);
        }
    }

    // Vertical pass -> RGB output [dst_h, dst_w, 3]
    output_rgb.resize((size_t)dst_h * dst_row_bytes);
    const size_t v_ops = (size_t)dst_h * dst_row_bytes * (size_t)std::max(1, ycoeff.ksize);
    const int nt_v = axcv::vision_effective_threads(v_ops, 131072);

#if defined(_OPENMP)
    #pragma omp parallel for schedule(static) num_threads(nt_v) if(nt_v > 1)
#endif
    for (int yy = 0; yy < dst_h; ++yy)
    {
        const int ymin = ycoeff.bounds[(size_t)yy * 2 + 0];
        const int ymax = ycoeff.bounds[(size_t)yy * 2 + 1];
        const int32_t* k = ycoeff.coeffs_int.data() + (size_t)yy * (size_t)ycoeff.ksize;

        uint8_t* out_row = output_rgb.data() + (size_t)yy * dst_row_bytes;
        size_t b = 0;

#if defined(__ARM_NEON) || defined(__aarch64__)
        const int32x4_t bias_v = vdupq_n_s32(1 << (kPillowPrecisionBits - 1));
        for (; b + 16 <= dst_row_bytes; b += 16)
        {
            int32x4_t acc0 = bias_v;
            int32x4_t acc1 = bias_v;
            int32x4_t acc2 = bias_v;
            int32x4_t acc3 = bias_v;
            for (int y = 0; y < ymax; ++y)
            {
                const uint8_t* tp = tmp_rgb.data() + (size_t)(y + ymin) * tmp_stride + b;
                const uint8x16_t pix = vld1q_u8(tp);
                const int32x4_t vw = vdupq_n_s32(k[y]);

                const uint16x8_t lo16 = vmovl_u8(vget_low_u8(pix));
                const uint16x8_t hi16 = vmovl_u8(vget_high_u8(pix));

                acc0 = vmlaq_s32(acc0, vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(lo16))), vw);
                acc1 = vmlaq_s32(acc1, vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(lo16))), vw);
                acc2 = vmlaq_s32(acc2, vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(hi16))), vw);
                acc3 = vmlaq_s32(acc3, vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(hi16))), vw);
            }
            const uint16x4_t u0 = vqmovun_s32(vshrq_n_s32(acc0, kPillowPrecisionBits));
            const uint16x4_t u1 = vqmovun_s32(vshrq_n_s32(acc1, kPillowPrecisionBits));
            const uint16x4_t u2 = vqmovun_s32(vshrq_n_s32(acc2, kPillowPrecisionBits));
            const uint16x4_t u3 = vqmovun_s32(vshrq_n_s32(acc3, kPillowPrecisionBits));

            const uint8x8_t out_lo = vqmovn_u16(vcombine_u16(u0, u1));
            const uint8x8_t out_hi = vqmovn_u16(vcombine_u16(u2, u3));
            vst1q_u8(out_row + b, vcombine_u8(out_lo, out_hi));
        }
#endif
        for (; b < dst_row_bytes; ++b)
        {
            int32_t ss = 1 << (kPillowPrecisionBits - 1);
            for (int y = 0; y < ymax; ++y)
            {
                const uint8_t px = tmp_rgb[(size_t)(y + ymin) * tmp_stride + b];
                ss += (int32_t)px * k[y];
            }
            out_row[b] = pillow_clip8(ss);
        }
    }

    return true;
}

static bool pillow_resize_bgr_to_rgb_u8(const axcv::Mat& src_bgr, std::vector<unsigned char>& output_rgb, int dst_w, int dst_h)
{
    const int src_w = axcv::width(src_bgr);
    const int src_h = axcv::height(src_bgr);
    const int channels = axcv::channels(src_bgr);
    if (!image_dims_ok(src_w, src_h) || !image_dims_ok(dst_w, dst_h) || channels < 3 || axcv::empty(src_bgr)) {
        return false;
    }
    return pillow_resize_raw_to_rgb_u8(axcv::row_ptr(src_bgr, 0),
                                       (size_t)axcv::step_bytes(src_bgr),
                                       src_w,
                                       src_h,
                                       channels,
                                       /*swap_rb=*/true,
                                       output_rgb,
                                       dst_w,
                                       dst_h);
}

static bool pillow_resize_rgb_u8(const std::vector<unsigned char>& src_rgb,
                                 int src_w,
                                 int src_h,
                                 std::vector<unsigned char>& output_rgb,
                                 int dst_w,
                                 int dst_h)
{
    if (!image_dims_ok(src_w, src_h) || !image_dims_ok(dst_w, dst_h) ||
        src_rgb.size() < (size_t)src_w * (size_t)src_h * 3) {
        return false;
    }
    if (src_w == dst_w && src_h == dst_h) {
        output_rgb = src_rgb;
        return true;
    }
    return pillow_resize_raw_to_rgb_u8(src_rgb.data(),
                                       (size_t)src_w * 3,
                                       src_w,
                                       src_h,
                                       /*src_channels=*/3,
                                       /*swap_rb=*/false,
                                       output_rgb,
                                       dst_w,
                                       dst_h);
}

} // namespace

std::vector<axcv::Mat> ReadImages(const std::string& path) {
    std::vector<axcv::Mat> src;

    if (is_file(path)) {
        axcv::Mat img = axcv::imread(path, axcv::IMREAD_COLOR);
        if (axcv::empty(img)) {
            std::cerr << "failed to read image: " << path << "\n";
            return {};
        }
        src.push_back(img);
        return src;
    }

    if (is_directory(path)) {
        auto paths = list_files(path);
        for (auto& p : paths) {
            axcv::Mat img = axcv::imread(p, axcv::IMREAD_COLOR);
            if (axcv::empty(img)) {
                std::cerr << "failed to read image: " << p << "\n";
                continue;
            }
            src.push_back(img);
        }
        return src;
    }

    std::cerr << "invalid path: " << path << "\n";
    return {};
}

int Qwen2VideoProcessor(std::vector<axcv::Mat>& src,
                        std::vector<std::vector<unsigned char>>& output,
                        int tgt_h, int tgt_w,
                        int temporal_patch_size,
                        int merge_size,
                        int patch_size) {
    if (src.empty()) return 0;
    if (!image_dims_ok(tgt_w, tgt_h) || patch_size <= 0 || patch_size > kMaxPatchSize ||
        merge_size <= 0 || merge_size > kMaxPatchGroup ||
        temporal_patch_size <= 0 || temporal_patch_size > kMaxPatchGroup) {
        std::fprintf(stderr, "[image_processor] invalid vision geometry: %dx%d patch=%d merge=%d temporal=%d\n",
                     tgt_w, tgt_h, patch_size, merge_size, temporal_patch_size);
        output.clear();
        return -1;
    }

    std::vector<std::vector<unsigned char>> imgs_resized(src.size());
    if (src.size() == 1) {
        if (!pillow_resize_bgr_to_rgb_u8(src[0], imgs_resized[0], tgt_w, tgt_h)) {
            return 0;
        }
    } else {
        int ok = 1;
        const int nt_frames = std::min<int>((int)src.size(), axcv::vision_omp_threads());
#if defined(_OPENMP)
        #pragma omp parallel for schedule(dynamic, 1) num_threads(nt_frames) if(nt_frames > 1) reduction(&:ok)
#endif
        for (int i = 0; i < (int)src.size(); ++i) {
            if (!pillow_resize_bgr_to_rgb_u8(src[(size_t)i], imgs_resized[(size_t)i], tgt_w, tgt_h)) {
                ok = 0;
            }
        }
        if (!ok) return 0;
    }

    if (imgs_resized.empty()) return 0;

    const size_t raw_frames = imgs_resized.size();
    size_t padded_frames = raw_frames;
    // Qwen patchifier expects a multiple of temporal_patch_size frames (pads by repeating last frame).
    if (temporal_patch_size > 1 && (padded_frames % (size_t)temporal_patch_size) != 0) {
        padded_frames += (size_t)temporal_patch_size - (padded_frames % (size_t)temporal_patch_size);
    }

    const int channel = 3;
    const int grid_t = (int)(padded_frames / (size_t)temporal_patch_size);
    const int grid_h = tgt_h / patch_size;
    const int grid_w = tgt_w / patch_size;
    const int merge_h = grid_h / merge_size;
    const int merge_w = grid_w / merge_size;
    const size_t patch_row_bytes = (size_t)patch_size * (size_t)channel;
    const size_t subpatch_bytes = (size_t)temporal_patch_size * (size_t)patch_size * patch_row_bytes;
    const size_t merge_block_bytes = (size_t)merge_size * (size_t)merge_size * subpatch_bytes;
    const size_t block_bytes = (size_t)merge_h * (size_t)merge_w * merge_block_bytes;

    output.clear();
    output.reserve((size_t)grid_t);

    // Fast contiguous row-slice path when compiled target dims align with patch_size
    // (always true for ViT grids; avoids allocating/copying the redundant `patches` buffer
    // and replaces 884k per-byte push_backs with contiguous patch_size*3 memcpy calls).
    const bool aligned_grid = (grid_h * patch_size == tgt_h) && (grid_w * patch_size == tgt_w);
    if (aligned_grid) {
        const size_t src_row_bytes = (size_t)tgt_w * (size_t)channel;
        const int total_merge_blocks = merge_h * merge_w;
        const int nt_patch = axcv::vision_effective_threads(block_bytes, 262144);

        for (int d0 = 0; d0 < grid_t; ++d0) {
            std::vector<unsigned char> out_t(block_bytes);
            unsigned char* out_base = out_t.data();

#if defined(_OPENMP)
            #pragma omp parallel for schedule(static) num_threads(nt_patch) if(nt_patch > 1 && total_merge_blocks > 1)
#endif
            for (int mb = 0; mb < total_merge_blocks; ++mb) {
                const int d2 = mb / merge_w;
                const int d5 = mb % merge_w;
                unsigned char* dst = out_base + (size_t)mb * merge_block_bytes;

                for (int d3 = 0; d3 < merge_size; ++d3) {
                    const int base_y = (d2 * merge_size + d3) * patch_size;
                    for (int d6 = 0; d6 < merge_size; ++d6) {
                        const size_t x_byte_offset = (size_t)((d5 * merge_size + d6) * patch_size) * (size_t)channel;
                        for (int d1 = 0; d1 < temporal_patch_size; ++d1) {
                            const size_t f_idx = std::min<size_t>((size_t)d0 * (size_t)temporal_patch_size + (size_t)d1,
                                                                  raw_frames - 1);
                            const unsigned char* frame_base = imgs_resized[f_idx].data();
                            for (int d4 = 0; d4 < patch_size; ++d4) {
                                const unsigned char* src_ptr =
                                    frame_base + (size_t)(base_y + d4) * src_row_bytes + x_byte_offset;
                                std::memcpy(dst, src_ptr, patch_row_bytes);
                                dst += patch_row_bytes;
                            }
                        }
                    }
                }
            }
            output.push_back(std::move(out_t));
        }
        return 0;
    }

    // Fallback for unaligned test dimensions: preserve exact flat-index semantics.
    while (imgs_resized.size() < padded_frames) {
        imgs_resized.push_back(imgs_resized.back());
    }
    std::vector<unsigned char> patches(imgs_resized.size() * (size_t)tgt_w * (size_t)tgt_h * (size_t)channel);
    for (size_t i = 0; i < imgs_resized.size(); ++i) {
        std::memcpy(patches.data() + i * (size_t)tgt_w * (size_t)tgt_h * (size_t)channel,
                    imgs_resized[i].data(),
                    (size_t)tgt_w * (size_t)tgt_h * (size_t)channel);
    }
    for (int d0 = 0; d0 < grid_t; d0++) {
        std::vector<unsigned char> out_t(block_bytes);
        size_t out_idx = 0;
        for (int d2 = 0; d2 < merge_h; d2++) {
            for (int d5 = 0; d5 < merge_w; d5++) {
                for (int d3 = 0; d3 < merge_size; d3++) {
                    for (int d6 = 0; d6 < merge_size; d6++) {
                        for (int d1 = 0; d1 < temporal_patch_size; d1++) {
                            for (int d4 = 0; d4 < patch_size; d4++) {
                                size_t idx = (size_t)d0 * temporal_patch_size * grid_h * patch_size * grid_w * patch_size * channel;
                                idx += (size_t)d1 * grid_h * patch_size * grid_w * patch_size * channel;
                                idx += (size_t)d2 * merge_size * patch_size * grid_w * patch_size * channel;
                                idx += (size_t)d3 * patch_size * grid_w * patch_size * channel;
                                idx += (size_t)d4 * grid_w * patch_size * channel;
                                idx += (size_t)d5 * merge_size * patch_size * channel;
                                idx += (size_t)d6 * patch_size * channel;
                                std::memcpy(out_t.data() + out_idx, patches.data() + idx, patch_row_bytes);
                                out_idx += patch_row_bytes;
                            }
                        }
                    }
                }
            }
        }
        output.push_back(std::move(out_t));
    }

    return 0;
}

int PaddleOCRVLImageProcessor(axcv::Mat& src,
                              std::vector<unsigned char>& output,
                              int tgt_h, int tgt_w,
                              int patch_size) {
    if (patch_size <= 0 || patch_size > kMaxPatchSize || !image_dims_ok(tgt_w, tgt_h)) {
        return -1;
    }
    // Match python/infer_axmodel.py: first resize the user image to 768x576,
    // then let the PaddleOCR processor resize to the compiled 756x588 grid.
    std::vector<unsigned char> base_rgb;
    if (!pillow_resize_bgr_to_rgb_u8(src, base_rgb, 768, 576)) {
        return -1;
    }

    std::vector<unsigned char> rgb;
    if (!pillow_resize_rgb_u8(base_rgb, 768, 576, rgb, tgt_w, tgt_h)) {
        return -1;
    }

    const int grid_h = tgt_h / patch_size;
    const int grid_w = tgt_w / patch_size;
    const int N = grid_h * grid_w;
    const int C = 3;
    const size_t patch_elems = (size_t)C * (size_t)patch_size * (size_t)patch_size;

    // Output layout: [N, C, pH, pW] matching PaddleOCR-VL VIT input format (1, N, C, pH, pW).
    output.resize((size_t)N * patch_elems);
    const int nt = axcv::vision_effective_threads(output.size(), 262144);

#if defined(_OPENMP)
    #pragma omp parallel for schedule(static) num_threads(nt) if(nt > 1)
#endif
    for (int n = 0; n < N; n++) {
        const int gh = n / grid_w;
        const int gw = n % grid_w;
        unsigned char* dst = output.data() + (size_t)n * patch_elems;
        size_t local_idx = 0;
        for (int c = 0; c < C; c++) {
            for (int ph = 0; ph < patch_size; ph++) {
                const int row = gh * patch_size + ph;
                const uint8_t* row_ptr = rgb.data() + (size_t)row * (size_t)tgt_w * (size_t)C + (size_t)gw * (size_t)patch_size * (size_t)C + c;
                for (int pw = 0; pw < patch_size; pw++) {
                    dst[local_idx++] = row_ptr[pw * C];
                }
            }
        }
    }

    return 0;
}

int LocateAnythingImageProcessor(axcv::Mat& src,
                                 std::vector<unsigned char>& output,
                                 int tgt_h, int tgt_w,
                                 int patch_size) {
    if (patch_size <= 0 || patch_size > kMaxPatchSize || !image_dims_ok(tgt_w, tgt_h)) {
        return -1;
    }
    // Direct port of infer_locateanything_axengine.py image_to_patches():
    // Pillow bicubic resize to tgt_w x tgt_h (560x560), then patchify channel-first
    // per patch into [N, C, pH, pW] (N = grid_h*grid_w). Normalization (pixel/127.5-1)
    // is applied by the caller via encode_block_normalized_float(mean=0.5, std=0.5).
    std::vector<unsigned char> rgb;
    if (!pillow_resize_bgr_to_rgb_u8(src, rgb, tgt_w, tgt_h)) {
        return -1;
    }

    const int grid_h = tgt_h / patch_size;
    const int grid_w = tgt_w / patch_size;
    const int N = grid_h * grid_w;
    const int C = 3;
    const size_t patch_elems = (size_t)C * (size_t)patch_size * (size_t)patch_size;

    output.resize((size_t)N * patch_elems);
    const int nt = axcv::vision_effective_threads(output.size(), 262144);

#if defined(_OPENMP)
    #pragma omp parallel for schedule(static) num_threads(nt) if(nt > 1)
#endif
    for (int n = 0; n < N; n++) {
        const int gh = n / grid_w;
        const int gw = n % grid_w;
        unsigned char* dst = output.data() + (size_t)n * patch_elems;
        size_t local_idx = 0;
        for (int c = 0; c < C; c++) {
            for (int ph = 0; ph < patch_size; ph++) {
                const int row = gh * patch_size + ph;
                const uint8_t* row_ptr = rgb.data() + (size_t)row * (size_t)tgt_w * (size_t)C + (size_t)gw * (size_t)patch_size * (size_t)C + c;
                for (int pw = 0; pw < patch_size; pw++) {
                    dst[local_idx++] = row_ptr[pw * C];
                }
            }
        }
    }

    return 0;
}

int Gemma4ImageProcessor(axcv::Mat& src,
                         std::vector<unsigned char>& output,
                         int tgt_h, int tgt_w,
                         int patch_size) {
    if (!image_dims_ok(tgt_w, tgt_h) || patch_size <= 0 || patch_size > kMaxPatchSize) {
        std::fprintf(stderr, "[image_processor] invalid vision geometry: %dx%d patch=%d\n", tgt_w, tgt_h, patch_size);
        output.clear();
        return -1;
    }
    axcv::Mat img_rs;
    if (axcv::width(src) != tgt_w || axcv::height(src) != tgt_h) {
        axcv::resize(src, img_rs, tgt_w, tgt_h);
    } else {
        img_rs = src;
    }

    axcv::Mat rgb;
    axcv::cvtColorBGR2RGB(img_rs, rgb);

    const int grid_h = tgt_h / patch_size;
    const int grid_w = tgt_w / patch_size;
    const size_t patch_row_bytes = (size_t)patch_size * 3;
    const size_t pixel_dim = (size_t)patch_size * patch_row_bytes;
    output.resize((size_t)grid_h * (size_t)grid_w * pixel_dim);

    unsigned char* dst = output.data();
    for (int gh = 0; gh < grid_h; ++gh) {
        for (int gw = 0; gw < grid_w; ++gw) {
            const size_t col_offset = (size_t)gw * patch_row_bytes;
            for (int ph = 0; ph < patch_size; ++ph) {
                const int row = gh * patch_size + ph;
                const uint8_t* row_ptr = axcv::row_ptr(rgb, row) + col_offset;
                std::memcpy(dst, row_ptr, patch_row_bytes);
                dst += patch_row_bytes;
            }
        }
    }

    return 0;
}

int MiniCPMV46ImageProcessor(axcv::Mat& src,
                             std::vector<unsigned char>& output,
                             int tgt_h,
                             int tgt_w,
                             int patch_size) {
    std::vector<unsigned char> rgb;
    if (!pillow_resize_bgr_to_rgb_u8(src, rgb, tgt_w, tgt_h)) {
        return -1;
    }

    if (patch_size <= 0 || tgt_h % patch_size != 0 || tgt_w % patch_size != 0) {
        return -1;
    }

    const int channels = 3;
    const int grid_h = tgt_h / patch_size;
    const int grid_w = tgt_w / patch_size;

    // Match transformers MiniCPMV4_6ImageProcessor.reshape_by_patch:
    // unfold [C,H,W] -> [C, patch_h, num_patches, patch_w] -> [C, patch_h, -1].
    output.resize((size_t)channels * (size_t)patch_size * (size_t)grid_h *
                  (size_t)grid_w * (size_t)patch_size);

    const size_t row_elems = (size_t)grid_h * (size_t)grid_w * (size_t)patch_size;
    const int nt = axcv::vision_effective_threads(output.size(), 262144);

#if defined(_OPENMP)
    #pragma omp parallel for collapse(2) schedule(static) num_threads(nt) if(nt > 1)
#endif
    for (int c = 0; c < channels; ++c) {
        for (int ph = 0; ph < patch_size; ++ph) {
            unsigned char* dst = output.data() + ((size_t)c * (size_t)patch_size + (size_t)ph) * row_elems;
            size_t local_idx = 0;
            for (int gh = 0; gh < grid_h; ++gh) {
                const int y = gh * patch_size + ph;
                const unsigned char* src_row = rgb.data() + (size_t)y * (size_t)tgt_w * 3 + c;
                for (int x = 0; x < grid_w * patch_size; ++x) {
                    dst[local_idx++] = src_row[(size_t)x * 3];
                }
            }
        }
    }

    return 0;
}

static std::vector<axcv::Mat> splitImageSafe(axcv::Mat src, int rows, int cols, int tile_w, int tile_h) {
    std::vector<axcv::Mat> subImages;

    const int full_w = std::max(1, tile_w) * cols;
    const int full_h = std::max(1, tile_h) * rows;

    // SmolVLM2 reference: first resize to (2*tile_w)x(2*tile_h) then split to 2x2 tiles.
    if (axcv::width(src) != full_w || axcv::height(src) != full_h) {
        axcv::Mat img_rs;
        axcv::resize(src, img_rs, full_w, full_h);
        src = std::move(img_rs);
    }

    const int subHeight = axcv::height(src) / rows;
    const int subWidth = axcv::width(src) / cols;

    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            int x = j * subWidth;
            int y = i * subHeight;
            int w = (j == cols - 1) ? axcv::width(src) - x : subWidth;
            int h = (i == rows - 1) ? axcv::height(src) - y : subHeight;

            if (x >= 0 && y >= 0 && x + w <= axcv::width(src) && y + h <= axcv::height(src)) {
                axcv::Mat subImage = axcv::crop_clone(src, x, y, w, h);
                if (axcv::width(subImage) != tile_w || axcv::height(subImage) != tile_h) {
                    axcv::Mat rs;
                    axcv::resize(subImage, rs, tile_w, tile_h);
                    subImage = std::move(rs);
                }
                subImages.push_back(std::move(subImage));
            }
        }
    }

    return subImages;
}

int Smolvlm2ImageProcessor(std::vector<axcv::Mat>& src,
                           std::vector<std::vector<unsigned char>>& output,
                           int tgt_w,
                           int tgt_h) {
    if (src.empty()) return 0;
    tgt_w = std::max(1, tgt_w);
    tgt_h = std::max(1, tgt_h);

    std::vector<axcv::Mat> resized;
    resized.reserve(src.size() * 5);

    for (auto& img : src) {
        auto splited = splitImageSafe(img, 2, 2, tgt_w, tgt_h);
        resized.insert(resized.end(), splited.begin(), splited.end());
        if (axcv::width(img) != tgt_w || axcv::height(img) != tgt_h) {
            axcv::Mat rs;
            axcv::resize(img, rs, tgt_w, tgt_h);
            img = std::move(rs);
        }
        resized.push_back(img);
    }

    output.clear();
    output.reserve(resized.size());
    for (auto& img : resized) {
        std::vector<unsigned char> imgdata;
        imgdata.resize((size_t)tgt_w * (size_t)tgt_h * 3);
        // Pack in row-major contiguous.
        for (int r = 0; r < tgt_h; ++r) {
            const uint8_t* sp = axcv::row_ptr(img, r);
            std::memcpy(imgdata.data() + (size_t)r * (size_t)tgt_w * 3, sp, (size_t)tgt_w * 3);
        }
        output.push_back(std::move(imgdata));
    }

    return 0;
}

int Smolvlm2VideoProcessor(std::vector<axcv::Mat>& src,
                           std::vector<std::vector<unsigned char>>& output,
                           int tgt_w,
                           int tgt_h) {
    if (src.empty()) return 0;
    tgt_w = std::max(1, tgt_w);
    tgt_h = std::max(1, tgt_h);

    output.clear();
    output.reserve(src.size());

    for (auto& img : src) {
        if (axcv::width(img) != tgt_w || axcv::height(img) != tgt_h) {
            axcv::Mat rs;
            axcv::resize(img, rs, tgt_w, tgt_h);
            img = std::move(rs);
        }
        std::vector<unsigned char> imgdata;
        imgdata.resize((size_t)tgt_w * (size_t)tgt_h * 3);
        for (int r = 0; r < tgt_h; ++r) {
            const uint8_t* sp = axcv::row_ptr(img, r);
            std::memcpy(imgdata.data() + (size_t)r * (size_t)tgt_w * 3, sp, (size_t)tgt_w * 3);
        }
        output.push_back(std::move(imgdata));
    }

    return 0;
}
