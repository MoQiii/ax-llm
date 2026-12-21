// Regression guard for vision preprocessing layout and bit-exact SIMD/OpenMP parity.
//
// Background:
// 1) A bug once shipped where the channel loop (d8) was hoisted out of the innermost
//    position in Qwen2VideoProcessor, producing a channel-PLANAR tensor instead of
//    channel-INTERLEAVED HWC-per-patch.
// 2) Multi-threaded OpenMP + ARM NEON optimizations across Pillow bicubic resize,
//    patchifiers, and SimpleCV wrappers must preserve 100% bit-exactness (0-bit drift)
//    against the original single-threaded scalar reference implementation.
//
// This test is host- and board-runnable and needs no NPU hardware.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "ax_cv.hpp"
#include "image_processor.hpp"

// Build a synthetic BGR image. Each channel occupies a distinct value range for
// channel-interleave checks when rich_pattern=false, or full [0,255] high-frequency
// gradients when rich_pattern=true (to stress bicubic negative lobes and clamping).
static axcv::Mat make_synthetic_image(int H, int W, bool rich_pattern = false, int seed = 0)
{
#if defined(AXLLM_USE_OPENCV)
    axcv::Mat m(H, W, CV_8UC3);
#else
    axcv::Mat m(H, W, 3);
#endif
    for (int y = 0; y < H; ++y) {
        uint8_t* row = axcv::row_ptr(m, y);
        for (int x = 0; x < W; ++x) {
            if (!rich_pattern) {
                const int p = (y * W + x) % 40;
                row[3 * x + 0] = (uint8_t)(0 + p);    // B in [0,39]
                row[3 * x + 1] = (uint8_t)(100 + p);  // G in [100,139]
                row[3 * x + 2] = (uint8_t)(200 + p);  // R in [200,239]
            } else {
                const uint32_t h = (uint32_t)(y * 1315423911u) ^ (uint32_t)(x * 2654435761u) ^ (uint32_t)(seed * 97531u);
                row[3 * x + 0] = (uint8_t)((h & 0xFFu) ^ (uint32_t)((x + y) & 0xFF));
                row[3 * x + 1] = (uint8_t)(((h >> 8) & 0xFFu) ^ (uint32_t)((x * 3 - y) & 0xFF));
                row[3 * x + 2] = (uint8_t)(((h >> 16) & 0xFFu) ^ (uint32_t)((y * 5 + x) & 0xFF));
            }
        }
    }
    return m;
}

namespace scalar_ref {

constexpr int kPrecBits = 22;

struct AxisCoeffs {
    int ksize = 0;
    std::vector<int> bounds;
    std::vector<int32_t> coeffs_int;
};

static inline double bicubic_filter(double x)
{
    constexpr double a = -0.5;
    if (x < 0.0) x = -x;
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    if (x < 2.0) return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
    return 0.0;
}

static inline uint8_t clip8(int in)
{
    const int v = in >> kPrecBits;
    if (v < 0) return 0;
    if (v > 255) return 255;
    return (uint8_t)v;
}

static void precompute_axis(int inSize, int outSize, AxisCoeffs& out)
{
    double filterscale = (double)inSize / (double)outSize;
    const double scale = filterscale;
    if (filterscale < 1.0) filterscale = 1.0;
    const double support = 2.0 * filterscale;
    const int ksize = (int)std::ceil(support) * 2 + 1;

    out.ksize = ksize;
    out.bounds.assign((size_t)outSize * 2, 0);
    out.coeffs_int.assign((size_t)outSize * (size_t)ksize, 0);

    const double ss = 1.0 / filterscale;
    const double fixed_scale = (double)(1u << kPrecBits);
    std::vector<double> tmp((size_t)ksize, 0.0);

    for (int xx = 0; xx < outSize; ++xx) {
        const double center = (xx + 0.5) * scale;
        double ww = 0.0;
        int xmin = (int)(center - support + 0.5);
        if (xmin < 0) xmin = 0;
        int xmax = (int)(center + support + 0.5);
        if (xmax > inSize) xmax = inSize;
        xmax -= xmin;
        if (xmax < 0) xmax = 0;
        if (xmax > ksize) xmax = ksize;

        std::fill(tmp.begin(), tmp.end(), 0.0);
        for (int x = 0; x < xmax; ++x) {
            const double w = bicubic_filter((x + xmin - center + 0.5) * ss);
            tmp[(size_t)x] = w;
            ww += w;
        }
        if (ww != 0.0) {
            for (int x = 0; x < xmax; ++x) tmp[(size_t)x] /= ww;
        }
        out.bounds[(size_t)xx * 2 + 0] = xmin;
        out.bounds[(size_t)xx * 2 + 1] = xmax;
        int32_t* dst = out.coeffs_int.data() + (size_t)xx * (size_t)ksize;
        for (int x = 0; x < ksize; ++x) {
            const double v = tmp[(size_t)x] * fixed_scale;
            dst[x] = (tmp[(size_t)x] < 0.0) ? (int32_t)(-0.5 + v) : (int32_t)(0.5 + v);
        }
    }
}

// Original unoptimized RGBX scalar reference.
static void pillow_resize_rgbx_ref(const uint8_t* src_ptr,
                                   size_t src_stride,
                                   int src_w,
                                   int src_h,
                                   int channels,
                                   bool swap_rb,
                                   std::vector<unsigned char>& out_rgb,
                                   int dst_w,
                                   int dst_h)
{
    const size_t src_step = (size_t)src_w * 4;
    std::vector<uint8_t> src_rgbx((size_t)src_h * src_step);
    for (int y = 0; y < src_h; ++y) {
        const uint8_t* sp = src_ptr + (size_t)y * src_stride;
        uint8_t* dp = src_rgbx.data() + (size_t)y * src_step;
        for (int x = 0; x < src_w; ++x) {
            const uint8_t* px = sp + (size_t)x * (size_t)channels;
            dp[4 * x + 0] = swap_rb ? px[2] : px[0];
            dp[4 * x + 1] = px[1];
            dp[4 * x + 2] = swap_rb ? px[0] : px[2];
            dp[4 * x + 3] = 0;
        }
    }
    if (src_w == dst_w && src_h == dst_h) {
        out_rgb.resize((size_t)dst_w * (size_t)dst_h * 3);
        for (int y = 0; y < src_h; ++y) {
            for (int x = 0; x < src_w; ++x) {
                const uint8_t* px = src_rgbx.data() + (size_t)y * src_step + (size_t)x * 4;
                out_rgb[((size_t)y * dst_w + x) * 3 + 0] = px[0];
                out_rgb[((size_t)y * dst_w + x) * 3 + 1] = px[1];
                out_rgb[((size_t)y * dst_w + x) * 3 + 2] = px[2];
            }
        }
        return;
    }

    AxisCoeffs xc, yc;
    precompute_axis(src_w, dst_w, xc);
    precompute_axis(src_h, dst_h, yc);

    const size_t tmp_step = (size_t)dst_w * 4;
    std::vector<uint8_t> tmp_rgbx((size_t)src_h * tmp_step, 0);
    for (int yy = 0; yy < src_h; ++yy) {
        const uint8_t* row = src_rgbx.data() + (size_t)yy * src_step;
        uint8_t* out_row = tmp_rgbx.data() + (size_t)yy * tmp_step;
        for (int xx = 0; xx < dst_w; ++xx) {
            const int xmin = xc.bounds[(size_t)xx * 2 + 0];
            const int xmax = xc.bounds[(size_t)xx * 2 + 1];
            const int32_t* k = xc.coeffs_int.data() + (size_t)xx * (size_t)xc.ksize;
            int ss0 = 1 << (kPrecBits - 1), ss1 = ss0, ss2 = ss0;
            for (int x = 0; x < xmax; ++x) {
                const uint8_t* px = row + (size_t)(x + xmin) * 4;
                const int32_t kw = k[x];
                ss0 += (int)px[0] * kw;
                ss1 += (int)px[1] * kw;
                ss2 += (int)px[2] * kw;
            }
            out_row[4 * xx + 0] = clip8(ss0);
            out_row[4 * xx + 1] = clip8(ss1);
            out_row[4 * xx + 2] = clip8(ss2);
            out_row[4 * xx + 3] = 0;
        }
    }

    out_rgb.resize((size_t)dst_h * (size_t)dst_w * 3);
    for (int yy = 0; yy < dst_h; ++yy) {
        const int ymin = yc.bounds[(size_t)yy * 2 + 0];
        const int ymax = yc.bounds[(size_t)yy * 2 + 1];
        const int32_t* k = yc.coeffs_int.data() + (size_t)yy * (size_t)yc.ksize;
        uint8_t* out_row = out_rgb.data() + (size_t)yy * (size_t)dst_w * 3;
        for (int xx = 0; xx < dst_w; ++xx) {
            int ss0 = 1 << (kPrecBits - 1), ss1 = ss0, ss2 = ss0;
            for (int y = 0; y < ymax; ++y) {
                const uint8_t* px = tmp_rgbx.data() + (size_t)(y + ymin) * tmp_step + (size_t)xx * 4;
                const int32_t kw = k[y];
                ss0 += (int)px[0] * kw;
                ss1 += (int)px[1] * kw;
                ss2 += (int)px[2] * kw;
            }
            out_row[3 * xx + 0] = clip8(ss0);
            out_row[3 * xx + 1] = clip8(ss1);
            out_row[3 * xx + 2] = clip8(ss2);
        }
    }
}

static void qwen2_patchify_ref(const std::vector<axcv::Mat>& src,
                               std::vector<std::vector<unsigned char>>& output,
                               int tgt_h, int tgt_w, int tp, int merge, int patch)
{
    std::vector<std::vector<unsigned char>> resized;
    for (const auto& img : src) {
        std::vector<unsigned char> rgb;
        pillow_resize_rgbx_ref(axcv::row_ptr(img, 0), (size_t)axcv::step_bytes(img),
                               axcv::width(img), axcv::height(img), axcv::channels(img),
                               true, rgb, tgt_w, tgt_h);
        resized.push_back(std::move(rgb));
    }
    while (tp > 1 && (resized.size() % (size_t)tp) != 0) {
        resized.push_back(resized.back());
    }
    const int C = 3;
    const int grid_t = (int)resized.size() / tp;
    const int grid_h = tgt_h / patch;
    const int grid_w = tgt_w / patch;
    output.clear();
    for (int d0 = 0; d0 < grid_t; ++d0) {
        std::vector<unsigned char> out_t;
        out_t.reserve((size_t)(grid_h / merge) * (grid_w / merge) * merge * merge * tp * patch * patch * C);
        for (int d2 = 0; d2 < grid_h / merge; ++d2)
            for (int d5 = 0; d5 < grid_w / merge; ++d5)
                for (int d3 = 0; d3 < merge; ++d3)
                    for (int d6 = 0; d6 < merge; ++d6)
                        for (int d1 = 0; d1 < tp; ++d1)
                            for (int d4 = 0; d4 < patch; ++d4)
                                for (int d7 = 0; d7 < patch; ++d7)
                                    for (int d8 = 0; d8 < C; ++d8) {
                                        const auto& fr = resized[(size_t)(d0 * tp + d1)];
                                        const int y = (d2 * merge + d3) * patch + d4;
                                        const int x = (d5 * merge + d6) * patch + d7;
                                        out_t.push_back(fr[((size_t)y * tgt_w + x) * 3 + d8]);
                                    }
        output.push_back(std::move(out_t));
    }
}

} // namespace scalar_ref

static int compare_bytes(const char* label,
                         const std::vector<unsigned char>& got,
                         const std::vector<unsigned char>& ref)
{
    if (got.size() != ref.size()) {
        std::printf("FAIL %s: size got=%zu expected=%zu\n", label, got.size(), ref.size());
        return 1;
    }
    for (size_t i = 0; i < got.size(); ++i) {
        if (got[i] != ref[i]) {
            std::printf("FAIL %s: byte mismatch @%zu got=%u expected=%u\n",
                        label, i, (unsigned)got[i], (unsigned)ref[i]);
            return 1;
        }
    }
    return 0;
}

int main()
{
    int fails = 0;

    // 1. Original 64x64 identity HWC channel-interleave guard.
    {
        const int patch = 16, merge = 2, tp = 2;
        const int H = 64, W = 64, C = 3;
        axcv::Mat img = make_synthetic_image(H, W, false);
        std::vector<axcv::Mat> src{img};
        std::vector<std::vector<unsigned char>> out;
        Qwen2VideoProcessor(src, out, H, W, tp, merge, patch);

        const int grid_h = H / patch, grid_w = W / patch;
        const size_t expect_len =
            (size_t)(grid_h / merge) * (grid_w / merge) * merge * merge * tp * patch * patch * C;

        if (out.size() != 1 || out[0].size() != expect_len) {
            std::printf("FAIL 64x64 shape: blocks=%zu len=%zu expected 1x%zu\n",
                        out.size(), out.empty() ? 0 : out[0].size(), expect_len);
            return 1;
        }

        std::vector<std::vector<unsigned char>> ref;
        scalar_ref::qwen2_patchify_ref(src, ref, H, W, tp, merge, patch);
        fails += compare_bytes("Qwen2VideoProcessor(64x64 identity)", out[0], ref[0]);

        int bad = 0;
        for (size_t k = 0; k + 2 < out[0].size(); k += 3) {
            const unsigned char R = out[0][k], G = out[0][k + 1], B = out[0][k + 2];
            if (!(R >= 200 && G >= 100 && G < 150 && B < 50)) {
                if (++bad <= 3) std::printf("  interleave break @%zu: (%u,%u,%u)\n", k, R, G, B);
            }
        }
        if (bad) {
            std::printf("FAIL interleave: %d triples not (R,G,B)\n", bad);
            ++fails;
        }
    }

    // 2. 2K (2560x1440 -> 384x384) downscale + odd prime-ish (517x349 -> 225x195, patch=15, merge=1)
    //    and multi-frame (3 frames, odd temporal padding) bit-exactness vs scalar reference.
    {
        axcv::Mat img_2k = make_synthetic_image(1440, 2560, true, 1);
        std::vector<axcv::Mat> src_2k{img_2k};
        std::vector<std::vector<unsigned char>> got_2k, ref_2k;
        Qwen2VideoProcessor(src_2k, got_2k, 384, 384, 2, 2, 16);
        scalar_ref::qwen2_patchify_ref(src_2k, ref_2k, 384, 384, 2, 2, 16);
        if (got_2k.size() != ref_2k.size()) {
            std::printf("FAIL Qwen2 2K blocks=%zu expected=%zu\n", got_2k.size(), ref_2k.size());
            ++fails;
        } else {
            fails += compare_bytes("Qwen2VideoProcessor(2560x1440->384x384)", got_2k[0], ref_2k[0]);
        }

        // Odd dimensions + upsample/downsample mix to exercise NEON horizontal/vertical scalar tails.
        axcv::Mat img_odd1 = make_synthetic_image(349, 517, true, 2);
        axcv::Mat img_odd2 = make_synthetic_image(349, 517, true, 3);
        axcv::Mat img_odd3 = make_synthetic_image(349, 517, true, 4);
        std::vector<axcv::Mat> src_multi{img_odd1, img_odd2, img_odd3};
        std::vector<std::vector<unsigned char>> got_multi, ref_multi;
        Qwen2VideoProcessor(src_multi, got_multi, 225, 195, 2, 1, 15);
        scalar_ref::qwen2_patchify_ref(src_multi, ref_multi, 225, 195, 2, 1, 15);
        if (got_multi.size() != 2 || ref_multi.size() != 2) {
            std::printf("FAIL Qwen2 multi-frame blocks=%zu expected=2\n", got_multi.size());
            ++fails;
        } else {
            fails += compare_bytes("Qwen2VideoProcessor(3-frame odd block0)", got_multi[0], ref_multi[0]);
            fails += compare_bytes("Qwen2VideoProcessor(3-frame odd block1)", got_multi[1], ref_multi[1]);
        }
    }

    // 3. PaddleOCRVL, LocateAnything, MiniCPMV46 bit-exactness against scalar reference.
    {
        axcv::Mat img = make_synthetic_image(511, 683, true, 7);

        // PaddleOCRVL: two-stage resize (src -> 768x576 -> 756x588, patch=14)
        std::vector<unsigned char> got_paddle;
        if (PaddleOCRVLImageProcessor(img, got_paddle, 588, 756, 14) != 0) {
            std::printf("FAIL PaddleOCRVLImageProcessor returned error\n");
            ++fails;
        } else {
            std::vector<unsigned char> base_rgb, rgb, ref_paddle;
            scalar_ref::pillow_resize_rgbx_ref(axcv::row_ptr(img, 0), (size_t)axcv::step_bytes(img),
                                               axcv::width(img), axcv::height(img), 3, true, base_rgb, 768, 576);
            scalar_ref::pillow_resize_rgbx_ref(base_rgb.data(), 768 * 3, 768, 576, 3, false, rgb, 756, 588);
            const int gh_n = 588 / 14, gw_n = 756 / 14;
            ref_paddle.reserve((size_t)gh_n * gw_n * 3 * 14 * 14);
            for (int n = 0; n < gh_n * gw_n; ++n) {
                const int gh = n / gw_n, gw = n % gw_n;
                for (int c = 0; c < 3; ++c)
                    for (int ph = 0; ph < 14; ++ph)
                        for (int pw = 0; pw < 14; ++pw)
                            ref_paddle.push_back(rgb[((size_t)(gh * 14 + ph) * 756 + (gw * 14 + pw)) * 3 + c]);
            }
            fails += compare_bytes("PaddleOCRVLImageProcessor", got_paddle, ref_paddle);
        }

        // LocateAnything: src -> 560x560, patch=16
        std::vector<unsigned char> got_loc;
        if (LocateAnythingImageProcessor(img, got_loc, 560, 560, 16) != 0) {
            std::printf("FAIL LocateAnythingImageProcessor returned error\n");
            ++fails;
        } else {
            std::vector<unsigned char> rgb, ref_loc;
            scalar_ref::pillow_resize_rgbx_ref(axcv::row_ptr(img, 0), (size_t)axcv::step_bytes(img),
                                               axcv::width(img), axcv::height(img), 3, true, rgb, 560, 560);
            const int gh_n = 560 / 16, gw_n = 560 / 16;
            ref_loc.reserve((size_t)gh_n * gw_n * 3 * 16 * 16);
            for (int n = 0; n < gh_n * gw_n; ++n) {
                const int gh = n / gw_n, gw = n % gw_n;
                for (int c = 0; c < 3; ++c)
                    for (int ph = 0; ph < 16; ++ph)
                        for (int pw = 0; pw < 16; ++pw)
                            ref_loc.push_back(rgb[((size_t)(gh * 16 + ph) * 560 + (gw * 16 + pw)) * 3 + c]);
            }
            fails += compare_bytes("LocateAnythingImageProcessor", got_loc, ref_loc);
        }

        // MiniCPMV46: src -> 448x448, patch=14
        std::vector<unsigned char> got_mcpm;
        if (MiniCPMV46ImageProcessor(img, got_mcpm, 448, 448, 14) != 0) {
            std::printf("FAIL MiniCPMV46ImageProcessor returned error\n");
            ++fails;
        } else {
            std::vector<unsigned char> rgb, ref_mcpm;
            scalar_ref::pillow_resize_rgbx_ref(axcv::row_ptr(img, 0), (size_t)axcv::step_bytes(img),
                                               axcv::width(img), axcv::height(img), 3, true, rgb, 448, 448);
            const int gh_n = 448 / 14, gw_n = 448 / 14;
            ref_mcpm.reserve((size_t)3 * 448 * 448);
            for (int c = 0; c < 3; ++c)
                for (int ph = 0; ph < 14; ++ph)
                    for (int gh = 0; gh < gh_n; ++gh)
                        for (int gw = 0; gw < gw_n; ++gw)
                            for (int pw = 0; pw < 14; ++pw)
                                ref_mcpm.push_back(rgb[((size_t)(gh * 14 + ph) * 448 + (gw * 14 + pw)) * 3 + c]);
            fails += compare_bytes("MiniCPMV46ImageProcessor", got_mcpm, ref_mcpm);
        }
    }

#if !defined(AXLLM_USE_OPENCV)
    // 4. SimpleCV multi-threaded axcv::resize & NEON axcv::cvtColorBGR2RGB parity vs SimpleCV reference.
    {
        axcv::Mat img = make_synthetic_image(727, 1283, true, 11);

        axcv::Mat got_rgb, ref_rgb;
        axcv::cvtColorBGR2RGB(img, got_rgb);
        SimpleCV::cvtColor(img, ref_rgb, SimpleCV::ColorSpace::RGB, SimpleCV::ColorSpace::BGR);
        if (got_rgb.width != ref_rgb.width || got_rgb.height != ref_rgb.height ||
            std::memcmp(got_rgb.data, ref_rgb.data, (size_t)got_rgb.height * (size_t)got_rgb.step) != 0) {
            std::printf("FAIL axcv::cvtColorBGR2RGB != SimpleCV::cvtColor\n");
            ++fails;
        }

        axcv::Mat got_rs, ref_rs;
        axcv::resize(img, got_rs, 384, 384);
        SimpleCV::resize(img, ref_rs, 384, 384);
        if (got_rs.width != ref_rs.width || got_rs.height != ref_rs.height ||
            std::memcmp(got_rs.data, ref_rs.data, (size_t)got_rs.height * (size_t)got_rs.step) != 0) {
            std::printf("FAIL axcv::resize (multi-split) != SimpleCV::resize\n");
            ++fails;
        }

        std::vector<unsigned char> got_gemma;
        if (Gemma4ImageProcessor(img, got_gemma, 384, 384, 16) != 0) {
            std::printf("FAIL Gemma4ImageProcessor returned error\n");
            ++fails;
        } else {
            axcv::Mat ref_g_rgb;
            SimpleCV::cvtColor(ref_rs, ref_g_rgb, SimpleCV::ColorSpace::RGB, SimpleCV::ColorSpace::BGR);
            std::vector<unsigned char> ref_gemma;
            ref_gemma.reserve((size_t)384 * 384 * 3);
            for (int gh = 0; gh < 384 / 16; ++gh)
                for (int gw = 0; gw < 384 / 16; ++gw)
                    for (int ph = 0; ph < 16; ++ph) {
                        const uint8_t* rp = axcv::row_ptr(ref_g_rgb, gh * 16 + ph);
                        for (int pw = 0; pw < 16; ++pw) {
                            const uint8_t* px = rp + (gw * 16 + pw) * 3;
                            ref_gemma.push_back(px[0]);
                            ref_gemma.push_back(px[1]);
                            ref_gemma.push_back(px[2]);
                        }
                    }
            fails += compare_bytes("Gemma4ImageProcessor", got_gemma, ref_gemma);
        }
    }
#endif

    if (fails) {
        std::printf("vision_preprocess_test: FAILED (%d check(s))\n", fails);
        return 1;
    }
    std::printf("vision_preprocess_test: PASS (all layout & bit-exact SIMD/OpenMP checks passed, threads=%d)\n",
                axcv::vision_omp_threads());
    return 0;
}
