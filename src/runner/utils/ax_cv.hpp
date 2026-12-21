#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

#if defined(_OPENMP)
#include <omp.h>
#endif

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

// Minimal OpenCV-like facade used by vision preprocessing.
//
// Backend selection:
// - If OpenCV is found by CMake: compile with -DAXLLM_USE_OPENCV and use cv::Mat.
// - Otherwise: use SimpleCV (stb-based) as a fallback.
//
// Note: SimpleCV resize/cvtColor may have slight numeric differences vs OpenCV.

namespace axcv {

// Default thread cap (4) balances 2K image preprocessing latency on embedded ARM64 SoCs
// (AX650) and high-core-count PCIe hosts (AXCL) without thread-barrier thrashing.
// Override at runtime via AXLLM_VISION_THREADS=<1..64>.
inline int vision_omp_threads()
{
#if defined(_OPENMP)
    static const int cached_threads = []() {
        int max_t = omp_get_max_threads();
        if (max_t < 1) max_t = 1;
        int def_t = (max_t > 4) ? 4 : max_t;
        const char* env = std::getenv("AXLLM_VISION_THREADS");
        if (env && env[0] != '\0') {
            const int req = std::atoi(env);
            if (req >= 1 && req <= 64) return req;
        }
        return def_t;
    }();
    return cached_threads;
#else
    return 1;
#endif
}

inline int vision_effective_threads(size_t work_items, size_t min_items_per_thread = 16384)
{
#if defined(_OPENMP)
    if (omp_in_parallel()) return 1;
    const int max_t = vision_omp_threads();
    if (max_t <= 1 || min_items_per_thread == 0 || work_items < min_items_per_thread * 2) {
        return 1;
    }
    const size_t by_work = work_items / min_items_per_thread;
    return (int)std::min<size_t>((size_t)max_t, std::max<size_t>(1, by_work));
#else
    (void)work_items;
    (void)min_items_per_thread;
    return 1;
#endif
}

namespace detail {

// Bit-exact 3-channel R<->B swap supporting both in-place (sp == dp) and out-of-place buffers.
inline void swap_rb_row_3ch(const uint8_t* sp, uint8_t* dp, int width)
{
    int x = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
    for (; x + 16 <= width; x += 16) {
        uint8x16x3_t v = vld3q_u8(sp + (size_t)x * 3);
        const uint8x16_t tmp = v.val[0];
        v.val[0] = v.val[2];
        v.val[2] = tmp;
        vst3q_u8(dp + (size_t)x * 3, v);
    }
#endif
    for (; x < width; ++x) {
        const uint8_t c0 = sp[3 * x + 0];
        const uint8_t c1 = sp[3 * x + 1];
        const uint8_t c2 = sp[3 * x + 2];
        dp[3 * x + 0] = c2;
        dp[3 * x + 1] = c1;
        dp[3 * x + 2] = c0;
    }
}

} // namespace detail

} // namespace axcv

#if defined(AXLLM_USE_OPENCV)
#include <opencv2/opencv.hpp>

namespace axcv {

using Mat = cv::Mat;

static constexpr int IMREAD_COLOR = cv::IMREAD_COLOR;

inline bool empty(const Mat& m) { return m.empty(); }
inline int width(const Mat& m) { return m.cols; }
inline int height(const Mat& m) { return m.rows; }
inline int channels(const Mat& m) { return m.channels(); }
inline int step_bytes(const Mat& m) { return (int)m.step; }
inline const uint8_t* row_ptr(const Mat& m, int y) { return m.ptr<uint8_t>(y); }
inline uint8_t* row_ptr(Mat& m, int y) { return m.ptr<uint8_t>(y); }

inline Mat imread(const std::string& path, int flags = IMREAD_COLOR) { return cv::imread(path, flags); }

inline void resize(const Mat& src, Mat& dst, int dst_w, int dst_h)
{
    cv::resize(src, dst, cv::Size(dst_w, dst_h), 0, 0, cv::INTER_CUBIC);
}

inline void cvtColorBGR2RGB(const Mat& src, Mat& dst) { cv::cvtColor(src, dst, cv::COLOR_BGR2RGB); }

inline Mat crop_clone(const Mat& src, int x, int y, int w, int h)
{
    return src(cv::Rect(x, y, w, h)).clone();
}

} // namespace axcv

#else

#include "SimpleCV.hpp"
#include "stb_image_resize2.h"

namespace axcv {

using Mat = SimpleCV::Mat;

// Kept for call-site compatibility (ignored by SimpleCV wrapper).
static constexpr int IMREAD_COLOR = 1;

inline bool empty(const Mat& m) { return m.empty(); }
inline int width(const Mat& m) { return m.width; }
inline int height(const Mat& m) { return m.height; }
inline int channels(const Mat& m) { return m.channels; }
inline int step_bytes(const Mat& m) { return m.step; }
inline const uint8_t* row_ptr(const Mat& m, int y) { return (const uint8_t*)(m.data + (size_t)y * (size_t)m.step); }
inline uint8_t* row_ptr(Mat& m, int y) { return (uint8_t*)(m.data + (size_t)y * (size_t)m.step); }

inline Mat imread(const std::string& path, int /*flags*/ = IMREAD_COLOR)
{
    // Decode directly as 3-channel RGB via stb_image, then swap R<->B with OpenMP + NEON
    // instead of SimpleCV's single-threaded scalar swap_rb_inplace. Output is bit-identical
    // to SimpleCV::imread(path, SimpleCV::ColorSpace::BGR).
    Mat m = SimpleCV::imread(path, SimpleCV::ColorSpace::RGB);
    if (m.empty()) return m;
    if (m.channels == 3 && m.depth == SimpleCV::Depth::U8 && m.elem_size == 1) {
        const int nt = vision_effective_threads((size_t)m.width * (size_t)m.height, 32768);
#if defined(_OPENMP)
        #pragma omp parallel for schedule(static) num_threads(nt) if(nt > 1)
#endif
        for (int y = 0; y < m.height; ++y) {
            uint8_t* rp = row_ptr(m, y);
            detail::swap_rb_row_3ch(rp, rp, m.width);
        }
        return m;
    }
    return SimpleCV::imread(path, SimpleCV::ColorSpace::BGR);
}

inline void resize(const Mat& src, Mat& dst, int dst_w, int dst_h)
{
    if (src.empty() || dst_w <= 0 || dst_h <= 0 ||
        src.depth != SimpleCV::Depth::U8 || src.elem_size != 1 ||
        src.step < src.width * src.channels * src.elem_size ||
        dst.data == src.data || src.channels < 1 || src.channels > 4) {
        SimpleCV::resize(src, dst, dst_w, dst_h);
        return;
    }

    const size_t work = (size_t)std::max(src.width, dst_w) * (size_t)std::max(src.height, dst_h);
    const int nt = vision_effective_threads(work, 32768);
    if (nt <= 1) {
        SimpleCV::resize(src, dst, dst_w, dst_h);
        return;
    }

    const bool can_reuse =
        dst.data &&
        dst.width == dst_w &&
        dst.height == dst_h &&
        dst.channels == src.channels &&
        dst.depth == src.depth &&
        dst.elem_size == src.elem_size &&
        dst.step >= dst_w * src.channels * src.elem_size;
    if (!can_reuse) {
        dst.create(dst_h, dst_w, src.channels, src.depth, 0);
    }
    if (dst.step < dst.width * dst.channels * dst.elem_size) {
        dst.release();
        return;
    }

    stbir_pixel_layout layout = STBIR_RGB;
    switch (src.channels) {
    case 1: layout = STBIR_1CHANNEL; break;
    case 2: layout = STBIR_2CHANNEL; break;
    case 3: layout = STBIR_RGB; break;
    case 4: layout = STBIR_RGBA; break;
    default:
        dst.release();
        return;
    }

    // Matches stbir_resize_uint8_linear (STBIR_TYPE_UINT8, STBIR_EDGE_CLAMP, STBIR_FILTER_DEFAULT)
    // bit-identically while splitting output scanlines across worker threads.
    STBIR_RESIZE r;
    stbir_resize_init(&r,
                      src.data, src.width, src.height, src.step,
                      dst.data, dst.width, dst.height, dst.step,
                      layout, STBIR_TYPE_UINT8);
    const int splits = stbir_build_samplers_with_splits(&r, nt);
    if (splits <= 0) {
        stbir_free_samplers(&r);
        SimpleCV::resize(src, dst, dst_w, dst_h);
        return;
    }

    int ok = 1;
    if (splits == 1) {
        ok = stbir_resize_extended_split(&r, 0, 1);
    } else {
#if defined(_OPENMP)
        #pragma omp parallel for schedule(static) num_threads(splits) reduction(&:ok)
#endif
        for (int s = 0; s < splits; ++s) {
            if (!stbir_resize_extended_split(&r, s, 1)) ok = 0;
        }
    }
    stbir_free_samplers(&r);
    if (!ok) dst.release();
}

inline void cvtColorBGR2RGB(const Mat& src, Mat& dst)
{
    if (!src.empty() && src.channels == 3 &&
        src.depth == SimpleCV::Depth::U8 && src.elem_size == 1 &&
        src.step >= src.width * 3) {
        if (dst.data != src.data) {
            const bool compat = !dst.empty() &&
                                dst.depth == SimpleCV::Depth::U8 &&
                                dst.elem_size == 1 &&
                                dst.height == src.height &&
                                dst.width == src.width &&
                                dst.channels == 3 &&
                                dst.step >= src.width * 3 &&
                                dst.data != nullptr;
            if (!compat) {
                dst.create(src.height, src.width, 3, src.depth, 0);
            }
        }
        const int nt = vision_effective_threads((size_t)src.width * (size_t)src.height, 32768);
#if defined(_OPENMP)
        #pragma omp parallel for schedule(static) num_threads(nt) if(nt > 1)
#endif
        for (int y = 0; y < src.height; ++y) {
            detail::swap_rb_row_3ch(row_ptr(src, y), row_ptr(dst, y), src.width);
        }
        return;
    }
    SimpleCV::cvtColor(src, dst, SimpleCV::ColorSpace::RGB, SimpleCV::ColorSpace::BGR);
}

inline Mat crop_clone(const Mat& src, int x, int y, int w, int h)
{
    if (src.empty() || w <= 0 || h <= 0) return Mat();
    Mat out(h, w, src.channels);
    const int c = src.channels;
    for (int r = 0; r < h; ++r) {
        const uint8_t* sp = row_ptr(src, y + r) + (size_t)x * (size_t)c;
        uint8_t* dp = row_ptr(out, r);
        std::memcpy(dp, sp, (size_t)w * (size_t)c);
    }
    return out;
}

} // namespace axcv

#endif

