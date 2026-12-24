#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "runner/LLMPostprocess.hpp"

namespace {

int g_pass = 0;
int g_fail = 0;

void check_impl(bool cond, const char *expr, int line)
{
    if (cond)
    {
        ++g_pass;
    }
    else
    {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

// Exact reference full-vocabulary stable sort + uniform categorical draw (matching exact
// mathematical definition of top_k -> top_p -> min_p over softmax(logits / T)).
int reference_sample(const std::vector<float> &raw_logits,
                     float temperature,
                     int top_k,
                     float top_p,
                     float min_p,
                     int pad_token_id,
                     uint64_t seed)
{
    const int n = (int)raw_logits.size();
    std::vector<float> logits = raw_logits;
    if (temperature > 0.0f && temperature != 1.0f)
    {
        for (float &v : logits) v /= temperature;
    }
    if (pad_token_id >= 0 && pad_token_id < n)
    {
        logits[(size_t)pad_token_id] = -std::numeric_limits<float>::infinity();
    }

    std::mt19937_64 gen(seed);
    float max_logit = -std::numeric_limits<float>::infinity();
    for (float v : logits)
    {
        if (std::isfinite(v) && v > max_logit) max_logit = v;
    }
    if (!std::isfinite(max_logit)) return 0;

    if (!(top_k > 0 && top_k < n) && !(top_p < 1.0f) && !(min_p > 0.0f))
    {
        std::vector<double> probs((size_t)n, 0.0);
        double sum = 0.0;
        for (int i = 0; i < n; ++i)
        {
            if (std::isfinite(logits[(size_t)i]))
            {
                probs[(size_t)i] = std::exp((double)logits[(size_t)i] - (double)max_logit);
                sum += probs[(size_t)i];
            }
        }
        const double r = std::uniform_real_distribution<double>(0.0, sum)(gen);
        double acc = 0.0;
        for (int i = 0; i + 1 < n; ++i)
        {
            acc += probs[(size_t)i];
            if (r < acc) return i;
        }
        return n - 1;
    }

    std::vector<int> idx;
    idx.reserve((size_t)n);
    for (int i = 0; i < n; ++i)
    {
        if (std::isfinite(logits[(size_t)i]) || (top_k > 0 && top_k < n))
            idx.push_back(i);
    }
    std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) {
        const float va = std::isfinite(logits[(size_t)a]) ? logits[(size_t)a] : -std::numeric_limits<float>::infinity();
        const float vb = std::isfinite(logits[(size_t)b]) ? logits[(size_t)b] : -std::numeric_limits<float>::infinity();
        return va > vb;
    });
    if (top_k > 0 && top_k < (int)idx.size())
        idx.resize((size_t)top_k);

    const double top0 = (double)logits[(size_t)idx[0]];
    std::vector<double> probs(idx.size(), 0.0);
    double sum = 0.0;
    for (size_t i = 0; i < idx.size(); ++i)
    {
        const float v = logits[(size_t)idx[i]];
        probs[i] = std::isfinite(v) ? std::exp((double)v - top0) : 0.0;
        sum += probs[i];
    }
    size_t keep = idx.size();
    if (top_p < 1.0f && sum > 0.0)
    {
        double cum = 0.0;
        for (size_t i = 0; i < idx.size(); ++i)
        {
            cum += probs[i] / sum;
            if (cum >= top_p) { keep = i + 1; break; }
        }
    }
    if (min_p > 0.0f && !probs.empty())
    {
        const double floor_p = (double)min_p * probs[0];
        size_t k = 1;
        while (k < keep && probs[k] >= floor_p) ++k;
        keep = k;
    }
    double kept_sum = 0.0;
    for (size_t i = 0; i < keep; ++i) kept_sum += probs[i];
    if (keep <= 1 || !(kept_sum > 0.0)) return idx[0];
    const double r = std::uniform_real_distribution<double>(0.0, kept_sum)(gen);
    double acc = 0.0;
    for (size_t i = 0; i + 1 < keep; ++i)
    {
        acc += probs[i];
        if (r < acc) return idx[i];
    }
    return idx[keep - 1];
}

void test_bf16_argmax_neon_and_pad()
{
    const int n = 262144;
    std::vector<unsigned short> bf16_buf((size_t)n);
    std::mt19937 rng(12345);
    std::normal_distribution<float> dist(-4.0f, 2.5f);
    for (int i = 0; i < n; ++i)
        bf16_buf[(size_t)i] = bfloat16(dist(rng)).data;

    // Place exact ties and highest peak at non-aligned index, and test pad_token_id masking
    bf16_buf[17] = bfloat16(19.5f).data;
    bf16_buf[19] = bfloat16(19.5f).data; // tie: index 17 must win
    bf16_buf[262141] = bfloat16(23.0f).data;

    LLMPostprocess pp;
    SamplingRequest greedy_req;
    greedy_req.has_temperature = true;
    greedy_req.temperature = 0.0f;
    pp.set_request_sampling_override(greedy_req);

    std::vector<int> hist;
    CHECK(pp.apply_bf16(bf16_buf.data(), n, hist) == 262141);

    // Mask out 262141 as pad_token_id -> index 17 must win over tied index 19
    pp.set_pad_token_id(262141);
    CHECK(pp.apply_bf16(bf16_buf.data(), n, hist) == 17);

    // Mask out 17 (inside first NEON 8-element block [16..23]) -> index 19 must win
    bf16_buf[262141] = bfloat16(-1.0f).data;
    pp.set_pad_token_id(17);
    CHECK(pp.apply_bf16(bf16_buf.data(), n, hist) == 19);
    pp.clear_request_sampling_override();
}

void test_exact_parity_against_full_sort()
{
    const int n = 65536;
    std::mt19937 gen(42);
    std::normal_distribution<float> bg(-8.0f, 2.0f);
    std::vector<float> logits((size_t)n);

    LLMPostprocess pp;
    pp.set_pad_token_id(13);

    // 1) Peaked LLM-like distributions with top_p (no top_k), min_p, top_k+top_p, pure temperature
    for (int trial = 0; trial < 40; ++trial)
    {
        for (int i = 0; i < n; ++i) logits[(size_t)i] = bg(gen);
        // Inject 25 realistic high-probability head tokens
        for (int h = 0; h < 25; ++h)
        {
            const int idx = (trial * 997 + h * 173) % n;
            logits[(size_t)idx] = 4.0f + (float)(25 - h) * 0.45f;
        }

        const uint64_t seed = 10000ULL + (uint64_t)trial;
        struct Mode { float temp; bool has_tp; float tp; bool has_tk; int tk; bool has_mp; float mp; };
        const Mode modes[] = {
            {0.8f, true,  0.85f, false, 0,  false, 0.0f},  // top_p only (main target)
            {0.7f, true,  0.99f, false, 0,  false, 0.0f},  // wide top_p=0.99
            {0.9f, false, 1.0f,  false, 0,  true,  0.05f}, // min_p only
            {0.8f, true,  0.90f, true,  32, false, 0.0f},  // top_k + top_p
            {1.1f, false, 1.0f,  false, 0,  false, 0.0f},  // pure temperature multinomial
        };

        for (const auto &m : modes)
        {
            SamplingRequest sr;
            sr.has_temperature = true;
            sr.temperature = m.temp;
            sr.has_top_p = m.has_tp;
            sr.top_p = m.tp;
            sr.has_top_k = m.has_tk;
            sr.top_k = m.tk;
            sr.has_min_p = m.has_mp;
            sr.min_p = m.mp;
            sr.has_seed = true;
            sr.seed = seed;
            pp.set_request_sampling_override(sr);

            std::vector<float> work = logits;
            std::vector<int> hist;
            const int got = pp.apply(work, hist);
            const int exp_id = reference_sample(logits,
                                                m.temp,
                                                m.has_tk ? m.tk : 0,
                                                m.has_tp ? m.tp : 1.0f,
                                                m.has_mp ? m.mp : 0.0f,
                                                /*pad_token_id=*/13,
                                                seed);
            CHECK(got == exp_id);
        }
    }

    // 2) Pathological completely flat / uniform distribution (exercises automatic fallback!)
    std::fill(logits.begin(), logits.end(), 1.5f);
    for (int trial = 0; trial < 10; ++trial)
    {
        const uint64_t seed = 99999ULL + (uint64_t)trial;
        SamplingRequest sr;
        sr.has_temperature = true;
        sr.temperature = 1.0f;
        sr.has_top_p = true;
        sr.top_p = 0.80f;
        sr.has_seed = true;
        sr.seed = seed;
        pp.set_request_sampling_override(sr);

        std::vector<float> work = logits;
        std::vector<int> hist;
        const int got = pp.apply(work, hist);
        const int exp_id = reference_sample(logits, 1.0f, 0, 0.80f, 0.0f, 13, seed);
        CHECK(got == exp_id);
    }
    pp.clear_request_sampling_override();
}

void test_penalties_stamp_exactness()
{
    const int n = 1024;
    std::vector<float> base((size_t)n, 2.0f);
    base[10] = 6.0f;
    base[20] = -4.0f;
    base[30] = 5.0f;
    std::vector<int> history = {10, 20, 10, 30, 10, -1, 99999};

    LLMPostprocess pp;
    SamplingRequest sr;
    sr.has_temperature = true;
    sr.temperature = 0.0f; // greedy after penalties
    sr.has_repetition_penalty = true;
    sr.repetition_penalty = 2.0f;
    sr.has_frequency_penalty = true;
    sr.frequency_penalty = 0.5f;
    sr.has_presence_penalty = true;
    sr.presence_penalty = 0.25f;
    pp.set_request_sampling_override(sr);

    std::vector<float> work = base;
    pp.apply(work, history);
    // Token 10 appeared 3 times in window (default window=20):
    //   rep_penalty (HF): 6.0 / 2.0 = 3.0
    //   freq+pres: 3.0 - 3 * 0.5 - 0.25 = 1.25
    CHECK(std::fabs(work[10] - 1.25f) < 1e-5f);
    // Token 20 appeared 1 time (negative logit):
    //   rep_penalty (HF): -4.0 * 2.0 = -8.0
    //   freq+pres: -8.0 - 1 * 0.5 - 0.25 = -8.75
    CHECK(std::fabs(work[20] - (-8.75f)) < 1e-5f);
    // Unseen token 50 untouched: 2.0
    CHECK(std::fabs(work[50] - 2.0f) < 1e-5f);
    pp.clear_request_sampling_override();
}

void test_262k_top_p_speed()
{
    const int n = 262144; // Gemma-4 vocabulary size
    std::vector<unsigned short> bf16_logits((size_t)n);
    std::mt19937 rng(2026);
    std::normal_distribution<float> bg(-6.0f, 2.0f);
    for (int i = 0; i < n; ++i)
        bf16_logits[(size_t)i] = bfloat16(bg(rng)).data;
    for (int k = 0; k < 48; ++k)
        bf16_logits[(size_t)(k * 4093 % n)] = bfloat16(3.0f + 0.35f * (float)(48 - k)).data;

    LLMPostprocess pp;
    pp.set_temperature(true, 0.8f);
    pp.set_top_p_sampling(true, 0.85f);
    pp.set_repetition_penalty(true, 1.15f);
    std::vector<int> history(64);
    std::iota(history.begin(), history.end(), 100);

    // Warmup persistent buffers
    (void)pp.apply_bf16(bf16_logits.data(), n, history);

    constexpr int kIters = 50;
    const auto t0 = std::chrono::steady_clock::now();
    int sink = 0;
    for (int it = 0; it < kIters; ++it)
    {
        sink ^= pp.apply_bf16(bf16_logits.data(), n, history);
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double ms_per_tok = std::chrono::duration<double, std::milli>(t1 - t0).count() / kIters;
    std::printf("[PERF] 262,144-vocab BF16 top_p=0.85 + temp=0.8 + rep_penalty: %.3f ms/token (sink=%d)\n",
                ms_per_tok, sink);
    CHECK(ms_per_tok < 15.0); // < 0.3ms on x86_64, < 2ms on Cortex-A55 (was ~75ms)
}

// Standalone mirror test of the High-Water-Mark KV clearing policy in LLMImpl.hpp
struct MockKvLayer
{
    bool is_linear = false;
    int shared_src = -1;
    int layer_kv = 64; // elements (uint16_t) per token
    std::vector<uint16_t> buf;
};

struct MockHighWaterKvState
{
    bool device_kv_all_zero = false;
    int device_kv_dirty_tokens = -1;
    std::vector<MockKvLayer> layers;
    size_t last_cleared_bytes = 0;

    void mark_dirty_all()
    {
        device_kv_all_zero = false;
        device_kv_dirty_tokens = -1;
    }

    void note_dirty_tokens(int end_tokens)
    {
        if (end_tokens <= 0) { mark_dirty_all(); return; }
        device_kv_all_zero = false;
        if (device_kv_dirty_tokens >= 0 && end_tokens > device_kv_dirty_tokens)
            device_kv_dirty_tokens = end_tokens;
    }

    void write_tokens(int start_tok, int count)
    {
        note_dirty_tokens(start_tok + count);
        for (auto &l : layers)
        {
            if (l.is_linear)
            {
                std::fill(l.buf.begin(), l.buf.end(), 0x3C00);
            }
            else if (l.shared_src >= 0)
            {
                // Simulates Gemma-4 staging at both `[start_tok..)` and `dst_tokens - 1`
                for (int t = start_tok; t < start_tok + count; ++t)
                    std::fill_n(l.buf.data() + (size_t)t * (size_t)l.layer_kv, l.layer_kv, 0x3C00);
                const size_t cap_toks = l.buf.size() / (size_t)l.layer_kv;
                std::fill_n(l.buf.data() + (cap_toks - 1) * (size_t)l.layer_kv, l.layer_kv, 0x3C00);
            }
            else
            {
                for (int t = start_tok; t < start_tok + count; ++t)
                    std::fill_n(l.buf.data() + (size_t)t * (size_t)l.layer_kv, l.layer_kv, 0x3C00);
            }
        }
    }

    void clear_all()
    {
        last_cleared_bytes = 0;
        if (device_kv_all_zero) return;
        const int dirty_toks = device_kv_dirty_tokens;
        for (auto &l : layers)
        {
            const size_t r_size = l.buf.size() * sizeof(uint16_t);
            size_t max_dirty = std::numeric_limits<size_t>::max();
            if (dirty_toks >= 0 && !l.is_linear && l.shared_src < 0)
                max_dirty = (size_t)dirty_toks * (size_t)l.layer_kv * sizeof(uint16_t);
            const size_t cb = std::min(r_size, max_dirty);
            if (cb > 0)
            {
                std::memset(l.buf.data(), 0, cb);
                last_cleared_bytes += cb;
            }
        }
        device_kv_all_zero = true;
        device_kv_dirty_tokens = 0;
    }

    bool all_buffers_strictly_zero() const
    {
        for (const auto &l : layers)
        {
            for (uint16_t v : l.buf)
                if (v != 0) return false;
        }
        return true;
    }
};

void test_high_water_mark_kv_clearing()
{
    MockHighWaterKvState st;
    const size_t kMaxCtx = 2048;
    // Layer 0: standard full attention (2048 * 64 * 2 = 256 KB)
    // Layer 1: linear attention state (fixed 16 KB)
    // Layer 2: Gemma-4 shared-KV staging layer (256 KB)
    st.layers.push_back({false, -1, 64, std::vector<uint16_t>(kMaxCtx * 64, 0xDEAD)});
    st.layers.push_back({true,  -1,  0, std::vector<uint16_t>(8192, 0xBEEF)});
    st.layers.push_back({false,  0, 64, std::vector<uint16_t>(kMaxCtx * 64, 0xCAFE)});

    // 1. Fresh Init (`dirty_tokens == -1`): MUST clear 100% of uninitialized CMM!
    st.clear_all();
    CHECK(st.all_buffers_strictly_zero());
    CHECK(st.last_cleared_bytes == (256 * 1024 + 16 * 1024 + 256 * 1024));
    CHECK(st.device_kv_all_zero);
    CHECK(st.device_kv_dirty_tokens == 0);

    // 2. Redundant second clear (`SetKVCache` after `ResetKVCache`): 0 bytes touched
    st.clear_all();
    CHECK(st.last_cleared_bytes == 0);

    // 3. Short 64-token request runs, then `ResetKVCache()`:
    //    - Layer 0 clears ONLY 64/2048 = 1/32 of 256 KB (8 KB)!
    //    - Layer 1 (linear) & Layer 2 (shared-KV tail staging) clear full 16 KB + 256 KB!
    //    - All 3 buffers end up 100% zero!
    st.write_tokens(0, 64);
    CHECK(!st.device_kv_all_zero);
    CHECK(st.device_kv_dirty_tokens == 64);
    st.clear_all();
    CHECK(st.all_buffers_strictly_zero());
    CHECK(st.last_cleared_bytes == (8 * 1024 + 16 * 1024 + 256 * 1024));

    // 4. Slot switch (`mark_dirty_all`) simulates switching to an uninitialized slot:
    std::fill(st.layers[0].buf.begin(), st.layers[0].buf.end(), 0x7777);
    st.mark_dirty_all();
    CHECK(st.device_kv_dirty_tokens == -1);
    st.write_tokens(0, 32);
    // Sticky `-1`: because slot was never full-cleared yet, `dirty_tokens` MUST stay `-1`!
    CHECK(st.device_kv_dirty_tokens == -1);
    st.clear_all();
    CHECK(st.all_buffers_strictly_zero());
    CHECK(st.last_cleared_bytes == (256 * 1024 + 16 * 1024 + 256 * 1024));
}

} // namespace

int main()
{
    test_bf16_argmax_neon_and_pad();
    test_exact_parity_against_full_sort();
    test_penalties_stamp_exactness();
    test_262k_top_p_speed();
    test_high_water_mark_kv_clearing();

    std::printf("sampler_kv_opt_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
