#pragma once
#include <fstream>
#include <iostream>
#include <vector>
#include <random>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <cstdint>
#include <limits>
#include <unordered_set>
#include <unordered_map>
#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif
#include "utils/bfloat16.hpp"
#include "utils/json.hpp"
#include "utils/sample_log.h"
#include "SamplingRequest.hpp"
#include "GrammarSampler.hpp"

class LLMPostprocess
{
private:
    struct RequestSamplingOverride : SamplingRequest
    {
        bool force_greedy = false;
    };

    struct EffectiveSampling
    {
        bool enable_temperature = false;
        float temperature = 1.0f;
        bool enable_repetition_penalty = false;
        float repetition_penalty = 1.0f;
        int penalty_window = 20;
        bool repetition_penalty_hf = false; // request-level: HF rule over all generated tokens
        bool enable_frequency_penalty = false;
        float frequency_penalty = 0.0f;
        bool enable_presence_penalty = false;
        float presence_penalty = 0.0f;
        bool enable_diversity_penalty = false;
        std::vector<int> common_phrases;
        float diversity_penalty = 1.0f;
        bool enable_top_p_sampling = false;
        float top_p = 1.0f;
        bool enable_top_k_sampling = false;
        int top_k = 1;
        float min_p = 0.0f;
        bool greedy = false;
    };

    // Sampling RNG for the decoding thread; set_request_sampling_override() seeds it from a
    // request seed so sampled outputs are reproducible.
    static std::mt19937_64 &rng()
    {
        static thread_local std::mt19937_64 gen(std::random_device{}());
        return gen;
    }

    static thread_local RequestSamplingOverride &request_override()
    {
        static thread_local RequestSamplingOverride override_cfg;
        return override_cfg;
    }

    struct LogitCand
    {
        float val;
        int id;
    };

    // Persistent per-instance scratch buffers: eliminates per-token heap allocations
    // (~1-3 MB/step on 152k-262k vocabularies) during autoregressive decoding.
    std::vector<float> fp32_logits_buf_;
    std::vector<LogitCand> cand_buf_;
    std::vector<double> probs_buf_;
    std::vector<int> valid_ids_buf_;
    std::vector<uint32_t> seen_stamp_;
    uint32_t cur_stamp_ = 0;

    uint32_t next_seen_stamp(size_t vocab_n)
    {
        if (seen_stamp_.size() < vocab_n)
            seen_stamp_.resize(vocab_n, 0);
        if (++cur_stamp_ == 0)
        {
            std::fill(seen_stamp_.begin(), seen_stamp_.end(), 0);
            cur_stamp_ = 1;
        }
        return cur_stamp_;
    }

    static bool cand_desc_cmp(const LogitCand &a, const LogitCand &b)
    {
        return (a.val != b.val) ? (a.val > b.val) : (a.id < b.id);
    }

    // Zero-allocation categorical draw over `probs[0..keep)` with precomputed `kept_sum > 0`.
    static size_t sample_categorical_prefix(const double *probs, size_t keep, double kept_sum, std::mt19937_64 &gen)
    {
        if (keep <= 1 || !(kept_sum > 0.0)) return 0;
        const double r = std::uniform_real_distribution<double>(0.0, kept_sum)(gen);
        double acc = 0.0;
        for (size_t i = 0; i + 1 < keep; ++i)
        {
            acc += probs[i];
            if (r < acc) return i;
        }
        return keep - 1;
    }

    // 	控制随机性
    void apply_temperature(std::vector<float> &logits, float temperature)
    {
        const size_t n = logits.size();
        float *p = logits.data();
        size_t i = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
        const float32x4_t v_temp = vdupq_n_f32(temperature);
        for (; i + 8 <= n; i += 8)
        {
            vst1q_f32(p + i, vdivq_f32(vld1q_f32(p + i), v_temp));
            vst1q_f32(p + i + 4, vdivq_f32(vld1q_f32(p + i + 4), v_temp));
        }
#endif
        for (; i < n; ++i)
        {
            p[i] /= temperature;
        }
    }

    // 防止重复
    // HF / vLLM repetition penalty: every token seen so far has its logit divided by `penalty`
    // when positive and multiplied by it when negative (once per distinct token).
    void apply_repetition_penalty(std::vector<float> &logits, const std::vector<int> &history, float penalty)
    {
        if (penalty == 1.0f || penalty <= 0.0f || history.empty()) return;
        const int n = (int)logits.size();
        const uint32_t st = next_seen_stamp((size_t)n);
        for (int token : history)
        {
            if (token < 0 || token >= n) continue;
            if (seen_stamp_[(size_t)token] == st) continue;
            seen_stamp_[(size_t)token] = st;
            logits[(size_t)token] = logits[(size_t)token] < 0.0f
                                        ? logits[(size_t)token] * penalty
                                        : logits[(size_t)token] / penalty;
        }
    }

    void apply_repetition_penalty(std::vector<float> &logits,
                                  const std::vector<int> &generated_tokens,
                                  float repetition_penalty,
                                  int penalty_window)
    {
        if (repetition_penalty == 1.0f || generated_tokens.empty())
        {
            return; // 如果 penalty = 1.0 或者没有生成 token，则不进行修改
        }

        const int n = (int)logits.size();
        const int start_idx = std::max(0, (int)generated_tokens.size() - penalty_window);
        const uint32_t st = next_seen_stamp((size_t)n);
        const float scale = std::sqrt(repetition_penalty);

        for (int i = start_idx; i < (int)generated_tokens.size(); ++i)
        {
            const int token = generated_tokens[(size_t)i];
            if (token < 0 || token >= n)
                continue;
            if (seen_stamp_[(size_t)token] == st)
                continue;
            seen_stamp_[(size_t)token] = st;

            if (logits[(size_t)token] > 0.0f)
            {
                logits[(size_t)token] /= scale;
            }
            else
            {
                logits[(size_t)token] *= scale;
            }
        }
    }

    // OpenAI-style frequency & presence penalties (additive on logits), applied
    // over the same recent window as repetition_penalty (penalty_window; <=0 means
    // the whole generated history):
    //   logit[t] -= frequency_penalty * count(t)   (per occurrence)
    //   logit[t] -= presence_penalty               (once if t appeared at all)
    void apply_frequency_presence_penalty(std::vector<float> &logits,
                                          const std::vector<int> &generated_tokens,
                                          float frequency_penalty,
                                          float presence_penalty,
                                          int penalty_window)
    {
        if ((frequency_penalty == 0.0f && presence_penalty == 0.0f) || generated_tokens.empty())
            return;

        const int n = (int)logits.size();
        const int start_idx = penalty_window > 0
                                  ? std::max(0, (int)generated_tokens.size() - penalty_window)
                                  : 0;
        const uint32_t st = next_seen_stamp((size_t)n);
        for (int i = start_idx; i < (int)generated_tokens.size(); ++i)
        {
            const int t = generated_tokens[(size_t)i];
            if (t < 0 || t >= n) continue;
            logits[(size_t)t] -= frequency_penalty;
            if (seen_stamp_[(size_t)t] != st)
            {
                seen_stamp_[(size_t)t] = st;
                logits[(size_t)t] -= presence_penalty;
            }
        }
    }

    static int argmax_index(const std::vector<float> &logits)
    {
        if (logits.empty())
            return 0;
        return (int)std::distance(logits.begin(), std::max_element(logits.begin(), logits.end()));
    }

    int argmax_index_bf16(const unsigned short *logits, int n) const
    {
        if (!logits || n <= 0)
            return 0;

        int max_index = -1;
        float max_value = -std::numeric_limits<float>::infinity();
        int i = 0;
#if defined(__ARM_NEON) && defined(__aarch64__)
        for (; i + 8 <= n; i += 8)
        {
            if (pad_token_id >= i && pad_token_id < i + 8)
            {
                for (int k = i; k < i + 8; ++k)
                {
                    if (k == pad_token_id) continue;
                    const float value = bfloat16(logits[k]).fp32();
                    if (max_index < 0 || value > max_value)
                    {
                        max_value = value;
                        max_index = k;
                    }
                }
                continue;
            }
            const uint16x8_t v16 = vld1q_u16(logits + i);
            const float32x4_t lo = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(v16), 16));
            const float32x4_t hi = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(v16), 16));
            const float blk_max = vmaxvq_f32(vmaxq_f32(lo, hi));
            if (max_index < 0 || blk_max > max_value || std::isnan(blk_max))
            {
                for (int k = i; k < i + 8; ++k)
                {
                    const float value = bfloat16(logits[k]).fp32();
                    if (max_index < 0 || value > max_value)
                    {
                        max_value = value;
                        max_index = k;
                    }
                }
            }
        }
#endif
        for (; i < n; ++i)
        {
            if (pad_token_id >= 0 && i == pad_token_id)
                continue;
            const float value = bfloat16(logits[i]).fp32();
            if (max_index < 0 || value > max_value)
            {
                max_value = value;
                max_index = i;
            }
        }
        return max_index >= 0 ? max_index : 0;
    }

    // 增强多样性
    void apply_diversity_penalty(std::vector<float> &logits, const std::vector<int> &common_phrases, float penalty)
    {
        for (int token : common_phrases)
        {
            if (token < logits.size())
            {
                logits[token] *= penalty;
            }
        }
    }

    // Softmax function
    std::vector<float> softmax(const std::vector<float> &logits)
    {
        std::vector<float> probs(logits.size());
        float max_logit = *std::max_element(logits.begin(), logits.end());
        float sum = 0.0f;

        for (size_t i = 0; i < logits.size(); ++i)
        {
            probs[i] = std::exp(logits[i] - max_logit);
            sum += probs[i];
        }

        for (float &p : probs)
        {
            p /= sum;
        }

        return probs;
    }

    bool enable_temperature = false;
    float temperature = 1.0f;

    bool enable_repetition_penalty = false;
    float repetition_penalty = 1.0f;
    int penalty_window = 20;

    bool enable_frequency_penalty = false;
    float frequency_penalty = 0.0f;
    bool enable_presence_penalty = false;
    float presence_penalty = 0.0f;

    bool enable_diversity_penalty = false;
    std::vector<int> common_phrases;
    float diversity_penalty = 1.0f;

    bool enable_top_p_sampling = false;
    float top_p = 1.0f;

    bool enable_top_k_sampling = false;
    int top_k = 1;
    int enable_top_k_flag_unused_ = 0;
    std::shared_ptr<axllm::grammar::GrammarMatcher> active_grammar_;

    int argmax_index_fp32_constrained(const std::vector<float> &logits, axllm::grammar::GrammarMatcher &gm)
    {
        const int n = (int)logits.size();
        if (n <= 0) return 0;
        const int best = argmax_index(logits);
        if (gm.AcceptsToken(best))
        {
            gm.AcceptToken(best);
            return best;
        }
        constexpr int kShortlist = 64;
        struct Cand { float val; int id; };
        Cand top[kShortlist];
        int top_n = 0;
        float min_top = -std::numeric_limits<float>::infinity();
        int min_pos = 0;
        for (int i = 0; i < n; ++i)
        {
            const float v = logits[(size_t)i];
            if (!std::isfinite(v)) continue;
            if (top_n < kShortlist)
            {
                top[top_n++] = {v, i};
                if (top_n == kShortlist)
                {
                    min_pos = 0;
                    for (int k = 1; k < kShortlist; ++k)
                        if (top[k].val < top[min_pos].val) min_pos = k;
                    min_top = top[min_pos].val;
                }
            }
            else if (v > min_top)
            {
                top[min_pos] = {v, i};
                min_pos = 0;
                for (int k = 1; k < kShortlist; ++k)
                    if (top[k].val < top[min_pos].val) min_pos = k;
                min_top = top[min_pos].val;
            }
        }
        std::sort(top, top + top_n, [](const Cand &a, const Cand &b) { return a.val > b.val; });
        for (int k = 0; k < top_n; ++k)
        {
            if (gm.AcceptsToken(top[k].id))
            {
                gm.AcceptToken(top[k].id);
                return top[k].id;
            }
        }

        std::vector<int> order((size_t)n);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            return logits[(size_t)a] > logits[(size_t)b];
        });
        for (int id : order)
        {
            if (!std::isfinite(logits[(size_t)id])) continue;
            if (gm.AcceptsToken(id))
            {
                gm.AcceptToken(id);
                return id;
            }
        }
        const int eos = gm.primary_eos_id();
        return (eos >= 0 && eos < n) ? eos : best;
    }

    int argmax_index_bf16_constrained(const unsigned short *logits, int n, axllm::grammar::GrammarMatcher &gm)
    {
        if (!logits || n <= 0) return 0;
        const int best = argmax_index_bf16(logits, n);
        if (gm.AcceptsToken(best))
        {
            gm.AcceptToken(best);
            return best;
        }

        constexpr int kShortlist = 64;
        struct Cand { float val; int id; };
        Cand top[kShortlist];
        int top_n = 0;
        float min_top = -std::numeric_limits<float>::infinity();
        int min_pos = 0;
        for (int i = 0; i < n; ++i)
        {
            if (pad_token_id >= 0 && i == pad_token_id) continue;
            const float v = bfloat16(logits[i]).fp32();
            if (top_n < kShortlist)
            {
                top[top_n++] = {v, i};
                if (top_n == kShortlist)
                {
                    min_pos = 0;
                    for (int k = 1; k < kShortlist; ++k)
                        if (top[k].val < top[min_pos].val) min_pos = k;
                    min_top = top[min_pos].val;
                }
            }
            else if (v > min_top)
            {
                top[min_pos] = {v, i};
                min_pos = 0;
                for (int k = 1; k < kShortlist; ++k)
                    if (top[k].val < top[min_pos].val) min_pos = k;
                min_top = top[min_pos].val;
            }
        }
        std::sort(top, top + top_n, [](const Cand &a, const Cand &b) { return a.val > b.val; });
        for (int k = 0; k < top_n; ++k)
        {
            if (gm.AcceptsToken(top[k].id))
            {
                gm.AcceptToken(top[k].id);
                return top[k].id;
            }
        }

        std::vector<int> order((size_t)n);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            return bfloat16(logits[a]).fp32() > bfloat16(logits[b]).fp32();
        });
        for (int id : order)
        {
            if (pad_token_id >= 0 && id == pad_token_id) continue;
            if (gm.AcceptsToken(id))
            {
                gm.AcceptToken(id);
                return id;
            }
        }
        const int eos = gm.primary_eos_id();
        return (eos >= 0 && eos < n) ? eos : best;
    }

    int sample_filtered_constrained(const std::vector<float> &logits,
                                    int top_k,
                                    float top_p,
                                    float min_p,
                                    axllm::grammar::GrammarMatcher &gm)
    {
        const int n = (int)logits.size();
        if (n <= 0) return 0;

        float max_all = -std::numeric_limits<float>::infinity();
        int best_any = 0;
        for (int i = 0; i < n; ++i)
        {
            const float lv = logits[(size_t)i];
            if (std::isfinite(lv) && lv > max_all)
            {
                max_all = lv;
                best_any = i;
            }
        }
        if (!std::isfinite(max_all))
        {
            const int eos = gm.primary_eos_id();
            return (eos >= 0 && eos < n) ? eos : 0;
        }

        // Fast band pre-filter (`logit >= max_all - 20`): avoids sorting 152k-262k cold tokens
        // when the grammar accepts normal high-probability tokens, while seamlessly falling back
        // to the full finite vocabulary if grammar constraints force low-logit tokens.
        valid_ids_buf_.clear();
        float max_valid_logit = -std::numeric_limits<float>::infinity();
        const int want_min_valid = (top_k > 0) ? std::min(top_k, 64) : 64;

        cand_buf_.clear();
        const float fast_floor = max_all - 20.0f;
        for (int i = 0; i < n; ++i)
        {
            const float lv = logits[(size_t)i];
            if (std::isfinite(lv) && lv >= fast_floor)
                cand_buf_.push_back({lv, i});
        }
        std::sort(cand_buf_.begin(), cand_buf_.end(), cand_desc_cmp);
        for (const auto &c : cand_buf_)
        {
            if (valid_ids_buf_.size() >= 64 && (max_valid_logit - c.val) > 20.0f)
                break;
            if (gm.AcceptsToken(c.id))
            {
                if (valid_ids_buf_.empty()) max_valid_logit = c.val;
                valid_ids_buf_.push_back(c.id);
                if (top_k > 0 && (int)valid_ids_buf_.size() >= top_k)
                    break;
            }
        }

        const bool done_by_topk = (top_k > 0 && (int)valid_ids_buf_.size() >= top_k);
        const bool done_by_drop = ((int)valid_ids_buf_.size() >= want_min_valid &&
                                   std::isfinite(max_valid_logit) &&
                                   (max_valid_logit - fast_floor) >= 20.0f);
        if (!done_by_topk && !done_by_drop && (int)cand_buf_.size() < n)
        {
            // Expand to remaining finite tokens below `fast_floor`
            cand_buf_.clear();
            for (int i = 0; i < n; ++i)
            {
                const float lv = logits[(size_t)i];
                if (std::isfinite(lv) && lv < fast_floor)
                    cand_buf_.push_back({lv, i});
            }
            std::sort(cand_buf_.begin(), cand_buf_.end(), cand_desc_cmp);
            for (const auto &c : cand_buf_)
            {
                if (valid_ids_buf_.size() >= 64 && (max_valid_logit - c.val) > 20.0f)
                    break;
                if (gm.AcceptsToken(c.id))
                {
                    if (valid_ids_buf_.empty()) max_valid_logit = c.val;
                    valid_ids_buf_.push_back(c.id);
                    if (top_k > 0 && (int)valid_ids_buf_.size() >= top_k)
                        break;
                }
            }
        }

        if (valid_ids_buf_.empty())
        {
            const int eos = gm.primary_eos_id();
            return (eos >= 0 && eos < n) ? eos : best_any;
        }

        probs_buf_.resize(valid_ids_buf_.size());
        double sum = 0.0;
        for (size_t i = 0; i < valid_ids_buf_.size(); ++i)
        {
            probs_buf_[i] = std::exp((double)logits[(size_t)valid_ids_buf_[i]] - (double)max_valid_logit);
            sum += probs_buf_[i];
        }
        size_t keep = valid_ids_buf_.size();
        if (top_p < 1.0f && sum > 0.0)
        {
            double cum = 0.0;
            for (size_t i = 0; i < valid_ids_buf_.size(); ++i)
            {
                cum += probs_buf_[i] / sum;
                if (cum >= top_p) { keep = i + 1; break; }
            }
        }
        if (min_p > 0.0f && !probs_buf_.empty())
        {
            const double floor_p = (double)min_p * probs_buf_[0];
            size_t k = 1;
            while (k < keep && probs_buf_[k] >= floor_p) ++k;
            keep = k;
        }
        double kept_sum = 0.0;
        for (size_t i = 0; i < keep; ++i) kept_sum += probs_buf_[i];
        const int chosen = valid_ids_buf_[sample_categorical_prefix(probs_buf_.data(), keep, kept_sum, rng())];
        gm.AcceptToken(chosen);
        return chosen;
    }

    int pad_token_id = -1;

    EffectiveSampling resolve_effective_sampling() const
    {
        EffectiveSampling eff;
        const auto &ov = request_override();

        eff.enable_temperature = enable_temperature;
        eff.temperature = temperature;
        if (ov.has_temperature)
        {
            eff.enable_temperature = true;
            eff.temperature = ov.temperature;
        }

        eff.enable_repetition_penalty = enable_repetition_penalty;
        eff.repetition_penalty = repetition_penalty;
        eff.penalty_window = penalty_window;
        eff.enable_frequency_penalty = enable_frequency_penalty;
        eff.frequency_penalty = frequency_penalty;
        eff.enable_presence_penalty = enable_presence_penalty;
        eff.presence_penalty = presence_penalty;
        // Per-request overrides (OpenAI API). A value of 0 disables that penalty.
        if (ov.has_frequency_penalty)
        {
            eff.enable_frequency_penalty = (ov.frequency_penalty != 0.0f);
            eff.frequency_penalty = ov.frequency_penalty;
        }
        if (ov.has_presence_penalty)
        {
            eff.enable_presence_penalty = (ov.presence_penalty != 0.0f);
            eff.presence_penalty = ov.presence_penalty;
        }
        eff.enable_diversity_penalty = enable_diversity_penalty;
        eff.common_phrases = common_phrases;
        eff.diversity_penalty = diversity_penalty;

        eff.enable_top_p_sampling = enable_top_p_sampling;
        eff.top_p = top_p;
        if (ov.has_top_p)
        {
            eff.enable_top_p_sampling = true;
            eff.top_p = ov.top_p;
        }

        eff.enable_top_k_sampling = enable_top_k_sampling;
        eff.top_k = top_k;
        if (ov.has_top_k)
        {
            eff.enable_top_k_sampling = ov.top_k > 0;
            eff.top_k = ov.top_k;
        }
        if (ov.has_min_p) eff.min_p = ov.min_p;
        if (ov.has_repetition_penalty)
        {
            eff.enable_repetition_penalty = ov.repetition_penalty != 1.0f;
            eff.repetition_penalty = ov.repetition_penalty;
            eff.repetition_penalty_hf = true;
        }

        if (ov.force_greedy)
        {
            eff.greedy = true;
            eff.enable_temperature = false;
            eff.enable_top_p_sampling = false;
            eff.enable_top_k_sampling = false;
            return eff;
        }

        eff.greedy = eff.enable_temperature && eff.temperature <= 0.0f;
        if (eff.greedy)
        {
            eff.enable_temperature = false;
            eff.enable_top_p_sampling = false;
            eff.enable_top_k_sampling = false;
        }
        else
        {
            if (eff.top_p >= 1.0f) eff.enable_top_p_sampling = false;
            if (eff.top_k < 1) eff.enable_top_k_sampling = false;
            if (!(eff.min_p > 0.0f && eff.min_p < 1.0f)) eff.min_p = 0.0f;
        }

        return eff;
    }

    // Multinomial sample over the full softmax distribution (logits already
    // temperature-scaled). Prevents "temperature enabled but no top_p/top_k"
    // from silently collapsing to greedy argmax.
    // Sample from softmax(logits) restricted by top_k (<= 0: off), then top_p (>= 1: off), then
    // min_p (<= 0: off), in that order (as vLLM / HF do when several are set).
    //
    // Performance & exactness guarantee:
    // Uses a certified log-probability threshold pre-filter (`logit >= max_logit - delta`) with
    // persistent buffers so 152k-262k vocabularies skip full-array `std::sort` (~75 ms -> <0.3 ms
    // on Cortex-A55). For `top_p < 1`, verifies that worst-case excluded tail mass `u_tail`
    // cannot change the truncated prefix `keep` (`keep_lower == keep_upper`); if an unusually flat
    // distribution ever sits on a boundary, widens `delta` / falls back to full sort automatically
    // so the sampled token distribution is 100% mathematically identical to full-vocab sort.
    int sample_filtered(const std::vector<float> &logits, int top_k, float top_p, float min_p)
    {
        const int n = (int)logits.size();
        if (n <= 0)
            return 0;

        const float *lp = logits.data();
        float max_logit = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < n; ++i)
        {
            const float v = lp[i];
            if (std::isfinite(v) && v > max_logit)
                max_logit = v;
        }
        if (!std::isfinite(max_logit))
            return 0;

        const bool use_topk = (top_k > 0 && top_k < n);
        const bool use_topp = (top_p < 1.0f);
        const bool use_minp = (min_p > 0.0f);

        // 1) Pure temperature multinomial (no top_k, no top_p, no min_p): no sort needed.
        if (!use_topk && !use_topp && !use_minp)
        {
            probs_buf_.resize((size_t)n);
            double sum = 0.0;
            for (int i = 0; i < n; ++i)
            {
                const float v = lp[i];
                const double p = std::isfinite(v) ? std::exp((double)v - (double)max_logit) : 0.0;
                probs_buf_[(size_t)i] = p;
                sum += p;
            }
            return (int)sample_categorical_prefix(probs_buf_.data(), (size_t)n, sum, rng());
        }

        // 2) `top_k` active (optionally followed by `top_p` and `min_p` over the top-K slice).
        if (use_topk)
        {
            cand_buf_.clear();
            const float floor_v = max_logit - 20.0f;
            for (int i = 0; i < n; ++i)
            {
                const float v = lp[i];
                if (std::isfinite(v) && v >= floor_v)
                    cand_buf_.push_back({v, i});
            }
            if ((int)cand_buf_.size() < top_k)
            {
                cand_buf_.clear();
                cand_buf_.reserve((size_t)n);
                for (int i = 0; i < n; ++i)
                {
                    const float v = lp[i];
                    if (std::isfinite(v))
                        cand_buf_.push_back({v, i});
                    else
                        cand_buf_.push_back({-std::numeric_limits<float>::infinity(), i});
                }
            }
            if ((int)cand_buf_.size() > top_k)
            {
                std::partial_sort(cand_buf_.begin(), cand_buf_.begin() + top_k, cand_buf_.end(), cand_desc_cmp);
                cand_buf_.resize((size_t)top_k);
            }
            else
            {
                std::sort(cand_buf_.begin(), cand_buf_.end(), cand_desc_cmp);
            }

            const size_t m = cand_buf_.size();
            if (m == 0) return 0;
            const double top0 = (double)cand_buf_[0].val;
            probs_buf_.resize(m);
            double sum = 0.0;
            for (size_t i = 0; i < m; ++i)
            {
                const double p = std::isfinite(cand_buf_[i].val) ? std::exp((double)cand_buf_[i].val - top0) : 0.0;
                probs_buf_[i] = p;
                sum += p;
            }
            size_t keep = m;
            if (use_topp && sum > 0.0)
            {
                double cum = 0.0;
                for (size_t i = 0; i < m; ++i)
                {
                    cum += probs_buf_[i] / sum;
                    if (cum >= top_p) { keep = i + 1; break; }
                }
            }
            if (use_minp && m > 0)
            {
                const double floor_p = (double)min_p * probs_buf_[0];
                size_t k = 1;
                while (k < keep && probs_buf_[k] >= floor_p) ++k;
                keep = k;
            }
            double kept_sum = 0.0;
            for (size_t i = 0; i < keep; ++i) kept_sum += probs_buf_[i];
            return cand_buf_[sample_categorical_prefix(probs_buf_.data(), keep, kept_sum, rng())].id;
        }

        // 3) `top_p` and/or `min_p` without `top_k` (e.g. default `post_config.json`).
        const float deltas[2] = {
            (!use_topp && use_minp) ? std::max(1.0f, -std::log(min_p) + 0.5f) : 20.0f,
            34.0f
        };
        const int num_passes = (!use_topp && use_minp) ? 1 : 2;

        for (int pass = 0; pass < num_passes; ++pass)
        {
            const float floor_v = max_logit - deltas[pass];
            cand_buf_.clear();
            float max_excl = -std::numeric_limits<float>::infinity();
            size_t excl_count = 0;
            for (int i = 0; i < n; ++i)
            {
                const float v = lp[i];
                if (!std::isfinite(v)) continue;
                if (v >= floor_v)
                {
                    cand_buf_.push_back({v, i});
                }
                else
                {
                    ++excl_count;
                    if (v > max_excl) max_excl = v;
                }
            }
            if (cand_buf_.empty()) break;

            std::sort(cand_buf_.begin(), cand_buf_.end(), cand_desc_cmp);
            const size_t m = cand_buf_.size();
            probs_buf_.resize(m);
            double sum_c = 0.0;
            for (size_t i = 0; i < m; ++i)
            {
                const double p = std::exp((double)cand_buf_[i].val - (double)max_logit);
                probs_buf_[i] = p;
                sum_c += p;
            }

            size_t keep = m;
            if (use_topp)
            {
                const double u_tail = (excl_count > 0 && std::isfinite(max_excl))
                                          ? ((double)excl_count * std::exp((double)max_excl - (double)max_logit))
                                          : 0.0;
                const double sum_hi = sum_c + u_tail;
                if (u_tail > 0.0 && sum_c < (double)top_p * sum_hi)
                {
                    continue; // candidate band does not yet cover `top_p`; widen or fall back
                }
                size_t keep_lo = m;
                size_t keep_hi = m;
                double pref = 0.0;
                bool got_lo = false, got_hi = false;
                for (size_t i = 0; i < m; ++i)
                {
                    pref += probs_buf_[i];
                    if (!got_lo && pref >= (double)top_p * sum_c)
                    {
                        keep_lo = i + 1;
                        got_lo = true;
                    }
                    if (!got_hi && pref >= (double)top_p * sum_hi)
                    {
                        keep_hi = i + 1;
                        got_hi = true;
                        break;
                    }
                }
                if (u_tail > 0.0 && (!got_hi || keep_lo != keep_hi))
                {
                    continue; // boundary sensitivity to tail mass; widen or fall back
                }
                keep = keep_hi;
            }

            if (use_minp && m > 0)
            {
                const double floor_p = (double)min_p * probs_buf_[0];
                size_t k = 1;
                while (k < keep && probs_buf_[k] >= floor_p) ++k;
                keep = k;
            }

            double kept_sum = 0.0;
            for (size_t i = 0; i < keep; ++i) kept_sum += probs_buf_[i];
            return cand_buf_[sample_categorical_prefix(probs_buf_.data(), keep, kept_sum, rng())].id;
        }

        // Exact full-vocabulary fallback (reached only for pathological near-uniform logits).
        cand_buf_.clear();
        cand_buf_.reserve((size_t)n);
        for (int i = 0; i < n; ++i)
        {
            const float v = lp[i];
            if (std::isfinite(v))
                cand_buf_.push_back({v, i});
        }
        if (cand_buf_.empty()) return 0;
        std::sort(cand_buf_.begin(), cand_buf_.end(), cand_desc_cmp);
        const size_t m = cand_buf_.size();
        probs_buf_.resize(m);
        double sum = 0.0;
        for (size_t i = 0; i < m; ++i)
        {
            const double p = std::exp((double)cand_buf_[i].val - (double)max_logit);
            probs_buf_[i] = p;
            sum += p;
        }
        size_t keep = m;
        if (use_topp && sum > 0.0)
        {
            double cum = 0.0;
            for (size_t i = 0; i < m; ++i)
            {
                cum += probs_buf_[i] / sum;
                if (cum >= top_p) { keep = i + 1; break; }
            }
        }
        if (use_minp && m > 0)
        {
            const double floor_p = (double)min_p * probs_buf_[0];
            size_t k = 1;
            while (k < keep && probs_buf_[k] >= floor_p) ++k;
            keep = k;
        }
        double kept_sum = 0.0;
        for (size_t i = 0; i < keep; ++i) kept_sum += probs_buf_[i];
        return cand_buf_[sample_categorical_prefix(probs_buf_.data(), keep, kept_sum, rng())].id;
    }

    int apply_logits(std::vector<float> &logits, const std::vector<int> &history, const EffectiveSampling &eff)
    {
        return apply_logits_impl(logits, history, eff, /*force_stochastic=*/false);
    }

    int apply_logits_impl(std::vector<float> &logits,
                          const std::vector<int> &history,
                          const EffectiveSampling &eff,
                          bool force_stochastic)
    {
        if (eff.enable_temperature)
            apply_temperature(logits, eff.temperature);
        if (eff.enable_repetition_penalty)
        {
            if (eff.repetition_penalty_hf)
                apply_repetition_penalty(logits, history, eff.repetition_penalty);
            else
                apply_repetition_penalty(logits, history, eff.repetition_penalty, eff.penalty_window);
        }
        if (eff.enable_frequency_penalty || eff.enable_presence_penalty)
            apply_frequency_presence_penalty(logits, history,
                                             eff.enable_frequency_penalty ? eff.frequency_penalty : 0.0f,
                                             eff.enable_presence_penalty ? eff.presence_penalty : 0.0f,
                                             eff.penalty_window);
        if (eff.enable_diversity_penalty)
            apply_diversity_penalty(logits, eff.common_phrases, eff.diversity_penalty);
        if (pad_token_id >= 0 && pad_token_id < (int)logits.size())
            logits[(size_t)pad_token_id] = -std::numeric_limits<float>::infinity();

        const bool use_stochastic =
            (force_stochastic || eff.enable_top_p_sampling || eff.enable_top_k_sampling || eff.min_p > 0.0f || eff.enable_temperature);

        if (active_grammar_ && active_grammar_->active())
        {
            if (use_stochastic)
            {
                return sample_filtered_constrained(logits,
                                                   eff.enable_top_k_sampling ? eff.top_k : 0,
                                                   eff.enable_top_p_sampling ? eff.top_p : 1.0f,
                                                   eff.min_p,
                                                   *active_grammar_);
            }
            return argmax_index_fp32_constrained(logits, *active_grammar_);
        }

        if (use_stochastic)
            return sample_filtered(logits,
                                   eff.enable_top_k_sampling ? eff.top_k : 0,
                                   eff.enable_top_p_sampling ? eff.top_p : 1.0f,
                                   eff.min_p);
        return argmax_index(logits);
    }

public:
    LLMPostprocess() {}

    void set_request_sampling_override(const SamplingRequest &req)
    {
        auto &ov = request_override();
        static_cast<SamplingRequest &>(ov) = req;
        // Penalties are not samplers: a request carrying only penalties still runs greedy
        // (penalties are applied to the argmax) unless it also asks for a sampler.
        ov.force_greedy = !req.has_temperature && !req.has_top_p && !req.has_top_k && !req.has_min_p;
        if (req.has_seed) rng().seed(req.seed);
    }

    void clear_request_sampling_override()
    {
        if (request_override().has_seed) rng().seed(std::random_device{}());
        request_override() = {};
    }

    void set_temperature(bool enable, float temperature)
    {
        enable_temperature = enable;
        this->temperature = temperature;
    }

    void set_repetition_penalty(bool enable, float penalty)
    {
        enable_repetition_penalty = enable;
        this->repetition_penalty = penalty;
    }

    void set_frequency_penalty(bool enable, float penalty)
    {
        enable_frequency_penalty = enable;
        this->frequency_penalty = penalty;
    }

    void set_presence_penalty(bool enable, float penalty)
    {
        enable_presence_penalty = enable;
        this->presence_penalty = penalty;
    }

    void set_diversity_penalty(bool enable, const std::vector<int> &common_phrases, float penalty)
    {
        enable_diversity_penalty = enable;
        this->common_phrases = common_phrases;
        this->diversity_penalty = penalty;
    }

    void set_top_p_sampling(bool enable, float top_p)
    {
        enable_top_k_sampling = false;
        enable_top_p_sampling = enable;
        this->top_p = top_p;
    }

    void set_top_k_sampling(bool enable, int top_k)
    {
        enable_top_p_sampling = false;
        enable_top_k_sampling = enable;
        this->top_k = top_k;
    }

    void set_pad_token_id(int token_id)
    {
        pad_token_id = token_id;
    }

    bool load_config(std::string config_path)
    {
        std::ifstream config_file(config_path);
        if (!config_file.is_open())
        {
            ALOGE("config file(%s) open failed", config_path.c_str());
            return false;
        }
        nlohmann::json config = nlohmann::json::parse(config_file);
        ALOGI("load config: \n%s\n", config.dump(4).c_str());

        // Missing keys must not crash: nlohmann operator[] returns null for an
        // absent key, and converting null -> bool/number throws type_error.302.
        // Use value(key, default) so an incomplete post_config.json degrades
        // gracefully (same approach as the frequency/presence penalties below).
        enable_temperature = config.value("enable_temperature", false);
        temperature = config.value("temperature", 1.0f);
        if (temperature <= 0.0f) temperature = 1.0f;

        enable_repetition_penalty = config.value("enable_repetition_penalty", false);
        repetition_penalty = config.value("repetition_penalty", 1.0f);
        penalty_window = config.value("penalty_window", 20);
        if (penalty_window < 0) penalty_window = 0;
        if (repetition_penalty < 0.0f) repetition_penalty = 1.0f;

        enable_top_p_sampling = config.value("enable_top_p_sampling", false);
        top_p = config.value("top_p", 1.0f);
        if (top_p <= 0.0f) top_p = 0.9f; // reasonable default
        if (top_p > 1.0f) top_p = 1.0f;

        enable_top_k_sampling = config.value("enable_top_k_sampling", false);
        top_k = config.value("top_k", 1);
        if (top_k < 1) top_k = 1;

        // Optional OpenAI-style penalties. Backward compatible: absent keys ->
        // disabled. A non-zero value implies enabled even without the flag.
        enable_frequency_penalty = config.value("enable_frequency_penalty", false);
        frequency_penalty = config.value("frequency_penalty", 0.0f);
        enable_presence_penalty = config.value("enable_presence_penalty", false);
        presence_penalty = config.value("presence_penalty", 0.0f);
        if (frequency_penalty != 0.0f) enable_frequency_penalty = true;
        if (presence_penalty != 0.0f) enable_presence_penalty = true;
        if (!enable_frequency_penalty) frequency_penalty = 0.0f;
        if (!enable_presence_penalty) presence_penalty = 0.0f;

        // 互斥处理：若同时开启 top_p 与 top_k，则优先 top_p
        if (enable_top_p_sampling && enable_top_k_sampling)
        {
            ALOGW("Both top_p and top_k enabled; prefer top_p and disable top_k");
            enable_top_k_sampling = false;
        }
        return true;
    }

    void set_grammar_matcher(std::shared_ptr<axllm::grammar::GrammarMatcher> matcher)
    {
        active_grammar_ = std::move(matcher);
    }

    void clear_grammar_matcher()
    {
        active_grammar_.reset();
    }

    const std::shared_ptr<axllm::grammar::GrammarMatcher> &grammar_matcher() const
    {
        return active_grammar_;
    }

    void reset_grammar_state()
    {
        if (active_grammar_) active_grammar_->Reset();
    }

    bool grammar_is_complete_and_terminal() const
    {
        return active_grammar_ && active_grammar_->active() && active_grammar_->is_complete_and_terminal();
    }

    int apply(std::vector<float> &logits, const std::vector<int> &history)
    {
        return apply_logits(logits, history, resolve_effective_sampling());
    }

    int apply_bf16(const unsigned short *logits, int n, const std::vector<int> &history)
    {
        const auto eff = resolve_effective_sampling();
        if (!eff.enable_repetition_penalty &&
            !eff.enable_frequency_penalty &&
            !eff.enable_presence_penalty &&
            !eff.enable_diversity_penalty &&
            !eff.enable_top_p_sampling &&
            !eff.enable_top_k_sampling &&
            !eff.enable_temperature)
        {
            if (active_grammar_ && active_grammar_->active())
                return argmax_index_bf16_constrained(logits, n, *active_grammar_);
            return argmax_index_bf16(logits, n);
        }

        const int sz = std::max(0, n);
        fp32_logits_buf_.resize((size_t)sz);
        float *dst = fp32_logits_buf_.data();
        int i = 0;
        if (eff.enable_temperature)
        {
#if defined(__ARM_NEON) || defined(__aarch64__)
            const float32x4_t v_temp = vdupq_n_f32(eff.temperature);
            for (; i + 8 <= sz; i += 8)
            {
                const uint16x8_t v16 = vld1q_u16(logits + i);
                const float32x4_t lo = vdivq_f32(vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(v16), 16)), v_temp);
                const float32x4_t hi = vdivq_f32(vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(v16), 16)), v_temp);
                vst1q_f32(dst + i, lo);
                vst1q_f32(dst + i + 4, hi);
            }
#endif
            for (; i < sz; ++i)
                dst[i] = bfloat16(logits[i]).fp32() / eff.temperature;
            EffectiveSampling eff_pre_scaled = eff;
            eff_pre_scaled.enable_temperature = false;
            // Preserve `use_stochastic` trigger when only temperature was enabled (no top_p/top_k/min_p)
            return apply_logits_impl(fp32_logits_buf_, history, eff_pre_scaled, /*force_stochastic=*/true);
        }
        else
        {
#if defined(__ARM_NEON) || defined(__aarch64__)
            for (; i + 8 <= sz; i += 8)
            {
                const uint16x8_t v16 = vld1q_u16(logits + i);
                const float32x4_t lo = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(v16), 16));
                const float32x4_t hi = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(v16), 16));
                vst1q_f32(dst + i, lo);
                vst1q_f32(dst + i + 4, hi);
            }
#endif
            for (; i < sz; ++i)
                dst[i] = bfloat16(logits[i]).fp32();
            return apply_logits(fp32_logits_buf_, history, eff);
        }
    }
};
