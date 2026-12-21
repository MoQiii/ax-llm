#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

#include "KvSlotTypes.hpp"    // KvCacheSlot, kSlotReuseMinPrefix, same_history_content
#include "BaseTokenizer.hpp"  // Content

// Pure multi-slot prefix-KV selection policy, extracted verbatim from LLM::Impl's
// select_kv_slot / select_kv_slot_by_history so the (bug-prone) 4-strategy + LRU
// decision can be host-unit-tested with NO engine/NPU (see tools/kv_slot_select_test.cpp).
// The caller applies the decision via commit_kv_slot_choice().

struct SlotDecision {
    int chosen = 0;   // slot index to serve this request from
    bool fresh = true; // true => reset that slot for a full prefill; false => reuse its prefix
    int shared = 0;    // matched prefix length (tokens) / matched history turns
};

// Number of matching leading elements (== diff_token_ids offset semantics).
inline int common_prefix_len(const std::vector<int> &a, const std::vector<int> &b) {
    const int n = (int)std::min(a.size(), b.size());
    int i = 0;
    while (i < n && a[(size_t)i] == b[(size_t)i]) ++i;
    return i;
}

// Token-based selection (text path). Choose the used slot with the longest leading
// token prefix; else a free slot; else salvage any overlap; else evict LRU. If a
// would-be reuse fits the cheap (history-less) prefill group, prefer a fresh prefill
// (faster than reuse via the wider history group). cheap_cap<=0 disables that path.
inline SlotDecision decide_slot_by_tokens(const std::vector<KvCacheSlot> &slots,
                                          const std::vector<int> &sel_tokens,
                                          int cheap_cap) {
    int best = -1, best_off = 0;
    uint64_t best_lru = 0;
    int free_slot = -1;
    int lru_victim = 0;
    uint64_t lru_min = 0;
    bool lru_init = false;
    for (int i = 0; i < (int)slots.size(); ++i) {
        const auto &s = slots[(size_t)i];
        if (!s.used) {
            if (free_slot < 0) free_slot = i;
            continue;
        }
        if (!lru_init || s.lru < lru_min) { lru_min = s.lru; lru_victim = i; lru_init = true; }
        const int off = common_prefix_len(s.last_tokens_ids, sel_tokens);
        if (off > best_off || (off == best_off && s.lru > best_lru)) {
            best_off = off; best = i; best_lru = s.lru;
        }
    }

    SlotDecision d;
    d.shared = best_off;
    if (best >= 0 && best_off >= kSlotReuseMinPrefix) { d.chosen = best; d.fresh = false; }
    else if (free_slot >= 0) { d.chosen = free_slot; d.fresh = true; }
    else if (best >= 0 && best_off > 0) { d.chosen = best; d.fresh = false; }
    else { d.chosen = lru_victim; d.fresh = true; }

    if (!d.fresh && best >= 0 && cheap_cap > 0 && (int)sel_tokens.size() <= cheap_cap)
        d.fresh = true;
    return d;
}

// Leading shared text bytes on the first non-identical turn when both sides place
// text before media (`type == TEXT || !media_before_text`). Lets VLM multi-slot
// selection route single-turn requests that embed a long static instruction prefix
// directly in the user turn (before the image/audio) to the slot holding that prefix.
inline int leading_reusable_text_bytes(const Content &lhs, const Content &rhs) {
    if (lhs.role != rhs.role) return 0;
    const bool lhs_text_first = (lhs.type == TEXT) || !lhs.media_before_text;
    const bool rhs_text_first = (rhs.type == TEXT) || !rhs.media_before_text;
    if (!lhs_text_first || !rhs_text_first) return 0;
    const size_t n = std::min(lhs.data.size(), rhs.data.size());
    size_t i = 0;
    while (i < n && lhs.data[i] == rhs.data[i]) ++i;
    return (int)i;
}

inline constexpr int kSlotReuseMinLeadingTextBytes = 64;

// History-based selection (VLM path: tokenizing VLM history needs the expensive
// vision Prepare, so match on the chat-history Content prefix instead). Used by
// Qwen*-VL / MiniCPM-V / Gemma4VL / etc. Share at least one full turn (e.g. system
// prompt) OR at least kSlotReuseMinLeadingTextBytes of text-before-media prefix.
inline SlotDecision decide_slot_by_history(const std::vector<KvCacheSlot> &slots,
                                           const std::vector<Content> &history) {
    int best = -1, best_common = 0, best_text_bytes = 0;
    uint64_t best_lru = 0;
    int free_slot = -1, lru_victim = 0;
    uint64_t lru_min = 0;
    bool lru_init = false;
    for (int i = 0; i < (int)slots.size(); ++i) {
        const auto &s = slots[(size_t)i];
        if (!s.used) {
            if (free_slot < 0) free_slot = i;
            continue;
        }
        if (!lru_init || s.lru < lru_min) { lru_min = s.lru; lru_victim = i; lru_init = true; }
        const auto &h = s.last_history_snapshot;
        const int n = (int)std::min(h.size(), history.size());
        int common = 0;
        while (common < n && same_history_content(h[(size_t)common], history[(size_t)common])) ++common;
        int lead_bytes = 0;
        if (common < n) {
            lead_bytes = leading_reusable_text_bytes(h[(size_t)common], history[(size_t)common]);
        } else if (common > 0) {
            // If `common` matched a media turn whose text string is identical (even if the
            // image differs), also count its text length so longer shared instructions win ties.
            const auto &last_matched = history[(size_t)(common - 1)];
            if (last_matched.type == TEXT || !last_matched.media_before_text)
                lead_bytes = (int)last_matched.data.size();
        }
        const bool better =
            (common > best_common) ||
            (common == best_common && lead_bytes > best_text_bytes) ||
            (common == best_common && lead_bytes == best_text_bytes && (common > 0 || lead_bytes > 0) && s.lru > best_lru) ||
            (best < 0 && common == 0 && lead_bytes == 0);
        if (better && (common > 0 || lead_bytes > 0)) {
            best_common = common;
            best_text_bytes = lead_bytes;
            best = i;
            best_lru = s.lru;
        }
    }

    SlotDecision d;
    d.shared = best_common;
    if (best >= 0 && (best_common >= 1 || best_text_bytes >= kSlotReuseMinLeadingTextBytes)) {
        d.chosen = best;
        d.fresh = false;
    }
    else if (free_slot >= 0) { d.chosen = free_slot; d.fresh = true; }
    else if (best >= 0 && (best_common > 0 || best_text_bytes > 0)) { d.chosen = best; d.fresh = false; }
    else { d.chosen = lru_victim; d.fresh = true; }
    return d;
}
