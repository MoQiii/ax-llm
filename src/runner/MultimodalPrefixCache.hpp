#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "BaseTokenizer.hpp"
#include "LLM.hpp"

// Engine-wide media-aware prefix KV cache utilities.
//
// Why this exists:
// Multimodal tokenizers (Qwen*-VL, Qwen3-Omni, InternVL3, Gemma4VL, MiniCPM-V,
// PaddleOCR-VL, SmolVLM2, FastVLM, LocateAnything, Moss/Audio, ...) expand every
// image/video/audio block into identical placeholder token IDs (e.g. <|image_pad|>).
// Raw token-ID prefix matching (`diff_token_ids`) cannot tell two different images
// apart and would wrongly reuse Image A's visual KV for Image B, so VLM previously
// wiped the entire KV cache on every non-append request.
//
// By pairing each cached token position with a 64-bit media signature:
//   - `0`     => pure text token (KV depends only on prior tokens + token ID)
//   - `!= 0`  => media placeholder token, encoding the whole media span's visual/audio
//                embeddings, optional DeepStack layer features, and 3D mRoPE coords
// any two requests across ALL VLM/Omni/Audio/Text models safely reuse:
//   1) Every chunk-aligned pure-text prefix before the first differing media block
//      (e.g. long System prompt or user rules placed before the image/audio), AND
//   2) Even the media KV tokens themselves when the exact same image/audio appears
//      at the same prefix position with a different trailing question,
// while guaranteeing 0 false KV reuse across distinct media inputs.

namespace axllm {
namespace mm_prefix {

inline constexpr uint64_t kFnvOffset64 = 14695981039346656037ULL;
inline constexpr uint64_t kFnvPrime64  = 1099511628211ULL;

inline uint64_t fnv1a_mix_bytes(uint64_t h, const void *data, size_t len)
{
    const auto *p = static_cast<const uint8_t *>(data);
    size_t i = 0;
    // Process 8 bytes at a time for speed on megabyte buffers (embeddings / JPEGs).
    for (; i + 8 <= len; i += 8)
    {
        uint64_t w = 0;
        std::memcpy(&w, p + i, sizeof(w));
        h ^= w;
        h *= kFnvPrime64;
    }
    for (; i < len; ++i)
    {
        h ^= static_cast<uint64_t>(p[i]);
        h *= kFnvPrime64;
    }
    return h;
}

inline uint64_t fnv1a_mix_u64(uint64_t h, uint64_t v)
{
    h ^= v;
    h *= kFnvPrime64;
    return h;
}

inline uint64_t ensure_nonzero_media_hash(uint64_t h)
{
    return (h == 0) ? 1ULL : h;
}

inline uint64_t fingerprint_media_bytes(const void *data, size_t len)
{
    uint64_t h = fnv1a_mix_u64(kFnvOffset64, static_cast<uint64_t>(len));
    if (data && len > 0) h = fnv1a_mix_bytes(h, data, len);
    return ensure_nonzero_media_hash(h);
}

// Content-based media file fingerprint (path-independent so HTTP Base64 requests
// materialized to fresh `/tmp/axllm_mm_XXXX.jpg` files match when content is identical,
// and diverge when content changes). Returns 0 if the path cannot be read (0 never
// matches any media turn).
inline uint64_t fingerprint_single_file_sampled(const std::filesystem::path &p)
{
    std::FILE *fp = std::fopen(p.string().c_str(), "rb");
    if (!fp) return 0;

    if (std::fseek(fp, 0, SEEK_END) != 0)
    {
        std::fclose(fp);
        return 0;
    }
    const long sz_long = std::ftell(fp);
    if (sz_long < 0)
    {
        std::fclose(fp);
        return 0;
    }
    const size_t file_sz = static_cast<size_t>(sz_long);
    uint64_t h = fnv1a_mix_u64(kFnvOffset64, static_cast<uint64_t>(file_sz));

    constexpr size_t kFullReadCap = 4u * 1024u * 1024u; // 4 MB: full hash for images/short clips
    constexpr size_t kWindowBytes = 1u * 1024u * 1024u; // 1 MB x 3 windows for large video/audio
    std::vector<uint8_t> buf(std::min<size_t>(file_sz, 65536u));

    auto hash_range = [&](size_t offset, size_t count) -> bool {
        if (count == 0) return true;
        if (std::fseek(fp, static_cast<long>(offset), SEEK_SET) != 0) return false;
        size_t rem = count;
        while (rem > 0)
        {
            const size_t chunk = std::min(rem, buf.size());
            const size_t got = std::fread(buf.data(), 1, chunk, fp);
            if (got != chunk) return false;
            h = fnv1a_mix_bytes(h, buf.data(), got);
            rem -= got;
        }
        return true;
    };

    bool ok = true;
    if (file_sz <= kFullReadCap)
    {
        ok = hash_range(0, file_sz);
    }
    else
    {
        ok = hash_range(0, kWindowBytes) &&
             hash_range((file_sz - kWindowBytes) / 2, kWindowBytes) &&
             hash_range(file_sz - kWindowBytes, kWindowBytes);
    }
    std::fclose(fp);
    return ok ? ensure_nonzero_media_hash(h) : 0;
}

inline uint64_t fingerprint_media_uri(const std::string &uri)
{
    if (uri.empty()) return 0;

    // Strip optional "video:<path>:<fps>" trailing ":<fps>" when path itself doesn't exist.
    std::string clean_path = uri;
    std::string fps_suffix;
    std::error_code ec;
    if (!std::filesystem::exists(clean_path, ec))
    {
        const size_t colon = clean_path.rfind(':');
        if (colon != std::string::npos && colon > 1)
        {
            const std::string cand = clean_path.substr(0, colon);
            if (std::filesystem::exists(cand, ec))
            {
                fps_suffix = clean_path.substr(colon);
                clean_path = cand;
            }
        }
    }

    const std::filesystem::path p(clean_path);
    if (std::filesystem::is_regular_file(p, ec))
    {
        uint64_t h = fingerprint_single_file_sampled(p);
        if (h == 0) return 0;
        if (!fps_suffix.empty())
            h = ensure_nonzero_media_hash(fnv1a_mix_bytes(h, fps_suffix.data(), fps_suffix.size()));
        return h;
    }

    if (std::filesystem::is_directory(p, ec))
    {
        std::vector<std::filesystem::path> entries;
        for (const auto &entry : std::filesystem::directory_iterator(p, ec))
        {
            if (entry.is_regular_file(ec)) entries.push_back(entry.path());
        }
        if (entries.empty()) return 0;
        std::sort(entries.begin(), entries.end());
        uint64_t h = fnv1a_mix_u64(kFnvOffset64, static_cast<uint64_t>(entries.size()));
        for (const auto &ep : entries)
        {
            const uint64_t fh = fingerprint_single_file_sampled(ep);
            if (fh == 0) return 0;
            h = fnv1a_mix_u64(h, fh);
        }
        if (!fps_suffix.empty())
            h = fnv1a_mix_bytes(h, fps_suffix.data(), fps_suffix.size());
        return ensure_nonzero_media_hash(h);
    }

    return 0;
}

inline uint64_t fingerprint_media_uris(const std::vector<std::string> &uris)
{
    if (uris.empty()) return 0;
    uint64_t h = fnv1a_mix_u64(kFnvOffset64, static_cast<uint64_t>(uris.size()));
    for (const auto &u : uris)
    {
        const uint64_t uh = fingerprint_media_uri(u);
        if (uh == 0) return 0;
        h = fnv1a_mix_u64(h, uh);
    }
    return ensure_nonzero_media_hash(h);
}

inline std::vector<uint64_t> build_history_media_turn_hashes(
    const std::vector<Content> &history,
    const std::vector<::MediaInputs> &media_inputs)
{
    std::vector<uint64_t> out(history.size(), 0);
    for (const auto &m : media_inputs)
    {
        if (m.content_index >= history.size() || m.uris.empty()) continue;
        out[m.content_index] = fingerprint_media_uris(m.uris);
    }
    return out;
}

// Checks that every turn in `history[0 .. check_count)` has the exact same media
// content fingerprint as the cached history snapshot. Protects incremental multi-turn
// fast paths (`cached_text_turn_requested` / `cached_media_turn_requested`) when a
// client modifies an earlier turn's image/audio payload while keeping text identical.
inline bool prior_history_media_matches(
    const std::vector<uint64_t> &cached_turn_hashes,
    const std::vector<Content> &history,
    const std::vector<::MediaInputs> &media_inputs,
    size_t check_count)
{
    if (check_count == 0) return true;
    if (check_count > history.size()) return false;

    const std::vector<uint64_t> cur_hashes = build_history_media_turn_hashes(history, media_inputs);
    for (size_t i = 0; i < check_count; ++i)
    {
        const uint64_t old_h = (i < cached_turn_hashes.size()) ? cached_turn_hashes[i] : 0;
        const uint64_t new_h = cur_hashes[i];
        const bool turn_expects_media =
            (history[i].type == IMAGE || history[i].type == VIDEO || history[i].type == AUDIO);
        if (turn_expects_media)
        {
            if (old_h == 0 || new_h == 0 || old_h != new_h) return false;
        }
        else if (old_h != new_h)
        {
            return false;
        }
    }
    return true;
}

// Builds per-token media signatures for `token_count` input tokens:
// - Pure text positions (`pos2vision[pos] < 0`) get `0`.
// - Contiguous media placeholder spans (`pos2vision[pos] >= 0`) share a span-level
//   content hash (covering all BF16 `vision_embed` vectors in the span, all optional
//   `deepstack_features` layers, span start, and span length), mixed with each token's
//   local offset and optional 3D mRoPE `(t, h, w)` coordinates.
// Because the whole-span hash is mixed into every token of that span, two distinct
// images/videos/audios diverge immediately at the VERY FIRST placeholder token of the
// span (even if their top-left patch embeddings happened to coincide).
inline std::vector<uint64_t> build_token_media_hashes(
    size_t token_count,
    const std::vector<int> &pos2vision,
    const std::vector<unsigned short> &vision_embed,
    int embed_size,
    const std::vector<std::vector<float>> &deepstack_features,
    const std::vector<std::vector<int>> &position_ids)
{
    std::vector<uint64_t> out(token_count, 0);
    if (token_count == 0 || pos2vision.empty() || embed_size <= 0) return out;

    const size_t n = std::min(token_count, pos2vision.size());
    const size_t emb_sz = static_cast<size_t>(embed_size);
    const bool has_mrope = position_ids.size() >= 3 &&
                           position_ids[0].size() >= n &&
                           position_ids[1].size() >= n &&
                           position_ids[2].size() >= n;

    size_t i = 0;
    while (i < n)
    {
        if (pos2vision[i] < 0)
        {
            ++i;
            continue;
        }
        const size_t span_start = i;
        while (i < n && pos2vision[i] >= 0) ++i;
        const size_t span_end = i;
        const size_t span_len = span_end - span_start;

        uint64_t span_hash = kFnvOffset64;
        span_hash = fnv1a_mix_u64(span_hash, static_cast<uint64_t>(span_start));
        span_hash = fnv1a_mix_u64(span_hash, static_cast<uint64_t>(span_len));
        span_hash = fnv1a_mix_u64(span_hash, static_cast<uint64_t>(deepstack_features.size()));

        for (size_t pos = span_start; pos < span_end; ++pos)
        {
            const int vidx = pos2vision[pos];
            if (vidx < 0) continue;
            const size_t elem_off = static_cast<size_t>(vidx) * emb_sz;
            if (elem_off + emb_sz <= vision_embed.size())
            {
                span_hash = fnv1a_mix_bytes(
                    span_hash,
                    vision_embed.data() + elem_off,
                    emb_sz * sizeof(unsigned short));
            }
            else
            {
                span_hash = fnv1a_mix_u64(span_hash, static_cast<uint64_t>(vidx) + 0x9e3779b97f4a7c15ULL);
            }

            for (size_t li = 0; li < deepstack_features.size(); ++li)
            {
                const auto &df = deepstack_features[li];
                if (elem_off + emb_sz <= df.size())
                {
                    span_hash = fnv1a_mix_bytes(
                        span_hash,
                        df.data() + elem_off,
                        emb_sz * sizeof(float));
                }
            }
            if (has_mrope)
            {
                span_hash = fnv1a_mix_u64(span_hash, static_cast<uint64_t>(static_cast<uint32_t>(position_ids[0][pos])));
                span_hash = fnv1a_mix_u64(span_hash, static_cast<uint64_t>(static_cast<uint32_t>(position_ids[1][pos])));
                span_hash = fnv1a_mix_u64(span_hash, static_cast<uint64_t>(static_cast<uint32_t>(position_ids[2][pos])));
            }
        }

        for (size_t pos = span_start; pos < span_end; ++pos)
        {
            uint64_t th = fnv1a_mix_u64(span_hash, static_cast<uint64_t>(pos - span_start));
            if (has_mrope)
            {
                th = fnv1a_mix_u64(th, static_cast<uint64_t>(static_cast<uint32_t>(position_ids[0][pos])));
                th = fnv1a_mix_u64(th, static_cast<uint64_t>(static_cast<uint32_t>(position_ids[1][pos])));
                th = fnv1a_mix_u64(th, static_cast<uint64_t>(static_cast<uint32_t>(position_ids[2][pos])));
            }
            out[pos] = ensure_nonzero_media_hash(th);
        }
    }

    return out;
}

// Computes the longest common token prefix where BOTH token IDs and media signatures
// match, and populates `out_diff` with the un-reused suffix `new_tokens[offset .. end)`.
inline int media_safe_common_prefix_len(
    const std::vector<int> &cached_tokens,
    const std::vector<uint64_t> &cached_media_hashes,
    const std::vector<int> &new_tokens,
    const std::vector<uint64_t> &new_media_hashes,
    std::vector<int> &out_diff)
{
    const size_t limit = std::min(cached_tokens.size(), new_tokens.size());
    size_t off = 0;
    while (off < limit)
    {
        if (cached_tokens[off] != new_tokens[off]) break;
        const uint64_t old_mh = (off < cached_media_hashes.size()) ? cached_media_hashes[off] : 0;
        const uint64_t new_mh = (off < new_media_hashes.size()) ? new_media_hashes[off] : 0;
        if (old_mh != new_mh) break;
        ++off;
    }
    out_diff.assign(new_tokens.begin() + static_cast<std::vector<int>::difference_type>(off),
                    new_tokens.end());
    return static_cast<int>(off);
}

} // namespace mm_prefix
} // namespace axllm
