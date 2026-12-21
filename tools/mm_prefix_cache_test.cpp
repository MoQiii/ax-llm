// Host & ARM64 unit test (no NPU/model files needed) for engine-wide multimodal
// prefix KV caching (`src/runner/MultimodalPrefixCache.hpp`).
//
// Verifies:
// 1) Long text-before-media prefix (System prompt or User text before image/audio)
//    is safely matched up to `first_media_pos`, and STOPS at the very first media
//    placeholder token when two requests carry DIFFERENT images/videos/audios
//    (even if their leading patch embeddings happen to coincide!).
// 2) Cross-modality prefix sharing (Text <-> VLM <-> Audio) preserves shared pure
//    text prefix and never leaks media tokens.
// 3) Identical media (same embeddings + DeepStack + mRoPE coordinates) at the same
//    token position matches across the media span too when only the trailing
//    question changes, while differing DeepStack or mRoPE breaks at span start.
// 4) Content-based file fingerprinting matches identical image bytes written to
//    different temporary paths (HTTP Base64 `/tmp/axllm_mm_*.jpg`) and rejects
//    modified image bytes in multi-turn history validation.

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "runner/MultimodalPrefixCache.hpp"

static int g_failures = 0;
#define CHECK(cond, msg)                                      \
    do {                                                      \
        if (!(cond)) {                                        \
            std::printf("FAIL: %s\n", (msg));                 \
            ++g_failures;                                     \
        } else {                                              \
            std::printf("ok  : %s\n", (msg));                 \
        }                                                     \
    } while (0)

int main()
{
    using namespace axllm::mm_prefix;

    const int emb_sz = 16;
    const int kImgPad = 151655;

    // Build synthetic sequence:
    //   [0 .. 299]   : 300 pure-text rule tokens (1000 .. 1299)
    //   [300 .. 307] : 8 media placeholder tokens (all token ID = kImgPad)
    //   [308 .. 319] : 12 trailing user question tokens
    auto make_tokens = [&](int tail_seed) {
        std::vector<int> ids;
        for (int i = 0; i < 300; ++i) ids.push_back(1000 + i);
        for (int i = 0; i < 8; ++i) ids.push_back(kImgPad);
        for (int i = 0; i < 12; ++i) ids.push_back(2000 + tail_seed * 100 + i);
        return ids;
    };

    std::vector<int> pos2vision(320, -1);
    for (int i = 0; i < 8; ++i) pos2vision[300 + i] = i;

    std::vector<unsigned short> embed_a(8 * emb_sz, 0x3C00); // 1.0 in fp16/bf16-ish pattern
    for (size_t i = 0; i < embed_a.size(); ++i) embed_a[i] = static_cast<unsigned short>(0x3C00 + (i % 31));

    // embed_b shares the first 6 media tokens identically with embed_a, differing ONLY at patch 7!
    // Whole-span hashing MUST still stop at token 300 (the first media token), never at 306.
    std::vector<unsigned short> embed_b = embed_a;
    embed_b[7 * emb_sz + 3] ^= 0x0001;

    std::vector<std::vector<float>> ds_a(2, std::vector<float>(8 * emb_sz, 0.25f));
    std::vector<std::vector<float>> ds_b = ds_a;
    ds_b[1][5 * emb_sz + 2] = 0.5f;

    std::vector<std::vector<int>> mrope_a(3, std::vector<int>(320, 0));
    for (int r = 0; r < 3; ++r)
        for (int i = 0; i < 320; ++i) mrope_a[r][i] = i;
    std::vector<std::vector<int>> mrope_b = mrope_a;
    mrope_b[2][304] += 1; // different spatial width grid coordinate

    const auto toks_q1 = make_tokens(1);
    const auto toks_q2 = make_tokens(2);

    const auto mh_a = build_token_media_hashes(toks_q1.size(), pos2vision, embed_a, emb_sz, ds_a, mrope_a);
    const auto mh_b = build_token_media_hashes(toks_q2.size(), pos2vision, embed_b, emb_sz, ds_a, mrope_a);

    // 1. Different image (only last patch differs): stops strictly at token 300!
    {
        std::vector<int> diff;
        const int off = media_safe_common_prefix_len(toks_q1, mh_a, toks_q2, mh_b, diff);
        CHECK(off == 300 && (int)diff.size() == 20 && diff[0] == kImgPad,
              "different image stops strictly at first media token (300), reusing all 300 text tokens");
    }

    // 2. Identical image + DeepStack + mRoPE, different trailing question: reuses text + media (308 tokens)!
    {
        const auto mh_a_q2 = build_token_media_hashes(toks_q2.size(), pos2vision, embed_a, emb_sz, ds_a, mrope_a);
        std::vector<int> diff;
        const int off = media_safe_common_prefix_len(toks_q1, mh_a, toks_q2, mh_a_q2, diff);
        CHECK(off == 308 && (int)diff.size() == 12 && diff[0] == 2200,
              "identical image + different trailing question reuses text + image span (308)");
    }

    // 3. Same vision_embed but different DeepStack or different mRoPE -> stops at 300!
    {
        const auto mh_ds_diff = build_token_media_hashes(toks_q2.size(), pos2vision, embed_a, emb_sz, ds_b, mrope_a);
        const auto mh_rope_diff = build_token_media_hashes(toks_q2.size(), pos2vision, embed_a, emb_sz, ds_a, mrope_b);
        std::vector<int> diff1, diff2;
        const int off1 = media_safe_common_prefix_len(toks_q1, mh_a, toks_q2, mh_ds_diff, diff1);
        const int off2 = media_safe_common_prefix_len(toks_q1, mh_a, toks_q2, mh_rope_diff, diff2);
        CHECK(off1 == 300, "DeepStack feature difference stops at media span start (300)");
        CHECK(off2 == 300, "3D mRoPE coordinate difference stops at media span start (300)");
    }

    // 4. Cross-modality (Text-only <-> VLM) sharing first 300 text tokens.
    {
        std::vector<int> text_only;
        for (int i = 0; i < 300; ++i) text_only.push_back(1000 + i);
        text_only.push_back(kImgPad); // even if a text token coincided with kImgPad ID!
        text_only.push_back(9999);
        std::vector<uint64_t> mh_text(text_only.size(), 0);

        std::vector<int> diff;
        const int off = media_safe_common_prefix_len(toks_q1, mh_a, text_only, mh_text, diff);
        CHECK(off == 300 && (int)diff.size() == 2,
              "VLM <-> text-only stops at 300 even if token 300 ID coincides");
    }

    // 5. File content fingerprinting across distinct Base64 temp filenames.
    {
        namespace fs = std::filesystem;
        const fs::path dir = fs::temp_directory_path() / "axllm_mm_prefix_test";
        std::error_code ec;
        fs::create_directories(dir, ec);
        const fs::path f1 = dir / "axllm_mm_001.jpg";
        const fs::path f2 = dir / "axllm_mm_002.jpg";
        const fs::path f3 = dir / "axllm_mm_003.jpg";
        {
            std::ofstream(f1, std::ios::binary) << "FAKE_JPEG_PAYLOAD_1234567890";
            std::ofstream(f2, std::ios::binary) << "FAKE_JPEG_PAYLOAD_1234567890";
            std::ofstream(f3, std::ios::binary) << "FAKE_JPEG_PAYLOAD_MODIFIED!!";
        }

        const std::vector<Content> hist1 = {
            {SYSTEM, TEXT, "sys"},
            {USER, IMAGE, "describe"},
            {ASSISTANT, TEXT, "ok"},
        };
        const std::vector<::MediaInputs> m1 = {{1, {f1.string()}}};
        const auto cached_turn_hashes = build_history_media_turn_hashes(hist1, m1);

        std::vector<Content> hist2 = hist1;
        hist2.push_back({USER, TEXT, "follow-up"});

        // Same image bytes in a different temp file (Base64 multi-turn) -> match!
        const std::vector<::MediaInputs> m2_same = {{1, {f2.string()}}};
        CHECK(prior_history_media_matches(cached_turn_hashes, hist2, m2_same, hist1.size()),
              "multi-turn Base64 same image bytes in different temp path -> match");

        // Modified image bytes in earlier turn -> reject incremental fast-path!
        const std::vector<::MediaInputs> m2_diff = {{1, {f3.string()}}};
        CHECK(!prior_history_media_matches(cached_turn_hashes, hist2, m2_diff, hist1.size()),
              "multi-turn modified earlier image bytes -> reject false KV reuse");

        fs::remove_all(dir, ec);
    }

    if (g_failures == 0)
    {
        std::printf("\nmm_prefix_cache_test: ALL PASS\n");
        return 0;
    }
    std::printf("\nmm_prefix_cache_test: %d FAILURE(S)\n", g_failures);
    return 1;
}
