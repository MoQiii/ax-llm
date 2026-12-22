// Host & ARM64 unit test (no NPU/model files needed) for engine-wide GBNF &
// OpenAI JSON Schema constrained decoding (`src/runner/GrammarSampler.hpp`).
//
// Exercises:
// 1) `response_format: {"type": "json_object"}` rejecting markdown fences (```json)
//    and accepting valid nested JSON with UTF-8 multi-byte tokens split mid-character
//    (byte-level BPE / SentencePiece `<0xHH>` behavior).
// 2) `response_format: {"type": "json_schema", ...}` with `properties`, `required` +
//    optional properties, `enum`, `minItems`/`maxItems`, `maxLength`, `oneOf`
//    (conditional `"result":"否"` => `"bbox":[]` vs `"result":"是"` => 4-int bbox),
//    and `$defs` / `$ref`.
// 3) Reasoning-model passthrough gates: `<think>...</think>` (Qwen3/Qwen3.5/GLM5/Kimi)
//    and `<|channel>thought\n...<channel|>` (Gemma4) emit unconstrained reasoning first,
//    then strictly enforce JSON Schema on the final answer, and hit deterministic
//    `is_complete_and_terminal()` the instant the root `}` closes.

#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "runner/GrammarSampler.hpp"
#include "runner/LLMPostprocess.hpp"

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

// Minimal fake tokenizer supporting arbitrary multi-byte / partial-UTF8 byte tokens.
class FakeTokenizer : public BaseTokenizer {
public:
    std::vector<std::string> vocab;
    int eos_id = 0;

    FakeTokenizer()
    {
        vocab.push_back(""); // 0: EOS
        // Single-byte tokens for all 256 byte values at ID 1..256 (simulates byte-fallback BPE!)
        for (int b = 0; b < 256; ++b)
        {
            vocab.push_back(std::string(1, (char)(unsigned char)b));
        }
        // Multi-char BPE tokens
        vocab.push_back("```json\n");             // 257
        vocab.push_back("{\"result\":");          // 258
        vocab.push_back("\"是\"");                // 259
        vocab.push_back("\"否\"");                // 260
        vocab.push_back(",\"confidence\":");      // 261
        vocab.push_back(",\"description\":");     // 262
        vocab.push_back(",\"bbox\":");            // 263
        vocab.push_back("[]}");                   // 264
        vocab.push_back("[575,530,653,924]}");    // 265
        vocab.push_back("<think>");               // 266
        vocab.push_back("先观察画面右侧人物..."); // 267
        vocab.push_back("</think>\n");            // 268
        vocab.push_back("<|channel>thought\n");   // 269
        vocab.push_back("<channel|>");            // 270
        vocab.push_back("");                      // 271: non-stop empty special token (must be blocked!)
        vocab.push_back("\n\n");                  // 272: Qwen3/Qwen3.5 double-newline after </think>
        vocab.push_back("\n}\n");                 // 273: GPT-2/SmolVLM2/Llama merged closing brace + trailing newline BPE token
    }

    bool load(const std::string) override { return true; }
    bool support(ContentType) override { return true; }
    bool is_stop(int token) override { return token == eos_id; }
    void add_stop_token(int) override {}
    bool add_stop_token(std::string) override { return false; }
    void clear_addition_stop_tokens() override {}
    std::vector<int> get_stop_tokens() override { return {eos_id}; }
    std::string apply_chat_template(const std::vector<Content> &, bool) override { return {}; }
    std::vector<int> encode(const std::string &) override { return {}; }
    std::string decode(const std::vector<int> &ids) override
    {
        std::string out;
        for (int id : ids) out += decode(id);
        return out;
    }
    std::string decode(int id) override
    {
        if (strict_bounds && (id < 0 || id >= (int)vocab.size()))
        {
            out_of_bounds_called = true;
            return {};
        }
        if (id < 0 || id >= (int)vocab.size()) return {};
        return vocab[(size_t)id];
    }

    bool strict_bounds = false;
    bool out_of_bounds_called = false;
};

static bool feed_string_bytes(axllm::grammar::GrammarMatcher &m, const std::string &s)
{
    for (unsigned char b : s)
    {
        const int tid = 1 + (int)b; // single-byte token in FakeTokenizer
        if (!m.AcceptsToken(tid)) return false;
        m.AcceptToken(tid);
    }
    return true;
}

int main()
{
    using namespace axllm::grammar;

    auto tok = std::make_shared<FakeTokenizer>();
    auto vtbl = VocabByteTable::Build(tok, (int)tok->vocab.size());

    // 1. json_object rejects ```json fence & empty special tokens, accepts partial UTF-8 bytes
    {
        nlohmann::json req = {{"response_format", {{"type", "json_object"}}}};
        std::string gbnf, err;
        CHECK(ResolveRequestGrammarGbnf(req, gbnf, err) && !gbnf.empty(), "resolve json_object GBNF");
        auto cg = std::make_shared<CompiledGrammar>();
        CHECK(GbnfCompiler::Compile(gbnf, *cg, err), ("compile json_object GBNF: " + err).c_str());

        GrammarMatcher m;
        CHECK(m.Init(cg, vtbl, false, false), "init json_object matcher");
        CHECK(!m.AcceptsToken(257), "json_object rejects ```json markdown fence at start");
        CHECK(!m.AcceptsToken(1 + (int)'<'), "non-thinking json_object strictly rejects '<' at start");
        CHECK(!m.AcceptsToken(266), "non-thinking json_object strictly rejects <think> at start");
        CHECK(!m.AcceptsToken(271), "json_object rejects empty non-stop control token");
        CHECK(!m.AcceptsToken(0),   "json_object rejects premature EOS at start");
        CHECK(m.AcceptsToken(258),  "json_object accepts '{\"result\":' BPE token");

        // Feed UTF-8 Chinese string "右侧人" byte-by-byte (simulating split UTF-8 byte BPE tokens!)
        const std::string valid_json = "{\"msg\": \"右侧人\", \"ok\": true, \"n\": -12.5e+2}";
        CHECK(feed_string_bytes(m, valid_json), "json_object accepts valid UTF-8 JSON byte-by-byte");
        CHECK(m.can_accept_eos(), "json_object accepts EOS after closing '}'");
        CHECK(m.is_complete_and_terminal(), "json_object hits deterministic terminal state right at '}'");
    }

    // 2. Conditional oneOf JSON Schema (customer phone detection schema!)
    {
        nlohmann::json schema = nlohmann::json::parse(R"JSON({
            "oneOf": [
                {
                    "type": "object",
                    "properties": {
                        "result": {"const": "否"},
                        "confidence": {"type": "integer"},
                        "description": {"type": "string", "maxLength": 6},
                        "bbox": {"type": "array", "maxItems": 0}
                    },
                    "required": ["result", "confidence", "description", "bbox"]
                },
                {
                    "type": "object",
                    "properties": {
                        "result": {"const": "是"},
                        "confidence": {"type": "integer"},
                        "description": {"type": "string", "maxLength": 10},
                        "bbox": {
                            "type": "array",
                            "items": {"type": "integer"},
                            "minItems": 4,
                            "maxItems": 4
                        }
                    },
                    "required": ["result", "confidence", "description", "bbox"]
                }
            ]
        })JSON");

        nlohmann::json req = {
            {"response_format", {
                {"type", "json_schema"},
                {"json_schema", {{"name", "phone_detect"}, {"strict", true}, {"schema", schema}}}
            }}
        };
        std::string gbnf, err;
        CHECK(ResolveRequestGrammarGbnf(req, gbnf, err), ("resolve conditional json_schema: " + err).c_str());
        auto cg = std::make_shared<CompiledGrammar>();
        CHECK(GbnfCompiler::Compile(gbnf, *cg, err), ("compile conditional json_schema: " + err).c_str());

        // Branch A: "result":"否" MUST end with "bbox":[] and MUST REJECT non-empty bbox!
        {
            GrammarMatcher m;
            m.Init(cg, vtbl);
            CHECK(feed_string_bytes(m, "{\"result\":\"否\",\"confidence\":0,\"description\":\"无人\",\"bbox\":"),
                  "oneOf '否' prefix accepted");
            CHECK(!m.AcceptsToken(265), "oneOf '否' rejects 4-element bbox '[575,530,653,924]}'");
            CHECK(m.AcceptsToken(264),  "oneOf '否' accepts empty bbox '[]}'");
            m.AcceptToken(264);
            CHECK(m.is_complete_and_terminal(), "oneOf '否' terminates immediately at '[]}'");
        }

        // Branch B: "result":"是" MUST have 4-integer bbox and MUST REJECT empty bbox!
        {
            GrammarMatcher m;
            m.Init(cg, vtbl);
            CHECK(feed_string_bytes(m, "{\"result\":\"是\",\"confidence\":95,\"description\":\"右侧男子持手机\",\"bbox\":"),
                  "oneOf '是' prefix accepted");
            CHECK(!m.AcceptsToken(264), "oneOf '是' rejects empty bbox '[]}'");
            CHECK(m.AcceptsToken(265),  "oneOf '是' accepts 4-integer bbox '[575,530,653,924]}'");
            m.AcceptToken(265);
            CHECK(m.is_complete_and_terminal(), "oneOf '是' terminates immediately at '[575,530,653,924]}'");
        }
    }

    // 3. Optional vs Required properties + $defs/$ref (parsed via ordered_json to preserve optional order,
    //    AND via unordered json + propertyOrdering)
    {
        nlohmann::ordered_json schema = nlohmann::ordered_json::parse(R"JSON({
            "$defs": {
                "Tag": {"type": "string", "enum": ["person", "phone"]}
            },
            "type": "object",
            "properties": {
                "note": {"type": "string"},
                "label": {"$ref": "#/$defs/Tag"},
                "extra": {"type": ["integer", "null"]}
            },
            "required": ["label"]
        })JSON");
        std::string gbnf, err;
        CHECK(JsonSchemaToGbnf::CompileJsonSchema(schema, gbnf, err), "compile optional+$ref schema");
        auto cg = std::make_shared<CompiledGrammar>();
        CHECK(GbnfCompiler::Compile(gbnf, *cg, err), ("compile optional+$ref GBNF: " + err).c_str());

        // Omit both optional `note` and `extra`
        {
            GrammarMatcher m; m.Init(cg, vtbl);
            CHECK(feed_string_bytes(m, "{\"label\":\"phone\"}") && m.is_complete_and_terminal(),
                  "optional properties omitted -> valid");
        }
        // Include optional `note` and nullable `extra: null`
        {
            GrammarMatcher m; m.Init(cg, vtbl);
            CHECK(feed_string_bytes(m, "{\"note\":\"ok\",\"label\":\"person\",\"extra\":null}") && m.is_complete_and_terminal(),
                  "optional properties present + null union -> valid");
        }
        // Invalid enum value rejected
        {
            GrammarMatcher m; m.Init(cg, vtbl);
            CHECK(!feed_string_bytes(m, "{\"label\":\"car\"}"), "invalid enum value 'car' rejected");
        }

        // Multi-line pretty-printed JSON with 4-space indentation + trailing '\n}' + integer digit cap
        {
            const nlohmann::json math_schema = nlohmann::json::parse(R"({
                "type": "object",
                "properties": { "product": { "type": "integer" } },
                "required": ["product"]
            })");
            std::string mg, me;
            CHECK(JsonSchemaToGbnf::CompileJsonSchema(math_schema, mg, me), "compile math_schema");
            auto mcg = std::make_shared<CompiledGrammar>();
            CHECK(GbnfCompiler::Compile(mg, *mcg, me), ("compile math GBNF: " + me).c_str());

            GrammarMatcher m1; m1.Init(mcg, vtbl);
            CHECK(feed_string_bytes(m1, "{\n    \"product\": 888") &&
                  m1.AcceptsToken(273) && (m1.AcceptToken(273), m1.is_complete_and_terminal()),
                  "pretty-printed JSON accepts merged '\\n}\\n' BPE token and immediately reaches terminal state");

            GrammarMatcher m2; m2.Init(mcg, vtbl);
            CHECK(!feed_string_bytes(m2, "{\"product\": 88888888888888888888}"),
                  "runaway 20-digit integer is rejected by int64 precision cap");
        }
    }

    // 4. Reasoning model passthrough gates (<think>...</think> and <|channel>thought...<channel|>)
    {
        std::string gbnf = JsonSchemaToGbnf::BuildJsonObjectGbnf(), err;
        auto cg = std::make_shared<CompiledGrammar>();
        GbnfCompiler::Compile(gbnf, *cg, err);

        // Qwen3 / Qwen3.5 starts_in_thinking_block = true
        {
            GrammarMatcher m;
            m.Init(cg, vtbl, /*starts_in_thinking_block=*/true, /*allow_channel_thought_block=*/false);
            CHECK(m.AcceptsToken(267), "thinking mode allows free-form Chinese reasoning before </think>");
            CHECK(!m.AcceptsToken(0),  "thinking mode blocks premature EOS before </think>");
            m.AcceptToken(267);
            m.AcceptToken(268); // "</think>\n"
            CHECK(m.AcceptsToken(272), "after </think>, double-newline token '\\n\\n' is accepted");
            m.AcceptToken(272);
            CHECK(!m.AcceptsToken(257), "after </think>, ```json fence is strictly blocked");
            CHECK(feed_string_bytes(m, "{\n  \"ok\": 1\n}") && m.is_complete_and_terminal(),
                  "after </think>\\n\\n, pretty-printed JSON object completes and terminates");
        }

        // Gemma4 <|channel>thought\n...<channel|>
        {
            GrammarMatcher m;
            m.Init(cg, vtbl, /*starts_in_thinking_block=*/false, /*allow_channel_thought_block=*/true);
            CHECK(!m.AcceptsToken(1 + (int)'<'), "Gemma4 mode strictly rejects partial 1-byte '<' BPE token (prevents fake-tag swallow)");
            CHECK(m.AcceptsToken(269), "Gemma4 mode allows atomic <|channel>thought opener");
            m.AcceptToken(269);
            m.AcceptToken(267);
            m.AcceptToken(270); // "<channel|>"
            CHECK(!m.AcceptsToken(257), "after <channel|>, ```json fence is strictly blocked");
            CHECK(feed_string_bytes(m, "{\"gemma\":true}") && m.is_complete_and_terminal(),
                  "after <channel|>, valid JSON object completes and terminates");

            // Gemma4 non-thinking fallback: if model prefers direct JSON '{' over <|channel>, transitions cleanly
            GrammarMatcher m_direct;
            m_direct.Init(cg, vtbl, /*starts_in_thinking_block=*/false, /*allow_channel_thought_block=*/true);
            CHECK(feed_string_bytes(m_direct, "{\"direct\":1}") && m_direct.is_complete_and_terminal(),
                  "Gemma4 mode also accepts direct JSON object when model skips <|channel>");
        }

        // Qwen3 / SmolLM3 / MiniCPM5 atomic leading `<think>` (prompt did NOT pre-open `<think>`)
        {
            GrammarMatcher m;
            m.Init(cg, vtbl, /*starts_in_thinking_block=*/false, /*allow_channel_thought_block=*/false, /*allow_leading_think_block=*/true);
            CHECK(!m.AcceptsToken(1 + (int)'<'), "leading-<think> mode strictly rejects partial 1-byte '<' BPE token");
            CHECK(!m.AcceptsToken(257), "leading-<think> mode strictly rejects ```json fence");
            CHECK(m.AcceptsToken(266), "leading-<think> mode accepts atomic <think> special token");
            m.AcceptToken(266);
            m.AcceptToken(267);
            m.AcceptToken(268); // "</think>\n"
            CHECK(feed_string_bytes(m, "{\"qwen3\":42}") && m.is_complete_and_terminal(),
                  "leading-<think> mode enforces JSON after </think> and terminates");

            GrammarMatcher m_direct;
            m_direct.Init(cg, vtbl, /*starts_in_thinking_block=*/false, /*allow_channel_thought_block=*/false, /*allow_leading_think_block=*/true);
            CHECK(feed_string_bytes(m_direct, "{\"instruct\":true}") && m_direct.is_complete_and_terminal(),
                  "leading-<think> mode also accepts direct JSON on Instruct checkpoints");
        }

        // 5. End-to-end LLMPostprocess::apply_bf16 (greedy) & apply (stochastic) integration
        {
            LLMPostprocess post;
            auto m = std::make_shared<GrammarMatcher>();
            m->Init(cg, vtbl, false, false);
            post.set_grammar_matcher(m);

            // Put highest BF16 logit (10.0f) on illegal ```json (257), second highest (5.0f) on legal '{"result":' (258)
            std::vector<unsigned short> bf16_logits(tok->vocab.size(), bfloat16(-10.0f).data);
            bf16_logits[257] = bfloat16(10.0f).data;
            bf16_logits[258] = bfloat16(5.0f).data;
            std::vector<int> hist;
            const int picked = post.apply_bf16(bf16_logits.data(), (int)bf16_logits.size(), hist);
            CHECK(picked == 258, "LLMPostprocess::apply_bf16 skips illegal rank-1 ```json and selects rank-2 '{\"result\":'");

            // Stochastic sampling (`temperature=0.8, top_k=4`): next valid token must be a JSON value (e.g. '"是"' 259 or '"否"' 260)
            SamplingRequest sr;
            sr.has_temperature = true; sr.temperature = 0.8f;
            sr.has_top_k = true; sr.top_k = 4;
            sr.has_seed = true; sr.seed = 42;
            post.set_request_sampling_override(sr);
            bf16_logits.assign(tok->vocab.size(), bfloat16(-10.0f).data);
            bf16_logits[257] = bfloat16(20.0f).data;          // illegal ```json
            bf16_logits[1 + (int)'}'] = bfloat16(15.0f).data; // illegal '}' (value missing after ':')
            bf16_logits[260] = bfloat16(4.0f).data;           // legal '"否"'
            const int spicked = post.apply_bf16(bf16_logits.data(), (int)bf16_logits.size(), hist);
            CHECK(spicked == 260, "LLMPostprocess stochastic constrained sampler selects only grammar-valid token");

            // Closing '}' (token 1 + '}') completes and marks terminal!
            bf16_logits.assign(tok->vocab.size(), bfloat16(-10.0f).data);
            bf16_logits[1 + (int)'}'] = bfloat16(8.0f).data;
            const int end_picked = post.apply_bf16(bf16_logits.data(), (int)bf16_logits.size(), hist);
            CHECK(end_picked == (1 + (int)'}') && post.grammar_is_complete_and_terminal(),
                  "LLMPostprocess reaches deterministic terminal state on closing '}'");
            post.clear_request_sampling_override();
            post.clear_grammar_matcher();
        }

        // 6. NPU-padded `tokens_embed_num > file_vocab_size` (e.g. SentencePiece PaddleOCR-VL 101316 -> 103424)
        {
            const std::string tmp_tok = "/tmp/axllm_grammar_test_sp_header.txt";
            {
                std::ofstream out(tmp_tok);
                out << "430 0\n2 1 0\n0 1 2\n" << tok->vocab.size() << "\n";
            }
            const int probed = VocabByteTable::ProbeTokenizerFileVocabLimit(tmp_tok);
            std::remove(tmp_tok.c_str());
            CHECK(probed == (int)tok->vocab.size(), "ProbeTokenizerFileVocabLimit parses 430 header vocab count");

            tok->strict_bounds = true;
            tok->out_of_bounds_called = false;
            const int padded_embed_num = (int)tok->vocab.size() + 2048;
            auto padded_vtbl = VocabByteTable::Build(tok, padded_embed_num, probed);
            CHECK(!tok->out_of_bounds_called,
                  "VocabByteTable::Build never calls decode(id) on NPU-padded tail IDs >= file_vocab");
            CHECK(padded_vtbl->vocab_size == padded_embed_num &&
                  padded_vtbl->is_usable[(size_t)tok->vocab.size()] == 0 &&
                  padded_vtbl->is_usable[(size_t)padded_embed_num - 1] == 0,
                  "NPU-padded tail token IDs remain masked out (is_usable == 0)");
            tok->strict_bounds = false;
        }
    }

    if (g_failures == 0)
    {
        std::printf("\ngrammar_sampler_test: ALL PASS\n");
        return 0;
    }
    std::printf("\ngrammar_sampler_test: %d FAILURE(S)\n", g_failures);
    return 1;
}
