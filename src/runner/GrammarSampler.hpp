#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "BaseTokenizer.hpp"
#include "utils/json.hpp"

// Engine-wide GBNF Grammar & OpenAI JSON Schema Constrained Decoding.
//
// Designed for ALL LLM / VLM / Omni / Audio models in `ax-llm`:
// - Tokenizer-agnostic: operates on raw UTF-8 byte fragments decoded once per model
//   via `BaseTokenizer::decode(int id)` + `is_stop(int id)` (compatible with byte-level
//   BPE, Tiktoken, SentencePiece `<0xHH>` byte fallback, Gemma, Qwen, MiniCPM, Phi, ...).
// - Supports:
//     1) OpenAI `response_format: {"type": "json_object"}`
//     2) OpenAI `response_format: {"type": "json_schema", "json_schema": {"schema": ...}}`
//        (and vLLM `guided_json`)
//     3) Custom GBNF grammar strings (`guided_grammar` / `grammar`)
// - Reasoning-model aware: optional passthrough gate for `<think>...</think>` (Qwen3 /
//   Qwen3.5 / GLM5 / Kimi / SmolLM3) and `<|channel>...<channel|>` (Gemma4) so thinking
//   models emit unconstrained reasoning first and enforce schema strictly on final content.
// - Fast on embedded ARM Cortex-A55: lazy top-logit candidate validation (~0.005-0.2 ms/step
//   on 152k-token vocabularies) + deterministic early stop as soon as root JSON closes.

namespace axllm {
namespace grammar {

// ---------------------------------------------------------------------------
// Pre-decoded vocabulary byte table (built lazily once per loaded model)
// ---------------------------------------------------------------------------
struct VocabByteTable {
    int vocab_size = 0;
    std::vector<std::string> pieces;
    std::vector<uint8_t> is_stop;
    std::vector<uint8_t> is_usable; // non-stop AND non-empty piece
    int primary_eos_id = -1;

    // Probe the unpadded vocabulary count from a tokenizer.axera `.txt` asset (`430 <type>` header).
    // NPU-compiled models often pad `tokens_embed_num` up to a hardware alignment multiple (e.g.
    // PaddleOCR-VL-1.5 pads 101,316 SentencePiece tokens to `tokens_embed_num = 103,424`), while
    // `Sentencepiece::decode(id)` indexes `sentence_pieces_[id]` without a bounds check.
    // Capping `decode(id)` at the true file vocab length prevents out-of-bounds reads AND keeps all
    // padded tail IDs `[decode_limit .. vocab_n - 1]` marked `is_usable = 0` (masked out during sampling).
    static int ProbeTokenizerFileVocabLimit(const std::string &tokenizer_path)
    {
        if (tokenizer_path.empty()) return -1;
        std::ifstream f(tokenizer_path);
        if (!f.is_open()) return -1;
        std::string line;
        if (!std::getline(f, line)) return -1;
        std::istringstream l1(line);
        int magic = 0, tok_type = -1;
        if (!(l1 >> magic >> tok_type) || magic != 430) return -1;
        // Skip line 2 (`<special_num> <stop_num> <prefix_num>`) and line 3 (`<ids...>`)
        if (!std::getline(f, line)) return -1;
        if (!std::getline(f, line)) return -1;
        if (!std::getline(f, line)) return -1;
        std::istringstream l4(line);
        int file_vocab = -1;
        if (!(l4 >> file_vocab) || file_vocab <= 0) return -1;
        return file_vocab;
    }

    static std::shared_ptr<VocabByteTable> Build(const std::shared_ptr<BaseTokenizer> &tok,
                                                 int vocab_n,
                                                 int decode_vocab_limit = -1)
    {
        auto tbl = std::make_shared<VocabByteTable>();
        if (!tok || vocab_n <= 0) return tbl;

        const int decode_limit = (decode_vocab_limit > 0 && decode_vocab_limit < vocab_n)
                                     ? decode_vocab_limit
                                     : vocab_n;

        tbl->vocab_size = vocab_n;
        tbl->pieces.resize((size_t)vocab_n);
        tbl->is_stop.assign((size_t)vocab_n, 0);
        tbl->is_usable.assign((size_t)vocab_n, 0);

        const std::vector<int> stops = tok->get_stop_tokens();
        for (int sid : stops)
        {
            if (sid >= 0 && sid < vocab_n)
            {
                tbl->is_stop[(size_t)sid] = 1;
                if (tbl->primary_eos_id < 0) tbl->primary_eos_id = sid;
            }
        }

        for (int id = 0; id < decode_limit; ++id)
        {
            if (!tbl->is_stop[(size_t)id] && tok->is_stop(id))
            {
                tbl->is_stop[(size_t)id] = 1;
                if (tbl->primary_eos_id < 0) tbl->primary_eos_id = id;
            }
            if (tbl->is_stop[(size_t)id]) continue;

            std::string s;
            try
            {
                s = tok->decode(id);
            }
            catch (...)
            {
                s.clear();
            }
            // Disallow empty-piece non-stop control/pad tokens during active grammar decoding
            // so the model cannot loop infinitely emitting zero-byte special tokens.
            if (!s.empty())
            {
                tbl->pieces[(size_t)id] = std::move(s);
                tbl->is_usable[(size_t)id] = 1;
            }
        }
        return tbl;
    }
};

// ---------------------------------------------------------------------------
// Byte-level GBNF Pushdown Automaton
// ---------------------------------------------------------------------------
enum class ElemKind : uint8_t {
    EndAlt,    // end of an alternative in a rule
    RuleRef,   // reference to non-terminal rule_id
    ByteSet,   // 256-bit byte class (single byte match)
};

struct ByteBitmap {
    uint64_t words[4] = {0, 0, 0, 0};

    void clear() { words[0] = words[1] = words[2] = words[3] = 0; }
    void set(uint8_t b) { words[b >> 6] |= (1ULL << (b & 63)); }
    void reset(uint8_t b) { words[b >> 6] &= ~(1ULL << (b & 63)); }
    void set_range(uint8_t lo, uint8_t hi)
    {
        for (unsigned c = lo; c <= hi; ++c) set((uint8_t)c);
    }
    void invert()
    {
        for (int i = 0; i < 4; ++i) words[i] = ~words[i];
    }
    bool test(uint8_t b) const { return (words[b >> 6] & (1ULL << (b & 63))) != 0; }
    bool empty() const { return (words[0] | words[1] | words[2] | words[3]) == 0; }
};

struct GrammarElem {
    ElemKind kind = ElemKind::EndAlt;
    uint32_t rule_id = 0;
    ByteBitmap bytes{};
};

struct CompiledGrammar {
    // Each rule is a list of alternatives; each alternative is a contiguous slice of
    // `elems` ending with an `ElemKind::EndAlt` sentinel.
    struct AltSpan {
        uint32_t start = 0; // index into `elems`
    };
    std::vector<GrammarElem> elems;
    std::vector<std::vector<AltSpan>> rules;
    uint32_t root_rule_id = 0;
    // True for JSON grammars (`json_object` / `json_schema`): allows a single closing BPE token
    // such as `"}\n"` or `"\n}\n"` to carry trailing ASCII whitespace once root `}` / `]` completes,
    // immediately transitioning to the terminal complete state without an extra NPU decode step.
    bool allow_eof_trailing_ws = false;
};

// Parse GBNF grammar text into a byte-level CompiledGrammar.
// Supported GBNF constructs:
//   rulename ::= alt1 | alt2 ...
//   "literal" (escapes: \n \r \t \\ \" \' \xHH \uHHHH)
//   [abc0-9\x80-\xff] and [^"\\\x00-\x1f] (byte / UTF-8 codepoint ranges)
//   . (any byte)
//   ( ... ) grouping
//   e*  e+  e?  quantifiers
class GbnfCompiler {
public:
    static bool Compile(const std::string &src, CompiledGrammar &out, std::string &err)
    {
        GbnfCompiler c(src);
        return c.compile_impl(out, err);
    }

private:
    explicit GbnfCompiler(const std::string &s) : src_(s) {}

    const std::string &src_;
    size_t pos_ = 0;
    int anon_counter_ = 0;

    std::unordered_map<std::string, uint32_t> rule_ids_;
    std::unordered_set<uint32_t> defined_rules_;
    std::vector<std::string> rule_names_;
    std::vector<std::vector<std::vector<GrammarElem>>> raw_rules_;

    uint32_t get_or_add_rule(const std::string &name)
    {
        auto it = rule_ids_.find(name);
        if (it != rule_ids_.end()) return it->second;
        const uint32_t id = (uint32_t)raw_rules_.size();
        rule_ids_[name] = id;
        rule_names_.push_back(name);
        raw_rules_.emplace_back();
        return id;
    }

    uint32_t make_anon_rule()
    {
        return get_or_add_rule("$anon_" + std::to_string(anon_counter_++));
    }

    static bool is_ident_char(char c)
    {
        return std::isalnum((unsigned char)c) || c == '-' || c == '_';
    }

    void skip_ws_and_comments(bool skip_newlines)
    {
        while (pos_ < src_.size())
        {
            const char c = src_[pos_];
            if (c == '#')
            {
                while (pos_ < src_.size() && src_[pos_] != '\n') ++pos_;
                continue;
            }
            if (c == ' ' || c == '\t' || c == '\r' || (skip_newlines && c == '\n'))
            {
                ++pos_;
                continue;
            }
            break;
        }
    }

    static int hex_val(char c)
    {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
        if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
        return -1;
    }

    static void append_utf8(uint32_t cp, std::string &out)
    {
        if (cp <= 0x7Fu)
        {
            out.push_back((char)cp);
        }
        else if (cp <= 0x7FFu)
        {
            out.push_back((char)(0xC0u | (cp >> 6)));
            out.push_back((char)(0x80u | (cp & 0x3Fu)));
        }
        else if (cp <= 0xFFFFu)
        {
            out.push_back((char)(0xE0u | (cp >> 12)));
            out.push_back((char)(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back((char)(0x80u | (cp & 0x3Fu)));
        }
        else
        {
            out.push_back((char)(0xF0u | (cp >> 18)));
            out.push_back((char)(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back((char)(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back((char)(0x80u | (cp & 0x3Fu)));
        }
    }

    // Parses one escaped char/byte inside "..." or [...]
    bool parse_escaped_unit(uint32_t &out_cp, bool &is_raw_byte, std::string &err)
    {
        is_raw_byte = false;
        if (pos_ >= src_.size()) { err = "unexpected end of grammar escape"; return false; }
        const char c = src_[pos_++];
        if (c != '\\')
        {
            const uint8_t b0 = (uint8_t)c;
            if (b0 < 0x80u) { out_cp = b0; return true; }
            // Decode multi-byte UTF-8 literal character
            int need = 0;
            uint32_t cp = 0;
            if ((b0 & 0xE0u) == 0xC0u) { need = 1; cp = b0 & 0x1Fu; }
            else if ((b0 & 0xF0u) == 0xE0u) { need = 2; cp = b0 & 0x0Fu; }
            else if ((b0 & 0xF8u) == 0xF0u) { need = 3; cp = b0 & 0x07u; }
            else { is_raw_byte = true; out_cp = b0; return true; }
            if (pos_ + (size_t)need > src_.size()) { err = "truncated UTF-8 in grammar"; return false; }
            for (int i = 0; i < need; ++i)
            {
                const uint8_t bx = (uint8_t)src_[pos_++];
                cp = (cp << 6) | (bx & 0x3Fu);
            }
            out_cp = cp;
            return true;
        }
        if (pos_ >= src_.size()) { err = "dangling '\\' in grammar"; return false; }
        const char e = src_[pos_++];
        switch (e)
        {
        case 'n': out_cp = '\n'; return true;
        case 'r': out_cp = '\r'; return true;
        case 't': out_cp = '\t'; return true;
        case '\\': out_cp = '\\'; return true;
        case '"': out_cp = '"'; return true;
        case '\'': out_cp = '\''; return true;
        case '[': out_cp = '['; return true;
        case ']': out_cp = ']'; return true;
        case '-': out_cp = '-'; return true;
        case 'x': {
            if (pos_ + 2 > src_.size()) { err = "invalid \\xHH escape"; return false; }
            const int h1 = hex_val(src_[pos_]), h2 = hex_val(src_[pos_ + 1]);
            if (h1 < 0 || h2 < 0) { err = "invalid hex in \\xHH escape"; return false; }
            pos_ += 2;
            out_cp = (uint32_t)((h1 << 4) | h2);
            is_raw_byte = true;
            return true;
        }
        case 'u': {
            if (pos_ + 4 > src_.size()) { err = "invalid \\uHHHH escape"; return false; }
            uint32_t v = 0;
            for (int i = 0; i < 4; ++i)
            {
                const int hv = hex_val(src_[pos_ + (size_t)i]);
                if (hv < 0) { err = "invalid hex in \\uHHHH escape"; return false; }
                v = (v << 4) | (uint32_t)hv;
            }
            pos_ += 4;
            out_cp = v;
            return true;
        }
        case 'U': {
            if (pos_ + 8 > src_.size()) { err = "invalid \\UHHHHHHHH escape"; return false; }
            uint32_t v = 0;
            for (int i = 0; i < 8; ++i)
            {
                const int hv = hex_val(src_[pos_ + (size_t)i]);
                if (hv < 0) { err = "invalid hex in \\UHHHHHHHH escape"; return false; }
                v = (v << 4) | (uint32_t)hv;
            }
            pos_ += 8;
            out_cp = v;
            return true;
        }
        default:
            out_cp = (uint8_t)e;
            return true;
        }
    }

    static GrammarElem make_byte_elem(uint8_t b)
    {
        GrammarElem el;
        el.kind = ElemKind::ByteSet;
        el.bytes.set(b);
        return el;
    }

    static GrammarElem make_rule_ref(uint32_t rid)
    {
        GrammarElem el;
        el.kind = ElemKind::RuleRef;
        el.rule_id = rid;
        return el;
    }

    // Build a rule matching any single valid UTF-8 character EXCEPT the excluded ASCII bytes
    // in `ascii_excl` (used for negated character classes like `[^"\\\x00-\x1f]`).
    uint32_t build_negated_utf8_char_rule(const ByteBitmap &ascii_excl)
    {
        const uint32_t rid = make_anon_rule();
        std::vector<std::vector<GrammarElem>> alts;

        // 1-byte ASCII allowed
        GrammarElem a1;
        a1.kind = ElemKind::ByteSet;
        for (unsigned c = 0; c <= 0x7Fu; ++c)
        {
            if (!ascii_excl.test((uint8_t)c)) a1.bytes.set((uint8_t)c);
        }
        if (!a1.bytes.empty()) alts.push_back({a1});

        GrammarElem cont;
        cont.kind = ElemKind::ByteSet;
        cont.bytes.set_range(0x80u, 0xBFu);

        // 2-byte UTF-8: [C2-DF][80-BF]
        GrammarElem b2; b2.kind = ElemKind::ByteSet; b2.bytes.set_range(0xC2u, 0xDFu);
        alts.push_back({b2, cont});

        // 3-byte UTF-8: [E0-EF][80-BF]{2}
        GrammarElem b3; b3.kind = ElemKind::ByteSet; b3.bytes.set_range(0xE0u, 0xEFu);
        alts.push_back({b3, cont, cont});

        // 4-byte UTF-8: [F0-F4][80-BF]{3}
        GrammarElem b4; b4.kind = ElemKind::ByteSet; b4.bytes.set_range(0xF0u, 0xF4u);
        alts.push_back({b4, cont, cont, cont});

        raw_rules_[rid] = std::move(alts);
        defined_rules_.insert(rid);
        return rid;
    }

    bool parse_char_class(std::vector<GrammarElem> &out_seq, std::string &err)
    {
        // Current pos_ is right after '['
        bool negated = false;
        if (pos_ < src_.size() && src_[pos_] == '^')
        {
            negated = true;
            ++pos_;
        }

        ByteBitmap bm;
        bool has_raw_high_byte = false;
        std::vector<std::string> multi_byte_alts;
        bool first = true;

        while (pos_ < src_.size())
        {
            if (!first && src_[pos_] == ']')
            {
                ++pos_;
                if (negated)
                {
                    if (has_raw_high_byte)
                    {
                        bm.invert();
                        GrammarElem el; el.kind = ElemKind::ByteSet; el.bytes = bm;
                        out_seq.push_back(el);
                        return true;
                    }
                    const uint32_t rid = build_negated_utf8_char_rule(bm);
                    out_seq.push_back(make_rule_ref(rid));
                    return true;
                }

                if (multi_byte_alts.empty())
                {
                    GrammarElem el; el.kind = ElemKind::ByteSet; el.bytes = bm;
                    out_seq.push_back(el);
                    return true;
                }

                const uint32_t rid = make_anon_rule();
                std::vector<std::vector<GrammarElem>> alts;
                if (!bm.empty())
                {
                    GrammarElem el; el.kind = ElemKind::ByteSet; el.bytes = bm;
                    alts.push_back({el});
                }
                for (const auto &mb : multi_byte_alts)
                {
                    std::vector<GrammarElem> seq;
                    for (unsigned char ch : mb) seq.push_back(make_byte_elem(ch));
                    alts.push_back(std::move(seq));
                }
                raw_rules_[rid] = std::move(alts);
                defined_rules_.insert(rid);
                out_seq.push_back(make_rule_ref(rid));
                return true;
            }
            first = false;

            uint32_t cp1 = 0;
            bool raw1 = false;
            if (!parse_escaped_unit(cp1, raw1, err)) return false;
            if (raw1 && cp1 >= 0x80u) has_raw_high_byte = true;

            if (pos_ + 1 < src_.size() && src_[pos_] == '-' && src_[pos_ + 1] != ']')
            {
                ++pos_; // consume '-'
                uint32_t cp2 = 0;
                bool raw2 = false;
                if (!parse_escaped_unit(cp2, raw2, err)) return false;
                if (raw2 && cp2 >= 0x80u) has_raw_high_byte = true;
                if (cp2 < cp1) std::swap(cp1, cp2);

                if ((raw1 || raw2) || (cp1 <= 0x7Fu && cp2 <= 0x7Fu))
                {
                    bm.set_range((uint8_t)std::min<uint32_t>(cp1, 255u),
                                 (uint8_t)std::min<uint32_t>(cp2, 255u));
                }
                else
                {
                    // Expand small non-ASCII codepoint ranges or fallback to general UTF-8
                    if (cp2 - cp1 <= 256u)
                    {
                        for (uint32_t cp = cp1; cp <= cp2; ++cp)
                        {
                            if (cp <= 0x7Fu) bm.set((uint8_t)cp);
                            else { std::string s; append_utf8(cp, s); multi_byte_alts.push_back(std::move(s)); }
                        }
                    }
                    else
                    {
                        has_raw_high_byte = true;
                        bm.set_range(0x80u, 0xF4u);
                    }
                }
            }
            else
            {
                if (raw1 || cp1 <= 0x7Fu)
                {
                    bm.set((uint8_t)std::min<uint32_t>(cp1, 255u));
                }
                else
                {
                    std::string s;
                    append_utf8(cp1, s);
                    multi_byte_alts.push_back(std::move(s));
                }
            }
        }

        err = "unterminated '[' character class in grammar";
        return false;
    }

    uint32_t wrap_seq_as_rule(std::vector<GrammarElem> seq)
    {
        if (seq.size() == 1 && seq[0].kind == ElemKind::RuleRef)
            return seq[0].rule_id;
        const uint32_t rid = make_anon_rule();
        raw_rules_[rid] = {std::move(seq)};
        defined_rules_.insert(rid);
        return rid;
    }

    GrammarElem apply_quantifier(std::vector<GrammarElem> atom, char q)
    {
        // Note: use right-recursion (`R ::= A R | eps`) rather than left-recursion so
        // top-down Earley/PDA expansion never enters left-recursive loops!
        if (q == '?')
        {
            const uint32_t rid = make_anon_rule();
            raw_rules_[rid] = {std::move(atom), {}};
            defined_rules_.insert(rid);
            return make_rule_ref(rid);
        }
        if (q == '*')
        {
            const uint32_t rid = make_anon_rule();
            std::vector<GrammarElem> rec = std::move(atom);
            rec.push_back(make_rule_ref(rid));
            raw_rules_[rid] = {std::move(rec), {}};
            defined_rules_.insert(rid);
            return make_rule_ref(rid);
        }
        // q == '+'
        const uint32_t star_id = make_anon_rule();
        std::vector<GrammarElem> rec = atom;
        rec.push_back(make_rule_ref(star_id));
        raw_rules_[star_id] = {std::move(rec), {}};
        defined_rules_.insert(star_id);

        const uint32_t plus_id = make_anon_rule();
        atom.push_back(make_rule_ref(star_id));
        raw_rules_[plus_id] = {std::move(atom)};
        defined_rules_.insert(plus_id);
        return make_rule_ref(plus_id);
    }

    bool parse_alternatives(std::vector<std::vector<GrammarElem>> &out_alts, bool inside_parens, std::string &err)
    {
        std::vector<GrammarElem> cur_seq;

        while (true)
        {
            skip_ws_and_comments(/*skip_newlines=*/inside_parens);
            if (pos_ >= src_.size())
            {
                if (inside_parens) { err = "unterminated '(' in grammar"; return false; }
                break;
            }

            const char c = src_[pos_];
            if (c == '\n' && !inside_parens)
            {
                // Look ahead: a newline continues the rule ONLY if the next non-blank token starts with '|'
                const size_t saved = pos_;
                skip_ws_and_comments(/*skip_newlines=*/true);
                if (pos_ < src_.size() && src_[pos_] == '|')
                {
                    ++pos_;
                    out_alts.push_back(std::move(cur_seq));
                    cur_seq.clear();
                    continue;
                }
                pos_ = saved;
                break;
            }
            if (c == ')')
            {
                if (!inside_parens) { err = "unexpected ')' in grammar"; return false; }
                ++pos_;
                out_alts.push_back(std::move(cur_seq));
                return true;
            }
            if (c == '|')
            {
                ++pos_;
                out_alts.push_back(std::move(cur_seq));
                cur_seq.clear();
                continue;
            }

            std::vector<GrammarElem> atom;
            if (c == '"')
            {
                ++pos_;
                while (pos_ < src_.size() && src_[pos_] != '"')
                {
                    uint32_t cp = 0;
                    bool raw = false;
                    if (!parse_escaped_unit(cp, raw, err)) return false;
                    if (raw)
                    {
                        atom.push_back(make_byte_elem((uint8_t)cp));
                    }
                    else
                    {
                        std::string utf8;
                        append_utf8(cp, utf8);
                        for (unsigned char b : utf8) atom.push_back(make_byte_elem(b));
                    }
                }
                if (pos_ >= src_.size() || src_[pos_] != '"')
                {
                    err = "unterminated string literal in grammar";
                    return false;
                }
                ++pos_;
            }
            else if (c == '[')
            {
                ++pos_;
                if (!parse_char_class(atom, err)) return false;
            }
            else if (c == '.')
            {
                ++pos_;
                ByteBitmap empty_excl;
                const uint32_t rid = build_negated_utf8_char_rule(empty_excl);
                atom.push_back(make_rule_ref(rid));
            }
            else if (c == '(')
            {
                ++pos_;
                std::vector<std::vector<GrammarElem>> group_alts;
                if (!parse_alternatives(group_alts, /*inside_parens=*/true, err)) return false;
                const uint32_t gid = make_anon_rule();
                raw_rules_[gid] = std::move(group_alts);
                defined_rules_.insert(gid);
                atom.push_back(make_rule_ref(gid));
            }
            else if (is_ident_char(c))
            {
                const size_t start = pos_;
                while (pos_ < src_.size() && is_ident_char(src_[pos_])) ++pos_;
                const std::string name = src_.substr(start, pos_ - start);
                atom.push_back(make_rule_ref(get_or_add_rule(name)));
            }
            else
            {
                err = std::string("unexpected character in grammar: '") + c + "'";
                return false;
            }

            // Optional quantifier (*, +, ?) immediately following atom (skipping spaces/tabs only)
            skip_ws_and_comments(/*skip_newlines=*/false);
            if (pos_ < src_.size() && (src_[pos_] == '*' || src_[pos_] == '+' || src_[pos_] == '?'))
            {
                const char q = src_[pos_++];
                cur_seq.push_back(apply_quantifier(std::move(atom), q));
            }
            else
            {
                for (auto &el : atom) cur_seq.push_back(std::move(el));
            }
        }

        out_alts.push_back(std::move(cur_seq));
        return true;
    }

    bool compile_impl(CompiledGrammar &out, std::string &err)
    {
        while (true)
        {
            skip_ws_and_comments(/*skip_newlines=*/true);
            if (pos_ >= src_.size()) break;

            if (!is_ident_char(src_[pos_]))
            {
                err = std::string("expected rule name in grammar near '") + src_[pos_] + "'";
                return false;
            }
            const size_t name_start = pos_;
            while (pos_ < src_.size() && is_ident_char(src_[pos_])) ++pos_;
            const std::string rname = src_.substr(name_start, pos_ - name_start);

            skip_ws_and_comments(/*skip_newlines=*/false);
            if (pos_ + 3 > src_.size() || src_.compare(pos_, 3, "::=") != 0)
            {
                err = "expected '::=' after rule '" + rname + "'";
                return false;
            }
            pos_ += 3;

            const uint32_t rid = get_or_add_rule(rname);
            std::vector<std::vector<GrammarElem>> alts;
            if (!parse_alternatives(alts, /*inside_parens=*/false, err)) return false;

            auto &dst = raw_rules_[rid];
            for (auto &a : alts) dst.push_back(std::move(a));
            defined_rules_.insert(rid);
        }

        auto root_it = rule_ids_.find("root");
        if (root_it == rule_ids_.end() || !defined_rules_.count(root_it->second))
        {
            err = "grammar is missing required 'root' rule";
            return false;
        }
        for (size_t id = 0; id < raw_rules_.size(); ++id)
        {
            if (!defined_rules_.count((uint32_t)id))
            {
                err = "undefined grammar rule referenced: '" + rule_names_[id] + "'";
                return false;
            }
        }

        out = {};
        out.root_rule_id = root_it->second;
        out.allow_eof_trailing_ws = (src_.find("# axllm:allow-eof-ws") != std::string::npos);
        out.rules.resize(raw_rules_.size());
        for (size_t id = 0; id < raw_rules_.size(); ++id)
        {
            for (const auto &alt : raw_rules_[id])
            {
                CompiledGrammar::AltSpan sp;
                sp.start = (uint32_t)out.elems.size();
                for (const auto &el : alt) out.elems.push_back(el);
                GrammarElem end_el;
                end_el.kind = ElemKind::EndAlt;
                out.elems.push_back(end_el);
                out.rules[id].push_back(sp);
            }
        }
        return true;
    }
};

// ---------------------------------------------------------------------------
// OpenAI JSON Schema / `json_object` -> GBNF Compiler
// ---------------------------------------------------------------------------
class JsonSchemaToGbnf {
public:
    // Compile `type = "json_object"` (general RFC 8259 JSON object, zero markdown fences).
    static std::string BuildJsonObjectGbnf()
    {
        std::ostringstream oss;
        oss << "# axllm:allow-eof-ws\n"
            << "root    ::= wsl object\n"
            << "ws-sp4  ::= ( [ \\t] ( [ \\t] ( [ \\t] [ \\t]? )? )? )?\n"
            << "ws-sp8  ::= ( [ \\t] ( [ \\t] ( [ \\t] ( [ \\t] ws-sp4 )? )? )? )?\n"
            << "wsl     ::= ( [ \\t\\n\\r] ( [ \\t] [ \\t]? )? )?\n"
            << "ws      ::= ( [ \\t\\n\\r] ws-sp8 )?\n"
            << "value   ::= object | array | string | number | boolean | null\n"
            << "object  ::= \"{\" ws ( member ( ws \",\" ws member )* )? ws \"}\"\n"
            << "member  ::= string ws \":\" ws value\n"
            << "array   ::= \"[\" ws ( value ( ws \",\" ws value )* )? ws \"]\"\n"
            << "string  ::= \"\\\"\" char* \"\\\"\"\n"
            << "char    ::= [^\"\\\\\\x00-\\x1f] | \"\\\\\" ( [\"\\\\/bfnrt] | \"u\" [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] )\n"
            << "number  ::= \"-\"? ( \"0\" | [1-9] num-d18 ) ( \".\" [0-9] num-d15 )? ( [eE] [+-]? [0-9] num-d3 )?\n"
            << "boolean ::= \"true\" | \"false\"\n"
            << "null    ::= \"null\"\n";
        emit_bounded_digit_rules(oss, /*max_n=*/18);
        return oss.str();
    }

    template <typename JsonType>
    static bool CompileJsonSchema(const JsonType &schema, std::string &out_gbnf, std::string &err)
    {
        if (!schema.is_object() && !schema.is_boolean())
        {
            err = "JSON schema must be a JSON object or boolean";
            return false;
        }
        // Convert to ordered_json preserving ordered_json key order when available, while
        // restoring causal `propertyOrdering` / `required` field order when input came from
        // an unordered `nlohmann::json` (std::map alphabetizes object keys!).
        constexpr bool kIsOrdered = std::is_same<JsonType, nlohmann::ordered_json>::value;
        nlohmann::ordered_json norm = normalize_schema_order(schema, kIsOrdered);
        JsonSchemaToGbnf builder(norm);
        return builder.build(out_gbnf, err);
    }

private:
    template <typename JsonType>
    static nlohmann::ordered_json normalize_schema_order(const JsonType &node, bool preserve_existing_order)
    {
        if (node.is_object())
        {
            nlohmann::ordered_json out = nlohmann::ordered_json::object();
            for (auto it = node.begin(); it != node.end(); ++it)
            {
                if (it.key() == "properties" && it.value().is_object())
                {
                    nlohmann::ordered_json ordered_props = nlohmann::ordered_json::object();
                    std::vector<std::string> priority_keys;
                    if (node.contains("propertyOrdering") && node["propertyOrdering"].is_array())
                    {
                        for (const auto &k : node["propertyOrdering"])
                            if (k.is_string()) priority_keys.push_back(k.template get<std::string>());
                    }
                    else if (!preserve_existing_order && node.contains("required") && node["required"].is_array())
                    {
                        for (const auto &k : node["required"])
                            if (k.is_string()) priority_keys.push_back(k.template get<std::string>());
                    }

                    for (const auto &pk : priority_keys)
                    {
                        if (it.value().contains(pk) && !ordered_props.contains(pk))
                        {
                            ordered_props[pk] = normalize_schema_order(it.value()[pk], preserve_existing_order);
                        }
                    }
                    for (auto pit = it.value().begin(); pit != it.value().end(); ++pit)
                    {
                        if (!ordered_props.contains(pit.key()))
                        {
                            ordered_props[pit.key()] = normalize_schema_order(pit.value(), preserve_existing_order);
                        }
                    }
                    out["properties"] = std::move(ordered_props);
                }
                else
                {
                    out[it.key()] = normalize_schema_order(it.value(), preserve_existing_order);
                }
            }
            return out;
        }
        if (node.is_array())
        {
            nlohmann::ordered_json arr = nlohmann::ordered_json::array();
            for (const auto &el : node) arr.push_back(normalize_schema_order(el, preserve_existing_order));
            return arr;
        }
        if (node.is_string()) return node.template get<std::string>();
        if (node.is_boolean()) return node.template get<bool>();
        if (node.is_number_integer()) return node.template get<int64_t>();
        if (node.is_number_unsigned()) return node.template get<uint64_t>();
        if (node.is_number_float()) return node.template get<double>();
        return nullptr;
    }

    explicit JsonSchemaToGbnf(const nlohmann::ordered_json &root) : root_schema_(root) {}

    const nlohmann::ordered_json &root_schema_;
    int rule_seq_ = 0;
    std::vector<std::pair<std::string, std::string>> emitted_rules_;
    std::unordered_map<std::string, std::string> ref_rule_cache_;
    std::unordered_set<std::string> active_refs_;
    bool need_any_value_ = false;
    bool need_string_ = false;
    bool need_number_ = false;
    bool need_integer_ = false;
    bool need_boolean_ = false;
    bool need_null_ = false;

    std::string next_rule_name(const std::string &hint)
    {
        std::string clean;
        for (char c : hint)
        {
            if (std::isalnum((unsigned char)c) || c == '-') clean.push_back(c);
            else if (c == '_') clean.push_back('-');
        }
        if (clean.empty()) clean = "s";
        return "s-" + clean + "-" + std::to_string(rule_seq_++);
    }

    std::string add_rule(const std::string &hint, const std::string &rhs)
    {
        const std::string name = next_rule_name(hint);
        emitted_rules_.emplace_back(name, rhs);
        return name;
    }

    static std::string gbnf_quote_literal(const std::string &lit)
    {
        std::string out = "\"";
        for (unsigned char c : lit)
        {
            switch (c)
            {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u)
                {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\x%02x", (unsigned)c);
                    out += buf;
                }
                else
                {
                    out.push_back((char)c);
                }
                break;
            }
        }
        out.push_back('"');
        return out;
    }

    // GBNF expression matching the JSON-serialized form of any constant `nlohmann::json` value.
    static std::string json_const_to_gbnf(const nlohmann::ordered_json &v)
    {
        return gbnf_quote_literal(v.dump());
    }

    const nlohmann::ordered_json *resolve_json_pointer(const std::string &ref, std::string &err) const
    {
        if (ref == "#") return &root_schema_;
        if (ref.size() < 2 || ref[0] != '#' || ref[1] != '/')
        {
            err = "unsupported external JSON Schema $ref: " + ref;
            return nullptr;
        }
        const nlohmann::ordered_json *cur = &root_schema_;
        size_t pos = 2;
        while (pos <= ref.size())
        {
            const size_t slash = ref.find('/', pos);
            std::string seg = (slash == std::string::npos) ? ref.substr(pos) : ref.substr(pos, slash - pos);
            // Unescape RFC 6901 ~1 -> /, ~0 -> ~
            std::string key;
            for (size_t i = 0; i < seg.size(); ++i)
            {
                if (seg[i] == '~' && i + 1 < seg.size())
                {
                    if (seg[i + 1] == '1') { key.push_back('/'); ++i; continue; }
                    if (seg[i + 1] == '0') { key.push_back('~'); ++i; continue; }
                }
                key.push_back(seg[i]);
            }
            if (cur->is_object() && cur->contains(key))
            {
                cur = &((*cur)[key]);
            }
            else
            {
                err = "unresolved JSON Schema $ref: " + ref;
                return nullptr;
            }
            if (slash == std::string::npos) break;
            pos = slash + 1;
        }
        return cur;
    }

    // Emit right-nested optional digit chain `num-d1 .. num-d<max_n>` so PDA expansion stays O(1) (2 stacks)
    // while bounding JSON integer/number length to IEEE-754 / int64 precision (preventing runaway digit loops).
    static void emit_bounded_digit_rules(std::ostringstream &oss, int max_n)
    {
        if (max_n <= 0) return;
        oss << "num-d1 ::= [0-9]?\n";
        for (int k = 2; k <= max_n; ++k)
        {
            oss << "num-d" << k << " ::= ( [0-9] num-d" << (k - 1) << " )?\n";
        }
    }

    static std::string repeat_expr(const std::string &item, int min_n, int max_n)
    {
        // Note: min_n >= 0; max_n < 0 means unbounded
        std::string out;
        for (int i = 0; i < min_n; ++i)
        {
            if (i > 0) out += " ";
            out += item;
        }
        if (max_n < 0)
        {
            if (!out.empty()) out += " ";
            out += item + "*";
        }
        else
        {
            const int opt = std::max(0, max_n - min_n);
            if (opt > 0)
            {
                // Nested right-associative optional chain: (item (item (...)?)?)?
                // matches 0..opt occurrences with zero ambiguity!
                std::string nested = item;
                for (int k = 1; k < opt; ++k)
                    nested = item + " ( " + nested + " )?";
                if (!out.empty()) out += " ";
                out += "( " + nested + " )?";
            }
        }
        return out.empty() ? "\"\"" : out;
    }

    bool compile_node(const nlohmann::ordered_json &node, const std::string &hint, std::string &out_expr, std::string &err)
    {
        if (node.is_boolean())
        {
            if (!node.get<bool>())
            {
                err = "JSON schema node 'false' rejects all values";
                return false;
            }
            need_any_value_ = true;
            out_expr = "any-value";
            return true;
        }
        if (!node.is_object())
        {
            err = "JSON schema node must be an object or boolean";
            return false;
        }

        // 1. $ref
        if (node.contains("$ref") && node["$ref"].is_string())
        {
            const std::string ref = node["$ref"].get<std::string>();
            auto it = ref_rule_cache_.find(ref);
            if (it != ref_rule_cache_.end())
            {
                out_expr = it->second;
                return true;
            }
            const nlohmann::ordered_json *target = resolve_json_pointer(ref, err);
            if (!target) return false;

            const std::string placeholder = next_rule_name("ref");
            ref_rule_cache_[ref] = placeholder;
            std::string target_expr;
            if (!compile_node(*target, "def", target_expr, err)) return false;
            emitted_rules_.emplace_back(placeholder, target_expr);
            out_expr = placeholder;
            return true;
        }

        // 2. const / enum
        if (node.contains("const"))
        {
            out_expr = add_rule(hint, json_const_to_gbnf(node["const"]));
            return true;
        }
        if (node.contains("enum") && node["enum"].is_array())
        {
            const auto &arr = node["enum"];
            if (arr.empty()) { err = "JSON schema 'enum' cannot be empty"; return false; }
            std::string rhs;
            for (size_t i = 0; i < arr.size(); ++i)
            {
                if (i > 0) rhs += " | ";
                rhs += json_const_to_gbnf(arr[i]);
            }
            out_expr = add_rule(hint, rhs);
            return true;
        }

        // 3. anyOf / oneOf
        for (const char *comb : {"anyOf", "oneOf"})
        {
            if (node.contains(comb) && node[comb].is_array() && !node[comb].empty())
            {
                std::string rhs;
                for (size_t i = 0; i < node[comb].size(); ++i)
                {
                    std::string sub;
                    if (!compile_node(node[comb][i], hint + "-alt", sub, err)) return false;
                    if (i > 0) rhs += " | ";
                    rhs += sub;
                }
                out_expr = add_rule(hint, rhs);
                return true;
            }
        }

        // 4. allOf (single-item unwrap or object property merge)
        if (node.contains("allOf") && node["allOf"].is_array() && !node["allOf"].empty())
        {
            if (node["allOf"].size() == 1)
                return compile_node(node["allOf"][0], hint, out_expr, err);
            nlohmann::ordered_json merged = nlohmann::ordered_json::object();
            merged["type"] = "object";
            merged["properties"] = nlohmann::ordered_json::object();
            merged["required"] = nlohmann::ordered_json::array();
            for (const auto &part : node["allOf"])
            {
                if (!part.is_object()) continue;
                if (part.contains("properties") && part["properties"].is_object())
                {
                    for (auto it = part["properties"].begin(); it != part["properties"].end(); ++it)
                        merged["properties"][it.key()] = it.value();
                }
                if (part.contains("required") && part["required"].is_array())
                {
                    for (const auto &r : part["required"]) merged["required"].push_back(r);
                }
            }
            return compile_node(merged, hint, out_expr, err);
        }

        // 5. Multi-type union: "type": ["string", "null"]
        if (node.contains("type") && node["type"].is_array())
        {
            const auto &tarr = node["type"];
            if (tarr.empty()) { err = "JSON schema 'type' array cannot be empty"; return false; }
            std::string rhs;
            for (size_t i = 0; i < tarr.size(); ++i)
            {
                if (!tarr[i].is_string()) { err = "JSON schema 'type' elements must be strings"; return false; }
                nlohmann::ordered_json clone = node;
                clone["type"] = tarr[i];
                std::string sub;
                if (!compile_node(clone, hint, sub, err)) return false;
                if (i > 0) rhs += " | ";
                rhs += sub;
            }
            out_expr = add_rule(hint, rhs);
            return true;
        }

        std::string type;
        if (node.contains("type") && node["type"].is_string())
            type = node["type"].get<std::string>();
        else if (node.contains("properties") || node.contains("additionalProperties"))
            type = "object";
        else if (node.contains("items") || node.contains("prefixItems"))
            type = "array";

        if (type == "string")
        {
            const int min_len = std::max(0, node.value("minLength", 0));
            const int max_len = node.contains("maxLength") && node["maxLength"].is_number_integer()
                                    ? std::max(min_len, node["maxLength"].get<int>())
                                    : -1;
            need_string_ = true;
            if (min_len == 0 && max_len < 0)
            {
                out_expr = "prim-string";
                return true;
            }
            // Enforce exact JSON character count bounds (cap expansion at 128 to keep grammar compact)
            const int capped_min = std::min(min_len, 128);
            const int capped_max = (max_len < 0) ? -1 : std::min(max_len, 128);
            const std::string body = repeat_expr("jchar", capped_min, capped_max);
            out_expr = add_rule(hint + "-str", "\"\\\"\" " + (body == "\"\"" ? std::string("") : (body + " ")) + "\"\\\"\"");
            return true;
        }

        if (type == "integer")
        {
            need_integer_ = true;
            out_expr = "prim-integer";
            return true;
        }

        if (type == "number")
        {
            need_number_ = true;
            out_expr = "prim-number";
            return true;
        }

        if (type == "boolean")
        {
            need_boolean_ = true;
            out_expr = "prim-boolean";
            return true;
        }

        if (type == "null")
        {
            need_null_ = true;
            out_expr = "prim-null";
            return true;
        }

        if (type == "array")
        {
            if (node.contains("prefixItems") && node["prefixItems"].is_array() && !node["prefixItems"].empty())
            {
                const auto &pitems = node["prefixItems"];
                std::string seq = "\"[\" ws ";
                for (size_t i = 0; i < pitems.size(); ++i)
                {
                    std::string sub;
                    if (!compile_node(pitems[i], hint + "-i" + std::to_string(i), sub, err)) return false;
                    if (i > 0) seq += " ws \",\" ws ";
                    seq += sub;
                }
                seq += " ws \"]\"";
                out_expr = add_rule(hint + "-tuple", seq);
                return true;
            }

            std::string item_expr = "any-value";
            if (node.contains("items"))
            {
                if (node["items"].is_array() && !node["items"].empty())
                {
                    const auto &pitems = node["items"];
                    std::string seq = "\"[\" ws ";
                    for (size_t i = 0; i < pitems.size(); ++i)
                    {
                        std::string sub;
                        if (!compile_node(pitems[i], hint + "-i" + std::to_string(i), sub, err)) return false;
                        if (i > 0) seq += " ws \",\" ws ";
                        seq += sub;
                    }
                    seq += " ws \"]\"";
                    out_expr = add_rule(hint + "-tuple", seq);
                    return true;
                }
                else if (node["items"].is_object() || node["items"].is_boolean())
                {
                    if (!compile_node(node["items"], hint + "-item", item_expr, err)) return false;
                }
            }
            else
            {
                need_any_value_ = true;
            }

            const int min_items = std::max(0, node.value("minItems", 0));
            const int max_items = (node.contains("maxItems") && node["maxItems"].is_number_integer())
                                      ? std::max(min_items, node["maxItems"].get<int>())
                                      : -1;
            if (max_items == 0)
            {
                out_expr = add_rule(hint + "-empty-arr", "\"[\" ws \"]\"");
                return true;
            }

            const int cmin = std::min(min_items, 64);
            const int cmax = (max_items < 0) ? -1 : std::min(max_items, 64);
            const std::string comma_item = add_rule(hint + "-ci", "ws \",\" ws " + item_expr);

            std::string rhs;
            if (cmin == 0)
            {
                if (cmax < 0)
                    rhs = "\"[\" ws ( " + item_expr + " " + comma_item + "* )? ws \"]\"";
                else if (cmax == 1)
                    rhs = "\"[\" ws ( " + item_expr + " )? ws \"]\"";
                else
                    rhs = "\"[\" ws ( " + item_expr + " " + repeat_expr(comma_item, 0, cmax - 1) + " )? ws \"]\"";
            }
            else
            {
                const std::string tail = repeat_expr(comma_item, cmin - 1, (cmax < 0) ? -1 : (cmax - 1));
                rhs = "\"[\" ws " + item_expr + (tail == "\"\"" ? std::string("") : (" " + tail)) + " ws \"]\"";
            }
            out_expr = add_rule(hint + "-arr", rhs);
            return true;
        }

        if (type == "object")
        {
            const bool has_props = node.contains("properties") && node["properties"].is_object() && !node["properties"].empty();
            if (!has_props)
            {
                // Free-form or map-typed object
                if (node.contains("additionalProperties") && node["additionalProperties"].is_object())
                {
                    need_string_ = true;
                    std::string val_expr;
                    if (!compile_node(node["additionalProperties"], hint + "-ap", val_expr, err)) return false;
                    const std::string kv = add_rule(hint + "-kv", "prim-string ws \":\" ws " + val_expr);
                    out_expr = add_rule(hint + "-map", "\"{\" ws ( " + kv + " ( ws \",\" ws " + kv + " )* )? ws \"}\"");
                    return true;
                }
                need_any_value_ = true;
                out_expr = "any-object";
                return true;
            }

            std::unordered_set<std::string> req_set;
            if (node.contains("required") && node["required"].is_array())
            {
                for (const auto &r : node["required"])
                {
                    if (r.is_string()) req_set.insert(r.get<std::string>());
                }
            }

            struct PropRule {
                std::string name;
                std::string kv_rule;
                bool required = false;
            };
            std::vector<PropRule> props;
            for (auto it = node["properties"].begin(); it != node["properties"].end(); ++it)
            {
                std::string val_expr;
                if (!compile_node(it.value(), it.key(), val_expr, err)) return false;
                const std::string kv_rhs = gbnf_quote_literal("\"" + it.key() + "\"") + " ws \":\" ws " + val_expr;
                PropRule pr;
                pr.name = it.key();
                pr.kv_rule = add_rule("prop-" + it.key(), kv_rhs);
                pr.required = req_set.count(it.key()) > 0;
                props.push_back(std::move(pr));
            }

            // Build comma-safe sequence supporting any mix of required & optional properties
            // in schema order: `after[i]` matches `, prop_j ...` for remaining properties j >= i.
            const int n = (int)props.size();
            int first_req = -1;
            for (int i = 0; i < n; ++i)
            {
                if (props[(size_t)i].required) { first_req = i; break; }
            }

            std::vector<std::string> after((size_t)n + 1);
            for (int i = n - 1; i >= 0; --i)
            {
                const auto &p = props[(size_t)i];
                const std::string with_i = "ws \",\" ws " + p.kv_rule + (after[(size_t)i + 1].empty() ? std::string("") : (" " + after[(size_t)i + 1]));
                if (p.required)
                {
                    after[(size_t)i] = add_rule("af-" + std::to_string(i), with_i);
                }
                else
                {
                    if (after[(size_t)i + 1].empty())
                        after[(size_t)i] = add_rule("af-" + std::to_string(i), "( " + with_i + " )?");
                    else
                        after[(size_t)i] = add_rule("af-" + std::to_string(i), "( " + with_i + " ) | " + after[(size_t)i + 1]);
                }
            }

            // Which property can be the FIRST emitted property inside `{ ... }`?
            // Any property `0 .. (first_req >= 0 ? first_req : n - 1)`; if `first_req < 0`, `{}` is also valid!
            const int last_possible_first = (first_req >= 0) ? first_req : (n - 1);
            std::string body_alts;
            for (int i = 0; i <= last_possible_first; ++i)
            {
                if (!body_alts.empty()) body_alts += " | ";
                body_alts += props[(size_t)i].kv_rule;
                if (!after[(size_t)i + 1].empty())
                    body_alts += " " + after[(size_t)i + 1];
            }

            std::string obj_rhs;
            if (first_req >= 0)
                obj_rhs = "\"{\" ws ( " + body_alts + " ) ws \"}\"";
            else
                obj_rhs = "\"{\" ws ( " + body_alts + " )? ws \"}\"";

            out_expr = add_rule(hint + "-obj", obj_rhs);
            return true;
        }

        // Unconstrained schema `{}` -> any JSON value
        need_any_value_ = true;
        out_expr = "any-value";
        return true;
    }

    bool build(std::string &out_gbnf, std::string &err)
    {
        std::string root_expr;
        if (!compile_node(root_schema_, "root", root_expr, err)) return false;

        if (need_any_value_)
        {
            need_string_ = need_number_ = need_boolean_ = need_null_ = true;
        }

        std::ostringstream oss;
        oss << "# axllm:allow-eof-ws\n";
        oss << "root   ::= wsl " << root_expr << "\n";
        oss << "ws-sp4 ::= ( [ \\t] ( [ \\t] ( [ \\t] [ \\t]? )? )? )?\n";
        oss << "ws-sp8 ::= ( [ \\t] ( [ \\t] ( [ \\t] ( [ \\t] ws-sp4 )? )? )? )?\n";
        oss << "wsl    ::= ( [ \\t\\n\\r] ( [ \\t] [ \\t]? )? )?\n";
        oss << "ws     ::= ( [ \\t\\n\\r] ws-sp8 )?\n";

        for (const auto &kv : emitted_rules_)
        {
            oss << kv.first << " ::= " << kv.second << "\n";
        }

        if (need_any_value_)
        {
            oss << "any-value  ::= any-object | any-array | prim-string | prim-number | prim-boolean | prim-null\n";
            oss << "any-object ::= \"{\" ws ( any-member ( ws \",\" ws any-member )* )? ws \"}\"\n";
            oss << "any-member ::= prim-string ws \":\" ws any-value\n";
            oss << "any-array  ::= \"[\" ws ( any-value ( ws \",\" ws any-value )* )? ws \"]\"\n";
        }
        if (need_string_)
        {
            oss << "prim-string ::= \"\\\"\" jchar* \"\\\"\"\n";
            oss << "jchar       ::= [^\"\\\\\\x00-\\x1f] | \"\\\\\" ( [\"\\\\/bfnrt] | \"u\" [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] )\n";
        }
        else
        {
            // `jchar` may still be used by minLength/maxLength bounded strings
            oss << "jchar       ::= [^\"\\\\\\x00-\\x1f] | \"\\\\\" ( [\"\\\\/bfnrt] | \"u\" [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] )\n";
        }
        if (need_integer_)
        {
            oss << "prim-integer ::= \"-\"? ( \"0\" | [1-9] num-d18 )\n";
        }
        if (need_number_)
        {
            oss << "prim-number  ::= \"-\"? ( \"0\" | [1-9] num-d18 ) ( \".\" [0-9] num-d15 )? ( [eE] [+-]? [0-9] num-d3 )?\n";
        }
        if (need_integer_ || need_number_)
        {
            emit_bounded_digit_rules(oss, /*max_n=*/18);
        }
        if (need_boolean_)
        {
            oss << "prim-boolean ::= \"true\" | \"false\"\n";
        }
        if (need_null_)
        {
            oss << "prim-null    ::= \"null\"\n";
        }

        out_gbnf = oss.str();
        return true;
    }
};

// ---------------------------------------------------------------------------
// Live Grammar State Machine (multi-stack byte PDA + reasoning passthrough gate)
// ---------------------------------------------------------------------------
class GrammarMatcher {
public:
    // A single PDA stack is a vector of `uint32_t` element indices into `CompiledGrammar::elems`,
    // where `stack.back()` is the NEXT `ByteSet` element waiting to consume a byte (every stack
    // is kept eagerly expanded so `stack.back()` is ALWAYS a `ByteSet`, or `stack.empty()` means
    // a complete valid parse that can accept EOS!).
    using Stack = std::vector<uint32_t>;

    GrammarMatcher() = default;

    bool Init(std::shared_ptr<const CompiledGrammar> grammar,
              std::shared_ptr<const VocabByteTable> vocab,
              bool starts_in_thinking_block = false,
              bool allow_channel_thought_block = false,
              bool allow_leading_think_block = false)
    {
        grammar_ = std::move(grammar);
        vocab_ = std::move(vocab);
        if (!grammar_ || grammar_->rules.empty()) return false;

        starts_in_thinking_ = starts_in_thinking_block;
        allow_channel_thought_ = allow_channel_thought_block;
        allow_leading_think_ = allow_leading_think_block;
        Reset();
        return !stacks_.empty();
    }

    void Reset()
    {
        stacks_.clear();
        if (!grammar_) return;

        Stack init_stack;
        expand_rule(grammar_->root_rule_id, init_stack, stacks_, 0);
        dedup_stacks(stacks_);

        gate_buf_.clear();
        post_think_ws_bytes_ = 0;
        if (starts_in_thinking_)
            gate_mode_ = GateMode::InThinkTag;
        else if (allow_channel_thought_ || allow_leading_think_)
            gate_mode_ = GateMode::CheckLeadingTag;
        else
            gate_mode_ = GateMode::ActiveGrammar;
    }

    bool active() const { return grammar_ != nullptr && vocab_ != nullptr; }

    bool in_reasoning_passthrough() const
    {
        return gate_mode_ == GateMode::InThinkTag || gate_mode_ == GateMode::InChannelTag;
    }

    // True iff the grammar has reached at least one complete root parse (`stack.empty()`).
    bool can_accept_eos() const
    {
        if (in_reasoning_passthrough()) return false;
        for (const auto &st : stacks_)
        {
            if (st.empty()) return true;
        }
        return false;
    }

    // True iff the grammar has accepted a complete root parse AND has ZERO remaining byte
    // continuations (e.g., root JSON `}` just closed!). Allows `LLM_decode.cpp` to finish
    // generation immediately without wasting an extra NPU decode step just to sample EOS.
    bool is_complete_and_terminal() const
    {
        if (in_reasoning_passthrough() || stacks_.empty()) return false;
        bool has_empty = false;
        for (const auto &st : stacks_)
        {
            if (st.empty()) has_empty = true;
            else return false;
        }
        return has_empty;
    }

    // Fast non-mutating check: can `token_id` be emitted from the current state?
    bool AcceptsToken(int token_id) const
    {
        if (!grammar_ || !vocab_ || token_id < 0 || token_id >= vocab_->vocab_size) return false;

        // While inside `<think>...</think>` or `<|channel>...<channel|>`, allow any token
        // except premature EOS (the model must close reasoning and emit the structured output!).
        if (in_reasoning_passthrough())
        {
            return !vocab_->is_stop[(size_t)token_id];
        }

        // Right after `</think>` or `<channel|>`, allow bounded whitespace (e.g. `"\n\n"`) before JSON/grammar start.
        if (gate_mode_ == GateMode::StripPostThinkWs)
        {
            if (vocab_->is_stop[(size_t)token_id] || !vocab_->is_usable[(size_t)token_id]) return false;
            const std::string &piece = vocab_->pieces[(size_t)token_id];
            const size_t first = piece.find_first_not_of(" \t\r\n");
            if (first == std::string::npos)
                return (post_think_ws_bytes_ + piece.size()) <= 8;
            return accepts_bytes(stacks_, piece.data() + first, piece.size() - first);
        }

        // At generation start, check if the model is opening an atomic `<think>` or `<|channel>` special token.
        // We never accept partial 1-byte `'<'` prefixes (`NeedMore`): both `<think>` and `<|channel>` are single
        // special tokens in every supported tokenizer, and allowing partial `'<'` prefixes lets non-thinking BPE
        // subwords spell fake tags that hijack or deadlock generation.
        if (gate_mode_ == GateMode::CheckLeadingTag && !vocab_->is_stop[(size_t)token_id])
        {
            if (!vocab_->is_usable[(size_t)token_id]) return false;
            const std::string &piece = vocab_->pieces[(size_t)token_id];
            const GateProbe p = probe_leading_gate(piece);
            if (p.kind == GateProbe::EnteredThink || p.kind == GateProbe::EnteredChannel)
                return true;
            return accepts_bytes(stacks_, piece.data(), piece.size());
        }

        if (vocab_->is_stop[(size_t)token_id])
        {
            return can_accept_eos();
        }
        if (!vocab_->is_usable[(size_t)token_id]) return false;

        const std::string &piece = vocab_->pieces[(size_t)token_id];
        return accepts_bytes(stacks_, piece.data(), piece.size());
    }

    // Advance state after `token_id` is chosen.
    void AcceptToken(int token_id)
    {
        if (!grammar_ || !vocab_ || token_id < 0 || token_id >= vocab_->vocab_size) return;
        if (vocab_->is_stop[(size_t)token_id]) return;

        const std::string &piece = vocab_->pieces[(size_t)token_id];
        if (piece.empty()) return;

        if (gate_mode_ == GateMode::InThinkTag)
        {
            gate_buf_ += piece;
            const size_t close = gate_buf_.find("</think>");
            if (close != std::string::npos)
            {
                std::string rem = gate_buf_.substr(close + 8);
                // Strip leading whitespace between </think> and JSON start
                const size_t first = rem.find_first_not_of(" \t\r\n");
                if (first == std::string::npos)
                {
                    gate_buf_.clear();
                    gate_mode_ = GateMode::StripPostThinkWs;
                    return;
                }
                rem.erase(0, first);
                gate_buf_.clear();
                gate_mode_ = GateMode::ActiveGrammar;
                advance_bytes_inplace(rem.data(), rem.size());
            }
            else if (gate_buf_.size() > 16)
            {
                gate_buf_.erase(0, gate_buf_.size() - 16);
            }
            return;
        }

        if (gate_mode_ == GateMode::InChannelTag)
        {
            gate_buf_ += piece;
            const size_t close = gate_buf_.find("<channel|>");
            if (close != std::string::npos)
            {
                std::string rem = gate_buf_.substr(close + 10);
                const size_t first = rem.find_first_not_of(" \t\r\n");
                if (first == std::string::npos)
                {
                    gate_buf_.clear();
                    gate_mode_ = GateMode::StripPostThinkWs;
                    return;
                }
                rem.erase(0, first);
                gate_buf_.clear();
                gate_mode_ = GateMode::ActiveGrammar;
                advance_bytes_inplace(rem.data(), rem.size());
            }
            else if (gate_buf_.size() > 16)
            {
                gate_buf_.erase(0, gate_buf_.size() - 16);
            }
            return;
        }

        if (gate_mode_ == GateMode::StripPostThinkWs)
        {
            const size_t first = piece.find_first_not_of(" \t\r\n");
            if (first == std::string::npos)
            {
                post_think_ws_bytes_ += piece.size();
                return;
            }
            gate_mode_ = GateMode::ActiveGrammar;
            advance_bytes_inplace(piece.data() + first, piece.size() - first);
            return;
        }

        if (gate_mode_ == GateMode::CheckLeadingTag)
        {
            const GateProbe p = probe_leading_gate(piece);
            if (p.kind == GateProbe::EnteredThink)
            {
                gate_mode_ = GateMode::InThinkTag;
                gate_buf_.clear();
                if (!p.remainder.empty())
                {
                    gate_buf_ = p.remainder;
                    const size_t close = gate_buf_.find("</think>");
                    if (close != std::string::npos)
                    {
                        std::string tail = gate_buf_.substr(close + 8);
                        const size_t first = tail.find_first_not_of(" \t\r\n");
                        gate_buf_.clear();
                        if (first == std::string::npos) { gate_mode_ = GateMode::StripPostThinkWs; return; }
                        gate_mode_ = GateMode::ActiveGrammar;
                        advance_bytes_inplace(tail.data() + first, tail.size() - first);
                    }
                }
                return;
            }
            if (p.kind == GateProbe::EnteredChannel)
            {
                gate_mode_ = GateMode::InChannelTag;
                gate_buf_.clear();
                if (!p.remainder.empty())
                {
                    gate_buf_ = p.remainder;
                    const size_t close = gate_buf_.find("<channel|>");
                    if (close != std::string::npos)
                    {
                        std::string tail = gate_buf_.substr(close + 10);
                        const size_t first = tail.find_first_not_of(" \t\r\n");
                        gate_buf_.clear();
                        if (first == std::string::npos) { gate_mode_ = GateMode::StripPostThinkWs; return; }
                        gate_mode_ = GateMode::ActiveGrammar;
                        advance_bytes_inplace(tail.data() + first, tail.size() - first);
                    }
                }
                return;
            }
            gate_mode_ = GateMode::ActiveGrammar;
            gate_buf_.clear();
            advance_bytes_inplace(piece.data(), piece.size());
            return;
        }

        advance_bytes_inplace(piece.data(), piece.size());
    }

    int primary_eos_id() const { return vocab_ ? vocab_->primary_eos_id : -1; }

private:
    enum class GateMode : uint8_t {
        CheckLeadingTag,
        InThinkTag,
        InChannelTag,
        StripPostThinkWs,
        ActiveGrammar,
    };

    struct GateProbe {
        enum Kind { NormalContent, EnteredThink, EnteredChannel } kind = NormalContent;
        std::string remainder;
    };

    GateProbe probe_leading_gate(const std::string &piece) const
    {
        const size_t first = piece.find_first_not_of(" \t\r\n");
        if (first == std::string::npos)
            return {GateProbe::NormalContent, piece};

        const std::string rest = piece.substr(first);
        static const std::string kThinkOpen = "<think>";
        static const std::string kChanOpen = "<|channel>";

        if (allow_leading_think_ && rest.compare(0, kThinkOpen.size(), kThinkOpen) == 0)
            return {GateProbe::EnteredThink, rest.substr(kThinkOpen.size())};

        if (allow_channel_thought_ && rest.compare(0, kChanOpen.size(), kChanOpen) == 0)
            return {GateProbe::EnteredChannel, rest.substr(kChanOpen.size())};

        return {GateProbe::NormalContent, piece};
    }

    static constexpr int kMaxRecursionDepth = 96;

    // Eagerly expand top of `stack` until it is empty or `stack.back()` is a `ByteSet`.
    void expand_top(const Stack &base_stack, std::vector<Stack> &out_stacks, int depth) const
    {
        if (depth > kMaxRecursionDepth) return;
        if (base_stack.empty())
        {
            out_stacks.push_back(base_stack);
            return;
        }
        const uint32_t pos = base_stack.back();
        const GrammarElem &el = grammar_->elems[pos];
        if (el.kind == ElemKind::ByteSet)
        {
            out_stacks.push_back(base_stack);
            return;
        }
        if (el.kind == ElemKind::EndAlt)
        {
            Stack popped = base_stack;
            popped.pop_back();
            expand_top(popped, out_stacks, depth + 1);
            return;
        }
        // ElemKind::RuleRef: replace `pos` with `pos + 1` (continuation after rule finishes),
        // then push each alternative of `el.rule_id`.
        Stack cont = base_stack;
        cont.pop_back();
        if (grammar_->elems[pos + 1].kind != ElemKind::EndAlt)
        {
            cont.push_back(pos + 1);
        }
        expand_rule(el.rule_id, cont, out_stacks, depth + 1);
    }

    void expand_rule(uint32_t rule_id, const Stack &cont_stack, std::vector<Stack> &out_stacks, int depth) const
    {
        if (depth > kMaxRecursionDepth || rule_id >= grammar_->rules.size()) return;
        for (const auto &alt : grammar_->rules[rule_id])
        {
            if (grammar_->elems[alt.start].kind == ElemKind::EndAlt)
            {
                // Epsilon alternative
                expand_top(cont_stack, out_stacks, depth + 1);
            }
            else
            {
                Stack next = cont_stack;
                next.push_back(alt.start);
                expand_top(next, out_stacks, depth + 1);
            }
        }
    }

    static void dedup_stacks(std::vector<Stack> &stacks)
    {
        if (stacks.size() <= 1) return;
        std::sort(stacks.begin(), stacks.end());
        stacks.erase(std::unique(stacks.begin(), stacks.end()), stacks.end());
    }

    bool step_byte(const std::vector<Stack> &cur_stacks, uint8_t byte, std::vector<Stack> &next_stacks) const
    {
        next_stacks.clear();
        for (const auto &st : cur_stacks)
        {
            if (st.empty()) continue;
            const uint32_t pos = st.back();
            const GrammarElem &el = grammar_->elems[pos];
            if (el.kind != ElemKind::ByteSet || !el.bytes.test(byte)) continue;

            Stack advanced = st;
            advanced.pop_back();
            if (grammar_->elems[pos + 1].kind != ElemKind::EndAlt)
            {
                advanced.push_back(pos + 1);
            }
            expand_top(advanced, next_stacks, 0);
        }
        dedup_stacks(next_stacks);
        return !next_stacks.empty();
    }

    static bool has_completed_stack(const std::vector<Stack> &sts)
    {
        for (const auto &s : sts)
        {
            if (s.empty()) return true;
        }
        return false;
    }

    static bool is_all_ascii_ws(const char *p, size_t n)
    {
        for (size_t i = 0; i < n; ++i)
        {
            const char c = p[i];
            if (c != ' ' && c != '\t' && c != '\n' && c != '\r') return false;
        }
        return true;
    }

    bool accepts_bytes(const std::vector<Stack> &start_stacks, const char *data, size_t len) const
    {
        if (len == 0) return !start_stacks.empty();
        // Fast check on first byte before allocating any temporary stacks!
        const uint8_t b0 = (uint8_t)data[0];
        bool first_ok = false;
        for (const auto &st : start_stacks)
        {
            if (!st.empty() && grammar_->elems[st.back()].bytes.test(b0))
            {
                first_ok = true;
                break;
            }
        }
        if (!first_ok)
        {
            return grammar_->allow_eof_trailing_ws &&
                   has_completed_stack(start_stacks) &&
                   is_all_ascii_ws(data, len);
        }
        if (len == 1) return true; // Any matching ByteSet transitions to a valid continuation or EndAlt!

        std::vector<Stack> cur = start_stacks;
        std::vector<Stack> nxt;
        for (size_t i = 0; i < len; ++i)
        {
            if (!step_byte(cur, (uint8_t)data[i], nxt))
            {
                if (grammar_->allow_eof_trailing_ws &&
                    has_completed_stack(cur) &&
                    is_all_ascii_ws(data + i, len - i))
                {
                    return true;
                }
                return false;
            }
            cur.swap(nxt);
        }
        return !cur.empty();
    }

    void advance_bytes_inplace(const char *data, size_t len)
    {
        std::vector<Stack> nxt;
        for (size_t i = 0; i < len; ++i)
        {
            if (!step_byte(stacks_, (uint8_t)data[i], nxt))
            {
                if (grammar_->allow_eof_trailing_ws &&
                    has_completed_stack(stacks_) &&
                    is_all_ascii_ws(data + i, len - i))
                {
                    stacks_.assign(1, Stack{});
                    return;
                }
                stacks_.clear();
                return;
            }
            stacks_.swap(nxt);
        }
    }

    std::shared_ptr<const CompiledGrammar> grammar_;
    std::shared_ptr<const VocabByteTable> vocab_;
    std::vector<Stack> stacks_;
    bool starts_in_thinking_ = false;
    bool allow_channel_thought_ = false;
    bool allow_leading_think_ = false;
    GateMode gate_mode_ = GateMode::ActiveGrammar;
    std::string gate_buf_;
    size_t post_think_ws_bytes_ = 0;
};

// High-level helper: parse OpenAI `response_format` / vLLM `guided_json` / `guided_grammar`
// from a request JSON object into a compiled grammar string (empty `out_gbnf` => unconstrained).
inline bool ResolveRequestGrammarGbnf(const nlohmann::json &raw_req,
                                      std::string &out_gbnf,
                                      std::string &err)
{
    out_gbnf.clear();
    if (!raw_req.is_object()) return true;

    // 1. Explicit raw GBNF (`guided_grammar` / `grammar`)
    for (const char *gkey : {"guided_grammar", "grammar"})
    {
        if (raw_req.contains(gkey) && !raw_req[gkey].is_null())
        {
            if (!raw_req[gkey].is_string())
            {
                err = std::string("'") + gkey + "' must be a GBNF string";
                return false;
            }
            out_gbnf = raw_req[gkey].get<std::string>();
            return true;
        }
    }

    // 2. vLLM `guided_json` (JSON Schema object or stringified JSON Schema)
    if (raw_req.contains("guided_json") && !raw_req["guided_json"].is_null())
    {
        nlohmann::json schema_obj;
        if (raw_req["guided_json"].is_object() || raw_req["guided_json"].is_boolean())
        {
            schema_obj = raw_req["guided_json"];
        }
        else if (raw_req["guided_json"].is_string())
        {
            try
            {
                auto ordered_schema = nlohmann::ordered_json::parse(raw_req["guided_json"].get<std::string>());
                return JsonSchemaToGbnf::CompileJsonSchema(ordered_schema, out_gbnf, err);
            }
            catch (const std::exception &e)
            {
                err = std::string("invalid JSON in 'guided_json': ") + e.what();
                return false;
            }
        }
        else
        {
            err = "'guided_json' must be a JSON Schema object or JSON string";
            return false;
        }
        return JsonSchemaToGbnf::CompileJsonSchema(schema_obj, out_gbnf, err);
    }

    // 3. OpenAI `response_format`
    if (!raw_req.contains("response_format") || raw_req["response_format"].is_null())
        return true;

    const auto &rf = raw_req["response_format"];
    if (rf.is_string())
    {
        const std::string t = rf.get<std::string>();
        if (t == "text" || t.empty()) return true;
        if (t == "json_object" || t == "json")
        {
            out_gbnf = JsonSchemaToGbnf::BuildJsonObjectGbnf();
            return true;
        }
        err = "unsupported response_format '" + t + "' (expected 'text', 'json_object', or 'json_schema')";
        return false;
    }
    if (!rf.is_object())
    {
        err = "'response_format' must be an object or string";
        return false;
    }

    const std::string type = rf.value("type", std::string("text"));
    if (type == "text" || type.empty()) return true;
    if (type == "json_object")
    {
        if (rf.contains("schema") && (rf["schema"].is_object() || rf["schema"].is_boolean()))
            return JsonSchemaToGbnf::CompileJsonSchema(rf["schema"], out_gbnf, err);
        out_gbnf = JsonSchemaToGbnf::BuildJsonObjectGbnf();
        return true;
    }
    if (type == "json_schema")
    {
        const nlohmann::json *schema_ptr = nullptr;
        if (rf.contains("json_schema") && rf["json_schema"].is_object())
        {
            const auto &js = rf["json_schema"];
            if (js.contains("schema")) schema_ptr = &js["schema"];
        }
        else if (rf.contains("schema"))
        {
            schema_ptr = &rf["schema"];
        }
        if (!schema_ptr)
        {
            err = "response_format.type='json_schema' requires 'json_schema.schema'";
            return false;
        }
        return JsonSchemaToGbnf::CompileJsonSchema(*schema_ptr, out_gbnf, err);
    }

    err = "unsupported response_format.type='" + type + "' (expected 'text', 'json_object', or 'json_schema')";
    return false;
}

} // namespace grammar
} // namespace axllm
