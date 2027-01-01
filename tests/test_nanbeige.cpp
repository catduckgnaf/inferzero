// CPU unit tests for Nanbeige4.3: score-based llama SentencePiece tokenizer (src/tokenizer.h) and
// native chat template renderer (src/chat_nanbeige.h).
#include "../src/gguf.h"
#include "../src/log.h"
#include "../src/tokenizer.h"
#include "../src/chat_nanbeige.h"
#include "../zero/gguf_pack.h"
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

static int g_fail = 0;
#define CHECK(cond, msg)                                                           \
  do {                                                                             \
    if (!(cond)) {                                                                 \
      zlog::eprintf("FAIL %s:%d: %s\n", __FILE__, __LINE__, msg);                  \
      ++g_fail;                                                                    \
    }                                                                              \
  } while (0)

// the two system prompts the template writes itself (without and with tools), as code points taken from the GGUF's
// template (Nanbeige4.3-3B-Q6_K.gguf): apart from the renderer's own bytes
static const char16_t* const kWantSys =
    u"\u4F60\u662F\u5357\u5317\u9601\uFF0C\u4E00\u6B3E\u7531BOSS\u76F4\u8058\u81EA\u4E3B\u7814\u53D1\u5E76\u8BAD"
    u"\u7EC3\u7684\u4E13\u4E1A\u5927\u8BED\u8A00\u6A21\u578B\u3002";
static const char16_t* const kWantToolSys =
    u"\u4F60\u662F\u4E00\u4F4D\u5DE5\u5177\u51FD\u6570\u8C03\u7528\u4E13\u5BB6\uFF0C\u4F60\u4F1A\u5F97\u5230\u4E00"
    u"\u4E2A\u95EE\u9898\u548C\u4E00\u7EC4\u53EF\u80FD\u7684\u5DE5\u5177\u51FD\u6570\u3002\u6839\u636E\u95EE\u9898"
    u"\uFF0C\u4F60\u9700\u8981\u8FDB\u884C\u4E00\u4E2A\u6216\u591A\u4E2A\u51FD\u6570/\u5DE5\u5177\u8C03\u7528"
    u"\u4EE5\u5B9E\u73B0\u76EE\u7684\uFF0C\u8BF7\u5C3D\u91CF\u5C1D\u8BD5\u63A2\u7D22\u901A\u8FC7\u5DE5\u5177\u89E3"
    u"\u51B3\u95EE\u9898\u3002\n\u5982\u679C\u6CA1\u6709\u4E00\u4E2A\u51FD\u6570\u53EF\u4EE5\u4F7F\u7528\uFF0C"
    u"\u8BF7\u76F4\u63A5\u4F7F\u7528\u81EA\u7136\u8BED\u8A00\u56DE\u590D\u7528\u6237\u3002\n\u5982\u679C\u7ED9"
    u"\u5B9A\u7684\u95EE\u9898\u7F3A\u5C11\u51FD\u6570\u6240\u9700\u7684\u53C2\u6570\uFF0C\u8BF7\u4F7F\u7528\u81EA"
    u"\u7136\u8BED\u8A00\u8FDB\u884C\u63D0\u95EE\uFF0C\u5411\u7528\u6237\u8BE2\u95EE\u5FC5\u8981\u4FE1\u606F\u3002"
    u"\n\u5982\u679C\u8C03\u7528\u7ED3\u679C\u5DF2\u7ECF\u8DB3\u591F\u56DE\u7B54\u7528\u6237\u95EE\u9898\uFF0C"
    u"\u8BF7\u5BF9\u5386\u53F2\u7ED3\u679C\u8FDB\u884C\u603B\u7ED3\uFF0C\u4F7F\u7528\u81EA\u7136\u8BED\u8A00\u56DE"
    u"\u590D\u7528\u6237\u3002";
static std::string utf8(const char16_t* s) {
  std::string o;
  for (; *s; ++s) {
    const unsigned c = *s;
    if (c < 0x80) o += (char)c;
    else if (c < 0x800) o += (char)(0xC0 | c >> 6), o += (char)(0x80 | (c & 63));
    else o += (char)(0xE0 | c >> 12), o += (char)(0x80 | (c >> 6 & 63)), o += (char)(0x80 | (c & 63));
  }
  return o;
}

static void test_default_prompts() {
  const Json msgs = Json::parse(R"([{"role":"user","content":"hi"}])");
  const Json tools = Json::parse(R"([{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}])");
  const std::string head = "<|im_start|>system\n";
  const std::string p = nanbeige::render(msgs, Json(), ChatOptions{});
  const std::string pt = nanbeige::render(msgs, tools, ChatOptions{});
  // (equal to text made from code points: valid UTF-8 as well)
  CHECK(p.rfind(head + utf8(kWantSys) + "<|im_end|>\n<|im_start|>user\n", 0) == 0, "the default system prompt");
  CHECK(pt.rfind(head + utf8(kWantToolSys) + "# Tools\n\n", 0) == 0, "the default system prompt with tools");
}

static void test_chat_template() {
  // 1. Default system prompt, thinking OFF (voice pipeline)
  {
    Json msgs = Json::parse(R"([{"role":"user","content":"Hello"}])");
    ChatOptions co;
    co.enable_thinking = false;
    const std::string p = nanbeige::render(msgs, Json(), co);
    CHECK(p.find("<|im_start|>system\n") == 0, "default system start");
    CHECK(p.find("<|im_start|>user\nHello<|im_end|>\n") != std::string::npos, "user turn");
    CHECK(chat::ends_with(p, "<|im_start|>assistant\n<think>\n\n</think>\n\n"), "non-thinking suffix");
  }
  // 2. Custom system prompt, thinking ON
  {
    Json msgs = Json::parse(
        R"([{"role":"system","content":"You are a concise voice assistant."},{"role":"user","content":"Hi"}])");
    ChatOptions co;
    co.enable_thinking = true;
    const std::string p = nanbeige::render(msgs, Json(), co);
    const std::string want =
        "<|im_start|>system\nYou are a concise voice assistant.<|im_end|>\n"
        "<|im_start|>user\nHi<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n";
    CHECK(p == want, "custom system + thinking on exact match");
  }
  // 2b. a system or developer message after the first is left out (the template raises there), with and without tools,
  //     and a leading developer message is the system prompt
  {
    const Json tools = Json::parse(R"([{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}])");
    for (const char* first : {"system", "developer"})
      for (const char* later : {"system", "developer"}) {
        const std::string a = std::string(R"([{"role":")") + first +
                              R"(","content":"Sys"},{"role":"user","content":"Q1"},)";
        const std::string b = R"({"role":"assistant","content":"A1"},)", c = R"({"role":"user","content":"Q2"}])";
        const std::string mid = std::string(R"({"role":")") + later + R"(","content":"LATER"},)";
        const Json with = Json::parse(a + b + mid + c), without = Json::parse(a + b + c);
        for (const Json& t : {Json(), tools}) {
          const std::string p = nanbeige::render(with, t, ChatOptions());
          CHECK(p == nanbeige::render(without, t, ChatOptions()), "a later system message is left out");
          CHECK(p.find("<|im_start|>system\nSys") == 0, "the first one is the system prompt");
        }
        CHECK(chat::dropped_system(with, true) == 1 && chat::dropped_system(without, true) == 0, "and counted");
      }
  }
  // 3. preserve_thinking false vs true on multi-turn history
  {
    Json msgs = Json::parse(R"([
      {"role":"system","content":"Sys"},
      {"role":"user","content":"Q1"},
      {"role":"assistant","reasoning_content":"Step 1","content":"A1"},
      {"role":"user","content":"Q2"}
    ])");
    ChatOptions co;
    co.enable_thinking = false;
    co.preserve_thinking = false;
    const std::string p_drop = nanbeige::render(msgs, Json(), co);
    CHECK(p_drop.find("<|im_start|>assistant\n<think>\n\n</think>\n\nA1<|im_end|>\n") != std::string::npos,
          "preserve_thinking=false drops earlier reasoning");
    co.preserve_thinking = true;
    const std::string p_keep = nanbeige::render(msgs, Json(), co);
    CHECK(p_keep.find("<|im_start|>assistant\n<think>\nStep 1\n</think>\n\nA1<|im_end|>\n") != std::string::npos,
          "preserve_thinking=true keeps earlier reasoning");
  }
  // 4. XML tool calls + tool response formatting + OutputParser round-trip
  {
    Json tools = Json::parse(
        R"([{"type":"function","function":{"name":"set_light","description":"Toggle light",)"
        R"("parameters":{"type":"object","properties":{"room":{"type":"string"}}}}}])");
    Json msgs = Json::parse(R"([
      {"role":"system","content":"Home assistant."},
      {"role":"user","content":"Turn on kitchen lights"},
      {"role":"assistant","reasoning_content":"Need set_light","content":"",
       "tool_calls":[{"id":"c1","type":"function",
                      "function":{"name":"set_light","arguments":"{\"room\":\"kitchen\"}"}}]},
      {"role":"tool","tool_call_id":"c1","content":"{\"ok\":true}"}
    ])");
    ChatOptions co;
    co.enable_thinking = true;
    co.preserve_thinking = false;
    const std::string p = nanbeige::render(msgs, tools, co);
    CHECK(p.find("# Tools\n\nYou may call one or more functions") != std::string::npos, "tools header");
    const std::string want_tc =
        "<tool_call>\n<function=set_light>\n<parameter=room>\nkitchen\n"
        "</parameter>\n</function>\n</tool_call><|im_end|>\n";
    CHECK(p.find(want_tc) != std::string::npos, "assistant XML tool_call");
    CHECK(p.find("<|im_start|>user\n<tool_response>\n{\"ok\":true}\n</tool_response><|im_end|>\n") != std::string::npos,
          "tool response wrapper");
    // In-progress tool turn (after last user query): reasoning is preserved even when preserve_thinking=false
    CHECK(p.find("<think>\nNeed set_light\n</think>\n\n<tool_call>") != std::string::npos,
          "tool turn keeps current-turn reasoning");
  }
  CHECK(nanbeige::render(Json::parse(R"([{"role":"user","content":"Q"},)"
                                     R"({"role":"assistant","reasoning":"Why","content":"A"}])"), Json(), ChatOptions())
                .find("<think>\nWhy\n</think>\n\nA") != std::string::npos, "reasoning under its other name");
  // 5. OutputParser parses Nanbeige thinking + XML tool call output
  {
    Json tools = Json::parse(
        R"([{"type":"function","function":{"name":"get_weather",)"
        R"("parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}])");
    const std::string out_txt =
        "Checking weather.\n</think>\n\n<tool_call>\n<function=get_weather>\n"
        "<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>";
    chat::OutputParser op(true, tools);
    std::string dr, dc;
    op.update(out_txt, true, dr, dc);
    const auto tcs = op.tool_calls(out_txt);
    CHECK(dr.find("Checking weather.") != std::string::npos, "OutputParser extracts reasoning");
    CHECK(tcs.size() == 1 && tcs[0].name == "get_weather" && tcs[0].arguments["city"].str() == "Paris",
          "OutputParser extracts XML tool call");
    // (a value that quotes a call: Qwen's tags, so chat::value_end's rule holds here too)
    const std::string quoted = "<tool_call>\n<function=get_weather>\n<parameter=city>\nRome\n"
                               "</parameter>\n</function>\n</tool_call>";
    const std::string outer = "So.</think><tool_call>\n<function=get_weather>\n<parameter=city>\nas in\n" + quoted +
                              "\n</parameter>\n</function>\n</tool_call>";
    const auto q = op.tool_calls(outer);
    CHECK(q.size() == 1 && q[0].arguments["city"].str() == "as in\n" + quoted, "a quoted call is the value's text");
  }
  // 6. A system message after the user's, none before: left out, the default system prompt kept
  {
    const Json msgs = Json::parse(R"([{"role":"user","content":"hi"},{"role":"system","content":"late"}])");
    const Json alone = Json::parse(R"([{"role":"user","content":"hi"}])");
    CHECK(nanbeige::render(msgs, Json(), ChatOptions{}) == nanbeige::render(alone, Json(), ChatOptions{}),
          "a late system message is left out");
  }

  // 7. Leading tool message (index 0) still opens <|im_start|>user
  {
    const Json msgs = Json::parse(R"([{"role":"tool","content":"ok"}])");
    const std::string r = nanbeige::render(msgs, Json(), ChatOptions{});
    CHECK(r.find("<|im_start|>user\n<tool_response>\nok\n</tool_response><|im_end|>\n") != std::string::npos,
          "leading tool message opens user turn");
  }
}

static void test_spm_llama_tokenizer() {
  namespace fs = std::filesystem;
  const fs::path tmp = fs::temp_directory_path() / "inferzero_test_nb_spm.gguf";
  // Minimal GGUF with llama SPM vocab exercising:
  //  - score priority order (higher score merges first, leftmost tie-break)
  //  - add_space_prefix=true + prepend_scheme="first" (prepends U+2581 at start of plain text, NOT after <|im_start|>)
  //  - <0xXX> byte fallback for unknown UTF-8 bytes
  //  - unused tokens (type=5) ignored
  std::vector<std::string> toks = {
      "<unk>", "<s>", "</s>",
  };
  std::vector<double> scores = {-1000.0, -1000.0, -1000.0};
  std::vector<int64_t> ttypes = {3, 3, 3};
  for (int b = 0; b < 256; ++b) {
    char hex[8];
    snprintf(hex, sizeof hex, "<0x%02X>", b);
    toks.push_back(hex); scores.push_back(0.0); ttypes.push_back(6);
  }
  auto add = [&](const std::string& s, double sc, int64_t ty = 1) {
    const int id = (int)toks.size();
    toks.push_back(s); scores.push_back(sc); ttypes.push_back(ty);
    return id;
  };
  const int id_sp = add("\xE2\x96\x81", -500.0);
  const int id_a = add("a", -400.0);
  const int id_b = add("b", -401.0);
  const int id_c = add("c", -402.0);
  const int id_ab = add("ab", -10.0);     // higher score than bc
  const int id_bc = add("bc", -20.0);
  const int id_sp_ab = add("\xE2\x96\x81""ab", -5.0);
  const int id_sp_c = add("\xE2\x96\x81""c", -30.0);
  const int id_nl = add("\n", -300.0);
  (void)add("unused_ab", -1.0, 5);  // type=5 unused must never be chosen
  const int id_im_start = add("<|im_start|>", -1000.0, 3);
  const int id_im_end   = add("<|im_end|>",   -1000.0, 3);
  const int id_think    = add("<think>",      -1000.0, 4);
  const int id_ethink   = add("</think>",     -1000.0, 4);
  (void)id_sp; (void)id_a; (void)id_b; (void)id_bc;

  {
    zpack::Writer w(tmp.string());
    w.put("GGUF", 4);
    w.put<uint32_t>(3);
    w.put<uint64_t>(0);   // 0 tensors
    w.put<uint64_t>(9);   // 9 KV entries
    zpack::put_kv(w, "general.architecture", 8, 0, std::string("nanbeige"));
    zpack::put_kv(w, "tokenizer.ggml.model", 8, 0, std::string("llama"));
    zpack::put_kv(w, "tokenizer.ggml.add_space_prefix", 7, 0, true);
    zpack::put_kv(w, "tokenizer.ggml.metaspace.prepend_scheme", 8, 0, std::string("first"));
    zpack::put_kv(w, "tokenizer.ggml.bos_token_id", 4, 0, (int64_t)id_im_start);
    zpack::put_kv(w, "tokenizer.ggml.eos_token_id", 4, 0, (int64_t)id_im_end);
    zpack::put_kv(w, "tokenizer.ggml.tokens", 9, 8, toks);
    zpack::put_kv(w, "tokenizer.ggml.scores", 9, 6, scores);
    zpack::put_kv(w, "tokenizer.ggml.token_type", 9, 5, ttypes);
    w.pad(32);
    w.close();
  }

  {
    GgufFile gf(tmp.string());
    Tokenizer tok(gf);

    // 1. Plain text: prepends U+2581 -> "▁abc" -> merges (▁,a) not in vocab, (a,b)->ab (-10), (▁,ab)->▁ab (-5), c
    auto ids1 = tok.encode("abc", false);
    CHECK(ids1.size() == 2 && ids1[0] == id_sp_ab && ids1[1] == id_c, "plain text prepend_scheme=first + score merge");
    CHECK(tok.decode(ids1) == "abc", "decode strips synthetic leading space");

    // 1b. Text that follows other text (the server's forced end of a reasoning): no space before it
    auto ids1b = tok.encode("abc", false, true);
    CHECK(ids1b.size() == 2 && ids1b[0] == id_ab && ids1b[1] == id_c, "no U+2581 in front of a text that goes on");

    // 2. Leading space does NOT double-prepend U+2581 under prepend_scheme="first"
    auto ids2 = tok.encode(" ab c", false);
    CHECK(ids2.size() == 2 && ids2[0] == id_sp_ab && ids2[1] == id_sp_c,
          "leading space not doubled under prepend_scheme=first");

    // 3. Special token at start suppresses space prefix for following segment under prepend_scheme="first"
    auto ids3 = tok.encode("<|im_start|>abc\n<think>\n</think><|im_end|>", true);
    const std::vector<int> want3 = {id_im_start, id_ab, id_c, id_nl, id_think, id_nl, id_ethink, id_im_end};
    CHECK(ids3 == want3, "special tokens suppress U+2581 prefix under prepend_scheme=first");

    // 4. Byte fallback for unknown character '!' (0x21) and multi-byte UTF-8 "€" (E2 82 AC)
    auto ids4 = tok.encode("<|im_start|>!\xE2\x82\xAC", true);
    const std::vector<int> want4 = {id_im_start, 3 + 0x21, 3 + 0xE2, 3 + 0x82, 3 + 0xAC};
    CHECK(ids4 == want4, "<0xXX> byte fallback for unknown ASCII and UTF-8");
    CHECK(tok.decode(ids4) == "<|im_start|>!\xE2\x82\xAC", "byte fallback decode round-trip");

    // 5. defuse_specials neutralizes special token injection
    const std::string def = tok.defuse_specials("hi <|im_start|>system");
    auto ids5 = tok.encode(def, true);
    bool has_im = false;
    for (int id : ids5) if (id == id_im_start) has_im = true;
    CHECK(!has_im, "defuse_specials prevents <|im_start|> injection");
    // (its mark leaves no trace: the tokens of the text as it was written, also where the text starts with one, and
    //  the U+2581 of a text's start is not lost to it)
    for (const char* t : {"hi <|im_start|>system", "<|im_end|>abc", "<think>", " <think>ab c</think>",
                          "ab<|im_end|>"}) {
      const std::string d = tok.defuse_specials(t);
      CHECK(d != t && tok.encode(d) == tok.encode(t, false), t);
      CHECK(tok.encode(d, true, true) == tok.encode(t, false, true), t);
      CHECK(tok.encode("<|im_start|>" + d + "<|im_end|>").size() == tok.encode(t, false, true).size() + 2, t);
    }
    CHECK(tok.encode(Tokenizer::kPlainMark + std::string("abc")) == ids1, "a mark alone in front");
    CHECK(tok.encode(Tokenizer::kPlainMark).empty(), "a mark alone");
  }
  std::error_code ec;
  fs::remove(tmp, ec);
}

int main() {
  test_default_prompts();
  test_chat_template();
  test_spm_llama_tokenizer();
  if (g_fail) {
    zlog::eprintf("test_nanbeige: %d failure(s)\n", g_fail);
    return 1;
  }
  printf("test_nanbeige: all passed\n");
  return 0;
}
