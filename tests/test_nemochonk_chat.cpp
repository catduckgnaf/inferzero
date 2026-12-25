// NemoChonk's chat format (src/chat_nemochonk.h), its tool-call constraint (tcon::NemoCall) and its text split
// (tokenizer.h, llama.cpp's "tekken-num3").
//   .\build.ps1 tests\test_nemochonk_chat.cpp; bin\test_nemochonk_chat.exe [model.gguf [text.txt ids.txt]...]
// With the model's GGUF the rendered prompts are compared with the file's own Jinja template, and each text's first
// tokens with the ids llama.cpp gave for it (comma separated). Without one, only the cases below.
#include "../src/chat_jinja.h"
#include "../src/chat_nemochonk.h"
#include "../src/tokenizer.h"
#include "../tools/tool_constraint.h"
#include <chrono>
#include <cstdio>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

static int fails = 0;
static void check(bool ok, const std::string& what) {
  if (ok) return;
  std::printf("FAIL %s\n", what.c_str());
  ++fails;
}
static void same(const std::string& got, const std::string& want, const std::string& what) {
  if (got == want) return;
  size_t i = 0;
  while (i < got.size() && i < want.size() && got[i] == want[i]) ++i;
  std::printf("FAIL %s: differs at %zu\n  got:  ...%s\n  want: ...%s\n", what.c_str(), i,
              got.substr(i > 20 ? i - 20 : 0, 90).c_str(), want.substr(i > 20 ? i - 20 : 0, 90).c_str());
  ++fails;
}
static Json J(const std::string& s) {
  Json j;
  if (!Json::try_parse(s, j)) check(false, "test JSON: " + s);
  return j;
}
static std::string slurp(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  std::stringstream s;
  s << f.rdbuf();
  return s.str();
}

struct Case {
  const char *name, *messages, *tools, *effort, *want;
};
#define SET_HIGH "[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]"
#define TOOL_F "{\"type\":\"function\",\"function\":{\"name\":\"f\",\"description\":\"d\",\"parameters\":" \
               "{\"type\":\"object\",\"properties\":{\"x\":{\"type\":\"integer\"}},\"required\":[\"x\"]}}}"
static const Case kCases[] = {
    {"medium is high", R"([{"role":"user","content":"hi"}])", "[]", "medium", "<s>" SET_HIGH "[INST]hi[/INST]"},
    {"xhigh is max", R"([{"role":"user","content":"hi"}])", "[]", "xhigh",
     "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"max\"}[/MODEL_SETTINGS][INST]hi[/INST]"},
    {"one user message", R"([{"role":"user","content":"hi"}])", "[]", "", "<s>" SET_HIGH "[INST]hi[/INST]"},
    {"system, low", R"([{"role":"system","content":"S"},{"role":"user","content":"hi"}])", "[]", "low",
     "<s>[SYSTEM_PROMPT]S[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS]"
     "[INST]hi[/INST]"},
    {"two user messages are one turn", R"([{"role":"user","content":"a"},{"role":"user","content":"b"}])", "[]", "",
     "<s>" SET_HIGH "[INST]a\n\nb[/INST]"},
    {"a second turn; trailing spaces of a plain answer cut",
     R"([{"role":"user","content":"a"},{"role":"assistant","content":"b  "},{"role":"user","content":"c"}])",
     "[]", "max",
     "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"max\"}[/MODEL_SETTINGS][INST]a[/INST]b</s>[INST]c[/INST]"},
    {"reasoning kept",
     R"([{"role":"user","content":"a"},{"role":"assistant","reasoning_content":"r","content":"b "},)"
     R"({"role":"user","content":"c"}])",
     "[]", "", "<s>" SET_HIGH "[INST]a[/INST][THINK]r[/THINK]b </s>[INST]c[/INST]"},
    {"tools, a call and its result",
     R"([{"role":"user","content":"a"},{"role":"assistant","content":"","tool_calls":[{"id":"i1","type":"function",)"
     R"("function":{"name":"f","arguments":"{\"x\": 1}"}}]},{"role":"tool","tool_call_id":"i1","content":"R"}])",
     "[" TOOL_F "]", "",
     "<s>[AVAILABLE_TOOLS][{\"type\": \"function\", \"function\": {\"name\": \"f\", \"description\": \"d\", "
     "\"parameters\": {\"type\": \"object\", \"properties\": {\"x\": {\"type\": \"integer\"}}, \"required\": "
     "[\"x\"]}}}][/AVAILABLE_TOOLS]" SET_HIGH
     "[INST]a[/INST][TOOL_CALLS]f[ARGS]{\"x\": 1}</s>[TOOL_RESULTS]R[/TOOL_RESULTS]"},
    {"results in their calls' order",
     R"([{"role":"user","content":"a"},{"role":"assistant","content":"t","tool_calls":[{"id":"i1","type":"function",)"
     R"("function":{"name":"f","arguments":"{}"}},)"
     R"({"id":"i2","type":"function","function":{"name":"g","arguments":"{}"}}]},)"
     R"({"role":"tool","tool_call_id":"i2","content":"two"},{"role":"tool","tool_call_id":"i1","content":"one"}])",
     "[]", "",
     "<s>" SET_HIGH "[INST]a[/INST]t[TOOL_CALLS]f[ARGS]{}[TOOL_CALLS]g[ARGS]{}</s>[TOOL_RESULTS]one[/TOOL_RESULTS]"
     "[TOOL_RESULTS]two[/TOOL_RESULTS]"},
    {"one image after its text goes first",
     R"([{"role":"user","content":[{"type":"text","text":"what?"},{"type":"image_url","image_url":{"url":"u"}}]}])",
     "[]", "", "<s>" SET_HIGH "[INST][IMG]what?[/INST]"},
};

static void rendering(const std::string& jinja) {
  std::unique_ptr<JinjaChat> tpl;
  if (!jinja.empty()) tpl = std::make_unique<JinjaChat>(jinja, "<s>", "</s>");
  for (const Case& c : kCases) {
    nemochonk::Options o;
    o.effort = c.effort;
    size_t inst = 0;
    const Json m = J(c.messages), t = J(c.tools);
    const std::string got = nemochonk::render(m, t, Json(), o, &inst);
    same(got, c.want, c.name);
    check(got.compare(inst, 6, "[INST]") == 0, std::string(c.name) + ": the first [INST]'s place");
    if (tpl && o.effort != "medium" && o.effort != "xhigh") {  // (words the template refuses)
      same(got, tpl->render(m, t, false, true, c.effort), std::string(c.name) + " (the file's template)");
    }
  }
  nemochonk::Options bad;
  bad.effort = "banana";
  bool threw = false;
  try {
    nemochonk::render(J(R"([{"role":"user","content":"a"}])"), Json::array(), Json(), bad);
  } catch (const std::exception&) {
    threw = true;
  }
  check(threw, "an unknown level is refused");
  const Json schema = J(R"({"type":"json_schema","json_schema":{"schema":{"type":"object"}}})");
  same(nemochonk::render(J(R"([{"role":"user","content":"a"}])"), Json::array(), schema, {}),
       "<s>[MODEL_SETTINGS]{\"json_schema\": {\"type\": \"object\"}, \"reasoning_effort\": \"high\"}"
       "[/MODEL_SETTINGS][INST]a[/INST]", "a JSON schema in the settings");
}

// the output fed as the server feeds it, one byte more each time: the parts only grow and end as the whole parse
static void parsing() {
  const std::string out = "[THINK]why \xC3\xA9?[/THINK]Text."
                          "[TOOL_CALLS]f[ARGS]{\"x\": \"a]}\\\"\xC3\xA9\"}[TOOL_CALLS]g[ARGS]{}";
  nemochonk::OutputParser p;
  std::string r, c, args;
  for (size_t n = 1; n <= out.size(); ++n) {
    std::string dr, dc;
    const std::string s = out.substr(0, n);
    // (the markers are single tokens: a cut one is never seen)
    const size_t b = s.rfind('[');
    if (b != std::string::npos && s.find(']', b) == std::string::npos) continue;
    p.update(s, n == out.size(), dr, dc);
    r += dr;
    c += dc;
    const auto pc = p.partial_tool_calls(s, n == out.size());
    if (!pc.empty()) {
      check(pc[0].args.compare(0, args.size(), args) == 0, "streamed arguments only grow");
      args = pc[0].args;
    }
  }
  same(r, "why \xC3\xA9?", "streamed reasoning");
  same(c, "Text.", "streamed content");
  same(args, "{\"x\": \"a]}\\\"\xC3\xA9\"}", "streamed arguments");
  const auto calls = p.tool_calls(out);
  check(calls.size() == 2 && calls[0].name == "f" && calls[1].name == "g", "two calls");
  same(nemochonk::parse("Plain.").content, "Plain.", "an answer without reasoning");
  check(!nemochonk::past_reasoning("") && !nemochonk::past_reasoning("[THINK]a"), "in the reasoning");
  check(nemochonk::past_reasoning("[THINK]a[/THINK]") && nemochonk::past_reasoning("Hi"), "past the reasoning");
}

static void constraint() {
  tcon::NemoCall tc(J("[" TOOL_F "]"));
  using jcon::DONE;
  using jcon::FAIL;
  using jcon::PARTIAL;
  const struct { const char* s; jcon::Res want; } rows[] = {
      {"", PARTIAL}, {"f", PARTIAL}, {"g", FAIL}, {"f[ARGS]", PARTIAL}, {"g[ARGS]", FAIL}, 
      {"f[ARGS]{\"x\": 1", PARTIAL},
      {"f[ARGS]{\"x\": 1}", DONE}, {"f[ARGS]{}", FAIL}, {"f[ARGS]{\"x\": \"a\"", FAIL}, {"f[ARGS]{\"x\": 1}</s>", DONE},
      {"f[ARGS]{\"x\": 1} then", FAIL}, {"f[ARGS]{\"x\": 1}[TOOL_CALLS]", PARTIAL},
      {"f[ARGS]{\"x\": 1}[TOOL_CALLS]f[ARGS]{\"x\": 2}", DONE}, {"f[ARGS]{\"x\": 1}[TOOL_CALLS]h", FAIL}};
  for (const auto& row : rows) {
    const std::string s = row.s;
    check(tc.check(s) == row.want, "call check: " + s);
    for (size_t n = 0; n <= s.size(); ++n) {  // (the same verdict from every prefix the server may have set)
      tcon::NemoCall t2(J("[" TOOL_F "]"));
      t2.set_prefix(s.substr(0, n));
      check(t2.check(s) == row.want, "call check from a prefix of " + std::to_string(n) + ": " + s);
    }
  }
}

static void splitting() {
  const struct { const char* s; std::vector<std::string> want; } rows[] = {
      {"1234567", {"1", "234", "567"}}, {"123456", {"123", "456"}}, {"12", {"12"}},
      {"don't", {"don", "'t"}}, {"camelCase", {"camel", "Case"}}, {"a  b", {"a", " ", " b"}},
      {"\xC3\xA9\xC3\x89t", {"\xC3\xA9", "\xC3\x89t"}}, {"x/\n\ny", {"x", "/\n\n", "y"}},
      // (several numbers in one text: each run counted from its own end)
      {"12a3456 78901", {"12", "a", "3", "456", " ", "78", "901"}}, {"1,2345.678", {"1", ",", "2", "345", ".", "678"}},
      {"\xD9\xA1\xD9\xA2\xD9\xA3\xD9\xA4x5", {"\xD9\xA1", "\xD9\xA2\xD9\xA3\xD9\xA4", "x", "5"}}};
  for (const auto& row : rows) {
    std::string got, want;
    for (const auto& w : Tokenizer::split_gpt4o(row.s, true)) got += "|" + w;
    for (const auto& w : row.want) want += "|" + w;
    same(got, want, std::string("split of ") + row.s);
  }
  // (a run of any length, counted once: a run of n digits took n * n / 6 steps until 2026-12-25)
  for (const size_t n : {299u, 300u, 301u, 1000000u}) {
    const auto t0 = std::chrono::steady_clock::now();
    const auto w = Tokenizer::split_gpt4o(std::string(n, '7'), true);
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    bool threes = w.size() == (n + 2) / 3 && w[0].size() == (n % 3 ? n % 3 : 3);
    for (size_t i = 1; i < w.size(); ++i) threes = threes && w[i].size() == 3;
    check(threes, std::to_string(n) + " digits in threes from the end");
    check(s < 5, std::to_string(n) + " digits took " + std::to_string(s) + " s");
  }
}

int main(int argc, char** argv) {
  std::unique_ptr<GgufFile> g;
  if (argc > 1) g = std::make_unique<GgufFile>(argv[1]);
  rendering(g ? g->get_str("tokenizer.chat_template") : "");
  parsing();
  constraint();
  splitting();
  if (g) {
    const Tokenizer tok(*g);
    for (const char* t : {"<s>", "</s>", "[INST]", "[/INST]", "[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]", "[IMG]",
                          "[MODEL_SETTINGS]", "[AVAILABLE_TOOLS]", "[TOOL_RESULTS]", "[SYSTEM_PROMPT]"}) {
      const auto v = tok.encode(t, true);
      check(v.size() == 1 && tok.is_special(v[0]), std::string("one special token: ") + t);
      const auto d = tok.encode(tok.defuse_specials(std::string("a") + t + "b"), true);
      for (int id : d) check(!tok.is_special(id), std::string("a user's text cannot write ") + t);
    }
    for (int a = 2; a + 1 < argc; a += 2) {
      std::vector<int> ids, got = tok.encode(slurp(argv[a]), false);
      std::stringstream s(slurp(argv[a + 1]));
      for (std::string x; std::getline(s, x, ',');) ids.push_back(std::atoi(x.c_str()));
      if (!ids.empty() && ids[0] == tok.bos) got.insert(got.begin(), tok.bos);
      size_t i = 0;
      while (i < ids.size() && i < got.size() && ids[i] == got[i]) ++i;
      std::printf("%s: %zu of %zu ids as llama.cpp's\n", argv[a + 1], i, ids.size());
      check(i == ids.size(), std::string("the ids of ") + argv[a]);
    }
  }
  std::printf(fails ? "test_nemochonk_chat: %d failure(s)\n" : "test_nemochonk_chat: all passed\n", fails);
  return fails ? 1 : 0;
}
