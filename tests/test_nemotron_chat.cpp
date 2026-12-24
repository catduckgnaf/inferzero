// Nemotron-H's chat format (src/chat_nemotron.h) and its text split (tokenizer.h, llama.cpp's "tekken").
//   .\build.ps1 tests\test_nemotron_chat.cpp; bin\test_nemotron_chat.exe [model.gguf [text.txt ids.txt]...]
// With the model's GGUF the rendered prompts are compared with the file's own Jinja template, and each text's tokens
// with the ids llama.cpp gave for it (comma separated). Without one, only the cases below.
#include "../src/chat_jinja.h"
#include "../src/chat_nemotron.h"
#include "../src/tokenizer.h"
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

#define SYS0 "<|im_start|>system\n<|im_end|>\n"
#define GEN "<|im_start|>assistant\n<think>"
#define TOOLS \
  R"([{"type":"function","function":{"name":"f","description":" d ","parameters":{"type":"object","properties":)" \
  R"({"x":{"type":"integer","description":"an x","enum":[1,2]},"y":{"type":["string","null"],"minimum":1,)" \
  R"("items":{"type":"string"}}},"required":["x"],"additionalProperties":false},"strict":true}},)" \
  R"({"type":"function","function":{"name":"g"}}])"
struct Case {
  const char *name, *messages, *tools, *want;  // (want empty: only against the file's template)
  bool thinking = true;
};
static const Case kCases[] = {
    {"one user message", R"([{"role":"user","content":" hi "}])", "[]",
     SYS0 "<|im_start|>user\n hi <|im_end|>\n" GEN},
    {"thinking off", R"([{"role":"user","content":"hi"}])", "[]",
     SYS0 "<|im_start|>user\nhi<|im_end|>\n" GEN "</think>", false},
    {"a system message, a later one", R"([{"role":"system","content":"S "},{"role":"user","content":"a"},)"
     R"({"role":"system","content":"T"},{"role":"user","content":"b"}])", "[]",
     "<|im_start|>system\nS <|im_end|>\n<|im_start|>user\na<|im_end|>\n<|im_start|>system\nT<|im_end|>\n"
     "<|im_start|>user\nb<|im_end|>\n" GEN},
    {"earlier turns, with and without reasoning",
     R"([{"role":"user","content":"a"},{"role":"assistant","reasoning_content":" r\n","content":" b "},)"
     R"({"role":"user","content":"c"},{"role":"assistant","content":" d "},{"role":"user","content":"e"}])", "[]",
     SYS0 "<|im_start|>user\na<|im_end|>\n<|im_start|>assistant\n<think>r</think>b<|im_end|>\n"
     "<|im_start|>user\nc<|im_end|>\n<|im_start|>assistant\n<think></think> d<|im_end|>\n"
     "<|im_start|>user\ne<|im_end|>\n" GEN},
    {"calls and their results",
     R"([{"role":"user","content":"a"},{"role":"assistant","reasoning_content":"r","content":"","tool_calls":[)"
     R"({"id":"1","type":"function","function":{"name":"f",)"
     R"("arguments":"{\"x\": 1, \"y\": \"s\", \"z\": [1, \"q\"]}"}},)"
     R"({"id":"2","type":"function","function":{"name":"g","arguments":"{}"}}]},)"
     R"({"role":"tool","tool_call_id":"1","content":"R1"},{"role":"tool","tool_call_id":"2","content":"R2"}])", "[]",
     SYS0 "<|im_start|>user\na<|im_end|>\n<|im_start|>assistant\n<think>r</think>\n<tool_call>\n<function=f>\n"
     "<parameter=x>\n1\n</parameter>\n<parameter=y>\ns\n</parameter>\n<parameter=z>\n[1, \"q\"]\n</parameter>\n"
     "</function>\n</tool_call>\n<tool_call>\n<function=g>\n</function>\n</tool_call>\n<|im_end|>\n"
     "<|im_start|>tool\n<tool_response>\nR1\n</tool_response>\n<tool_response>\nR2\n</tool_response>\n<|im_end|>\n"
     GEN},
    {"tools", R"([{"role":"user","content":"a"}])", TOOLS, ""},
    {"tools and a system message", R"([{"role":"system","content":"S"},{"role":"user","content":"a"}])", TOOLS, ""},
    {"calls without content, then a user", R"([{"role":"user","content":"a"},{"role":"assistant","content":null,)"
     R"("tool_calls":[{"type":"function","function":{"name":"f","arguments":"{\"b\": true, \"o\": {\"k\": 1.5}}"}}]},)"
     R"({"role":"tool","content":"R"},{"role":"assistant","content":"done"},{"role":"user","content":"b"}])",
     TOOLS, ""},
};

static void rendering(const std::string& source) {
  std::unique_ptr<JinjaChat> tpl;
  if (!source.empty()) tpl = std::make_unique<JinjaChat>(source, "<s>", "<|im_end|>");
  for (const Case& c : kCases) {
    const Json m = J(c.messages), t = J(c.tools);
    nemotron::Options o;
    o.thinking = c.thinking;
    const std::string got = nemotron::render(m, t, o);
    if (*c.want) same(got, c.want, c.name);
    if (tpl) same(got, tpl->render(m, t, true, c.thinking), std::string(c.name) + " (the file's template)");
  }
  nemotron::Options cut;
  cut.keep_reasoning = false, cut.bos = "<s>";
  same(nemotron::render(J(R"([{"role":"user","content":"a"},{"role":"assistant","reasoning_content":"r",)"
                          R"("content":"b"},{"role":"user","content":"c"}])"), Json::array(), cut),
       "<s>" SYS0 "<|im_start|>user\na<|im_end|>\n<|im_start|>assistant\n<think></think>b<|im_end|>\n"
       "<|im_start|>user\nc<|im_end|>\n" GEN, "earlier reasoning dropped, the start token first");
  same(nemotron::py_str(J(R"([true, null, "it's", "a\nb", {"k": 1}])")), "[True, None, \"it's\", 'a\\nb', {'k': 1}]",
       "Python's list");
}

static void splitting() {
  const struct { const char* s; std::vector<std::string> want; } rows[] = {
      {"1234", {"1", "2", "3", "4"}}, {"a 12", {"a", " ", "1", "2"}}, {"don't", {"don", "'t"}},
      {"camelCase", {"camel", "Case"}}, {"a  b", {"a", " ", " b"}}, {"x/\n\ny", {"x", "/\n\n", "y"}}};
  for (const auto& row : rows) {
    std::string got, want;
    for (const auto& w : Tokenizer::split_gpt4o(row.s, true, true)) got += "|" + w;
    for (const auto& w : row.want) want += "|" + w;
    same(got, want, std::string("split of ") + row.s);
  }
}

int main(int argc, char** argv) {
  std::unique_ptr<GgufFile> g;
  if (argc > 1) g = std::make_unique<GgufFile>(argv[1]);
  rendering(g ? g->get_str("tokenizer.chat_template") : "");
  splitting();
  if (g) {
    const Tokenizer tok(*g);
    for (const char* t : {"<s>", "<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>"}) {
      const auto v = tok.encode(t, true);
      check(v.size() == 1 && tok.is_special(v[0]), std::string("one special token: ") + t);
    }
    for (int a = 2; a + 1 < argc; a += 2) {
      std::vector<int> ids, got = tok.encode(slurp(argv[a]), true);
      std::stringstream s(slurp(argv[a + 1]));
      for (std::string x; std::getline(s, x, ',');) ids.push_back(std::atoi(x.c_str()));
      if (!ids.empty() && ids[0] == tok.bos) got.insert(got.begin(), tok.bos);
      size_t i = 0;
      while (i < ids.size() && i < got.size() && ids[i] == got[i]) ++i;
      std::printf("%s: %zu of %zu ids as llama.cpp's\n", argv[a + 1], i, ids.size());
      check(i == ids.size() && i == got.size(), std::string("the ids of ") + argv[a]);
    }
  }
  std::printf(fails ? "test_nemotron_chat: %d failure(s)\n" : "test_nemotron_chat: all passed\n", fails);
  return fails ? 1 : 0;
}
