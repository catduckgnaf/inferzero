// DeepSeek-V4.1's chat format (src/chat_deepseek.h): prompts and answers worked by hand from the model repository's
// encoding/encoding.py. In the texts here a bar stands for U+FF5C and _ in a sentence token for U+2581 (fw()).
#include "../src/chat_deepseek.h"
#include "../src/tokenizer.h"
#include <cstdio>
#include <string>

static int fails = 0;
static void check(const std::string& got, const std::string& want, const std::string& what) {
  if (got == want) return;
  std::printf("FAIL %s\n  got  [%s]\n  want [%s]\n", what.c_str(), got.c_str(), want.c_str());
  ++fails;
}
static std::string fw(std::string s) {
  auto all = [&](const std::string& a, const std::string& b) {
    for (size_t p = 0; (p = s.find(a, p)) != std::string::npos; p += b.size()) s.replace(p, a.size(), b);
  };
  all("|", "\xEF\xBD\x9C");
  all("_of_", "\xE2\x96\x81of\xE2\x96\x81");
  return s;
}
static Json J(const std::string& s) { return Json::parse(s); }
static std::string effort(int n) {
  return "<|System|>Reasoning Effort: " + std::to_string(n) +
         " (range 1-100, the higher the value, the more thorough the reasoning)\n\n";
}
static const std::string kB = "<|begin_of_sentence|>", kE = "<|end_of_sentence|>";

static const std::string kTool = R"({"name": "get", "description": "D", "parameters": {"type": "object"}})";
static const std::string kSpec = deepseek::kTools + kTool + "\n\nYou MUST strictly follow the above defined tool name "
                                 "and parameter schemas to invoke tool calls.\n";

static void prompt(const std::string& msgs, const std::string& tools, bool think, const std::string& eff,
                   const std::string& want, const std::string& what) {
  std::string got;
  try {
    got = deepseek::render(J(msgs), J(tools), think, J(eff));
  } catch (const std::exception& e) {
    got = std::string("error: ") + e.what();
  }
  std::string w = fw(want);  // (@: the tools' text, put in after fw: it has a plain bar of its own)
  const size_t at = w.find('@');
  if (at != std::string::npos) w.replace(at, 1, kSpec);
  check(got, w, what);
}

static void answer(const std::string& raw, bool think, const std::string& reasoning, const std::string& content,
                   const std::string& calls, const std::string& what) {
  const std::string s = fw(raw);
  const auto p = deepseek::parse(s, think);
  std::string c;
  for (const auto& t : p.tool_calls) c += t.name + t.arguments.dump() + ";";
  check(p.reasoning, fw(reasoning), what + ": reasoning");
  check(p.content, fw(content), what + ": content");
  check(c, fw(calls), what + ": calls");
  // streamed byte by byte: the pieces add up to the whole, nothing taken back
  deepseek::OutputParser st(think);
  std::string r, t, dr, dc;
  size_t n = 0;
  for (size_t i = 1; i <= s.size(); ++i) {
    st.update(s.substr(0, i), false, dr, dc);
    r += dr, t += dc;
    const auto partial = st.partial_tool_calls(s.substr(0, i), false);
    const size_t k = partial.size();
    if (k < n) check("fewer calls", "more", what + ": streamed calls");
    if (k > p.tool_calls.size()) check("extra call", "none", what + ": streamed calls");
    for (size_t j = 0; j < k && j < p.tool_calls.size(); ++j) {
      check(partial[j].name, p.tool_calls[j].name, what + ": streamed name");
      check(partial[j].args, p.tool_calls[j].arguments.dump(), what + ": streamed arguments");
    }
    n = k;
  }
  st.update(s, true, dr, dc);
  check(std::to_string(st.partial_tool_calls(s, true).size()), std::to_string(p.tool_calls.size()),
        what + ": final streamed calls");
  check(r + dr, p.reasoning, what + ": streamed reasoning");
  check(t + dc, p.content, what + ": streamed content");
}

int main() {
  const std::string q = R"([{"role":"user","content":"Hi"}])";
  prompt(q, "null", true, "null", kB + effort(75) + "<|User|>Hi<|Assistant|><think>", "thinking");
  prompt(q, "null", false, "null", kB + "<|User|>Hi<|Assistant|></think>", "no thinking");
  prompt(q, "null", true, "\"low\"", kB + effort(50) + "<|User|>Hi<|Assistant|><think>", "effort low");
  prompt(q, "null", true, "33", kB + effort(33) + "<|User|>Hi<|Assistant|><think>", "effort 33");
  prompt(q, "null", true, "0", "error: Invalid reasoning_effort for DeepSeek-V4.1: a whole number from 1 to 100, or "
         "one of low, medium, high, max", "effort 0");
  prompt(R"([{"role":"system","content":"S"},{"role":"user","content":"Hi"}])", "null", false, "null",
         kB + "<|System|>S<|User|>Hi<|Assistant|></think>", "system, no thinking");
  // earlier reasoning is dropped without tools; the turn before the last user message opens with </think>
  const std::string two = R"([{"role":"system","content":"S"},{"role":"user","content":"A"},)"
                          R"({"role":"assistant","reasoning_content":"R","content":"B"},)"
                          R"({"role":"user","content":"C"}])";
  prompt(two, "null", true, "null",
         kB + effort(75) + "S<|User|>A<|Assistant|></think>B" + kE + "<|User|>C<|Assistant|><think>", "two turns");
  // a system message in between opens an answer; user messages in a row are one turn
  prompt(R"([{"role":"user","content":"A"},{"role":"user","content":"B"},{"role":"system","content":"S"}])", "null",
         false, "null", kB + "<|User|>A\n\nB<|System|>S<|Assistant|></think>", "a system message last");

  // tools: in the first system turn, an empty one when there is none; the reasoning stays; results in call order
  const std::string tools = R"([{"type":"function","function":)" + kTool + "}]";
  prompt(R"([{"role":"user","content":"A"},{"role":"assistant","reasoning_content":"R","content":"","tool_calls":[)"
         R"({"id":"1","type":"function","function":{"name":"get",)"
         R"("arguments":"{\"c\":\"x y\",\"n\":2,\"l\":[1,\"a\"]}"}},)"
         R"({"id":"2","type":"function","function":{"name":"get","arguments":"{}"}}]},)"
         R"({"role":"tool","tool_call_id":"2","content":"r2"},{"role":"tool","tool_call_id":"1","content":"r1"}])",
         tools, true, "null",
         kB + effort(75) + "\n\n@<|User|>A<|Assistant|><think>R</think>\n\n<|DSML| calls>\n"
         "<|DSML| invoke name=\"get\">\n<|DSML| parameter name=\"c\" string=\"true\">x y</|DSML| parameter>\n"
         "<|DSML| parameter name=\"n\" string=\"false\">2</|DSML| parameter>\n"
         "<|DSML| parameter name=\"l\" string=\"false\">[1, \"a\"]</|DSML| parameter>\n</|DSML| invoke>\n"
         "<|DSML| invoke name=\"get\">\n\n</|DSML| invoke>\n</|DSML| calls>" + kE +
         "<|User|><tool_result>r1</tool_result>\n\n<tool_result>r2</tool_result><|Assistant|><think>",
         "tool calls and results");

  answer("R</think>Hello" + kE, true, "R", "Hello", "", "reasoning and answer");
  answer("Hello\n\nthere", false, "", "Hello\n\nthere", "", "answer alone");
  answer("still thinking", true, "still thinking", "", "", "cut off in the reasoning");
  const std::string call = "\n\n<|DSML| calls>\n<|DSML| invoke name=\"get\">\n"
                           "<|DSML| parameter name=\"c\" string=\"true\">2</|DSML| parameter>\n"
                           "<|DSML| parameter name=\"n\" string=\"false\">2</|DSML| parameter>\n</|DSML| invoke>\n";
  const std::string done = R"(get{"c":"2","n":2};)";
  answer("R</think>Let me look." + call + "</|DSML| calls>" + kE, true, "R", "Let me look.", done, "a call");
  answer("R</think>" + call + "<|DSML| invoke name=\"b\">\n</|DSML| invoke>\n</|DSML| calls>" + kE, true, "R", "",
         done + "b{};", "two calls");
  answer("R</think>" + call + "<|DSML| invoke name=\"b\">\n<|DSML| para", true, "R", "", done,
         "cut off in the second call");
  answer("R" + call + "</|DSML| calls>" + kE, true, "R", "", done, "a call with no </think>");
  const std::string quoted = "like" + call + "</|DSML| calls> so";
  answer(quoted + "</think>Yes" + kE, true, quoted, "Yes", "", "a call the reasoning quotes");
  answer("<|DSML| calls>\nnothing", false, "", "<|DSML| calls>\nnothing", "", "no call in the block: kept as text");
  const std::string open = "<|DSML| calls>\n", close = "</|DSML| calls>";
  const std::string cut = "<|DSML| invoke name=\"cut\">\n"
                          "<|DSML| parameter name=\"x\" string=\"true\">one</|DSML| parameter>\n";
  const std::string next = "<|DSML| invoke name=\"next\">\n"
                           "<|DSML| parameter name=\"y\" string=\"true\"></|DSML| parameter>\n"
                           "<|DSML| parameter name=\"z\" string=\"false\">null</|DSML| parameter>\n"
                           "</|DSML| invoke>\n";
  const std::string parsed = R"(next{"y":"","z":null};)";
  answer(open + cut, false, "", open + cut, "", "cut after a whole parameter");
  answer(call + cut, false, "", "", done, "cut after a whole parameter in a second invoke");
  answer(open + cut + close + next, false, "", open + cut + close + next, "", "nothing borrowed past the block");
  answer(open + next + close + "ignored" + next, false, "", "", parsed, "no calls past the block");
  answer(open + cut + next + close, false, "", "", parsed, "no invoke close before another call");
  answer(call + cut + "bad</|DSML| invoke>\n" + next + close, false, "", "", done + parsed,
         "bad middle call skipped");
  answer(open + "<|DSML| invoke name=\"lost\n" + next + close, false, "", "", parsed, "unclosed name");
  answer(open + cut + "<|DSML| parameter name=\"bad\" string=\"true\">lost\n" + next + close,
         false, "", "", parsed, "unclosed value before another call");
  answer(open + cut + "<|DSML| parameter name=\"a\" string=\"bad\">x</|DSML| parameter></|DSML| invoke>" +
             next + close, false, "", "", parsed, "bad flag");
  answer(open + next, false, "", "", parsed, "complete invoke before a cut block");
  answer("<|DSML| calls>\n<|DSML| invoke name=\"get\">\n<|DSML| parameter name=\"n\" string=\"false\">two</|DSML| "
         "parameter>\n</|DSML| invoke>\n</|DSML| calls>", false, "", "", R"(get{"n":"two"};)",
         "a value that is not JSON");

  // the tool marker has no '<' of its own and is one token all the same; in a user's text it is none
  {
    const std::string bar = deepseek::kDsml;
    const Tokenizer tk({"<", bar, " ", "c", "<think>"}, {1, 4, 1, 1, 4}, {}, true);
    const auto ids = tk.encode("<" + bar + "c<think>" + bar);
    check(ids == std::vector<int>{0, 1, 3, 4, 1} ? "ok" : "no", "ok", "the tool marker is one token");
    bool found = false;
    for (int id : tk.encode(tk.defuse_specials("<" + bar + "c<think>"))) found = found || id == 1 || id == 4;
    check(found ? "found" : "none", "none", "markers in a user's text");
  }

  if (fails) return std::printf("%d FAILED\n", fails), 1;
  std::printf("ALL OK\n");
  return 0;
}
