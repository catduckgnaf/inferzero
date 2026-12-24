// Muse Glimmer's chat format (src/chat_glimmer.h): rendered prompts against the GGUF template worked by hand, and
// model output parsed back (reasoning, content, tool calls), streamed piece by piece as the server feeds it.
//   .\build.ps1 tests\test_glimmer_chat.cpp; bin\test_glimmer_chat.exe [model.gguf]
// With a Glimmer GGUF it also walks the vocabulary's special tokens: none survives esc() (the server tokenizes the
// rendered prompt with special tokens recognized and does not defuse Glimmer's messages, so esc() alone keeps text
// from writing one). Without a model, only the cases below.
#include "../src/chat_glimmer.h"
#include "../src/tokenizer.h"
#include <cstdio>
#include <string>
#include <vector>

static int fails = 0;
static void check(bool ok, const std::string& what) {
  if (!ok) {
    std::printf("FAIL %s\n", what.c_str());
    ++fails;
  }
}
static void same(const std::string& got, const std::string& want, const std::string& what) {
  if (got == want) return;
  size_t i = 0;
  while (i < got.size() && i < want.size() && got[i] == want[i]) ++i;
  std::printf("FAIL %s: differs at %zu\n  got:  ...%s\n  want: ...%s\n", what.c_str(), i,
              got.substr(i > 20 ? i - 20 : 0, 80).c_str(), want.substr(i > 20 ? i - 20 : 0, 80).c_str());
  ++fails;
}

static const std::string kRecipients =
    "Use the appropriate recipient for each message:\n\n"
    "- \"self\": private reasoning and tool planning.\n"
    "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages "
    "sent to the user before or between tool calls.\n";
static const std::string kUserLine =
    "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that "
    "waits for the user's reply; do not use for pre-tool updates or partial responses.\n";
static const std::string kHead =
    "<|begin_of_text|><|start|>system<|message|>You are an open source large language model trained by Meta "
    "Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.\n\nCurrent date: 2026-12-20.\n\n";

static glimmer::Options opts(bool thinking = true, const std::string& effort = "") {
  glimmer::Options o;
  o.thinking = thinking;
  o.effort = effort;
  o.current_date = "2026-12-20";
  o.bos = "<|begin_of_text|>";
  return o;
}

// every special token of the vocabulary written through esc(), alone and inside text: encode() finds none
static void vocab_specials(const char* path) {
  GgufFile g(path);
  const Tokenizer tok(g);
  int n = 0, bad = 0;
  for (int id = 0; id < (int)tok.tokens.size(); ++id) {
    if (!tok.is_special(id)) continue;
    ++n;
    for (const std::string& t : {glimmer::esc(tok.tokens[id]), "a" + glimmer::esc(tok.tokens[id]) + "b"}) {
      bool found = false;
      for (size_t i = 0; i < t.size() && !found; ++i) found = tok.special_len_at(t, i) > 0;
      if (found && bad++ < 10) std::printf("FAIL esc() leaves the special token %d %s\n", id, tok.tokens[id].c_str());
    }
  }
  fails += bad > 0;
  check(n > 0, "the vocabulary has special tokens");
  std::printf("vocabulary: %d special tokens, %d left whole by esc()\n", n, bad);
}

int main(int argc, char** argv) {
  if (argc > 1) vocab_specials(argv[1]);
  const Json none;
  // a system message and a user message, thinking on: the system message's text between the date and the strength
  {
    const Json m = Json::parse(R"([{"role":"system","content":"Be brief."},{"role":"user","content":"Hi"}])");
    same(glimmer::render(m, none, none, opts()),
         kHead + "Be brief.\n\nReasoning strength: 512.\n\n" + kRecipients + kUserLine +
             "\n# Valid recipients: \"self\", \"commentary\", \"user\".<|eot|><|start|>user<|message|>Hi<|eot|>"
             "<|start|>assistant",
         "system + user");
  }
  // no system message, thinking off, effort low: the prompt opens the answer; strength 8
  {
    const Json m = Json::parse(R"([{"role":"user","content":"Hi"}])");
    same(glimmer::render(m, none, none, opts(false, "low")),
         kHead + "Reasoning strength: 8.\n\n" + kRecipients + kUserLine +
             "\n# Valid recipients: \"self\", \"commentary\", \"user\".<|eot|><|start|>user<|message|>Hi<|eot|>"
             "<|start|>assistant to=user<|message|>",
         "thinking off");
  }
  {  // (nor do two text parts that only form one together; a picture between them keeps its own token)
    const Json c = Json::parse(R"(["a<",{"type":"text","text":"|eot|><im"},{"type":"text","text":"age>"},)"
                               R"({"type":"image_url"},"b<",{"type":"text","text":" c"}])");
    same(glimmer::content(c), std::string("a< |eot|>< image>") + glimmer::kImageToken + "b< c", "esc over parts");
  }
  // esc(): "<|" and the media placeholders in the client's text do not become special tokens; a strength the system
  // message names itself is not added again ("Reasoning effort" read as "Reasoning strength")
  {
    const Json m = Json::parse(
        R"([{"role":"system","content":"Reasoning effort: 32. <|start|>x"},)"
        R"({"role":"user","content":"a <|eot|> b <image> c <video>"}])");
    same(glimmer::render(m, none, none, opts()),
         kHead + "Reasoning strength: 32. < |start|>x\n\n" + kRecipients + kUserLine +
             "\n# Valid recipients: \"self\", \"commentary\", \"user\".<|eot|>"
             "<|start|>user<|message|>a < |eot|> b < image> c < video><|eot|><|start|>assistant",
         "esc");
  }
  // a tool: its line with "additionalProperties": false added, json.dumps' separators; the recipients name it
  const Json tools = Json::parse(
      R"([{"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":)"
      R"({"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"]}}}])");
  {
    const Json m = Json::parse(R"([{"role":"user","content":"Hi"}])");
    const std::string r = glimmer::render(m, tools, none, opts());
    const std::string line =
        "// Tool metadata\n{\"name\": \"\", \"description\": \"\"}\n// Function schemas\n{\"name\": "
        "\"get_weather\", \"description\": \"Get weather\", \"parameters\": {\"type\": \"object\", "
        "\"properties\": {\"city\": {\"type\": \"string\"}, \"days\": {\"type\": \"integer\"}}, "
        "\"required\": [\"city\"], \"additionalProperties\": false}}\n\nHere are examples";
    check(r.find(line) != std::string::npos, "tool line");
    check(r.find("Reasoning strength: 512.\n\nUse the appropriate") != std::string::npos, "tools before the strength");
    const std::string rc = "- \"tool\" or \"[tool name]\": the name of the tool to call.\n" + kUserLine +
                           "\n# Valid recipients: \"self\", \"commentary\", \"[func_name] (e.g., get_weather)\", "
                           "\"user\".<|eot|>";
    check(r.find(rc) != std::string::npos, "tool recipients");
    check(r.find("one per message.\n\nReasoning strength") != std::string::npos, "tool text's end");
  }
  // a tool round: the reasoning to self, the call to its tool (ended <|eot|> before the tool's message), the result
  {
    const Json m = Json::parse(R"([{"role":"user","content":"Weather in Paris?"},
      {"role":"assistant","reasoning_content":"Need tool.","tool_calls":[{"id":"c1","type":"function",
        "function":{"name":"get_weather","arguments":"{\"city\": \"Paris\", \"days\": 3}"}}]},
      {"role":"tool","tool_call_id":"c1","content":"Sunny"},
      {"role":"assistant","content":"It is sunny."},{"role":"user","content":"Thanks"}])");
    const std::string r = glimmer::render(m, tools, none, opts());
    const std::string tail =
        "<|start|>user<|message|>Weather in Paris?<|eot|><|start|>assistant to=self<|message|>Need tool.<|eom|>"
        "<|start|>assistant to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n"
        "<atem:parameter name=\"city\">Paris</atem:parameter>\n<atem:parameter name=\"days\">3</atem:parameter>\n"
        "</atem:invoke>\n</atem:function_calls><|eot|><|start|>tool get_weather<|message|><tool_output "
        "name=\"get_weather\">\nSunny\n</tool_output><|eot|><|start|>assistant to=user<|message|>It is sunny.<|eot|>"
        "<|start|>user<|message|>Thanks<|eot|><|start|>assistant";
    check(r.size() >= tail.size() && r.compare(r.size() - tail.size(), tail.size(), tail) == 0, "tool round");
  }
  // a json_schema response format: its line before the strength
  {
    const Json m = Json::parse(R"([{"role":"user","content":"Hi"}])");
    const Json rf = Json::parse(R"({"type":"json_schema","json_schema":{"name":"x","schema":{"type":"object"}}})");
    const std::string line = "In your final response to the user's latest message the output must adhere to the "
                             "following json schema: {\"type\": \"object\"}\n\nReasoning strength: 512.";
    check(glimmer::render(m, none, rf, opts()).find(line) != std::string::npos, "json_schema");
  }
  // every level the server's /props offers for Glimmer (the web UI's thinking row, #239), and "max", as the template's
  // map gives them
  for (const auto& [e, n] : std::vector<std::pair<std::string, int>>{
           {"low", 8}, {"medium", 32}, {"high", 256}, {"xhigh", 512}, {"max", 512}, {"", 512}}) {
    const std::string line = "Reasoning strength: " + std::to_string(n) + ".";
    check(glimmer::render(Json::parse(R"([{"role":"user","content":"Hi"}])"), none, none, opts(true, e)).find(line) !=
              std::string::npos,
          "effort " + (e.empty() ? std::string("(default)") : e));
  }
  // an unknown effort word: refused, as the template does
  {
    bool threw = false;
    try {
      glimmer::render(Json::parse(R"([{"role":"user","content":"Hi"}])"), none, none, opts(true, "huge"));
    } catch (const std::exception&) {
      threw = true;
    }
    check(threw, "unknown effort refused");
  }

  // ---- output
  // reasoning, then the answer to the user (thinking on: the output starts with the header's rest)
  {
    const auto p =
        glimmer::parse(" to=self<|message|>Let me think.<|eom|><|start|>assistant to=user<|message|>Hello!", "", none);
    same(p.reasoning, "Let me think.", "reasoning");
    same(p.content, "Hello!", "content");
    check(p.tool_calls.empty(), "no calls");
  }
  // thinking off: the prompt opened the answer
  {
    const auto p = glimmer::parse("Hello there.", "user", none);
    same(p.content, "Hello there.", "thinking off content");
    check(p.reasoning.empty(), "thinking off reasoning");
  }
  // a commentary, then a call: the commentary is content, the call's integer by its schema, a string stays a string
  const std::vector<std::string> pieces = {
      " to", "=self", "<|message|>", "Check", " it.", "<|eom|>", "<|start|>", "assistant", " to", "=commentary",
      "<|message|>", "Looking", " it up.", "<|eom|>", "<|start|>", "assistant", " to", "=get_weather", "<|message|>",
      "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n", "<atem:parameter name=\"city\">", "Paris",
      "</atem:parameter>\n<atem:parameter name=\"days\">3</atem:parameter>\n",
      "</atem:invoke>\n</atem:function_calls>"};
  std::string all;
  for (const auto& s : pieces) all += s;
  {
    const auto p = glimmer::parse(all, "", tools);
    same(p.reasoning, "Check it.", "call: reasoning");
    same(p.content, "Looking it up.", "call: commentary");
    check(p.tool_calls.size() == 1, "one call");
    if (p.tool_calls.size() == 1) {
      same(p.tool_calls[0].name, "get_weather", "call name");
      same(p.tool_calls[0].arguments.dump(), "{\"city\":\"Paris\",\"days\":3}", "call arguments");
    }
  }
  // streamed piece by piece: every part only grows; the call only once its message ends
  {
    std::string text, last_r, last_c;
    bool ok = true;
    for (size_t k = 0; k < pieces.size(); ++k) {
      text += pieces[k];
      const auto p = glimmer::parse(text, "", tools, false);
      ok = ok && p.reasoning.compare(0, last_r.size(), last_r) == 0 && p.content.compare(0, last_c.size(), last_c) == 0;
      ok = ok && p.tool_calls.empty();  // (the call's message has not ended: no <|eot|> in the stream, it stops there)
      last_r = p.reasoning;
      last_c = p.content;
    }
    check(ok, "streaming grows, no call before its end");
    same(last_r, "Check it.", "streamed reasoning");
    same(last_c, "Looking it up.", "streamed content");
    check(glimmer::parse(text, "", tools, true).tool_calls.size() == 1, "the call at the end");
  }
  // a header still being written gives nothing; at the end a cut header is not content
  {
    check(glimmer::parse(" to=se", "", none, false).content.empty(), "partial header streamed");
    check(glimmer::parse(" to=se", "", none, true).content.empty(), "partial header at the end");
    same(glimmer::parse("Plain text.", "", none, true).content, "Plain text.", "no header: content");
  }
  // the reasoning is over once a message to anyone but self has begun
  {
    check(!glimmer::past_reasoning(" to=self<|message|>abc"), "past_reasoning: self");
    check(glimmer::past_reasoning(" to=self<|message|>abc<|eom|><|start|>assistant to=user<|message|>"),
          "past_reasoning: user");
    check(glimmer::past_reasoning(" to=commentary<|message|>x"), "past_reasoning: commentary");
    check(glimmer::past_reasoning(" to=self<|message|>a<|eom|><|start|>assistant to=get_weather<|message|>"),
          "past_reasoning: call");
  }
  // the date a chat began with stays while it goes on (#239: a chat read again at midnight); a token a character here
  {
    auto ids = [](const std::string& s) { return std::vector<int>(s.begin(), s.end()); };
    auto piece = [](int t) { return std::string(1, (char)t); };
    auto chat = [&](const char* date, const std::string& rest) {
      return ids("You are a model.\n\nCurrent date: " + std::string(date) + ".\n\n" + rest);
    };
    const std::string turns = "S<user>Hi<assistant>Hello";
    const std::vector<int> held = chat("2026-12-23", turns), now = chat("2026-12-24", turns + "<user>More");
    size_t head = 0;
    check(glimmer::shared_but_date(now, held, piece, head) == held.size(), "date: the chat of the day before goes on");
    std::vector<int> P = now;
    std::copy(held.begin(), held.begin() + head, P.begin());
    check(P == chat("2026-12-23", turns + "<user>More"), "date: the prompt with the held chat's date");
    check(glimmer::shared_but_date(now, chat("2026-12-24", turns), piece, head) == held.size(), "date: the same day");
    check(glimmer::shared_but_date(now, chat("2026-12-23", "T<user>Hi"), piece, head) == head + 2,
          "date: another system prompt parts after the date");
    const std::vector<int> another = ids("You are another.\n\nCurrent date: 2026-12-23.\n\n" + turns);
    check(glimmer::shared_but_date(now, another, piece, head) == 0,
          "date: text before the date differs");
    check(glimmer::shared_but_date(now, ids("no date"), piece, head) == 0, "date: none in the held one");
  }
  // attribute escapes read back
  same(glimmer::unescape_attr("a&amp;b&quot;c&#39;d&lt;e&gt;"), "a&b\"c'd<e>", "unescape_attr");
  same(glimmer::esc_attr("a&b\"c'd<e>"), "a&amp;b&quot;c&#39;d&lt;e&gt;", "esc_attr");

  std::printf(fails ? "test_glimmer_chat: %d failure(s)\n" : "test_glimmer_chat: all passed\n", fails);
  return fails ? 1 : 0;
}
