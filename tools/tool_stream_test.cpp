// Checks the streaming of tool calls (chat::partial_tool_calls, Inkling's parser) against
// the parsers of whole responses: for every prefix of a response, each call's streamed arguments must be a prefix of
// its final arguments, end on a whole UTF-8 character and only grow; the final arguments must be valid JSON equal to
// parse_tool_calls' (with a repeated key read as JSON readers do: the last value counts). Then the reasoning and
// content of every parser, fed a byte at a time: each piece whole UTF-8 characters, all of them the whole response's.
// usage: tool_stream_test [fuzz iterations]
#include "../src/chat_inkling.h"
#include "../src/log.h"
#include <cstdio>
#include <random>

static int failures = 0;
static void fail(const char* what, const std::string& text, size_t n, const std::string& detail) {
  if (++failures <= 10) zlog::eprintf("FAIL %s at prefix %zu/%zu: %s\n  text: %s\n", what, n, text.size(), detail.c_str(), text.c_str());
}

// A parsed object with repeated keys rebuilt the way Json::set builds it (first position, last value).
static Json dedupe(const Json& v) {
  if (v.is_array()) {
    Json a = Json::array();
    for (const Json& e : v.items()) a.push(dedupe(e));
    return a;
  }
  if (!v.is_object()) return v;
  Json o = Json::object();
  for (const auto& [k, e] : v.entries()) o.set(k, dedupe(e));
  return o;
}

template <class Partial, class Whole>
static void check(const std::string& text, Partial partial, Whole whole) {
  const std::vector<chat::PartialToolCall> fin = partial(text, true);
  const std::vector<chat::ToolCall> ref = whole(text);
  if (fin.size() != ref.size()) return fail("call count", text, text.size(), std::to_string(fin.size()) + " vs " + std::to_string(ref.size()));
  for (size_t k = 0; k < fin.size(); ++k) {
    if (fin[k].name != ref[k].name) fail("name", text, text.size(), fin[k].name + " vs " + ref[k].name);
    Json parsed;
    if (!Json::try_parse(fin[k].args, parsed)) { fail("final JSON", text, text.size(), fin[k].args); continue; }
    if (dedupe(parsed).dump() != ref[k].arguments.dump()) fail("final arguments", text, text.size(), fin[k].args + " vs " + ref[k].arguments.dump());
  }
  std::vector<chat::PartialToolCall> prev;
  for (size_t n = 0; n <= text.size(); ++n) {
    const std::vector<chat::PartialToolCall> pc = partial(text.substr(0, n), false);
    if (pc.size() > fin.size() || pc.size() < prev.size()) { fail("partial count", text, n, std::to_string(pc.size())); break; }
    for (size_t k = 0; k < pc.size(); ++k) {
      const std::string& a = pc[k].args;
      if (pc[k].name != fin[k].name) fail("partial name", text, n, pc[k].name + " vs " + fin[k].name);
      if (fin[k].args.compare(0, a.size(), a) != 0) fail("not a prefix", text, n, a + "  |  " + fin[k].args);
      if (k < prev.size() && a.size() < prev[k].args.size()) fail("shrank", text, n, a);
      if (chat::utf8_end(a, 0, a.size()) != a.size()) fail("split UTF-8", text, n, a);
    }
    if (failures > 10) return;
    prev = pc;
  }
}

int main(int argc, char** argv) {
  const int iters = argc > 1 ? atoi(argv[1]) : 3000;
  const Json tools = Json::parse(R"([
    {"type":"function","function":{"name":"write","parameters":{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}}}}},
    {"type":"function","function":{"name":"edit","parameters":{"type":"object","properties":{"path":{"type":"string"},"edits":{"type":"array"}}}}},
    {"type":"function","function":{"name":"read","parameters":{"type":"object","properties":{"path":{"type":"string"},"limit":{"type":"integer"}}}}},
    {"type":"function","function":{"name":"bash","parameters":{"type":"object","properties":{"command":{"type":"string"},"timeout":{"type":["number","null"]}}}}}])");
  auto qp = [&](const std::string& t, bool f) { return chat::partial_tool_calls(t, tools, f); };
  auto qw = [&](const std::string& t) { return chat::parse_tool_calls(t, tools); };

  const std::vector<std::string> qwen = {
    "I'll write it.\n\n<tool_call>\n<function=write>\n<parameter=path>\nsrc/a.py\n</parameter>\n<parameter=content>\n"
    "def f(x):\n\treturn \"x\\n\" + 'é 中文 😀'\n\n# </function> <parameter </tool </param\n</parameter>\n</function>\n</tool_call>",
    "<tool_call>\n<function=edit>\n<parameter=path>\nREADME.md\n</parameter>\n<parameter=edits>\n"
    "[{\"oldText\": \"a\\nb\", \"newText\": \"c\"}]\n</parameter>\n</function>\n</tool_call>",
    "<tool_call>\n<function=read>\n<parameter=path>\nx\n</parameter>\n<parameter=limit>\n40\n</parameter>\n</function>\n</tool_call>\n"
    "<tool_call>\n<function=bash>\n<parameter=command>\nls -la\n\n</parameter>\n<parameter=timeout>\nsoon\n</parameter>\n</function>\n</tool_call>",
    "<tool_call>\n<function=write>\n<parameter=path>\na\n<parameter=content>\nno closing tags\n</function>\n</tool_call>",
    "<tool_call>\n<function=write>\n<parameter=content>\ntruncated mid value \xF0\x9F\x98",
    "<tool_call>\n<function=bash>\n<parameter=command>\n\n</parameter>\n<parameter=other>\n{\"k\": [1, 2]}\n</parameter>\n</function>\n</tool_call>",
    "<tool_call>\n<function=write>\n<parameter=path>\na\n</parameter>\n<parameter=path>\nb\n</parameter>\n</function>\n</tool_call>",
    "<tool_call>\nno function here\n</tool_call>\n<tool_call>\n<function= write >\n<parameter= content >x</parameter></function></tool_call>",
    "text only, no tool call </tool_call> <function=x>",
    // an edits array that is not valid JSON (a raw line break inside a string): streamed, then repeated as a string
    "<tool_call>\n<function=edit>\n<parameter=path>\nR\n</parameter>\n<parameter=edits>\n"
    "[{\"oldText\": \"line1\nline2\", \"newText\": \"x\"}]\n</parameter>\n</function>\n</tool_call>",
    "<tool_call>\n<function=edit>\n<parameter=edits>\n[{\"oldText\": \"a\", \"newText\": 1.5e3, \"n\": null}, [true, false]]\n</parameter>\n</function>\n</tool_call>",
  };
  for (const auto& t : qwen) check(t, qp, qw);
  // array parameters stream while they are written (Pi's edit puts its whole change in `edits`): before "newText"
  // is generated, the first edit's oldText is already in the arguments
  {
    const std::string& t = qwen[1];
    const size_t cut = t.find("\"newText\"");
    const auto pc = qp(t.substr(0, cut), false);
    if (pc.empty() || pc[0].args.find("\"oldText\": \"a\\nb\"") == std::string::npos)
      fail("edits not streamed", t, cut, pc.empty() ? "none" : pc[0].args);
  }

  // Pi's tools (pi-coding-agent 1.1 with pi-unsloth-webtools, pi-browser-control and MCP codemode; parameter types as
  // Pi sends them): one call each, as Qwen writes them. Final arguments must have the schema's types, and long string
  // and array values must stream before their parameter is closed.
  {
    const Json pi = Json::parse(R"([
      {"name":"read","p":{"path":"string","offset":"number","limit":"number"}},
      {"name":"bash","p":{"command":"string","timeout":"number"}},
      {"name":"edit","p":{"path":"string","edits":"array"}},
      {"name":"write","p":{"path":"string","content":"string"}},
      {"name":"web_search","p":{"query":"string","maxResults":"number","timeoutMs":"number"}},
      {"name":"web_fetch","p":{"url":"string","maxChars":"number","timeoutMs":"number"}},
      {"name":"browser_open","p":{"url":"string","headed":"boolean","keep_open":"boolean","width":"number","height":"number"}},
      {"name":"browser_navigate","p":{"action":"string","url":"string","take_screenshot":"boolean"}},
      {"name":"browser_screenshot","p":{"highlight_interactive":"boolean","full_page":"boolean"}},
      {"name":"browser_click","p":{"target":"number","x":"number","y":"number","selector":"string","button":"string","double_click":"boolean","take_screenshot":"boolean"}},
      {"name":"browser_type","p":{"text":"string","target":"number","selector":"string","clear":"boolean","press_enter":"boolean","take_screenshot":"boolean"}},
      {"name":"browser_scroll","p":{"direction":"string","amount":"number","take_screenshot":"boolean"}},
      {"name":"browser_hover","p":{"target":"number","selector":"string","x":"number","y":"number","take_screenshot":"boolean"}},
      {"name":"browser_inspect_element","p":{"target":"number","selector":"string"}},
      {"name":"browser_console_logs","p":{"level":"string","clear":"boolean"}},
      {"name":"browser_close","p":{}},
      {"name":"codemode","p":{"code":"string"}}])");
    Json ptools = Json::array();
    for (const Json& t : pi.items()) {
      Json props = Json::object();
      for (const auto& [k, ty] : t["p"].entries()) {
        Json p = Json::object();
        p.set("type", ty);
        props.set(k, p);
      }
      Json params = Json::object();
      params.set("type", "object");
      params.set("properties", props);
      Json fn = Json::object();
      fn.set("name", t["name"]);
      fn.set("parameters", params);
      Json tool = Json::object();
      tool.set("type", "function");
      tool.set("function", fn);
      ptools.push(tool);
    }
    auto call = [](const std::string& fn, std::initializer_list<std::pair<const char*, std::string>> ps) {
      std::string s = "<tool_call>\n<function=" + fn + ">\n";
      for (const auto& [k, v] : ps) s += std::string("<parameter=") + k + ">\n" + v + "\n</parameter>\n";
      return s + "</function>\n</tool_call>";
    };
    const std::vector<std::string> calls = {
      call("read", {{"path", "src/main.py"}, {"offset", "10"}, {"limit", "40"}}),
      call("bash", {{"command", "grep -rn \"TODO\" src | head -n 20 && echo 'done \\ ok' > out.txt"}, {"timeout", "120"}}),
      call("edit", {{"path", "app/x.py"}, {"edits", "[{\"oldText\": \"x = 1\\n\", \"newText\": \"x = 2  # caf\xC3\xA9 \xE4\xB8\xAD\\n\"}, {\"oldText\": \"a\", \"newText\": \"b\"}]"}}),
      call("write", {{"path", "data/config.json"}, {"content", "{\"name\": \"test\", \"values\": [1, 2, 3]}\n<not a tag> \xF0\x9F\x98\x80"}}),
      call("web_search", {{"query", "intel arc opencl dp4a performance"}, {"maxResults", "5"}}),
      call("web_fetch", {{"url", "https://example.com/a?b=1&c=2"}, {"maxChars", "2000"}, {"timeoutMs", "15000"}}),
      call("browser_open", {{"url", "http://localhost:3000"}, {"headed", "false"}, {"keep_open", "True"}, {"width", "1280"}, {"height", "720"}}),
      call("browser_navigate", {{"action", "goto"}, {"url", "https://example.com/login"}, {"take_screenshot", "true"}}),
      call("browser_screenshot", {{"full_page", "true"}}),
      call("browser_click", {{"target", "12"}, {"button", "left"}, {"double_click", "False"}}),
      call("browser_type", {{"text", "hello \"world\"\nsecond line with </p> and <b>"}, {"selector", "#q"}, {"press_enter", "true"}}),
      call("browser_scroll", {{"direction", "down"}, {"amount", "600"}}),
      call("browser_hover", {{"selector", "a.nav[href='/docs']"}}),
      call("browser_inspect_element", {{"target", "7"}}),
      call("browser_console_logs", {{"level", "error"}, {"clear", "true"}}),
      "<tool_call>\n<function=browser_close>\n</function>\n</tool_call>",
      call("codemode", {{"code", "const r = await tools.mcp__db__lookup({ sku: \"A-17\" });\nif (r.n < 3 && r.ok) return `got ${r.n}`;"}}),
    };
    auto ppart = [&](const std::string& t, bool f) { return chat::partial_tool_calls(t, ptools, f); };
    auto pwhole = [&](const std::string& t) { return chat::parse_tool_calls(t, ptools); };
    for (size_t c = 0; c < calls.size(); ++c) {
      const std::string& t = calls[c];
      check(t, ppart, pwhole);
      const auto fin = ppart(t, true);
      Json args;
      if (fin.size() != 1 || !Json::try_parse(fin[0].args, args)) { fail("Pi tool: final arguments", t, t.size(), fin.empty() ? "none" : fin[0].args); continue; }
      const Json& types = pi[(int)c]["p"];
      const Json last = dedupe(args);  // (kept: entries() points into it)
      for (const auto& [k, v] : last.entries()) {
        const std::string ty = types[k].str();
        const bool good = ty == "string" ? v.is_string() : ty == "number" ? v.is_number() : ty == "boolean" ? v.is_bool() : ty == "array" ? v.is_array() : false;
        if (!good) fail(("Pi tool " + fin[0].name + ": type of " + k).c_str(), t, t.size(), v.dump() + " is not a " + ty);
      }
      // a long string / array value streams: half way through it, the arguments already hold its start
      for (const auto& [k, ty] : types.entries()) {
        if (ty.str() != "string" && ty.str() != "array") continue;
        const size_t ks = t.find("<parameter=" + k + ">\n");
        if (ks == std::string::npos) continue;
        const size_t vs = ks + k.size() + 13, ve = t.find("\n</parameter>", vs);
        if (ve - vs < 20) continue;
        const auto mid = ppart(t.substr(0, vs + (ve - vs) / 2), false);
        const std::string head = t.substr(vs, 6);
        const std::string want = ty.str() == "array" ? head : chat::json_str_body(head);
        if (mid.empty() || mid[0].args.find("\"" + k + "\":") == std::string::npos || mid[0].args.find(want) == std::string::npos)
          fail(("Pi tool " + fin[0].name + ": " + k + " not streamed").c_str(), t, vs + (ve - vs) / 2, mid.empty() ? "none" : mid[0].args);
      }
    }
    printf("Pi's tools: %zu calls checked\n", calls.size());
  }

  // a value that quotes a tool call (a file about tool calls): every tag of the quoted call is the value's text, with
  // real line ends and with a string's \n, and what follows it still ends the value; a lone </tool_call> ends the call
  {
    const std::string end = "\n</parameter>\n</function>\n</tool_call>", par = "\n<parameter=";
    const std::string q1 = "<tool_call>\n<function=write>" + par + "path>\nnot_real.txt" + end;
    const std::string q2 = "s = \"<tool_call>\\n<function=read>\\n<parameter=path>\\nx\\n</parameter>\\n"
                           "</function>\\n</tool_call>\";";
    const std::string q3 = "<function=read><parameter=path>x</parameter></function>";
    // (qn: a quoted call whose own value quotes a call)
    const std::string qn = "<tool_call>\n<function=write>" + par + "content>\n" + q1 + "\nb " + q3 + end;
    const std::string qnn = "<tool_call>\n<function=write>" + par + "content>\n" + qn + "\nc" + end;
    for (const std::string& v : {q1, q2, q3, "a\n" + q1 + "\nb " + q3 + "\n" + q2, q1 + "\n" + q1 + "\n\n", qn,
                                 "x " + qn + "\n" + q1 + " y", qnn,
                                 std::string("a </function> b"), q1 + "\n</function>\n" + q3,
                                 std::string("open = \"<function=\" + name;"), std::string("<function=x> alone")}) {
      const std::string t =
          "<tool_call>\n<function=write>" + par + "path>\no\n</parameter>" + par + "content>\n" + v + end;
      const std::string two = t + "\n<tool_call>\n<function=read>" + par + "path>\nx" + end;
      for (const std::string& all : {t, two}) {
        check(all, qp, qw);
        const auto c = qw(all);
        if (c.size() != (all.size() > t.size() ? 2u : 1u) || c[0].arguments["content"].str() != v)
          fail("a quoted call in a value", all, all.size(), c.empty() ? "none" : c[0].arguments.dump());
      }
    }
    // (a quoted call that is never closed: the closing tags at the response's end are the real ones)
    const std::string s1 = "<function=read>" + par + "path>", s2 = "see " + s1 + "\nx, then";
    for (const std::string& v : {s1, s2, q1 + "\n" + s1, s1 + "\n</parameter>", s1 + "\n" + q1})
      for (const char* after : {"", "\n"}) {
        const std::string t = "<tool_call>\n<function=write>" + par + "content>\n" + v + end + after;
        check(t, qp, qw);
        const auto c = qw(t);
        if (c.size() != 1 || c[0].arguments["content"].str() != v)
          fail("a quoted call never closed", t, t.size(), c.empty() ? "none" : c[0].arguments.dump());
      }
    // (and one that is never closed with further real calls after the call: they run, the value stops before them;
    //  quoted calls in the value itself are no such run, as text follows them)
    for (const std::string& v : {s1, s2, q1 + "\n" + s1, s1 + "\n" + q1, s1 + "\n" + q1 + "\n" + q1,
                                 q1 + "\n" + q1 + "\n" + s1, "see <tool_call>\n" + s1 + "\nb", qn + "\n" + s1,
                                 "a </function> b\n" + s1})
      for (const std::string& more : {std::string(), "\n" + q1, "\n" + q1 + "\n" + q1 + "\n"}) {
        const std::string t = "<tool_call>\n<function=write>" + par + "content>\n" + v + end + more;
        check(t, qp, qw);
        const auto c = qw(t);
        const size_t want = more.empty() ? 1 : more.back() == '\n' ? 3 : 2;
        if (c.size() != want || c[0].arguments["content"].str() != v || c.back().name != "write")
          fail("a quoted call never closed, then real calls", t, t.size(), c.empty() ? "none" : c[0].arguments.dump());
      }
    // (whole parts of calls in any order: what is streamed stays the start of what the whole response gives)
    std::mt19937 mix(7);
    const std::vector<std::string> parts = {q1, q3, qn, s1, end, end, "\n", "x", "</function>", qnn,
                                            "<tool_call>\n", "</parameter>",
                                            "<tool_call>\n<function=write>" + par + "content>\n", "\n</function>"};
    for (int it = 0; it < iters / 10 && failures <= 10; ++it) {
      std::string t = "<tool_call>\n<function=write>" + par + "content>\n";
      for (int n = mix() % 9; n > 0; --n) t += parts[mix() % parts.size()];
      check(t, qp, qw);
    }
    const auto lone = qw("<tool_call>\n<function=write>\n<parameter=content>\na</tool_call>");
    if (lone.size() != 1 || lone[0].arguments["content"].str() != "a") fail("a lone </tool_call>", "", 0, "");
  }

  // random responses built from tag fragments and awkward characters
  std::mt19937 rng(12345);
  const std::vector<std::string> qa = {"<tool_call>", "</tool_call>", "<function=write>", "<function=edit>", "<function=read>",
    "<parameter=path>", "<parameter=content>", "<parameter=edits>", "<parameter=limit>", "</parameter>", "</function>", "\n", "\n",
    "a", "\xC3\xA9", "\"", "\\", "{", "}", "[", "]", ",", ":", "1", " ", "<", ">", "/", "=", "</", "<para", "</tool_c", "\xF0\x9F\x98\x80"};
  for (int it = 0; it < iters && failures <= 10; ++it) {
    std::string t = "<tool_call>\n<function=write>\n";
    for (int n = rng() % 40; n > 0; --n) t += qa[rng() % qa.size()];
    check(t, qp, qw);
  }

  // Inkling 2: a call comes whole once its message ends
  inkling::OutputParser ip;
  const std::string ink = "<|message_model|><|content_thinking|>\xE8\x80\x83\xE3\x81\x88\xE3\x82\x8B \xE2\x98\x95"
                          "<|end_message|><|message_model|><|content_text|>\xE3\x81\x93\xE3\x82\x93 caf\xC3\xA9 "
                          "\xF0\x9F\x98\x80.<|end_message|>";
  const std::string ink_call = "<|message_model|>write<|content_invoke_tool_json|>{\"name\":\"write\",\"args\":{"
                               "\"content\":\"\xE4\xB8\xAD\xE6\x96\x87 \xF0\x9F\x98\x80\",\"path\":\"a\"}}"
                               "<|end_message|>";
  check(ink + ink_call, [&](const std::string& t, bool f) { return ip.partial_tool_calls(t, f); },
        [&](const std::string& t) { return ip.tool_calls(t); });

  // reasoning / content deltas, text fed byte by byte (characters split over tokens; Inkling's markers whole, each is
  // one token): every delta must be whole UTF-8 characters, and together they must be the whole response's parts (but
  // for spaces and line breaks at the ends: the line break before <tool_call> is sent before the tag is seen).
  // cut: the response stops inside a character, whose bytes are not sent
  auto check_deltas = [](chat::OutputParserBase& p, const std::string& text, bool markers = false, size_t cut = 0) {
    std::string dr, dc, r, c;
    for (size_t n = 1; n <= text.size(); ++n) {
      const size_t open = text.rfind("<|", n - 1);
      if (markers && n < text.size() && open != std::string::npos && text.find("|>", open) + 2 > n) continue;
      p.update(text.substr(0, n), n == text.size(), dr, dc);
      for (const std::string* d : {&dr, &dc})
        if (!d->empty() && (chat::utf8_end(*d, 0, d->size()) != d->size() || ((unsigned char)(*d)[0] & 0xC0) == 0x80))
          fail("delta splits a UTF-8 character", text, n, *d);
      r += dr;
      c += dc;
    }
    const std::string whole = text.substr(0, text.size() - cut);
    if (chat::trim(r) != chat::trim(p.reasoning_text(whole))) fail("streamed reasoning", text, text.size(), r);
    if (chat::trim(c) != chat::trim(p.content_text(whole))) fail("streamed content", text, text.size(), c);
  };
  const std::string qwen_text =
      "caf\xC3\xA9 \xE2\x98\x95 \xF0\x9F\x98\x80</think>\n\nAnswer \xE2\x80\x94 na\xC3\xAFve \xE2\x98\x95.";
  for (const std::string& t : {qwen_text, qwen_text + "\n\n" + qwen[0]}) {
    chat::OutputParser p(true, tools);
    check_deltas(p, t);
  }
  for (const std::string& t : {ink, ink + ink_call}) {
    inkling::OutputParser p;
    check_deltas(p, t, true);
  }
  {
    chat::OutputParser q(true, tools);
    check_deltas(q, qwen_text + " \xE4\xB8", false, 2);
    inkling::OutputParser k;
    check_deltas(k, "<|message_model|><|content_text|>\xE3\x81\x93 \xE4\xB8", true, 2);
  }

  // the parser wrappers: Qwen calls only after the reasoning
  chat::OutputParser qparser(true, tools);
  const std::string qt = "reasoning <tool_call>\n<function=read>\n</think>\n\n<tool_call>\n<function=read>\n<parameter=path>\nx\n</parameter>\n</function>\n</tool_call>";
  const auto qc = qparser.partial_tool_calls(qt, true);
  if (qc.size() != 1 || qc[0].args != "{\"path\":\"x\"}") fail("Qwen parser after </think>", qt, qt.size(), qc.empty() ? "none" : qc[0].args);

  // a reasoning that never closes (#215): complete calls at its very end count, the same streamed and whole; calls
  // it goes on after, unfinished ones and those of tools not offered stay reasoning
  {
    const std::string c1 = "<tool_call>\n<function=read>\n<parameter=path>\nx\n</parameter>\n</function>\n</tool_call>";
    const std::string c2 = "<tool_call> <function=read> <parameter=path>y</parameter> </function> </tool_call>";
    const std::string other = "<tool_call>\n<function=nosuch>\n</function>\n</tool_call>";
    struct Case { std::string text, reason, content; size_t calls; };
    const Case cases[] = {
        {"Let me read it.\n" + c1, "Let me read it.", "", 1},
        {"Let me read it. " + c2 + "\n", "Let me read it.", "", 1},
        {c1, "", "", 1},
        {"Both.\n" + c1 + "\n" + c2, "Both.", "", 2},
        {"First " + c1 + " was an example. Now: " + c2, "First " + c1 + " was an example. Now:", "", 1},
        {"As in " + c1 + " I said", "As in " + c1 + " I said", "", 0},
        {"The <tool_call> tag opens it", "The <tool_call> tag opens it", "", 0},
        {"Cut " + c1.substr(0, c1.size() - 5), "Cut " + c1.substr(0, c1.size() - 5), "", 0},
        {"None " + other, "None " + other, "", 0},
        {"Idea " + c1 + "\n</think>\n\nDone.", "Idea " + c1, "Done.", 0},
        {"Idea " + c1 + "\n</think>\n\n" + c2, "Idea " + c1, "", 1}};
    for (const Case& c : cases) {
      chat::OutputParser p(true, tools);
      std::string dr, dc, r, t, last;
      std::vector<chat::PartialToolCall> live;
      for (size_t n = 1; n <= c.text.size(); ++n) {
        const std::string part = c.text.substr(0, n);
        p.update(part, false, dr, dc);
        r += dr, t += dc;
        live = p.partial_tool_calls(part, false);
        const std::string now = live.empty() ? "" : live[0].args;
        if (now.compare(0, last.size(), last) != 0)
          fail("unclosed reasoning: a call's arguments changed", c.text, n, now);
        last = now;
      }
      p.update(c.text, true, dr, dc);
      r += dr, t += dc;
      live = p.partial_tool_calls(c.text, true);
      const auto whole = p.tool_calls(c.text);
      bool ok = whole.size() == c.calls && live.size() == c.calls &&
                chat::trim(r) == c.reason &&
                chat::trim(t) == c.content &&
                p.reasoning_text(c.text) == c.reason && p.content_text(c.text) == c.content;
      for (size_t k = 0; ok && k < c.calls; ++k) {
        Json a;
        ok = live[k].done && live[k].name == whole[k].name && Json::try_parse(live[k].args, a) &&
             a.dump() == whole[k].arguments.dump();
      }
      if (!ok)
        fail("a reasoning that never closes", c.text, c.text.size(), "reasoning [" + r + "] content [" + t + "]");
      chat::OutputParser none(true, Json::array());  // (no tools offered: all of it reasoning, as before)
      if (c.text.find("</think>") == std::string::npos &&
          (!none.tool_calls(c.text).empty() || none.reasoning_text(c.text) != chat::trim(c.text)))
        fail("a reasoning that never closes, no tools", c.text, c.text.size(), none.reasoning_text(c.text));
    }
  }

  // (#215: after the server closed a reasoning, a stop is refused until the answer holds a visible character, within
  //  the guard's tokens)
  {
    struct G { int guard; const char* answer; bool refuse; };
    const G gs[] = {{64, "", true}, {64, "\n\n", true}, {1, " \t\r\n", true}, {64, "\nOK", false},
                    {64, "<tool_call>", false}, {0, "", false}, {0, "\n", false}, {-1, "", false}};
    for (const G& g : gs)
      if (chat::refuse_early_stop(g.guard, g.answer) != g.refuse)
        fail("a stop right after a closed reasoning", g.answer, std::strlen(g.answer), std::to_string(g.guard));
  }
  if (failures) { printf("%d FAILURE(S)\n", failures); return 1; }
  printf("tool call streaming: ALL OK (%zu cases, %d random)\n", qwen.size(), iters);
  return 0;
}
