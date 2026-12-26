// CPU-only tests of the API helpers: the constrained-JSON prefix checker (tools/json_constraint.h) and the request
// translation of the other API formats (tools/api_compat.h). Build: .\build.ps1 tests\test_api_compat.cpp
#include "../tools/api_compat.h"
#include "../tools/json_constraint.h"
#include "../tools/tool_constraint.h"
#include <cstdio>

static int fails = 0;
static void expect(bool ok, const char* what) {
  printf("%s %s\n", ok ? "ok  " : "FAIL", what);
  if (!ok) ++fails;
}

int main() {
  using jcon::Checker;
  // ---- json_object
  {
    Checker c(Json::object(), true);
    expect(c.check("") == jcon::PARTIAL, "object: empty is a prefix");
    expect(c.check("  {") == jcon::PARTIAL, "object: open brace");
    expect(c.check("{\"a\": [1, 2, {\"b\": null}], \"c\": \"x\\ny\"}") == jcon::DONE, "object: nested value done");
    expect(c.check("[1]") == jcon::FAIL, "object: array at top level refused");
    expect(c.check("{\"a\": 1}}") == jcon::FAIL, "object: trailing brace refused");
    expect(c.check("{\"a\": 01}") == jcon::FAIL, "object: leading zero refused");
    expect(c.check("{\"a\": tru") == jcon::PARTIAL, "object: literal prefix");
    expect(c.check("{\"a\": trux") == jcon::FAIL, "object: bad literal");
    expect(c.check("{\"a\": \"\\u00") == jcon::PARTIAL, "object: unicode escape prefix");
    expect(c.check("{\"a\": \"\\q\"}") == jcon::FAIL, "object: bad escape");
    expect(c.check("{\"a\":1}            ") == jcon::FAIL, "object: long whitespace after the value refused");
  }
  // ---- schema
  {
    Json sc = Json::parse(R"({"type":"object","properties":{"name":{"type":"string"},"age":{"type":"integer"},
      "tags":{"type":"array","items":{"enum":["a","bb"]},"maxItems":2},"kind":{"anyOf":[{"type":"null"},{"const":"x"}]}},
      "required":["name","age"]})");
    Checker c(sc, false);
    expect(c.check("{\"name\": \"Ann\", \"age\": 30}") == jcon::DONE, "schema: required keys");
    expect(c.check("{\"name\": \"Ann\"}") == jcon::FAIL, "schema: missing required key");
    expect(c.check("{\"na") == jcon::PARTIAL, "schema: key prefix");
    expect(c.check("{\"nx") == jcon::FAIL, "schema: unknown key prefix");
    expect(c.check("{\"name\": \"A\", \"name\": \"B\"") == jcon::FAIL, "schema: duplicate key");
    expect(c.check("{\"age\": 3.5") == jcon::FAIL, "schema: integer with a fraction");
    expect(c.check("{\"age\": \"3\"") == jcon::FAIL, "schema: wrong type");
    expect(c.check("{\"name\":\"a\",\"age\":1,\"tags\":[\"b") == jcon::PARTIAL, "schema: enum prefix");
    expect(c.check("{\"name\":\"a\",\"age\":1,\"tags\":[\"c") == jcon::FAIL, "schema: not an enum value");
    expect(c.check("{\"name\":\"a\",\"age\":1,\"tags\":[\"a\",\"bb\",\"a\"") == jcon::FAIL, "schema: maxItems");
    expect(c.check("{\"name\":\"a\",\"age\":1,\"kind\":null}") == jcon::DONE, "schema: anyOf null");
    expect(c.check("{\"name\":\"a\",\"age\":1,\"kind\":\"x\"}") == jcon::DONE, "schema: anyOf const");
    expect(c.check("{\"name\":\"a\",\"age\":1,\"kind\":\"y\"") == jcon::FAIL, "schema: anyOf no branch");
    Json ref = Json::parse(R"({"$defs":{"P":{"type":"object","properties":{"x":{"type":"number"}},"required":["x"]}},
      "type":"array","items":{"$ref":"#/$defs/P"}})");
    Checker r(ref, false);
    expect(r.check("[{\"x\": -1.5e3}, {\"x\": 2}]") == jcon::DONE, "schema: $ref items");
    expect(r.check("[{\"y\": 1}]") == jcon::FAIL, "schema: $ref unknown key");
    // escapes in keys and enums (#80, StealthDrifter: "message_\u000" passed as a prefix of message_kind, and a
    // finished \u escape read as '?', so the answer stopped with no token allowed)
    Json mk = Json::parse(R"({"type":"object","properties":{"message_kind":{"type":"string","enum":["story_turn"]},
      "content":{"type":"string"}},"required":["message_kind","content"],"additionalProperties":false})");
    Checker m(mk, false);
    expect(m.check("{\"message_\\u000") == jcon::FAIL, "escape: a key's \\u escape that cannot become the next character");
    expect(m.check("{\"message_\\") == jcon::FAIL && m.check("{\"message_\\u006b") == jcon::FAIL,
           "escape: a printable ASCII letter escaped is refused (the model writes the letter)");
    expect(m.check("{\"message_kind\": \"story_turn\", \"content\": \"\\u00e9\\ud83d\\ude00 \\u0027\"}") == jcon::FAIL,
           "escape: \\u0027 refused in a value too");
    expect(m.check("{\"message_kind\": \"story_turn\", \"content\": \"\\u00e9\\ud83d\\ude00\\n\\\"\"}") == jcon::DONE,
           "escape: a string with \\u00e9, a surrogate pair and short escapes");
    Json cafe = Json::parse(R"({"type":"object","properties":{"k":{"enum":["caf\u00e9","x\"y"]}},"required":["k"]})");
    Checker cf(cafe, false);
    expect(cf.check("{\"k\": \"caf\\u00e9\"}") == jcon::DONE && cf.check("{\"k\": \"caf\xC3\xA9\"}") == jcon::DONE,
           "escape: an enum value with \\u00e9 or the raw UTF-8");
    expect(cf.check("{\"k\": \"caf\\u00") == jcon::PARTIAL && cf.check("{\"k\": \"caf\\u00e") == jcon::PARTIAL &&
           cf.check("{\"k\": \"caf\\u00f") == jcon::FAIL, "escape: an enum prefix inside an escape, and one that cannot match");
    expect(cf.check("{\"k\": \"x\\\"y\"}") == jcon::DONE && cf.check("{\"k\": \"x\\") == jcon::PARTIAL, "escape: a quote in an enum value");
    expect(m.check("{\"message_kind\": \"story_turn\", \"content\": \"x\", \"extra\": 1}") == jcon::FAIL,
           "additionalProperties false: another key refused");
    // the same object inside anyOf under "reply" (#80 also saw extra keys there)
    Json an = Json::parse(R"({"type":"object","properties":{"reply":{"anyOf":[{"type":"object","properties":{
      "message_kind":{"type":"string","enum":["story_turn"]},"content":{"type":"string"}},"required":["message_kind","content"],
      "additionalProperties":false},{"type":"null"}]}},"required":["reply"],"additionalProperties":false})");
    Checker a(an, false);
    expect(a.check("{\"reply\": {\"message_kind\": \"story_turn\", \"content\": \"x\", \"ex") == jcon::FAIL,
           "anyOf: an extra key under additionalProperties false refused");
    expect(a.check("{\"reply\": {\"message_kind\": \"story_turn\", \"content\": \"x\"}}") == jcon::DONE, "anyOf: the object done");
    expect(a.check("{\"reply\": null}") == jcon::DONE, "anyOf: the null branch");
    // the memo of completed values (set_prefix): every prefix of an answer gives the same verdict with and without it,
    // and a later answer that does not extend the prefix is not misread
    {
      const std::string full = "{\"reply\": {\"message_kind\": \"story_turn\", \"content\": \"a long \\\"quoted\\\" text, 12 and 3.5\"}}";
      Checker plain(an, false), memo(an, false);
      bool same = true;
      for (size_t n = 0; n <= full.size(); ++n) {
        memo.set_prefix(full.substr(0, n));
        for (const char* tail : {"", "x", "\"", "}", ",", " "}) {
          const std::string s = full.substr(0, n) + tail;
          same = same && plain.check(s) == memo.check(s);
        }
      }
      memo.set_prefix("{\"reply\": nu");
      same = same && memo.check("{\"reply\": null}") == jcon::DONE && memo.check("{\"reply\": nuX") == jcon::FAIL;
      expect(same, "memo: the same verdict on every prefix and its continuations");
      Json nums = Json::parse(R"({"type":"object","properties":{"a":{"type":"array","items":{"type":"number"}}},"required":["a"]})");
      Checker np(nums, false), nm(nums, false);
      const std::string t = "{\"a\": [1, 23, 4.5e2, -7, 100]}";
      bool same2 = true;
      for (size_t n = 0; n <= t.size(); ++n) {
        nm.set_prefix(t.substr(0, n));
        for (const char* tail : {"", "1", "]", ",", "."}) {
          const std::string s = t.substr(0, n) + tail;
          same2 = same2 && np.check(s) == nm.check(s);
        }
      }
      expect(same2, "memo: numbers ending at the prefix's end are not kept as done");
    }
  }
  // ---- request translation
  {
    Json out;
    std::string err;
    Json oll = Json::parse(R"({"model":"qwen3.6-35b-a3b:latest","messages":[{"role":"user","content":"hi","images":["QUJD"]},
      {"role":"assistant","content":"","tool_calls":[{"function":{"name":"f","arguments":{"a":1}}}]},
      {"role":"tool","content":"42","tool_name":"f"}],"options":{"temperature":0.2,"num_predict":50},"think":false})");
    expect(apic::to_chat("ollama_chat", oll, out, err), "ollama: translated");
    expect(out["model"].str() == "qwen3.6-35b-a3b", "ollama: tag stripped");
    expect(out["messages"][0]["content"][1]["type"].str() == "image_url", "ollama: image part");
    expect(out["messages"][1]["tool_calls"][0]["function"]["arguments"].str() == "{\"a\":1}", "ollama: tool call arguments");
    expect(out["messages"][2]["tool_call_id"].str() == out["messages"][1]["tool_calls"][0]["id"].str(), "ollama: tool result id");
    expect(out["max_tokens"].as_int() == 50 && out["enable_thinking"].is_bool() && out["stream"].as_bool(), "ollama: options");
    Json ant = Json::parse(R"({"model":"m","max_tokens":100,"system":[{"type":"text","text":"S"}],"messages":[
      {"role":"user","content":[{"type":"text","text":"q"},{"type":"image","source":{"type":"base64","media_type":"image/jpeg","data":"QUJD"}}]},
      {"role":"assistant","content":[{"type":"text","text":"t"},{"type":"tool_use","id":"tu1","name":"g","input":{"b":2}}]},
      {"role":"user","content":[{"type":"tool_result","tool_use_id":"tu1","content":"ok"}]}],
      "tools":[{"name":"g","description":"d","input_schema":{"type":"object"}}],"tool_choice":{"type":"any"},
      "thinking":{"type":"enabled","budget_tokens":512},"stop_sequences":["END"]})");
    expect(apic::to_chat("anthropic", ant, out, err), "anthropic: translated");
    expect(out["messages"][0]["role"].str() == "system" && out["messages"][0]["content"].str() == "S", "anthropic: system");
    expect(out["messages"][1]["content"][1]["image_url"]["url"].str().rfind("data:image/jpeg;base64,", 0) == 0, "anthropic: image");
    expect(out["messages"][2]["tool_calls"][0]["id"].str() == "tu1", "anthropic: tool_use");
    expect(out["messages"][3]["role"].str() == "tool" && out["messages"][3]["tool_call_id"].str() == "tu1", "anthropic: tool_result");
    expect(out["tools"][0]["function"]["parameters"]["type"].str() == "object", "anthropic: tools");
    expect(out["tool_choice"].str() == "required" && out["thinking_token_budget"].as_int() == 512, "anthropic: choice, thinking");
    expect(out["response_format"].is_null(), "anthropic: no JSON format unless asked");
    // structured answers (output_config.format, output_format in the beta): held to the schema, or refused
    const std::string m = R"({"model":"m","messages":[{"role":"user","content":"hi"}],)";
    const std::string fmt = R"({"type":"json_schema","schema":{"type":"object","required":["a"]}})";
    const std::string tool = R"("tools":[{"name":"f","input_schema":{"type":"object"}}])";
    for (const std::string& k : {R"("output_config":{"format":)" + fmt + "}}", R"("output_format":)" + fmt + "}"}) {
      const bool ok = apic::to_chat("anthropic", Json::parse(m + k), out, err);
      const Json& rf = out["response_format"];
      expect(ok && rf["type"].str() == "json_schema" && rf["json_schema"]["schema"]["required"][0].str() == "a",
             "anthropic: the JSON schema kept");
    }
    const auto refused = [&](const std::string& rest, const char* why) {
      return !apic::to_chat("anthropic", Json::parse(m + rest), out, err) && err.find(why) != std::string::npos;
    };
    expect(refused(R"("output_config":{"format":{"type":"json_object"}}})", "json_schema"),
           "anthropic: another format refused");
    expect(refused(R"("output_config":{"format":{"type":"json_schema"}}})", "schema"),
           "anthropic: no schema refused");
    expect(refused(tool + R"(,"output_config":{"format":)" + fmt + "}}", "tools"),
           "anthropic: schema with tools refused");
    const std::string none = R"(,"tool_choice":{"type":"none"},"output_config":{"format":)" + fmt + "}}";
    expect(apic::to_chat("anthropic", Json::parse(m + tool + none), out, err),
           "anthropic: schema with tool_choice none");
    // the chat request every API becomes: tools with a JSON format refused, unless no call is wanted
    const auto both = [](const std::string& body) { return !apic::format_with_tools(Json::parse(body)).empty(); };
    const std::string ct = R"({"tools":[{"type":"function","function":{"name":"f"}}])";
    const std::string obj = R"(,"response_format":{"type":"json_object"})";
    expect(both(ct + obj + "}") && both(ct + R"(,"response_format":{"type":"json_schema"}})"),
           "chat: a JSON format with tools refused");
    expect(both(ct + obj + R"(,"tool_choice":"required"})"), "chat: a JSON format with a forced tool refused");
    expect(!both(ct + obj + R"(,"tool_choice":"none"})"), "chat: a JSON format with tool_choice none");
    expect(!both(ct + "}") && !both(ct + R"(,"response_format":{"type":"text"}})"), "chat: tools alone, or plain text");
    expect(!both(R"({"tools":[])" + obj + "}") && !both(R"({"tools":null)" + obj + "}"), "chat: no tools in the list");
    expect(apic::to_chat("anthropic", Json::parse(m + R"("output_config":{"effort":"low"}})"), out, err) &&
               out["response_format"].is_null(), "anthropic: output_config without a format");
    Json rsp = Json::parse(R"({"model":"m","instructions":"I","input":[{"role":"user","content":[{"type":"input_text","text":"a"}]},
      {"type":"function_call","call_id":"c1","name":"f","arguments":"{}"},{"type":"function_call","call_id":"c2","name":"f","arguments":"{}"},
      {"type":"function_call_output","call_id":"c1","output":"r1"}],"tools":[{"type":"function","name":"f","parameters":{}}],
      "text":{"format":{"type":"json_schema","name":"o","schema":{"type":"object"}}},"max_output_tokens":9})");
    expect(apic::to_chat("responses", rsp, out, err), "responses: translated");
    expect(out["messages"][2]["tool_calls"].size() == 2, "responses: consecutive calls merged");
    expect(out["messages"][3]["tool_call_id"].str() == "c1", "responses: call output");
    expect(out["response_format"]["type"].str() == "json_schema" && out["max_tokens"].as_int() == 9, "responses: format, tokens");
    Json cmp = Json::parse(R"({"model":"m","prompt":"def f(","max_tokens":8})");
    expect(apic::to_chat("completions", cmp, out, err) && out["__raw_prompt"].str() == "def f(", "completions: raw prompt");
    struct Refusal { const char* kind; const char* body; const char* message; const char* name; };
    const Refusal refusals[] = {
        {"completions", R"({"model":"m"})", "prompt required", "completions: missing prompt refused"},
        {"ollama_chat", R"({"model":"m"})", "messages required", "ollama: missing messages refused"},
        {"anthropic", R"({"model":"m"})", "messages required", "anthropic: missing messages refused"},
        {"responses", R"({"model":"m"})", "input required", "responses: missing input refused"},
        {"unknown", R"({"model":"m"})", "unknown API", "unknown API refused"},
        {"anthropic", R"({"model":"m","messages":[]})", "no messages", "anthropic: empty messages refused"},
        {"responses", R"({"model":"m","input":[]})", "no messages", "responses: empty input refused"},
    };
    for (const Refusal& r : refusals) {
      err.clear();
      const bool accepted = apic::to_chat(r.kind, Json::parse(r.body), out, err);
      expect(!accepted && err == r.message, r.name);
    }
    Json no_tag = Json::parse(R"({"model":"plain-name","messages":[{"role":"user","content":"hi"}]})");
    expect(apic::to_chat("ollama_chat", no_tag, out, err) && out["model"].str() == "plain-name",
           "model: unchanged when it has no tag");
  }
  // ---- constrained tool calls (tools/tool_constraint.h), with Pi-like tool schemas
  {
    const Json tools = Json::parse(R"([
      {"type":"function","function":{"name":"edit","parameters":{"type":"object","properties":{"path":{"type":"string"},
        "edits":{"type":"array","items":{"type":"object","properties":{"oldText":{"type":"string"},"newText":{"type":"string"}},
        "required":["oldText","newText"]}}},"required":["path","edits"]}}},
      {"type":"function","function":{"name":"read","parameters":{"type":"object","properties":{"path":{"type":"string"},
        "offset":{"type":"integer"},"limit":{"type":"integer"}},"required":["path"]}}},
      {"type":"function","function":{"name":"browser_navigate","parameters":{"type":"object","properties":{
        "action":{"type":"string","enum":["back","forward","reload"]}},"required":["action"]}}}])");
    tcon::QwenCall qc(tools);
    const std::string qok = "\n<function=edit>\n<parameter=path>\nx.py\n</parameter>\n<parameter=edits>\n"
                            "[{\"oldText\": \"a = {1, 2}\", \"newText\": \"b\"}]\n</parameter>\n</function>\n</tool_call>";
    bool qpre = true;
    for (size_t n = 0; n < qok.size(); ++n) qpre = qpre && qc.check(qok.substr(0, n)) == jcon::PARTIAL;
    expect(qpre && qc.check(qok) == jcon::DONE, "qwen call: a valid edit call, every prefix partial");
    const std::string qb = "\n<function=edit>\n<parameter=edits>\n[{\"oldText\": \"a\", \"newText\": \"b\"}]\n</parameter>\n";
    expect(qc.check(qb + "</") == jcon::FAIL && qc.check(qb + "<") == jcon::PARTIAL && qc.check(qb + "<parameter=pa") == jcon::PARTIAL,
           "qwen call: path cannot be left out");
    expect(qc.check("\n<function=edit>\n<parameter=edits>\n[{\"edits\"") == jcon::FAIL &&
               qc.check("\n<function=edit>\n<parameter=edits>\n[{\"oldText\": \"a\"}]\n</parameter>") == jcon::FAIL,
           "qwen call: array items follow the schema");
    expect(qc.check("\n<function=read>\n<parameter=offset>\n1") == jcon::PARTIAL &&
               qc.check("\n<function=read>\n<parameter=offset>\nabc") == jcon::FAIL &&
               qc.check("\n<function=read>\n<parameter=path>\nf\n</parameter>\n<parameter=offset>\n10\n</par") == jcon::PARTIAL,
           "qwen call: integer parameters as JSON");
    {  // (an integer before </parameter>: every prefix to the call's end partial; jcon took "12" as a number that may go
       //  on, and refused every token after </parameter, 2026-10-31)
      const std::string qi = "\n<function=read>\n<parameter=path>\nf\n</parameter>\n<parameter=offset>\n12\n</parameter>\n</function>\n</tool_call>";
      bool qint = true;
      for (size_t n = 0; n < qi.size(); ++n) qint = qint && qc.check(qi.substr(0, n)) == jcon::PARTIAL;
      expect(qint && qc.check(qi) == jcon::DONE, "qwen call: an integer parameter, then the call's end");
      expect(qc.check("\n<function=read>\n<parameter=path>\nf\n</parameter>\n<parameter=offset>\n1.5\n</parameter>") == jcon::FAIL,
             "qwen call: not an integer, refused at </parameter>");
    }
    {  // (a string enum: one of its values; any text passed before, 2026-10-31)
      const std::string qe = "\n<function=browser_navigate>\n<parameter=action>\nreload\n</parameter>\n</function>\n</tool_call>";
      bool qen = true;
      for (size_t n = 0; n < qe.size(); ++n) qen = qen && qc.check(qe.substr(0, n)) == jcon::PARTIAL;
      expect(qen && qc.check(qe) == jcon::DONE, "qwen call: an enum value, every prefix partial");
      expect(qc.check("\n<function=browser_navigate>\n<parameter=action>\nrelo") == jcon::PARTIAL &&
                 qc.check("\n<function=browser_navigate>\n<parameter=action>\nrefresh") == jcon::FAIL &&
                 qc.check("\n<function=browser_navigate>\n<parameter=action>\nreloadx") == jcon::FAIL &&
                 qc.check("\n<function=browser_navigate>\n<parameter=action>\nrel\n</parameter>") == jcon::FAIL,
             "qwen call: string enums enforced");
    }
    expect(qc.check("\n<function=xyz>") == jcon::FAIL && qc.check("\n<function=re") == jcon::PARTIAL &&
               qc.check("\n<function=read>\n<parameter=nope>") == jcon::FAIL, "qwen call: only the request's tools and keys");
    expect(qc.check("\n<function=read>\n<parameter=path>\nline 1\n<b>{x}</b> \"q\"\n</parameter>\n</function>\n</tool_call>") == jcon::DONE &&
               qc.check("\n<function=read>\n<parameter=path>\nf <parameter=") == jcon::FAIL, "qwen call: string values are raw text");
    expect(qc.open_call("x<tool_call>\n<fun") == 12 && qc.open_call("x<tool_call>\n</tool_call>") == std::string::npos,
           "qwen call: the open call is found");
  }
  // ---- a comma only where another key can follow (else the answer dead-ends: "{"name": "x", "age": 34," cut off)
  {
    Checker c(Json::parse(R"({"type":"object","properties":{"name":{"type":"string"},"age":{"type":"integer"}},"required":["name","age"]})"), false);
    expect(c.check("{\"name\": \"x\", \"age\": 34,") == jcon::FAIL && c.check("{\"name\": \"x\",") == jcon::PARTIAL &&
               c.check("{\"name\": \"x\", \"age\": 34}") == jcon::DONE, "json: no comma after the last allowed key");
  }
  // ---- Qwen template: earlier turns' reasoning dropped by default, kept with preserve_thinking
  {
    const Json msgs = Json::parse(R"([{"role":"user","content":"q1"},
      {"role":"assistant","content":"a1","reasoning_content":"r1"},{"role":"user","content":"q2"}])");
    ChatOptions co;
    const std::string dropped = chat::render(msgs, Json(), co, false);
    co.preserve_thinking = true;
    const std::string kept = chat::render(msgs, Json(), co, false);
    expect(dropped.find("r1") == std::string::npos && kept.find("<think>\nr1\n</think>\n\na1") != std::string::npos,
           "qwen template: preserve_thinking keeps earlier reasoning");
    // the prompt of the next turn extends the previous one (cache reuse) only with the reasoning kept
    const Json m2 = Json::parse(R"([{"role":"user","content":"q1"},{"role":"assistant","content":"a1","reasoning_content":"r1"}])");
    ChatOptions c2;
    c2.add_generation_prompt = false;
    c2.preserve_thinking = true;
    expect(kept.rfind(chat::render(m2, Json(), c2, false), 0) == 0, "qwen template: preserved prompt is append-only");
  }
  printf("%s (%d failed)\n", fails ? "FAILED" : "all passed", fails);
  return fails ? 1 : 0;
}
