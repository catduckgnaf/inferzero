// Checks the tool-call constraint's step memo (tools/tool_constraint.h: Step, QwenCall::set_prefix) against the
// constraint as it was (tests/tool_constraint_ref.h, namespace tcon_ref: every candidate the call copied and parsed
// from its start): for each call below, at every token of it, the verdict on EVERY token of the model's vocabulary
// must be the same, in the vocabulary's order and in a shuffled one (the memo's verdicts must not depend on which
// candidates came first). Also times a whole-vocabulary step both ways.
// No arguments: DeepSeek's DSML prefixes and refusals, without a model. With a model, also run the Qwen sweep.
// usage: test_tool_constraint [model.gguf [max steps per call, default 400]]
#include "../src/tokenizer.h"
#include "../tools/tool_constraint.h"
#include "tool_constraint_ref.h"
#include <chrono>
#include <cstdio>
#include <numeric>
#include <omp.h>
#include <random>

static double now_ms() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static const char* kTools = R"JSON([
 {"type":"function","function":{"name":"write_file","description":"Write a file","parameters":{"type":"object",
   "properties":{"path":{"type":"string"},"content":{"type":"string"}},"required":["path","content"]}}},
 {"type":"function","function":{"name":"create_tasks","description":"Create tasks","parameters":{"type":"object","required":["tasks"],
   "properties":{"project":{"type":"string"},"notify":{"type":"boolean"},
     "tasks":{"type":"array","items":{"type":"object","required":["id","title","status","priority","done","estimate_hours","tags"],
       "properties":{"id":{"type":"integer"},"title":{"type":"string"},
         "status":{"type":"string","enum":["pending","in_progress","completed","blocked"]},
         "priority":{"type":"string","enum":["low","medium","high","urgent"]},
         "done":{"type":"boolean"},"estimate_hours":{"type":"number"},"tags":{"type":"array","items":{"type":"string"}}}}}}}}},
 {"type":"function","function":{"name":"terminal","description":"Run a command","parameters":{"type":"object","required":["command"],
   "properties":{"command":{"type":"string"},"timeout":{"type":"integer"},"background":{"type":"boolean"},"workdir":{"type":"string"}}}}},
 {"type":"function","function":{"name":"search","description":"Search","parameters":{"type":"object","required":["query"],
   "properties":{"query":{"type":"string"},"scope":{"type":"string","enum":["this chat","all","project"]},
     "limit":{"type":"integer"},"filters":{"type":"object"},"mode":{"anyOf":[{"type":"string"},{"type":"null"}]}}}}},
 {"type":"function","function":{"name":"patch","description":"Edit a file","parameters":{"type":"object","required":["path","edits"],
   "additionalProperties":false,
   "properties":{"path":{"type":"string"},"dry_run":{"type":"boolean"},
     "edits":{"type":"array","minItems":1,"items":{"type":"object","required":["old","new"],"additionalProperties":false,
       "properties":{"old":{"type":"string"},"new":{"type":"string"},"count":{"type":"integer"}}}}}}}},
 {"type":"function","function":{"name":"terminal_status","description":"No parameters"}}
])JSON";

struct Case {
  const char* name;
  std::string call;  // the text after the open marker
};

static std::vector<Case> cases() {
  std::vector<Case> c;
  std::string script;
  for (int i = 0; i < 40; ++i)
    script += "    if size_" + std::to_string(i) + " < limit: print(f\"{name}: {size_" + std::to_string(i) + "} </param <tag> \\u00e9 \xC3\xA9 \xE2\x82\xAC\")  # line " +
              std::to_string(i) + "\n";
  c.push_back({"qwen write_file (text)",
               "\n<function=write_file>\n<parameter=path>\n/tmp/job.py\n</parameter>\n<parameter=content>\nimport os\n" + script +
                   "\n</parameter>\n</function>\n</tool_call>"});
  std::string tasks = "[";
  const char* st[] = {"pending", "in_progress", "completed", "blocked"};
  const char* pr[] = {"low", "medium", "high", "urgent"};
  for (int i = 1; i <= 14; ++i) {
    if (i > 1) tasks += ", ";
    tasks += "{\"id\": " + std::to_string(i) + ", \"title\": \"Move service " + std::to_string(i) + " to the new host \\\"B\\\"\", \"status\": \"" +
             st[i % 4] + "\", \"priority\": \"" + pr[(i * 3) % 4] + "\", \"done\": " + (i % 2 ? "false" : "true") + ", \"estimate_hours\": " +
             std::to_string(i) + ".5, \"tags\": [\"infra\", \"t" + std::to_string(i) + "\"]}";
  }
  tasks += "]";
  c.push_back({"qwen create_tasks (array of objects)",
               "\n<function=create_tasks>\n<parameter=tasks>\n" + tasks + "\n</parameter>\n<parameter=notify>\nfalse\n</parameter>\n"
               "<parameter=project>\nHomelab migration\n</parameter>\n</function>\n</tool_call>"});
  c.push_back({"qwen terminal (integer, boolean)",
               "\n<function=terminal>\n<parameter=command>\nls -la /mnt/user && echo \"<done>\"\n</parameter>\n<parameter=timeout>\n120\n</parameter>\n"
               "<parameter=background>\nfalse\n</parameter>\n<parameter=workdir>\n/tmp\n</parameter>\n</function>\n</tool_call>"});
  c.push_back({"qwen search (enum, object, anyOf)",
               "\n<function=search>\n<parameter=query>\nkernel p2pdma\n</parameter>\n<parameter=scope>\nthis chat\n</parameter>\n<parameter=limit>\n12\n</parameter>\n"
               "<parameter=filters>\n{\"a\": [1, 2, {\"b\": null}], \"c\": \"x\", \"d\": -0.5e3}\n</parameter>\n<parameter=mode>\nnull\n</parameter>\n</function>\n</tool_call>"});
  c.push_back({"qwen patch (objects with escapes)",
               "\n<function=patch>\n<parameter=path>\nsrc/a.cpp\n</parameter>\n<parameter=edits>\n[{\"old\": \"int a = 1;\\n\", \"new\": \"int a = 2; // \\\"two\\\" \\u00e9\\n\", \"count\": 1}, "
               "{\"old\": \"</parameter>\", \"new\": \"x\"}]\n</parameter>\n<parameter=dry_run>\ntrue\n</parameter>\n</function>\n</tool_call>"});
  c.push_back({"qwen no-parameter tool", "\n<function=terminal_status>\n</function>\n</tool_call>"});
  c.push_back({"qwen broken: unknown parameter",
               "\n<function=terminal>\n<parameter=command>\nls\n</parameter>\n<parameter=bogus>\n1\n</parameter>\n</function>\n</tool_call>"});
  c.push_back({"qwen broken: bad integer",
               "\n<function=terminal>\n<parameter=command>\nls\n</parameter>\n<parameter=timeout>\n12x\n</parameter>\n</function>\n</tool_call>"});
  c.push_back({"qwen second call (prefix restarts)",
               "\n<function=terminal>\n<parameter=command>\nuptime\n</parameter>\n<parameter=timeout>\n5\n</parameter>\n</function>\n</tool_call>"});
  return c;
}

static int dsml_tests() {
  const Json tools = Json::parse(R"JSON([
    {"function":{"name":"put","parameters":{"type":"object","required":["text","n"],
      "additionalProperties":false,"$defs":{"Mode":{"enum":["","a","abc"]},"N":{"type":"integer","minimum":2}},
      "properties":{
        "text":{"type":"string"},"n":{"type":"integer","enum":[1,10,12]},
        "mode":{"$ref":"#/$defs/Mode"},"maybe":{"type":["string","null"]},
        "num":{"type":["integer","boolean"]},"plain":{"type":["string"]},
        "choice":{"anyOf":[{"$ref":"#/$defs/Mode"},{"$ref":"#/$defs/N"}]},
        "list":{"type":"array","items":{"$ref":"#/$defs/N"}},
        "item":{"type":"object","required":["ok"],"properties":{"ok":{"type":"boolean"}}},
        "small":{"type":"string","maxLength":2},"any":{},"code":{"enum":[20,21]}}}}},
    {"name":"ping","parameters":{"properties":{}}},
    {"name":"none","parameters":{"additionalProperties":false}},
    {"name":"empty"},
    {"name":"ref","parameters":{"$ref":"#/$defs/P","$defs":{
      "P":{"properties":{"b":{"$ref":"#/$defs/B"}},"required":["b"]},"B":{"type":"boolean"}}}},
    {"namespace":{"name":"net"},"function":{"name":"send","parameters":{
      "additionalProperties":{"$ref":"#/$defs/B"},"$defs":{"B":{"type":"boolean"}}}}}
  ])JSON");
  int fails = 0;
  auto expect = [&](bool ok, const std::string& what) {
    if (!ok) ++fails, printf("FAIL DSML %s\n", what.c_str());
  };
  tcon::DsmlCall c(tools), memo(tools);
  const std::string invoke = deepseek::kInvoke, param = deepseek::kParam, end = deepseek::kParamEnd;
  const std::string done = deepseek::kInvokeEnd, close = c.close(), tail = done + close;
  const std::string put = invoke + "put\">", ping = invoke + "ping\">", send = invoke + "net::send\">";
  auto flag = [&](const std::string& key) { return param + key + "\" string=\""; };
  auto raw = [&](const std::string& key) { return flag(key) + "true\">"; };
  auto json = [&](const std::string& key) { return flag(key) + "false\">"; };
  const std::string text = put + raw("text"), n = text + end + json("n"), base = n + "1" + end;
  const std::string mode = base + raw("mode"), choice = base + json("choice");
  const std::string first = "\n" + put + "\n" + deepseek::render_arguments(Json::parse(R"JSON({
    "arguments":{"text":"<x>\"\\\n</x>é","n":12,"mode":"","maybe":null,"num":true,"plain":"",
                 "choice":"abc","list":[2,3],"item":{"ok":false},"any":{"k":"v"},"code":20}
  })JSON")) + "\n" + done;
  const std::string block = first + "\n" + ping + "\n\n" + done + "\n" + close;
  auto prefixes = [&](const std::string& call) {
    for (size_t i = 0; i <= call.size(); ++i) {
      const std::string p = call.substr(0, i);
      const auto want = i == call.size() ? tcon::DONE : tcon::PARTIAL;
      tcon::Step step(memo, p, true);
      bool ok = c.check(p) == want && memo.check(p) == want;
      for (const char* token : {"x", "<", "</", " ", "true", "false", "\"", ">", deepseek::kDsml})
        ok = ok && step.ok(token) == (c.check(p + token) != tcon::FAIL);
      if (i != call.size()) ok = ok && step.ok(call.substr(i, 1)) && step.ok(call.substr(i));
      if (!ok) {
        expect(false, "split at byte " + std::to_string(i) + " after " + p);
        break;
      }
    }
  };
  prefixes(block);
  prefixes(mode + "a" + end + json("maybe") + "null" + end + json("num") + "3" + end + tail);
  prefixes(choice + "2" + end + raw("maybe") + "yes" + end + raw("any") + end + tail);
  prefixes(base + json("any") + "1.2e3  " + end + tail);
  prefixes(invoke + "ref\">" + json("b") + "true" + end + tail);
  prefixes(n + "10" + end + done + send + json("custom") + "true" + end + tail);
  prefixes(invoke + "empty\">" + tail);
  prefixes(invoke + "none\">" + tail);
  expect(c.special_ok(deepseek::kDsml) && !c.special_ok(deepseek::kEos), "special tokens");
  expect(!c.may_stop(first), "stop before block close");

  // The opener and closer may each end with a one-byte token. A quoted block in reasoning opens nothing.
  std::string s = std::string(c.open()) + block;
  size_t from = s.npos;
  expect(!c.advance(s, 0, s.npos, from) && from == s.npos, "open reasoning");
  s += "</think>";
  const size_t answer = s.size(), start = answer + strlen(c.open());
  expect(!c.advance(s, 0, answer, from) && from == s.npos, "quoted block");
  const std::string full = std::string(c.open()) + block;
  for (size_t i = 0; i < full.size(); ++i) {
    s += full[i];
    const bool last = i + 1 == full.size();
    expect(c.advance(s, s.size() - 1, answer, from) == last, "block end at " + std::to_string(i));
    expect(from == (s.size() < start || last ? s.npos : start), "block start at " + std::to_string(i));
  }

  auto bad = [&](const std::string& call) {
    expect(c.check(call) == tcon::FAIL, "accepted " + call);
    tcon::Step step(memo, call.substr(0, call.size() - 1), true);
    expect(!step.ok(call.substr(call.size() - 1)), "memo accepted " + call);
  };
  bad(close);
  bad("</");
  bad(invoke + "bogus");
  bad(invoke + "pu\"");
  bad(invoke + "other::put\">");
  bad(invoke + "send\">");
  bad(put + "</");
  bad(put + done);
  bad(text + end + done);
  bad(put + param + "unknown");
  bad(text + end + raw("text"));
  bad(ping + deepseek::kOpenHead);
  bad(invoke + "none\">" + param);
  bad(invoke + "empty\">" + param);
  bad(invoke + "ref\">" + done);
  bad(invoke + "ref\">" + json("b") + "2");
  bad(send + raw("extra"));
  bad(send + json("extra") + "1");
  bad(put + flag("text") + "f");
  bad(put + flag("text") + "truX");
  bad(put + flag("n") + "t");
  bad(base + flag("num") + "t");
  bad(base + flag("plain") + "f");
  bad(base + flag("mode") + "f");
  bad(base + flag("code") + "t");
  bad(base + json("maybe") + "1");
  bad(base + json("maybe") + " \"x\"");
  bad(base + json("num") + "2.");
  bad(base + json("any") + "oops" + end);
  bad(base + json("any") + "\"x\"");
  bad(base + json("any") + end);
  bad(base + json("any") + "1e<");
  bad(base + json("any") + "[1,<");
  bad(base + json("code") + "22");
  bad(base + json("list") + "[1]");
  bad(base + json("item") + "{}");
  bad(base + json("item") + R"({"ok":"yes"})");
  bad(base + raw("small") + "abc");
  bad(n + "11");
  bad(n + "1.0");
  bad(mode + "ab<");
  bad(mode + "abcd");
  bad(choice + "true");
  bad(choice + "1<");
  bad(base + raw("choice") + "b");
  bad(text + deepseek::kCloseHead + ">");
  bad(text + param);
  bad(text + deepseek::kOpenHead + " typo");
  bad(text + done);
  bad(text + close);
  bad(text + deepseek::kCalls);
  bad(base + json("any") + "[\"" + deepseek::kCloseHead + " broken");
  bad(base + json("any") + "[\"" + param);
  bad(block + "text");
  bad(block + "\n");
  bad(block + c.open());
  for (const std::string& broken : {text + param, text + deepseek::kCloseHead + ">"}) {
    for (size_t i = text.size(); i < broken.size(); ++i) {
      tcon::Step step(memo, broken.substr(0, i), true);
      expect(!step.ok(broken.substr(i)), "accepted broken marker split at " + std::to_string(i));
    }
  }

  tcon::DsmlCall single(tools, false);
  expect(single.check(first + close) == tcon::DONE && single.check(first + "<") == tcon::PARTIAL, "single call");
  expect(single.check(first + deepseek::kOpenHead) == tcon::FAIL && single.check(block) == tcon::FAIL,
         "parallel calls off");
  std::string only;
  const std::string required = deepseek::forced_call(tools, "", only);
  expect(required == "\n\n" + std::string(c.open()) + "\n" + invoke && only.empty(), "required prefix");
  expect(c.check(required.substr(c.open_call(required)) + "ping\">" + tail) == tcon::DONE, "required choice");
  const std::string named = deepseek::forced_call(tools, "send", only);
  expect(only == "net::send" && named == required + only + "\">\n", "named prefix");
  tcon::DsmlCall one(tools);
  one.only(only);
  expect(one.check(named.substr(one.open_call(named)) + tail) == tcon::DONE, "named choice");
  expect(one.check(ping + tail) == tcon::FAIL && one.check(send + done + ping + tail) == tcon::FAIL,
         "named choice applies to every invoke");
  expect(deepseek::forced_call(tools, "unknown", only) == required && only.empty(), "unknown choice");

  const std::string long_text = text + std::string(65536, 'a');
  memo.set_prefix(long_text);
  memo.set_prefix(long_text + "</");
  expect(memo.check(long_text + end + json("n") + "1" + end + tail) == tcon::DONE, "long text");
  expect(memo.check(long_text + close) == tcon::FAIL, "bad close after long text");
  memo.set_prefix(base);
  expect(memo.check(base + tail) == tcon::DONE && memo.check(ping + tail) == tcon::DONE, "new prefix");
  return fails;
}

int main(int argc, char** argv) {
  if (dsml_tests()) return 1;
  if (argc < 2) {
    printf("DSML: all passed\n");
    return 0;
  }
  const int max_steps = argc > 2 ? atoi(argv[2]) : 400;
  GgufFile gf(argv[1]);
  Tokenizer tok(gf);
  const int V = (int)tok.tokens.size();
  std::vector<std::string> piece((size_t)V);
  std::vector<uint8_t> special((size_t)V, 0);
  for (int t = 0; t < V; ++t) {
    piece[(size_t)t] = tok.piece(t);
    special[(size_t)t] = tok.is_special(t);
  }
  const int N = V;
  printf("vocabulary: %d tokens, %d threads for the reference\n", V, omp_get_max_threads());

  const Json tools = Json::parse(kTools);
  tcon::QwenCall qwen(tools);
  std::vector<int> order_b((size_t)N);
  std::iota(order_b.begin(), order_b.end(), 0);
  std::mt19937 rng(12345);
  std::shuffle(order_b.begin(), order_b.end(), rng);

  long long mismatches = 0, verdicts = 0;
  // (the sweep of 2026-12-24, no reference: a parameter that is a $ref had no rule at all)
  {
    const Json rt = Json::parse(R"JSON([{"type":"function","function":{"name":"add","parameters":{"type":"object",
      "$defs":{"Item":{"type":"object","properties":{"qty":{"type":"integer"},"sub":{"$ref":"#/$defs/Kind"}},
        "required":["qty"],"additionalProperties":false},"Kind":{"type":"string","enum":["a","b"]}},
      "properties":{"item":{"$ref":"#/$defs/Item"},"kind":{"$ref":"#/$defs/Kind"},
        "n":{"type":"integer","enum":[1,10,12]}}}}}])JSON");
    tcon::QwenCall c(rt);
    const std::string pre = "\n<function=add>\n<parameter=", end = "\n</parameter>\n</function>\n</tool_call>";
    const std::pair<std::string, bool> t[] = {
        {"item>\n{\"qty\": 2, \"sub\": \"b\"}", true}, {"item>\n{\"qty\": \"two\"}", false},
        {"item>\n{\"qty\": 2, \"sub\": \"c\"}", false}, {"kind>\nb", true}, {"kind>\nc", false},
        {"n>\n12", true}, {"n>\n11", false}};
    for (const auto& [v, ok] : t)
      if ((c.check(pre + v + end) == tcon::DONE) != ok)
        ++mismatches, printf("MISMATCH qwen $ref / enum: %s\n", v.c_str());
  }
  // (2026-12-29, no reference: a value that quotes a whole call, allowed at every byte of it, and the server's end of
  //  the call is the real one; a parameter begun with none quoted, and one after a value not closed, stay refused)
  {
    const std::string head = "\n<function=terminal>\n<parameter=command>\n";
    const std::string tail = "\n</parameter>\n</function>\n</tool_call>";
    const std::string quoted =
        "cat > a.txt <<X\n<tool_call>\n<function=write>\n<parameter=path>\nx" + tail + "\nX";
    const std::string call = head + quoted + tail;
    for (size_t n = 0; n <= call.size(); ++n) {
      qwen.set_prefix(call.substr(0, n));
      const auto r = qwen.check(call.substr(0, n));
      if (r != (n == call.size() ? tcon::DONE : tcon::PARTIAL))
        ++mismatches, printf("MISMATCH qwen quoted call at %zu of %zu\n", n, call.size());
      const size_t e = qwen.closed(call.substr(0, n), 0, 0);
      if (e != (n == call.size() ? n - strlen(qwen.close()) : std::string::npos))
        ++mismatches, printf("MISMATCH qwen quoted call: closed at %zu of %zu\n", n, call.size());
    }
    // (one never closed: open to the end, and the response may stop once the closing tags are there, not before; nor
    //  where a required parameter is missing, or in a call that closes as any other)
    const std::string open = head + "echo '<function=x>\n<parameter=y>'" + tail;
    for (size_t n = 0; n <= open.size(); ++n) {
      qwen.set_prefix(open.substr(0, n));
      if (qwen.check(open.substr(0, n)) == tcon::FAIL || qwen.may_stop(open.substr(0, n)) != (n == open.size()) ||
          qwen.closed(open.substr(0, n), 0, 0) != std::string::npos)
        ++mismatches, printf("MISMATCH qwen quoted call never closed at %zu of %zu\n", n, open.size());
    }
    // (with a further whole call behind it: the response may stop there too, not inside that call)
    const std::string more = open + "\n<tool_call>" + head + "ls" + tail;
    for (size_t n = open.size(); n <= more.size(); ++n)
      if (qwen.may_stop(more.substr(0, n)) != (n <= open.size() + 1 || n == more.size()))  // (+ 1: the line break)
        ++mismatches, printf("MISMATCH qwen may stop, a call behind an open one, at %zu of %zu\n", n, more.size());
    const std::string part = "\n<function=patch>\n<parameter=path>\n<function=x>\n<parameter=y>" + tail;
    for (const std::string& c : {part, call})
      if (qwen.may_stop(c)) ++mismatches, printf("MISMATCH qwen may stop: %s\n", c.c_str());
    qwen.set_prefix("");
    for (const char* v : {"ls <parameter=timeout>", "ls\n<parameter=timeout>\n5", "f(\"<function=\") <parameter="})
      if (qwen.check(head + v) != tcon::FAIL) ++mismatches, printf("MISMATCH qwen accepted: %s\n", v);
  }
  for (const Case& cs : cases()) {
    const std::vector<int> ids = tok.encode(cs.call, true);
    std::vector<std::string> prefixes;  // the call after 0, 1, ... tokens
    std::string acc;
    prefixes.push_back(acc);
    for (int id : ids) {
      acc += tok.piece(id);
      prefixes.push_back(acc);
    }
    std::vector<size_t> steps;
    if ((int)prefixes.size() <= max_steps) {
      steps.resize(prefixes.size());
      std::iota(steps.begin(), steps.end(), 0);
    } else {
      for (int k = 0; k < max_steps; ++k) steps.push_back((size_t)((double)k * (double)(prefixes.size() - 1) / (max_steps - 1)));
      steps.erase(std::unique(steps.begin(), steps.end()), steps.end());
    }
    // the reference: every candidate the call copied and parsed (a checker per thread)
    std::vector<std::vector<uint8_t>> ref(steps.size());
    const double t_ref0 = now_ms();
#pragma omp parallel
    {
      const tcon_ref::QwenCall rc(tools);
#pragma omp for schedule(dynamic, 1)
      for (long long k = 0; k < (long long)steps.size(); ++k) {
        const std::string& call = prefixes[steps[(size_t)k]];
        std::vector<uint8_t>& out = ref[(size_t)k];
        out.resize((size_t)N);
        for (int t = 0; t < N; ++t) {
          const std::string& pc = piece[(size_t)t];
          out[(size_t)t] = !pc.empty() && (!special[(size_t)t] || rc.special_ok(pc)) && rc.check(call + pc) != jcon::FAIL;
        }
      }
    }
    const double ref_wall = now_ms() - t_ref0;
    // the memo, one step after the other on one checker, as the server runs them
    tcon::ToolCon& tc = qwen;
    long long bad = 0, allowed = 0;
    double new_ms = 0;
    for (size_t k = 0; k < steps.size(); ++k) {
      const std::string& call = prefixes[steps[k]];
      for (int pass = 0; pass < 2; ++pass) {
        const double t0 = now_ms();
        tcon::Step step(tc, call, true);
        std::vector<uint8_t> got((size_t)N);
        for (int r = 0; r < N; ++r) {
          const int t = pass == 0 ? r : order_b[(size_t)r];
          const std::string& pc = piece[(size_t)t];
          got[(size_t)t] = !pc.empty() && (!special[(size_t)t] || tc.special_ok(pc)) && step.ok(pc);
        }
        if (pass == 0) new_ms += now_ms() - t0;
        for (int t = 0; t < N; ++t) {
          ++verdicts;
          if (pass == 0) allowed += got[(size_t)t];
          if (got[(size_t)t] != ref[k][(size_t)t]) {
            if (++bad <= 5) {
              const std::string tail = call.substr(call.size() > 50 ? call.size() - 50 : 0);
              printf("  MISMATCH %s step %zu pass %d token %d [%s]: was %d, now %d | ...%s\n", cs.name, steps[k], pass, t, piece[(size_t)t].c_str(),
                     ref[k][(size_t)t], got[(size_t)t], tail.c_str());
            }
          }
        }
      }
    }
    // a whole-vocabulary step as it was, on one thread, at a few steps (the reference above ran on all threads)
    double old_ms = 0;
    int old_n = 0;
    {
      const tcon_ref::QwenCall rc(tools);
      for (size_t k = steps.size() / 8; k < steps.size() && old_n < 6; k += std::max<size_t>(1, steps.size() / 6), ++old_n) {
        const std::string& call = prefixes[steps[k]];
        const double t0 = now_ms();
        long long a = 0;
        for (int t = 0; t < N; ++t) {
          const std::string& pc = piece[(size_t)t];
          a += !pc.empty() && (!special[(size_t)t] || rc.special_ok(pc)) && rc.check(call + pc) != jcon::FAIL;
        }
        old_ms += now_ms() - t0;
        (void)a;
      }
    }
    mismatches += bad;
    printf("%-38s %4zu chars, %4zu steps, %7.1f allowed/step | whole-vocabulary step: was %8.1f ms, now %6.2f ms (%.0fx) | %s (reference %.0f s)\n", cs.name,
           cs.call.size(), steps.size(), (double)allowed / (double)steps.size(), old_n ? old_ms / old_n : 0.0, new_ms / (double)steps.size(),
           old_n && new_ms > 0 ? (old_ms / old_n) / (new_ms / (double)steps.size()) : 0.0, bad ? "MISMATCH" : "same verdicts", ref_wall / 1000);
    fflush(stdout);
  }
  printf("%lld verdicts compared, %lld mismatches\n", verdicts, mismatches);
  return mismatches ? 1 : 0;
}
