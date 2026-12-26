// tools/tool_constraint.h as it was before the step memo (namespace tcon_ref): test_tool_constraint.cpp compares the two.
// Constrained tool calls: while the model writes a tool call, only tokens that keep the call well formed and fitting
// the tool's parameter schema are drawn. A long call can no longer lose a required argument (Pi's edit without its
// path), nest an argument in the wrong place, write code as a key, or end before its arguments are closed. What the
// arguments say is still the model's choice: only the tokens that would break the call's form are left out, so a call
// that was already well formed is sampled exactly as without the constraint.
//
// Qwen 3.x: after <tool_call>: <function=NAME> then <parameter=KEY> VALUE </parameter> blocks, </function>
// </tool_call>; a string value is the raw text, other types are JSON (checked with jcon against the schema).
#pragma once
#include "../src/json.h"
#include "../tools/json_constraint.h"
#include <cstring>
#include <string>
#include <vector>

namespace tcon_ref {

using jcon::Res;
using jcon::FAIL;
using jcon::PARTIAL;
using jcon::DONE;
using jcon::has_type;
using jcon::integer_only;
using jcon::literal;

// A tool-call format: its open / close markers and the check of a call's text (the text after the open marker).
class ToolCon {
 public:
  virtual ~ToolCon() = default;
  virtual const char* open() const = 0;
  virtual const char* close() const = 0;
  // a control token's text allowed inside a call (a call syntax may use some)
  virtual bool special_ok(const std::string& piece) const { return piece == close(); }
  // FAIL, PARTIAL (it can still become a valid call) or DONE (the call is complete, the close marker included)
  virtual Res check(const std::string& s) const = 0;
  bool empty() const { return tools_.empty(); }

  // The text after the last open marker when that call is still open, else npos.
  size_t open_call(const std::string& text) const {
    const size_t o = text.rfind(open());
    if (o == std::string::npos || text.find(close(), o) != std::string::npos) return std::string::npos;
    return o + strlen(open());
  }

 protected:
  // tools: the request's "tools" (OpenAI form: [{type: function, function: {name, parameters}}])
  explicit ToolCon(const Json& tools) {
    for (const Json& t : tools.items()) {
      const Json& f = t.has("function") ? t["function"] : t;
      if (!f["name"].str().empty()) tools_.push_back({f["name"].str(), f["parameters"].is_object() ? f["parameters"] : Json::object()});
    }
  }
  // the parameters of tool `name` (nullptr if none); *prefix: some tool's name starts with `name`
  const Json* find(const std::string& name, bool* prefix) const {
    const Json* params = nullptr;
    *prefix = false;
    for (const auto& [n, p] : tools_) {
      if (n == name) params = &p;
      if (n.compare(0, name.size(), name) == 0) *prefix = true;
    }
    return params;
  }
  std::vector<std::pair<std::string, Json>> tools_;
};

// Qwen 3.x (chat.h render / parse_tool_calls): <tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n
// ... </function>\n</tool_call>. Between the parts up to two whitespace characters; a string value is any text without
// "</parameter>" or "<parameter=" (the parser would end it there); other types are JSON values of their schema.
class QwenCall : public ToolCon {
 public:
  explicit QwenCall(const Json& tools) : ToolCon(tools) {}
  const char* open() const override { return "<tool_call>"; }
  const char* close() const override { return "</tool_call>"; }

  Res check(const std::string& s) const override {
    size_t i = 0;
    Res r;
    if ((r = ws_lit(s, i, "<function=")) != DONE) return r;
    const size_t n0 = i;
    while (i < s.size() && s[i] != '>' && s[i] != '\n') ++i;
    const std::string name = s.substr(n0, i - n0);
    bool prefix = false;
    const Json* params = find(name, &prefix);
    if (i >= s.size()) return prefix ? PARTIAL : FAIL;
    if (s[i] != '>' || !params) return FAIL;
    ++i;
    const Json& props = (*params)["properties"];
    const Json& addl = (*params)["additionalProperties"];
    const bool any_key = addl.is_object() || addl.as_bool(false) || (!props.is_object() && !addl.is_bool());
    std::vector<std::string> seen;
    for (;;) {
      // the next part: a parameter, or the end of the function (only once every required parameter is there)
      size_t j = i;
      skip_ws(s, j);
      if (j >= s.size()) return PARTIAL;
      static const std::string kp = "<parameter=", kf = "</function>";
      const std::string rest = s.substr(j);
      auto starts = [](const std::string& a, const std::string& b) { return a.compare(0, b.size(), b) == 0; };
      const bool full_p = starts(rest, kp), pre_p = rest.size() < kp.size() && starts(kp, rest);
      const bool full_f = starts(rest, kf), pre_f = rest.size() < kf.size() && starts(kf, rest);
      if (!full_p && pre_p) return PARTIAL;  // ("<": a parameter or the end, "<p...": a parameter)
      if (!full_p && !full_f && !pre_f) return FAIL;
      if (!full_p) {  // the end of the function: only with every required parameter
        for (const Json& q : (*params)["required"].items())
          if (std::find(seen.begin(), seen.end(), q.str()) == seen.end()) return FAIL;
        i = j;
        if ((r = literal(s, i, "</function>")) != DONE) return r;
        if ((r = ws_lit(s, i, "</tool_call>")) != DONE) return r;
        return i == s.size() ? DONE : FAIL;
      }
      i = j;
      if ((r = literal(s, i, "<parameter=")) != DONE) return r;
      const size_t k0 = i;
      while (i < s.size() && s[i] != '>' && s[i] != '\n') ++i;
      const std::string key = s.substr(k0, i - k0);
      auto key_ok = [&](bool pre) {
        if (std::find(seen.begin(), seen.end(), key) != seen.end() && !pre) return false;
        if (any_key) return !key.empty() || pre;
        for (const auto& [name2, v] : props.entries()) {
          (void)v;
          if (std::find(seen.begin(), seen.end(), name2) != seen.end()) continue;
          if (pre ? name2.compare(0, key.size(), key) == 0 : name2 == key) return true;
        }
        return false;
      };
      if (i >= s.size()) return key_ok(true) ? PARTIAL : FAIL;
      if (s[i] != '>' || !key_ok(false)) return FAIL;
      seen.push_back(key);
      ++i;
      if (i < s.size() && s[i] == '\n') ++i;
      // the value, up to </parameter>
      static const std::string kend = "</parameter>";
      const size_t e = s.find(kend, i);
      const size_t bad = s.find("<parameter=", i);
      if (bad != std::string::npos && (e == std::string::npos || bad < e)) return FAIL;
      static const Json any = Json::object();
      const Json& vs = props[key].is_null() ? (addl.is_object() ? addl : any) : props[key];
      const bool is_str = vs["type"].is_string() && vs["type"].str() == "string";
      // a string with an enum: one of its values, raw text as any string here (it was any text: list_files'
      // scope "this chat" passed, and the server took it as "all")
      std::vector<std::string> opts;
      if (is_str)
        for (const Json& o : vs["enum"].items())
          if (o.is_string()) opts.push_back(o.str());
      if (e == std::string::npos) {
        if (!opts.empty()) {
          const std::string sofar = s.substr(i);
          static const std::string closing = "\n" + kend;
          for (const std::string& o : opts) {
            if (o.compare(0, sofar.size(), sofar) == 0) return PARTIAL;  // (the value being written)
            if (sofar.compare(0, o.size(), o) == 0) {  // (written, its </parameter> coming)
              const std::string tail = sofar.substr(o.size());
              if (closing.compare(0, tail.size(), tail) == 0 || kend.compare(0, tail.size(), tail) == 0) return PARTIAL;
            }
          }
          return FAIL;
        }
        if (is_str || !vs.has("type")) return PARTIAL;
        // a JSON value so far, possibly followed by the start of "\n</parameter>"
        const std::string v = s.substr(i);
        for (size_t cut = v.size() + 1; cut-- > 0 && v.size() - cut <= kend.size() + 1;) {
          const std::string tail = v.substr(cut);
          const std::string closing = "\n" + kend;
          const bool tail_ok = closing.compare(0, tail.size(), tail) == 0 || kend.compare(0, tail.size(), tail) == 0;
          if (tail_ok && jcon::Checker(vs, false).check(v.substr(0, cut)) != FAIL) return PARTIAL;
        }
        return FAIL;
      }
      std::string v = s.substr(i, e - i);
      if (!v.empty() && v.back() == '\n') v.pop_back();
      if (!opts.empty() && std::find(opts.begin(), opts.end(), v) == opts.end()) return FAIL;
      // (checked as a value that has ended: a number at the text's end is PARTIAL to jcon, "12" may become "123", which
      //  refused every token after an integer's </parameter> to the call's end, each draw a scan of the whole
      //  vocabulary: 7 tokens of every read_file with a section, Qwen 3.5 4B's tool calls at ~14 tok/s instead of ~18)
      if (!is_str && vs.has("type") && jcon::Checker(vs, false).check(v + "\n") != DONE) return FAIL;
      i = e + kend.size();
    }
  }

 private:
  static void skip_ws(const std::string& s, size_t& i) {
    for (int n = 0; n < 2 && i < s.size() && (s[i] == '\n' || s[i] == ' '); ++n) ++i;
  }
  static Res ws_lit(const std::string& s, size_t& i, const char* t) {
    skip_ws(s, i);
    if (i >= s.size()) return PARTIAL;
    return literal(s, i, t);
  }
};

}  // namespace tcon_ref
