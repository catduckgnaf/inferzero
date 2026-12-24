// Constrained tool calls: while the model writes a tool call, only tokens that keep the call well formed and fitting
// the tool's parameter schema are drawn. A long call can no longer lose a required argument (Pi's edit without its
// path), nest an argument in the wrong place, write code as a key, or end before its arguments are closed. What the
// arguments say is still the model's choice: only the tokens that would break the call's form are left out, so a call
// that was already well formed is sampled exactly as without the constraint.
//
// Gemma 4: after <|tool_call>: call:NAME{key:value,...}<tool_call|>; keys are bare words, strings are delimited by
// <|"|>, other values are numbers, true / false / null, [...] and {...}. Schema subset as jcon (type, properties,
// required, additionalProperties, items, minItems / maxItems, enum, const, anyOf / oneOf, $ref, {} = any value).
// Qwen 3.x: after <tool_call>: <function=NAME> then <parameter=KEY> VALUE </parameter> blocks, </function>
// </tool_call>; a string value is the raw text, other types are JSON (checked with jcon against the schema). Spark-X's
// calls likewise with their own tags (src/call_tags.h).
#pragma once
#include "../src/call_tags.h"
#include "../src/chat_nemochonk.h"
#include "../src/json.h"
#include "json_constraint.h"
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace tcon {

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
  // a control token's text allowed inside a call (the call syntax uses some, e.g. Gemma's <|"|>)
  virtual bool special_ok(const std::string& piece) const { return piece == close(); }
  // FAIL, PARTIAL (it can still become a valid call) or DONE (the call is complete, the close marker included)
  virtual Res check(const std::string& s) const = 0;
  // The call so far: until the next set_prefix every check is of a text that starts with it (one sampling step's
  // candidates are the call plus one token each). A format that can resume keeps what it parsed of the call, so
  // that a check costs the part being written and not the whole call; no verdict changes.
  virtual void set_prefix(const std::string& /*call*/) {}
  bool empty() const { return tools_.empty(); }
  // Calls to tool `name` alone (before the first check). For a forced call whose format has no sign of its own after
  // the name: "get" could go on as "get_all"
  void only(const std::string& name) {
    std::erase_if(tools_, [&](const auto& t) { return t.first != name; });
  }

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

class GemmaCall : public ToolCon {
 public:
  static constexpr const char* kOpen = "<|tool_call>";
  static constexpr const char* kClose = "<tool_call|>";
  static constexpr const char* kQ = "<|\"|>";

  explicit GemmaCall(const Json& tools) : ToolCon(tools) {}
  const char* open() const override { return kOpen; }
  const char* close() const override { return kClose; }
  bool special_ok(const std::string& piece) const override { return piece == kQ || piece == kClose; }

  // How `s` (the text after <|tool_call>) relates to a valid call: FAIL, PARTIAL (it can still become one) or
  // DONE (the call is complete, <tool_call|> included).
  Res check(const std::string& s) const override {
    size_t i = 0;
    Res r = literal(s, i, "call:");
    if (r != DONE) return r;
    const size_t n0 = i;
    while (i < s.size() && s[i] != '{') ++i;
    const std::string name = s.substr(n0, i - n0);
    bool prefix = false;
    const Json* params = find(name, &prefix);
    if (i >= s.size()) return prefix ? PARTIAL : FAIL;
    if (!params) return FAIL;
    root_ = params;
    alts_.start();
    r = value(*params, s, i, 0, true);
    if (r != DONE) return r;
    r = literal(s, i, kClose);  // then the call ends
    return r == DONE && i != s.size() ? FAIL : r;
  }

 private:
  mutable const Json* root_ = nullptr;
  mutable jcon::AltMemo alts_;

  const Json& resolve(const Json& sc) const {
    const std::string ref = sc["$ref"].str();
    return ref.empty() || !root_ ? sc : jcon::ref_target(*root_, ref);
  }

  Res value(const Json& sc0, const std::string& s, size_t& i, int depth, bool top = false) const {
    if (depth > 32) return FAIL;
    const Json& sc = resolve(sc0);
    for (const char* k : {"anyOf", "oneOf"}) {
      if (!sc[k].is_array()) continue;
      const jcon::AltMemo::Key key{&sc, i, depth};
      Res best = FAIL;
      if (alts_.get(key, best, i)) return best;
      size_t bi = i;
      for (const Json& br : sc[k].items()) {
        size_t j = i;
        const Res r = value(br, s, j, depth + 1);
        if (r == DONE) { best = DONE; bi = j; break; }
        if (r == PARTIAL && best == FAIL) { best = PARTIAL; bi = j; }
      }
      i = bi;
      alts_.put(key, best, i);
      return best;
    }
    if (i >= s.size()) return PARTIAL;
    if (top) return s[i] == '{' ? object(sc, s, i, depth) : FAIL;  // (the arguments: always an object)
    // enum / const: one of the allowed values, written as the call syntax writes it
    if (sc["enum"].is_array() || sc.has("const")) {
      std::vector<std::string> opts;
      if (sc.has("const")) opts.push_back(text_of(sc["const"]));
      for (const Json& e : sc["enum"].items()) opts.push_back(text_of(e));
      return jcon::one_of(opts, s, i);
    }
    const char c = s[i];
    if (c == '<') return has_type(sc, "string") ? string(s, i) : FAIL;
    if (c == '{') return has_type(sc, "object") ? object(sc, s, i, depth) : FAIL;
    if (c == '[') return has_type(sc, "array") ? array(sc, s, i, depth) : FAIL;
    if (c == '-' || (c >= '0' && c <= '9')) return has_type(sc, "number") ? number(s, i, integer_only(sc)) : FAIL;
    if (c == 't') return has_type(sc, "boolean") ? literal(s, i, "true") : FAIL;
    if (c == 'f') return has_type(sc, "boolean") ? literal(s, i, "false") : FAIL;
    if (c == 'n') return has_type(sc, "null") ? literal(s, i, "null") : FAIL;
    return FAIL;
  }
  static std::string text_of(const Json& v) {
    if (v.is_string()) return std::string(kQ) + v.str() + kQ;
    return v.dump();
  }
  // <|"|>text<|"|>: any text up to the closing delimiter
  Res string(const std::string& s, size_t& i) const {
    const Res r = literal(s, i, kQ);
    if (r != DONE) return r;
    const size_t e = s.find(kQ, i);
    if (e == std::string::npos) { i = s.size(); return PARTIAL; }
    i = e + strlen(kQ);
    return DONE;
  }
  static Res number(const std::string& s, size_t& i, bool integer) {
    if (s[i] == '-') ++i;
    if (i >= s.size()) return PARTIAL;
    if (s[i] == '0') ++i;
    else if (s[i] >= '1' && s[i] <= '9') { while (i < s.size() && isdigit((unsigned char)s[i])) ++i; }
    else return FAIL;
    if (i >= s.size()) return PARTIAL;
    if (s[i] == '.') {
      if (integer) return FAIL;
      ++i;
      if (i >= s.size()) return PARTIAL;
      if (!isdigit((unsigned char)s[i])) return FAIL;
      while (i < s.size() && isdigit((unsigned char)s[i])) ++i;
      if (i >= s.size()) return PARTIAL;
    }
    return DONE;  // (a number ends where ',', '}' or ']' follows: checked by the container)
  }
  Res object(const Json& sc, const std::string& s, size_t& i, int depth) const {
    ++i;  // '{'
    const Json& props = sc["properties"];
    const Json& addl = sc["additionalProperties"];
    const bool any_key = addl.is_object() || addl.as_bool(false) || (!props.is_object() && !addl.is_bool());
    std::vector<std::string> seen;
    auto required_seen = [&]() {
      for (const Json& r : sc["required"].items())
        if (std::find(seen.begin(), seen.end(), r.str()) == seen.end()) return false;
      return true;
    };
    for (bool first = true;; first = false) {
      if (i >= s.size()) return PARTIAL;
      if (s[i] == '}') {
        if (!required_seen()) return FAIL;
        ++i;
        return DONE;
      }
      if (!first) {
        if (s[i] != ',') return FAIL;
        if (!jcon::more_keys(props, any_key, seen)) return FAIL;  // (a comma only where another key can follow)
        if (++i >= s.size()) return PARTIAL;
      }
      // the key: a bare word, one of the listed properties not used yet (a prefix of one while being written)
      const size_t k0 = i;
      while (i < s.size() && (isalnum((unsigned char)s[i]) || s[i] == '_' || s[i] == '-' || s[i] == '.' || s[i] == '$')) ++i;
      const std::string key = s.substr(k0, i - k0);
      auto allowed = [&](bool prefix) {
        if (key.empty()) return prefix;
        if (std::find(seen.begin(), seen.end(), key) != seen.end() && !prefix) return false;
        if (any_key) return true;
        for (const auto& [name, v] : props.entries()) {
          (void)v;
          if (std::find(seen.begin(), seen.end(), name) != seen.end()) continue;
          if (prefix ? name.compare(0, key.size(), key) == 0 : name == key) return true;
        }
        return false;
      };
      if (i >= s.size()) return allowed(true) ? PARTIAL : FAIL;
      if (s[i] != ':' || !allowed(false)) return FAIL;
      seen.push_back(key);
      if (++i >= s.size()) return PARTIAL;
      static const Json any = Json::object();
      const Json& vs = props[key].is_null() ? (addl.is_object() ? addl : any) : props[key];
      const Res vr = value(vs, s, i, depth + 1);
      if (vr != DONE) return vr;
    }
  }
  Res array(const Json& sc, const std::string& s, size_t& i, int depth) const {
    ++i;  // '['
    static const Json any = Json::object();
    const Json& items = sc["items"].is_object() ? sc["items"] : any;
    const int64_t mn = sc["minItems"].as_int(0), mx = sc["maxItems"].as_int(1 << 30);
    for (int64_t n = 0;; ++n) {
      if (i >= s.size()) return PARTIAL;
      if (s[i] == ']') {
        if (n < mn) return FAIL;
        ++i;
        return DONE;
      }
      if (n > 0) {
        if (s[i] != ',') return FAIL;
        if (++i >= s.size()) return PARTIAL;
      }
      if (n >= mx) return FAIL;
      const Res r = value(items, s, i, depth + 1);
      if (r != DONE) return r;
    }
  }
};

// Qwen 3.x (chat.h render / parse_tool_calls): <tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n
// ... </function>\n</tool_call>. Between the parts up to two whitespace characters; a string value is any text without
// "</parameter>" or "<parameter=" (the parser would end it there); other types are JSON values of their schema.
class QwenCall : public ToolCon {
 public:
  explicit QwenCall(const Json& tools, const CallTags& tags = kQwenTags)
      : ToolCon(tools), g_(tags), kend_(tags.value_end), closing_((tags.newlines ? "\n" : "") + kend_) {}
  const char* open() const override { return "<tool_call>"; }
  const char* close() const override { return "</tool_call>"; }
  // (the tags, where a model has them as tokens of their own)
  bool special_ok(const std::string& piece) const override {
    if (piece == close()) return true;
    for (const char* t : {g_.param, g_.param_end, g_.value, g_.value_end})
      if (*g_.value && piece == t) return true;
    return false;
  }

  // The call so far (ToolCon::set_prefix). A parameter block that is closed inside it (its </parameter> read) is
  // parsed the same in every text that starts with it: where it ends and which keys were seen by then are kept (at_),
  // and a check of such a text starts there. The value being written, when it is JSON, keeps its completed members
  // in its checker's own memo (jcon set_prefix), on all of it but the last characters, which may yet be the start
  // of "\n</parameter>" and are cut off in turn below. Without this every candidate token was the whole call parsed
  // again, each closed JSON argument and each cut of the open one with a checker (and a copy of the schema) of its
  // own: a call with an array of objects ran at 22.8 tok/s where a call with a text argument ran at 56.1 (35B-A3B)
  void set_prefix(const std::string& p) override {
    if (p.size() < prefix_.size() || p.compare(0, prefix_.size(), prefix_) != 0) at_ = At();
    prefix_ = p;
    base_ = p.size();
    priming_ = true;
    (void)check(p);
    priming_ = false;
  }

  Res check(const std::string& s) const override {
    // (only for a text that starts with the prefix; any other is parsed from its start, as without a prefix)
    const bool live = base_ > 0 && s.size() >= base_ && s.compare(0, base_, prefix_) == 0;
    size_t i = 0;
    Res r;
    const Json* params = nullptr;
    std::vector<std::string> seen;
    if (live && at_.params) {
      i = at_.i;
      params = at_.params;
      seen = at_.seen;
    } else {
      if (*g_.func && (r = ws_lit(s, i, g_.func)) != DONE) return r;
      const size_t n0 = i;
      while (i < s.size() && s[i] != g_.name_end && s[i] != '\n') ++i;
      const std::string name = s.substr(n0, i - n0);
      bool prefix = false;
      params = find(name, &prefix);
      if (i >= s.size()) return prefix ? PARTIAL : FAIL;
      if (s[i] != g_.name_end || !params) return FAIL;
      if (g_.eat_name_end) ++i;
      if (live && i <= base_) at_ = At{i, params, {}};
    }
    const Json& props = (*params)["properties"];
    const Json& addl = (*params)["additionalProperties"];
    const bool any_key = addl.is_object() || addl.as_bool(false) || (!props.is_object() && !addl.is_bool());
    for (;;) {
      // the next part: a parameter, or the end of the function (only once every required parameter is there)
      size_t j = i;
      skip_ws(s, j);
      if (j >= s.size()) return PARTIAL;
      const std::string kp = g_.param, kf = g_.func_end;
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
        if ((r = literal(s, i, g_.func_end)) != DONE) return r;
        if (kf != close() && (r = ws_lit(s, i, close())) != DONE) return r;
        return i == s.size() ? DONE : FAIL;
      }
      i = j;
      if ((r = literal(s, i, g_.param)) != DONE) return r;
      const size_t k0 = i;
      while (i < s.size() && s[i] != g_.param_end[0] && s[i] != '\n') ++i;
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
      if (s[i] != g_.param_end[0] || !key_ok(false)) return FAIL;
      seen.push_back(key);
      if ((r = literal(s, i, g_.param_end)) != DONE) return r;
      if ((r = literal(s, i, g_.value)) != DONE) return r;
      if (g_.newlines && i < s.size() && s[i] == '\n') ++i;
      // the value, up to </parameter>
      const std::string &kend = kend_, &closing = closing_;
      const size_t e = s.find(kend, i);
      const size_t bad = s.find(kp, i);
      if (bad != std::string::npos && (e == std::string::npos || bad < e)) return FAIL;
      static const Json any = Json::object();
      // (a $ref followed first, to its type and enum: a parameter that is one, pydantic's nested models, had no
      //  "type" here and took any text)
      const Json* at = props[key].is_null() ? (addl.is_object() ? &addl : &any) : &props[key];
      for (int hop = 0; hop < 8 && at->has("$ref"); ++hop) at = &jcon::ref_target(*params, (*at)["$ref"].str());
      const Json& vs = *at;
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
        std::string v = s.substr(i);
        const size_t n = v.size(), tail_max = kend.size() + 1;
        jcon::Checker& ck = checker(vs, params);
        // (the call so far: the value's text without the characters a cut below may take off is in every text
        //  checked until the next step)
        if (priming_) ck.set_prefix(n > tail_max ? v.substr(0, n - tail_max) : std::string());
        for (size_t cut = n + 1; cut-- > 0 && n - cut <= tail_max;) {
          const size_t tl = n - cut;  // (the tail: the text from cut)
          const bool tail_ok = closing.compare(0, tl, s, i + cut, tl) == 0 || kend.compare(0, tl, s, i + cut, tl) == 0;
          if (!tail_ok) continue;
          v.resize(cut);  // (the cuts only shorten it)
          if (ck.check(v) != FAIL) return PARTIAL;
        }
        return FAIL;
      }
      std::string v = s.substr(i, e - i);
      if (g_.newlines && !v.empty() && v.back() == '\n') v.pop_back();
      if (!opts.empty() && std::find(opts.begin(), opts.end(), v) == opts.end()) return FAIL;
      // (checked as a value that has ended: a number at the text's end is PARTIAL to jcon, "12" may become "123", which
      //  refused every token after an integer's </parameter> to the call's end, each draw a scan of the whole
      //  vocabulary: 7 tokens of every read_file with a section, Qwen 3.5 4B's tool calls at ~14 tok/s instead of ~18)
      if (!is_str && vs.has("type") && checker(vs, params).check(v + "\n") != DONE) return FAIL;
      i = e + kend.size();
      if (live && i <= base_) {
        at_.i = i;
        at_.params = params;
        at_.seen = seen;
      }
    }
  }

 private:
  struct At {  // the end of the last parameter block closed inside the prefix (or of <function=NAME>)
    size_t i = 0;
    const Json* params = nullptr;
    std::vector<std::string> seen;
  };
  CallTags g_;
  std::string kend_, closing_;  // (the value's end, and with the newline the format puts before it)
  std::string prefix_;
  size_t base_ = 0;
  bool priming_ = false;
  mutable At at_;
  // a parameter's checker, made once (it was made, schema copied, for every check)
  mutable std::unordered_map<const Json*, std::unique_ptr<jcon::Checker>> checkers_;
  jcon::Checker& checker(const Json& vs, const Json* params) const {
    auto it = checkers_.find(&vs);
    if (it == checkers_.end()) it = checkers_.emplace(&vs, std::make_unique<jcon::Checker>(vs, false, params)).first;
    return *it->second;
  }
  static void skip_ws(const std::string& s, size_t& i) {
    for (int n = 0; n < 2 && i < s.size() && (s[i] == '\n' || s[i] == ' '); ++n) ++i;
  }
  static Res ws_lit(const std::string& s, size_t& i, const char* t) {
    skip_ws(s, i);
    if (i >= s.size()) return PARTIAL;
    return literal(s, i, t);
  }
};

// NemoChonk (src/chat_nemochonk.h): after [TOOL_CALLS]: NAME[ARGS] and the arguments as JSON (jcon against the
// tool's schema), then the end of the turn or the next [TOOL_CALLS]. No marker closes a call, so the text after the
// first [TOOL_CALLS] is one run of calls to the answer's end.
class NemoCall : public ToolCon {
 public:
  explicit NemoCall(const Json& tools) : ToolCon(tools) {
    for (const auto& t : tools_) args_.push_back(std::make_unique<jcon::Checker>(t.second, true));
  }
  const char* open() const override { return "[TOOL_CALLS]"; }
  const char* close() const override { return "</s>"; }
  bool special_ok(const std::string& piece) const override {
    return piece == close() || piece == open() || piece == "[ARGS]";
  }
  // The call so far: the calls complete in it are not read again, and the open one's checker keeps its members
  void set_prefix(const std::string& p) override {
    prefix_ = p;
    from_ = 0;
    size_t i = 0, a = 0;
    const jcon::Checker* c = nullptr;
    while (args_at(p, i, a, c) == DONE) {
      const size_t e = nemochonk::json_end(p, a);
      if (e == std::string::npos) {
        const_cast<jcon::Checker*>(c)->set_prefix(p.substr(a));
        return;
      }
      if (p.compare(e, strlen(open()), open()) != 0) return;
      from_ = i = e + strlen(open());
    }
  }
  Res check(const std::string& s) const override {
    size_t i = from_ && s.compare(0, prefix_.size(), prefix_) == 0 ? from_ : 0;
    for (;;) {
      size_t a = 0;
      const jcon::Checker* c = nullptr;
      Res r = args_at(s, i, a, c);
      if (r != DONE) return r;
      const size_t e = nemochonk::json_end(s, a);
      r = c->check(s.substr(a, e == std::string::npos ? std::string::npos : e - a));
      if (e == std::string::npos || r != DONE) return e == std::string::npos ? r : FAIL;
      if (e == s.size()) return DONE;
      size_t j = e;
      if (literal(s, j, close()) == DONE) return j == s.size() ? DONE : FAIL;
      j = e;
      r = literal(s, j, open());
      if (r != DONE) return r;
      i = j;
    }
  }

 private:
  // NAME[ARGS] at s[i]: where the arguments start and the tool's checker
  Res args_at(const std::string& s, size_t i, size_t& a, const jcon::Checker*& c) const {
    const size_t m = s.find("[ARGS]", i);
    const std::string name = s.substr(i, m == std::string::npos ? std::string::npos : m - i);
    if (m == std::string::npos) {  // (the name, or the marker, still being written)
      for (const auto& t : tools_)
        if ((t.first + "[ARGS]").compare(0, name.size(), name) == 0) return PARTIAL;
      return FAIL;
    }
    for (size_t k = 0; k < tools_.size(); ++k)
      if (tools_[k].first == name) {
        a = m + strlen("[ARGS]");
        c = args_[k].get();
        return DONE;
      }
    return FAIL;
  }
  std::vector<std::unique_ptr<jcon::Checker>> args_;
  std::string prefix_;
  size_t from_ = 0;
};

// One sampling step inside an open call: whether a token's text keeps the call valid (the predicate of
// Sampler::sample_allowed). Where few tokens fit (a parameter's name, an enum value, a closing tag) the sampler goes
// far down the vocabulary, up to all of it, and each candidate was the call copied and parsed. The checks are
// prefix-closed (a text that cannot become a call has no continuation that can), so after the first few candidates
// the verdict on a candidate's first byte and on its first two bytes is kept for the step, and a token whose prefix
// failed is refused without a parse (as json answers since #80). The same verdicts, so the same tokens.
class Step {
 public:
  // call: the open call's text so far; memo: false = every candidate parsed from the call's start, as before
  Step(ToolCon& tc, const std::string& call, bool memo) : tc_(tc), buf_(call), base_(call.size()), memo_(memo) {
    if (memo_) {
      tc_.set_prefix(call);
      std::memset(pre1_, -1, sizeof pre1_);
    }
  }
  // piece: a token's text (not empty)
  bool ok(const std::string& piece) {
    if (memo_ && ++tried_ > 8) {
      const uint8_t b0 = (uint8_t)piece[0];
      if (pre1_[b0] < 0) pre1_[b0] = fits(piece.data(), 1) ? 1 : 0;
      if (pre1_[b0] == 0) return false;
      if (piece.size() == 1) return true;
      const uint16_t k2 = (uint16_t)(b0 << 8 | (uint8_t)piece[1]);
      auto it = pre2_.find(k2);
      if (it == pre2_.end()) it = pre2_.emplace(k2, fits(piece.data(), 2)).first;
      if (!it->second) return false;
      if (piece.size() == 2) return true;
    }
    return fits(piece.data(), piece.size());
  }

 private:
  bool fits(const char* p, size_t n) {
    buf_.resize(base_);
    buf_.append(p, n);
    return tc_.check(buf_) != FAIL;
  }
  ToolCon& tc_;
  std::string buf_;
  size_t base_;
  bool memo_;
  int tried_ = 0;
  int8_t pre1_[256];
  std::unordered_map<uint16_t, bool> pre2_;
};

}  // namespace tcon
