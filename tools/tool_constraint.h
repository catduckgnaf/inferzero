// Constrained tool calls: while the model writes a tool call, only tokens that keep the call well formed and fitting
// the tool's parameter schema are drawn. A long call can no longer lose a required argument (Pi's edit without its
// path), nest an argument in the wrong place, write code as a key, or end before its arguments are closed. What the
// arguments say is still the model's choice: only the tokens that would break the call's form are left out, so a call
// that was already well formed is sampled exactly as without the constraint.
//
// Qwen 3.x: after <tool_call>: <function=NAME> then <parameter=KEY> VALUE </parameter> blocks, </function>
// </tool_call>; a string value is the raw text, other types are JSON (checked with jcon against the schema). Spark-X's
// calls likewise with their own tags (src/call_tags.h). DeepSeek puts several calls in one block and marks each
// value as text or JSON. NemoChonk writes the arguments as one JSON object.
#pragma once
#include "../src/call_tags.h"
#include "../src/chat_deepseek.h"
#include "../src/chat_nemochonk.h"
#include "../src/json.h"
#include "json_constraint.h"
#include <cctype>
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
  // where the call whose text starts at `call` is closed, looked for from `from` on (npos: still open)
  virtual size_t closed(const std::string& text, size_t call, size_t from) const {
    return text.find(close(), std::max(call, from));
  }
  // whether the response may stop here, the call not closed yet: its closing tags are there, taken for those of a call
  // that a value quotes and never closes
  virtual bool may_stop(const std::string& /*call*/) const { return false; }
  // a control token's text allowed inside a call (a call syntax may use some)
  virtual bool special_ok(const std::string& piece) const { return piece == close(); }
  // FAIL, PARTIAL (it can still become a valid call) or DONE (the call is complete, the close marker included)
  virtual Res check(const std::string& s) const = 0;
  // The call so far: until the next set_prefix every check is of a text that starts with it (one sampling step's
  // candidates are the call plus one token each). A format that can resume keeps what it parsed of the call, so
  // that a check costs the part being written and not the whole call; no verdict changes.
  virtual void set_prefix(const std::string& /*call*/) {}
  // Step has already put the prefix in its buffer. A candidate needs no comparison of those bytes.
  virtual Res check_next(const std::string& s) const { return check(s); }
  bool empty() const { return tools_.empty(); }
  // A named choice applies to every invoke in a block. Set it before the first check.
  void only(const std::string& name) {
    std::erase_if(tools_, [&](const auto& t) { return t.first != name; });
  }

  // The text after the last open marker when that call is still open, else npos.
  size_t open_call(const std::string& text) const {
    const size_t o = text.rfind(open());
    if (o == std::string::npos || text.find(close(), o) != std::string::npos) return std::string::npos;
    return o + strlen(open());
  }

  // Follow the markers completed by this piece. A marker may span many pieces, including the last byte alone.
  // answer is npos while reasoning is open. Return true when this piece closed the call.
  bool advance(const std::string& text, size_t before, size_t answer, size_t& call) const {
    if (answer == text.npos) return false;
    auto from = [&](size_t len) { return before < len ? 0 : before - len + 1; };
    if (call == text.npos) {
      const size_t n = strlen(open());
      const size_t o = text.find(open(), std::max(answer, from(n)));
      if (o == text.npos) return false;
      call = o + n;
    }
    if (closed(text, call, from(strlen(close()))) == text.npos) return false;
    call = text.npos;
    return true;
  }

 protected:
  // tools: the request's "tools" (OpenAI form: [{type: function, function: {name, parameters}}])
  explicit ToolCon(const Json& tools, std::string (*name)(const Json&) = nullptr,
                   const Json& missing = Json::object()) {
    for (const Json& t : tools.items()) {
      const Json& f = t.has("function") ? t["function"] : t;
      if (f["name"].str().empty()) continue;
      tools_.push_back({name ? name(t) : f["name"].str(), f["parameters"].is_object() ? f["parameters"] : missing});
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

// Calls with one tag per parameter share the key rules and a JSON checker per schema.
class TaggedCall : public ToolCon {
 protected:
  using ToolCon::ToolCon;
  struct Params {
    const Json& schema;
    const std::vector<std::string>& seen;
    const Json& props = schema["properties"];
    const Json& addl = schema["additionalProperties"];
    bool any_key = addl.is_object() || addl.as_bool(false) || (!props.is_object() && !addl.is_bool());

    bool used(const std::string& name) const {
      return std::find(seen.begin(), seen.end(), name) != seen.end();
    }
    bool complete() const {
      for (const Json& q : schema["required"].items())
        if (!used(q.str())) return false;
      return true;
    }
    bool key_ok(const std::string& key, bool prefix) const {
      if (!prefix && used(key)) return false;
      if (any_key) return prefix || !key.empty();
      for (const auto& [name, v] : props.entries()) {
        (void)v;
        if (!used(name) && (prefix ? name.compare(0, key.size(), key) == 0 : name == key)) return true;
      }
      return false;
    }
    const Json& value(const std::string& key) const {
      static const Json any = Json::object();
      return props[key].is_null() ? (addl.is_object() ? addl : any) : props[key];
    }
  };
  mutable std::unordered_map<const Json*, std::unique_ptr<jcon::Checker>> checkers_;
  jcon::Checker& checker(const Json& vs, const Json* params) const {
    auto it = checkers_.find(&vs);
    if (it == checkers_.end()) it = checkers_.emplace(&vs, std::make_unique<jcon::Checker>(vs, false, params)).first;
    return *it->second;
  }
  // A number at the end of the text could still grow. Whitespace settles it for the JSON checker.
  static bool finished(jcon::Checker& ck, const std::string& v) {
    return ck.check(v + "\n") == DONE;
  }
  static const Json& deref(const Json& root, const Json& schema) {
    const Json* at = &schema;
    for (int hop = 0; hop < 8 && at->has("$ref"); ++hop) at = &jcon::ref_target(root, (*at)["$ref"].str());
    return *at;
  }
};

// Qwen 3.x (chat.h render / parse_tool_calls): <tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n
// ... </function>\n</tool_call>. Between the parts up to two whitespace characters; a string value is any text without
// "</parameter>" or "<parameter=" (the parser would end it there) but in a whole call it quotes (chat::value_end);
// other types are JSON values of their schema.
class QwenCall : public TaggedCall {
 public:
  explicit QwenCall(const Json& tools, const CallTags& tags = kQwenTags)
      : TaggedCall(tools), g_(tags), kend_(tags.value_end), closing_((tags.newlines ? "\n" : "") + kend_) {}
  const char* open() const override { return "<tool_call>"; }
  const char* close() const override { return "</tool_call>"; }
  // (the tags, where a model has them as tokens of their own)
  bool special_ok(const std::string& piece) const override {
    if (piece == close()) return true;
    for (const char* t : {g_.param, g_.param_end, g_.value, g_.value_end})
      if (*g_.value && piece == t) return true;
    return false;
  }
  size_t closed(const std::string& text, size_t call, size_t from) const override {
    const size_t e = text.find(close(), std::max(call, from));
    return e == std::string::npos ? e : chat::call_end(text, call, false, g_);  // (not one that a value quotes)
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

  Res check(const std::string& s) const override { return check(s, false); }
  bool may_stop(const std::string& call) const override {
    // (the first call checked; what may follow it by then, further whole calls, was read as its open value's text)
    const size_t e = chat::call_end(call, 0, true, g_);
    return e != std::string::npos && chat::call_end(call, 0, false, g_) == std::string::npos &&
           check(call.substr(0, e + strlen(close())), true) == DONE;
  }

 private:
  // ended: s is all there is, so closing tags at its end close the call (chat::last_calls)
  Res check(const std::string& s, bool ended) const {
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
      // (a name that ends where the next tag starts: ended inside the prefix only when that sign is in it too. After
      //  "get" a candidate "<" ends the name, "_all" goes on with it)
      if (live && i + (g_.eat_name_end ? 0 : 1) <= base_) at_ = At{i, params, {}};
    }
    const Params keys{*params, seen};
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
        if (!keys.complete()) return FAIL;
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
      if (i >= s.size()) return keys.key_ok(key, true) ? PARTIAL : FAIL;
      if (s[i] != g_.param_end[0] || !keys.key_ok(key, false)) return FAIL;
      seen.push_back(key);
      if ((r = literal(s, i, g_.param_end)) != DONE) return r;
      if ((r = literal(s, i, g_.value)) != DONE) return r;
      if (g_.newlines && i < s.size() && s[i] == '\n') ++i;
      // the value, up to </parameter>
      const std::string &kend = kend_, &closing = closing_;
      chat::ValueEnd ve = chat::value_end(s, i, g_);
      while (ve.tag == chat::ValueEnd::CALL) ve = chat::value_end(s, ve.at + 1, g_);  // (a lone one: text here)
      if (ve.tag == chat::ValueEnd::NEXT) return FAIL;
      const size_t e = ended && ve.tag == chat::ValueEnd::OPEN ? chat::last_calls(s, i, false, g_) : ve.at;
      // (a $ref followed first, to its type and enum: a parameter that is one, pydantic's nested models, had no
      //  "type" here and took any text)
      const Json& vs = deref(*params, keys.value(key));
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
      if (!is_str && vs.has("type") && !finished(checker(vs, params), v)) return FAIL;
      i = e + kend.size();
      if (live && !ended && i <= base_) {
        at_.i = i;
        at_.params = params;
        at_.seen = seen;
      }
    }
  }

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
  static void skip_ws(const std::string& s, size_t& i) {
    for (int n = 0; n < 2 && i < s.size() && (s[i] == '\n' || s[i] == ' '); ++n) ++i;
  }
  static Res ws_lit(const std::string& s, size_t& i, const char* t) {
    skip_ws(s, i);
    if (i >= s.size()) return PARTIAL;
    return literal(s, i, t);
  }
};

// DeepSeek writes one block of invokes. The flag has to fit before its first letter is drawn, when the model
// has yet to write the value that tells a string from the other types of a union.
class DsmlCall : public TaggedCall {
 public:
  explicit DsmlCall(const Json& tools, bool parallel = true)
      : TaggedCall(tools, deepseek::tool_name, no_params()), parallel_(parallel) {}
  const char* open() const override { return deepseek::kCalls; }
  const char* close() const override { return deepseek::kCallsEnd; }
  bool special_ok(const std::string& piece) const override {
    return piece == deepseek::kDsml || piece == close();
  }

  void set_prefix(const std::string& p) override {
    if (p.compare(0, prefix_.size(), prefix_) != 0) at_ = At();
    prefix_ = p;
    if (read(p, at_, true) == FAIL) at_ = At();
  }
  Res check(const std::string& s) const override {
    if (!prefix_.empty() && s.compare(0, prefix_.size(), prefix_) == 0) return check_next(s);
    At at;
    return read(s, at, false);
  }
  Res check_next(const std::string& s) const override {
    At at = at_;
    return read(s, at, false);
  }

 private:
  static constexpr CallTags g = deepseek::kTags;
  bool parallel_;
  // Omitting parameters declares a tool without arguments. An explicit {} still allows any keys.
  static Json no_params() {
    Json p = Json::object();
    p.set("properties", Json::object());
    return p;
  }
  // Ask the value's checker which first bytes fit. This follows refs and alternatives and includes untyped enums.
  struct Forms {
    jcon::Checker& ck;
    bool raw, free, json = false;
    explicit Forms(jcon::Checker& c) : ck(c), raw(c.check("\"") != FAIL), free(raw && c.free_string_after("\"")) {
      for (char b : std::string("{[tfn-0123456789"))
        if (c.check(std::string(1, b)) != FAIL) {
          json = true;
          break;
        }
    }
  };
  mutable std::unordered_map<const Json*, Forms> forms_;
  struct At {
    size_t pos = 0, scan = 0;
    const Json* params = nullptr;
    std::vector<std::string> seen;
    bool called = false, raw = false;
    const Forms* value = nullptr;
  };
  At at_;
  std::string prefix_;

  // A lone '<' can still begin either tag. Refuse a branch as soon as only that branch remains.
  static Res either(const std::string& s, size_t& i, const char* a, const char* b, bool& second) {
    size_t j = i;
    const Res r = a ? literal(s, j, a) : FAIL;
    second = r == FAIL;
    if (second) return b ? literal(s, i, b) : FAIL;
    i = j;
    return r;
  }

  Res read(const std::string& s, At& at, bool prime) const {
    for (;;) {
      if (at.value) {
        const Res r = value(s, at, prime);
        if (r != DONE) return r;
        at.value = nullptr;
      }
      size_t i = at.pos;
      while (i < s.size() && (s[i] == '\n' || s[i] == ' ')) ++i;
      at.pos = i;
      if (i == s.size()) return PARTIAL;
      bool closing;
      Res r;
      if (!at.params) {
        const char* next = !at.called || parallel_ ? g.func : nullptr;
        r = either(s, i, next, at.called ? close() : nullptr, closing);
        if (r != DONE) return r;
        if (closing) return i == s.size() ? DONE : FAIL;
        const size_t n = i;
        while (i < s.size() && s[i] != g.name_end && s[i] != '<' && s[i] != '\n') ++i;
        bool prefix;
        const Json* params = find(s.substr(n, i - n), &prefix);
        if (i == s.size()) return prefix ? PARTIAL : FAIL;
        if (!params) return FAIL;
        if ((r = literal(s, i, deepseek::kTagEnd)) != DONE) return r;
        at.params = params;
        at.pos = i;
        continue;
      }
      const Params keys{deref(*at.params, *at.params), at.seen};
      const bool more = jcon::more_keys(keys.props, keys.any_key, at.seen);
      r = either(s, i, more ? g.param : nullptr, keys.complete() ? g.func_end : nullptr, closing);
      if (r != DONE) return r;
      if (closing) {
        at.called = true;
        at.params = nullptr;
        at.seen.clear();
        at.pos = i;
        continue;
      }
      const size_t k = i;
      while (i < s.size() && s[i] != g.param_end[0] && s[i] != '<' && s[i] != '\n') ++i;
      const std::string key = s.substr(k, i - k);
      if (!keys.key_ok(key, i == s.size())) return FAIL;
      if ((r = literal(s, i, g.param_end)) != DONE) return r;
      const Json& vs = keys.value(key);
      const Forms& f = forms_.try_emplace(&vs, checker(vs, at.params)).first->second;
      bool json;
      if ((r = either(s, i, f.raw ? "true" : nullptr, f.json ? "false" : nullptr, json)) != DONE) return r;
      if ((r = literal(s, i, g.value)) != DONE) return r;
      at.seen.push_back(key);
      at.raw = !json;
      at.value = &f;
      at.pos = at.scan = i;
    }
  }

  // Until a DSML head is whole, a tail such as "</" may still be ordinary text. A close can start only after
  // a complete value. Keep the ambiguous bytes for the next step, even when the bar itself was split.
  static Res value(const std::string& s, At& at, bool prime) {
    const Forms& f = *at.value;
    size_t end = s.size(), after = end;
    Res marker = FAIL;
    bool head = false;
    for (size_t p = s.find('<', at.scan); p != s.npos; p = s.find('<', p + 1)) {
      if (s.compare(p, strlen(deepseek::kOpenHead), deepseek::kOpenHead) == 0) return FAIL;
      head = s.compare(p, strlen(deepseek::kCloseHead), deepseek::kCloseHead) == 0;
      after = p;
      marker = literal(s, after, g.value_end);
      if (marker != FAIL) { end = p; break; }
      if (head) return FAIL;
    }
    const size_t from = at.scan;
    at.scan = chat::hold_tags(s, from, end, {deepseek::kOpenHead, deepseek::kCloseHead});
    if (at.raw && f.free) {
      // Free text needs only the new bytes checked for UTF-8 and markers.
      for (size_t p = from; p < end;) {
        if ((unsigned char)s[p] < 0x80) { ++p; continue; }
        const int n = jcon::utf8_len(s, p);
        if (!n) return FAIL;
        if (n < 0) { at.scan = std::min(at.scan, p); return PARTIAL; }
        p += (size_t)n;
      }
    } else {
      std::string v = s.substr(at.pos, end - at.pos);
      if (at.raw) {
        v = Json(v).dump();
        v.pop_back();
      } else {
        // A JSON string would evade the flag on a union or an untyped parameter.
        const size_t first = v.find_first_not_of(" \n\r\t");
        if (first != v.npos && v[first] == '"') return FAIL;
        if (prime) f.ck.set_prefix(v);
      }
      if (marker == FAIL) return f.ck.check(v) == FAIL ? FAIL : PARTIAL;
      const bool complete = at.raw ? f.ck.check(v + '"') == DONE
                                  : !v.empty() && isdigit((unsigned char)v.back()) ? finished(f.ck, v)
                                  : f.ck.check(v) == DONE;
      if (!complete) {
        if (head) return FAIL;
        return f.ck.check(v + s.substr(end)) == FAIL ? FAIL : PARTIAL;
      }
    }
    if (marker != DONE) return PARTIAL;
    at.pos = after;
    return DONE;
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
    return (memo_ ? tc_.check_next(buf_) : tc_.check(buf_)) != FAIL;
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
