// DeepSeek-V4.1's chat format, written out from the model repository's encoding/encoding.py (its chat_template.jinja
// is a port of it; MIT): messages and tools rendered into the prompt, and model output parsed back into OpenAI-style
// reasoning / content / tool calls.
//
// The format (| for U+FF5C): <|begin_of_sentence|>, then <|System|>TEXT, <|User|>TEXT and <|Assistant|>, after which
// <think> opens the reasoning, or </think> says there is none; an assistant turn ends with <|end_of_sentence|>.
// Thinking on, the prompt starts with a system turn holding "Reasoning Effort: N". Tool results have no turn of
// their own: they are <tool_result> blocks of the user turn. A tool call is written as
// <|DSML| calls><|DSML| invoke name="..."><|DSML| parameter name="..." string="true|false">VALUE.
#pragma once
#include "call_tags.h"
#include "chat.h"
#include "json.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace deepseek {

#define DS_BAR "\xEF\xBD\x9C"    // U+FF5C, the bar of the special tokens
#define DS_SPC "\xE2\x96\x81"    // U+2581, the space in them
#define DS_DSML DS_BAR "DSML" DS_BAR
inline constexpr const char* kBos = "<" DS_BAR "begin" DS_SPC "of" DS_SPC "sentence" DS_BAR ">";
inline constexpr const char* kEos = "<" DS_BAR "end" DS_SPC "of" DS_SPC "sentence" DS_BAR ">";
inline constexpr const char* kSystem = "<" DS_BAR "System" DS_BAR ">";
inline constexpr const char* kUser = "<" DS_BAR "User" DS_BAR ">";
inline constexpr const char* kAssistant = "<" DS_BAR "Assistant" DS_BAR ">";
inline constexpr const char* kDsml = DS_DSML;  // (one token: tool_choice "none" never draws it)
inline constexpr const char* kOpenHead = "<" DS_DSML;
inline constexpr const char* kCloseHead = "</" DS_DSML;
inline constexpr const char* kCalls = "<" DS_DSML " calls>";
inline constexpr const char* kCallsEnd = "</" DS_DSML " calls>";
inline constexpr const char* kInvoke = "<" DS_DSML " invoke name=\"";
inline constexpr const char* kInvokeEnd = "</" DS_DSML " invoke>";
inline constexpr const char* kParam = "<" DS_DSML " parameter name=\"";
inline constexpr const char* kParamEnd = "</" DS_DSML " parameter>";
inline constexpr const char* kTagEnd = "\">";
inline constexpr CallTags kTags = {kInvoke, '"', true, kParam, "\" string=\"", kTagEnd, kParamEnd, kInvokeEnd, false};
inline constexpr const char* kNlCalls = "\n\n<" DS_DSML " calls>";  // (as a call follows the answer's text)
inline constexpr const char* kTools =
    "## Tools\n\nYou have access to a set of tools to help answer the user's question. You can invoke tools by writing "
    "a \"<" DS_DSML " calls>\" block like the following:\n\n<" DS_DSML " calls>\n<" DS_DSML
    " invoke name=\"$TOOL_NAME\">\n<" DS_DSML
    " parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</" DS_DSML
    " parameter>\n...\n</" DS_DSML
    " invoke>\n<" DS_DSML " invoke name=\"$TOOL_NAME2\">\n...\n</" DS_DSML " invoke>\n</" DS_DSML
    " calls>\n\nString parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, "
    "booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\nIf thinking_mode is "
    "enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool "
    "calls or final response.\n\nOtherwise, output directly after </think> with tool calls or final response.\n\n"
    "### Available Tool Schemas\n\n";
#undef DS_DSML
#undef DS_SPC
#undef DS_BAR

// "Reasoning Effort": 1 to 100, or a word (none given: high). The format's own words are low, high and max; medium and
// xhigh, which OpenAI clients send, are ours: medium halfway from low to high, xhigh the same as max
inline int effort_budget(const Json& effort) {
  if (effort.is_null()) return 75;
  if (effort.is_number()) {
    const double v = effort.as_number();
    if (v == std::floor(v) && v >= 1 && v <= 100) return (int)v;
  } else if (effort.is_string()) {
    static const std::pair<const char*, int> map[] = {
        {"low", 50}, {"medium", 62}, {"high", 75}, {"xhigh", 100}, {"max", 100}};
    for (const auto& [k, v] : map)
      if (effort.as_string() == k) return v;
  }
  throw std::runtime_error("Invalid reasoning_effort for DeepSeek-V4.1: a whole number from 1 to 100, or one of low, "
                           "medium, high, max");
}

// "ns::name" for a tool or a call that gives its namespace apart (a string, or an object with a name)
inline std::string qualified_name(const std::string& name, const Json& ns) {
  const std::string n = ns.is_object() ? ns["name"].str() : ns.str();
  const size_t p = name.find("::");
  const std::string prefix = p == std::string::npos ? "" : name.substr(0, p);
  const std::string bare = p == std::string::npos ? name : name.substr(p + 2);
  if (p != std::string::npos && !n.empty() && n != prefix)
    throw std::runtime_error("Conflicting tool namespaces: " + n + " != " + prefix);
  if (bare.find("::") != std::string::npos || n.find("::") != std::string::npos)
    throw std::runtime_error("A tool's name and its namespace must not contain '::': " + name);
  return n.empty() ? name : n + "::" + bare;
}

inline std::string tool_name(const Json& tool) {
  const Json& fn = tool["function"].is_object() ? tool["function"] : tool;
  return qualified_name(fn["name"].str(), tool["namespace"].is_null() ? fn["namespace"] : tool["namespace"]);
}

// A named choice can give the bare name. The forced prefix must use the spelling in the prompt.
inline std::string forced_call(const Json& tools, const std::string& name, std::string& only) {
  only.clear();
  if (!name.empty()) {
    for (const Json& t : tools.items()) {
      const std::string full = tool_name(t);
      if (name == full) { only = full; break; }
      if (only.empty() && name == t["function"]["name"].str(t["name"].str())) only = full;
    }
  }
  return std::string(kNlCalls) + "\n" + kInvoke + (only.empty() ? std::string() : only + kTagEnd + "\n");
}

inline std::string render_tools(const Json& tools) {
  std::string out = kTools;
  for (size_t i = 0; i < tools.size(); ++i) {
    const Json& tool = tools[i];
    const Json& fn = tool["function"].is_object() ? tool["function"] : tool;
    const Json& ns = tool["namespace"].is_null() ? fn["namespace"] : tool["namespace"];
    Json spec = Json::object();  // (the function as it was sent, its keys in their order, without the namespace)
    for (const auto& [k, v] : fn.entries())
      if (k != "namespace" && !(&fn == &tool && k == "type")) spec.set(k, v);
    spec.set("name", tool_name(tool));
    if (ns.is_object() && !ns["description"].str().empty())
      spec.set("description", ns["description"].str() + "\n" + fn["description"].str());
    out += (i ? "\n" : "") + spec.dump(true);
  }
  return out + "\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n";
}

// The text blocks of a content, joined by blank lines. Another kind is refused in a message; in a tool's result it is
// named, as the format does
inline std::string joined_text(const Json& c, bool tool_result = false) {
  if (!c.is_array()) return c.str();
  std::string out;
  bool first = true;
  for (const Json& b : c.items()) {
    const std::string ty = b.is_object() ? b["type"].str() : "";
    std::string t;
    if (b.is_string()) t = b.as_string();
    else if (ty == "text" || ty == "input_text" || (ty.empty() && b.has("text"))) t = b["text"].str();
    else if (tool_result) t = "[Unsupported " + ty + "]";
    else if (ty == "image" || ty == "image_url" || ty == "input_image")
      throw std::runtime_error("DeepSeek-V4.1: images are not supported yet");
    else throw std::runtime_error("Unsupported content part type: " + ty);
    out += (first ? "" : "\n\n") + t;
    first = false;
  }
  return out;
}

// A call's arguments as parameters: strings as they are, the rest as JSON. Arguments that are no object, not even as
// JSON text (or JSON text of it), become one parameter "arguments"
inline std::string render_arguments(const Json& fn) {
  Json a = fn["arguments"];
  for (int i = 0; i < 2 && a.is_string(); ++i) {
    Json p;
    if (!Json::try_parse(a.as_string(), p)) break;
    a = p;
  }
  if (!a.is_object()) {
    const Json raw = fn["arguments"];
    a = Json::object();
    a.set("arguments", raw);
  }
  std::string out;
  for (const auto& [k, v] : a.entries())
    out += (out.empty() ? "" : "\n") + std::string(kParam) + k + kTags.param_end + (v.is_string() ? "true" : "false") +
           kTagEnd + (v.is_string() ? v.as_string() : v.dump(true)) + kParamEnd;
  return out;
}

// The prompt for messages / tools in OpenAI form, up to the opened answer. effort: the request's reasoning_effort
// (null: high). Earlier turns' reasoning goes in only when there are tools, as the format does it
inline std::string render(const Json& messages, const Json& tools, bool thinking, const Json& effort = Json()) {
  struct Block {
    bool result;
    std::string id, text;
  };
  struct Turn {
    std::string role;
    const Json* m = nullptr;    // (a user turn can hold several messages: its blocks)
    std::vector<Block> blocks;
  };
  // user messages and tool results that follow each other: one user turn
  std::vector<Turn> turns;
  for (const Json& m : messages.items()) {
    std::string role = m["role"].str();
    if (role == "developer") role = "system";
    if (role == "function") role = "tool";
    if (role == "user" || role == "tool") {
      if (turns.empty() || turns.back().role != "user") turns.push_back({"user", nullptr, {}});
      const bool res = role == "tool";
      turns.back().blocks.push_back({res, res ? m["tool_call_id"].str() : "", joined_text(m["content"], res)});
    } else if (role == "system" || role == "assistant") {
      turns.push_back({role, &m, {}});
    } else {
      throw std::runtime_error("Unknown message role: " + role);
    }
  }
  const bool has_tools = tools.is_array() && tools.size() > 0;
  static const Json kEmpty = Json::object();
  if (has_tools && (turns.empty() || turns[0].role != "system"))
    turns.insert(turns.begin(), Turn{"system", &kEmpty, {}});

  // the results of one turn in the order of the calls they answer
  std::vector<std::string> ids;
  int last_user = -1;  // (the last turn with the user's words: results alone start no new turn)
  for (size_t i = 0; i < turns.size(); ++i) {
    Turn& t = turns[i];
    if (t.role == "assistant" && (*t.m)["tool_calls"].size() > 0) {
      ids.clear();
      for (const Json& tc : (*t.m)["tool_calls"].items()) ids.push_back(tc["id"].str(tc["function"]["id"].str()));
    } else if (t.role == "user") {
      std::vector<Block> res;
      for (const Block& b : t.blocks)
        if (b.result) res.push_back(b);
      auto order = [&](const Block& b) {  // (an id no call has: with the first)
        for (size_t k = ids.size(); k-- > 0;)
          if (!ids[k].empty() && ids[k] == b.id) return k;
        return (size_t)0;
      };
      std::stable_sort(res.begin(), res.end(), [&](const Block& a, const Block& b) { return order(a) < order(b); });
      size_t k = 0;
      for (Block& b : t.blocks)
        if (b.result) b = res[k++];
      if (res.size() < t.blocks.size()) last_user = (int)i;
    } else if (t.role == "system" && i > 0) {
      last_user = (int)i;
    }
  }

  std::string out = kBos;
  if (thinking)
    out += std::string(kSystem) + "Reasoning Effort: " + std::to_string(effort_budget(effort)) +
           " (range 1-100, the higher the value, the more thorough the reasoning)\n\n";
  for (size_t i = 0; i < turns.size(); ++i) {
    const Turn& t = turns[i];
    const bool last = i + 1 == turns.size();
    if (t.role == "system") {
      if (i > 0 || !thinking) out += kSystem;
      out += joined_text((*t.m)["content"]);
      if (i == 0 && has_tools) out += "\n\n" + render_tools(tools);
    } else if (t.role == "user") {
      out += kUser;
      for (size_t k = 0; k < t.blocks.size(); ++k)
        out += (k ? "\n\n" : "") +
               (t.blocks[k].result ? "<tool_result>" + t.blocks[k].text + "</tool_result>" : t.blocks[k].text);
    } else {
      const Json& m = *t.m;
      if (thinking && (has_tools || (int)i > last_user))
        out += (m["reasoning_content"].is_string() ? m["reasoning_content"] : m["reasoning"]).str() + "</think>";
      out += joined_text(m["content"]);
      if (m["tool_calls"].size() > 0) {
        out += std::string(kNlCalls) + "\n";
        for (const Json& tc : m["tool_calls"].items()) {
          const Json& fn = tc["function"];
          out += kInvoke + tool_name(tc) + kTagEnd + "\n" + render_arguments(fn) + "\n" + kInvokeEnd + "\n";
        }
        out += kCallsEnd;
      }
      out += kEos;
    }
    // the answer's header: before an assistant turn, and at the end (there also after an assistant turn or a system
    // turn alone, where the format writes none: the model would have nothing to answer)
    const bool asks = t.role == "user" || (t.role == "system" && i > 0);
    if (last || (asks && turns[i + 1].role == "assistant")) {
      const bool think = thinking && (last || has_tools || (int)i >= last_user);
      out += std::string(kAssistant) + (think ? "<think>" : "</think>");
    }
  }
  return out;
}

struct Parsed {
  std::string reasoning, content;
  std::vector<chat::ToolCall> tool_calls;
};

// Stop at the next invoke even if this one lost its closing tag. It must never borrow another call's parameters.
inline bool parse_invoke(std::string_view s, chat::ToolCall& tc) {
  auto take = [&](std::string_view tag) {
    if (!s.starts_with(tag)) return false;
    s.remove_prefix(tag.size());
    return true;
  };
  auto name = [&](std::string& out, const char* end) {
    const size_t n = s.find_first_of("\"<\n");
    if (!n || n == s.npos) return false;
    out = s.substr(0, n);
    s.remove_prefix(n);
    return take(end);
  };
  if (!name(tc.name, kTagEnd)) return false;
  for (;;) {
    while (!s.empty() && (s.front() == '\n' || s.front() == ' ')) s.remove_prefix(1);
    if (take(kInvokeEnd)) return true;
    std::string key;
    if (!take(kParam) || !name(key, kTags.param_end)) return false;
    const bool raw = take("true");
    if ((!raw && !take("false")) || !take(kTagEnd)) return false;
    const size_t e = s.find(kParamEnd);
    if (e == s.npos) return false;
    const auto body = s.substr(0, e);
    if (body.find(kOpenHead) != s.npos || body.find(kCloseHead) != s.npos) return false;
    const std::string val(body);
    Json v;
    // (a value that says it is JSON and is not: kept as text, so nothing is lost)
    if (raw || !Json::try_parse(val, v)) v = Json(val);
    tc.arguments.set(key, std::move(v));
    s.remove_prefix(e + strlen(kParamEnd));
  }
}

// Model output after the prompt (special tokens as their text). thinking: the prompt opened <think>, so the text
// starts as reasoning. Streaming (final false): text that may be the start of </think> or of the calls is held back,
// and a call counts once it is complete, so every part only grows. Calls the reasoning writes before its </think> are
// reasoning; with no </think> at all they end it. A calls block with no complete call is kept as content
inline Parsed parse(const std::string& s, bool thinking, bool final = true) {
  static const std::string kThinkEnd = "</think>", calls = kCalls, invoke = kInvoke;
  Parsed r;
  const std::string t = s.substr(0, s.find(kEos));
  size_t pos = 0;
  if (thinking) {
    const size_t e = t.find(kThinkEnd), c = t.find(calls);
    if (e == std::string::npos && (c == std::string::npos || !final)) {
      const size_t to = std::min(c, t.size());
      r.reasoning = t.substr(0, final ? to : chat::hold_tags(t, 0, to, {"</think>", kNlCalls, kCalls, kEos}));
      if (c != std::string::npos && chat::ends_with(r.reasoning, "\n\n")) r.reasoning.resize(r.reasoning.size() - 2);
      return r;
    }
    r.reasoning = t.substr(0, e != std::string::npos ? e : c);
    if (e == std::string::npos && chat::ends_with(r.reasoning, "\n\n")) r.reasoning.resize(r.reasoning.size() - 2);
    pos = e == std::string::npos ? c : e + kThinkEnd.size();
  }
  const size_t c = t.find(calls, pos);
  if (c == std::string::npos) {
    r.content = t.substr(pos, (final ? t.size() : chat::hold_tags(t, pos, t.size(), {kNlCalls, kCalls, kEos})) - pos);
    return r;
  }
  r.content = t.substr(pos, c - pos);
  if (chat::ends_with(r.content, "\n\n")) r.content.resize(r.content.size() - 2);
  std::string_view block(t);
  block.remove_prefix(c + calls.size());
  block = block.substr(0, block.find(kCallsEnd));
  for (size_t p = block.find(invoke); p != block.npos;) {
    const size_t start = p + invoke.size();
    p = block.find(invoke, start);
    chat::ToolCall tc;
    if (parse_invoke(block.substr(start, p - start), tc)) r.tool_calls.push_back(std::move(tc));
  }
  if (final && r.tool_calls.empty()) r.content = t.substr(pos);
  return r;
}

// The server's parser (chat::OutputParserBase) over parse()
class OutputParser : public chat::OutputParserBase {
 public:
  explicit OutputParser(bool thinking) : thinking_(thinking) {}
  void update(const std::string& text, bool final, std::string& d_reason, std::string& d_content) override {
    const Parsed p = parse(text, thinking_, final);
    d_reason = chat::new_end(p.reasoning, sent_r_);
    d_content = chat::new_end(p.content, sent_c_);
  }
  std::string reasoning_text(const std::string& text) const override { return parse(text, thinking_).reasoning; }
  std::string content_text(const std::string& text) const override { return parse(text, thinking_).content; }
  std::vector<chat::ToolCall> tool_calls(const std::string& text) const override {
    return parse(text, thinking_).tool_calls;
  }
  std::vector<chat::PartialToolCall> partial_tool_calls(const std::string& text, bool final) const override {
    std::vector<chat::PartialToolCall> v;
    for (const auto& tc : parse(text, thinking_, final).tool_calls) v.push_back({tc.name, tc.arguments.dump(), true});
    return v;
  }

 private:
  bool thinking_;
  size_t sent_r_ = 0, sent_c_ = 0;
};

}  // namespace deepseek
