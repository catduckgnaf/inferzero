// Chat formatting for Qwen3.5 / Qwen3.6 / Qwen3.8 GGUF chat templates (ChatML + <think> + XML tool calls),
// implemented directly instead of through a Jinja interpreter, plus parsing of model output back into
// OpenAI-style reasoning / content / tool_calls.
#pragma once
#include "call_tags.h"
#include "json.h"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

struct ChatOptions {
  bool add_generation_prompt = true;
  bool enable_thinking = true;
  std::string reasoning_effort;  // Qwen3.8 template: "xhigh" (default), "medium", "low"
  bool preserve_thinking = false;  // Qwen3.6 template option: earlier turns keep their reasoning (Qwen3.8: always)
};

namespace chat {

inline std::string trim(const std::string& s) {
  const char* ws = " \t\n\r\f\v";
  const size_t a = s.find_first_not_of(ws);
  if (a == std::string::npos) return "";
  const size_t b = s.find_last_not_of(ws);
  return s.substr(a, b - a + 1);
}
inline std::string rstrip_nl(std::string s) { while (!s.empty() && s.back() == '\n') s.pop_back(); return s; }
inline std::string lstrip_nl(const std::string& s) { size_t i = 0; while (i < s.size() && s[i] == '\n') ++i; return s.substr(i); }
inline bool starts_with(const std::string& s, const std::string& p) { return s.compare(0, p.size(), p) == 0; }
inline bool ends_with(const std::string& s, const std::string& p) {
  return s.size() >= p.size() && s.compare(s.size() - p.size(), p.size(), p) == 0;
}

// Text of a message content: a string, or an array of parts (text parts are concatenated; an image part becomes
// Qwen-VL's placeholder, which the server replaces with the image's embedding rows, as the Qwen3.5 template does).
inline std::string content_text(const Json& c) {
  if (c.is_string()) return c.as_string();
  std::string out;
  if (c.is_array())
    for (const Json& part : c.items()) {
      if (part.is_string()) out += part.as_string();
      else if (part["type"].str() == "image_url" || part["type"].str() == "image")
        out += "<|vision_start|><|image_pad|><|vision_end|>";
      else if (part["type"].str() == "text" || part.has("text")) out += part["text"].str();
    }
  return out;
}

// Tool-call arguments as an object (OpenAI clients send a JSON string).
inline Json arguments_object(const Json& tc) {
  const Json& fn = tc.has("function") ? tc["function"] : tc;
  const Json& a = fn["arguments"];
  if (a.is_object()) return a;
  Json parsed;
  if (a.is_string() && Json::try_parse(a.as_string(), parsed) && parsed.is_object()) return parsed;
  return Json::object();
}

// Renders messages + tools into the prompt text. `style_q38` selects the Qwen3.8 template variant
// (reasoning-effort system preamble, reasoning preserved in history) over the Qwen3.5 one.
// How many system / developer messages render() leaves out: those after the leading one (two for Qwen3.5's template)
inline int dropped_system(const Json& messages, bool style_q38) {
  int n = 0;
  size_t lead = 0;
  for (size_t i = 0; i < messages.size(); ++i) {
    const std::string r = messages[i]["role"].str();
    if (r != "system" && r != "developer") continue;
    if (i == lead && lead < (style_q38 ? 1u : 2u)) ++lead;
    else ++n;
  }
  return n;
}
inline std::string render(const Json& messages, const Json& tools, const ChatOptions& opt, bool style_q38) {
  std::string out;
  const size_t n = messages.size();
  if (n == 0) throw std::runtime_error("No messages provided.");
  auto role = [&](size_t i) { return messages[i]["role"].str(); };
  const bool has_tools = tools.is_array() && tools.size() > 0;

  std::string reasoning_instructions;
  if (style_q38 && opt.enable_thinking) {
    const std::string eff = opt.reasoning_effort.empty() ? "xhigh" : opt.reasoning_effort;
    if (eff == "xhigh")
      reasoning_instructions = "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, "
                               "consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.";
    else if (eff == "low")
      reasoning_instructions = "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion "
                               "without unnecessary elaboration.";
  }

  // system prompt (Qwen3.5 merges up to two leading system/developer messages)
  size_t num_sys = 0;
  std::string system;
  auto is_sys = [&](size_t i) { return role(i) == "system" || role(i) == "developer"; };
  if (is_sys(0)) {
    system = trim(content_text(messages[0]["content"]));
    num_sys = 1;
    if (!style_q38 && n > 1 && is_sys(1)) {
      system += "\n" + trim(content_text(messages[1]["content"]));
      num_sys = 2;
    }
  }
  if (has_tools) {
    out += "<|im_start|>system\n";
    if (!reasoning_instructions.empty()) out += reasoning_instructions + "\n\n";
    out += "# Tools\n\nYou have access to the following functions:\n\n<tools>";
    for (const Json& t : tools.items()) out += "\n" + t.dump(true);
    out += "\n</tools>";
    out += "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n"
           "<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second "
           "parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls "
           "MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML "
           "tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language "
           "BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your "
           "current knowledge and do not tell the user about function calls\n</IMPORTANT>";
    if (!system.empty()) out += "\n\n" + system;
    out += "<|im_end|>\n";
  } else if (!system.empty()) {
    out += "<|im_start|>system\n" + (reasoning_instructions.empty() ? "" : reasoning_instructions + "\n\n") + system + "<|im_end|>\n";
  } else if (!reasoning_instructions.empty()) {
    out += "<|im_start|>system\n" + reasoning_instructions + "<|im_end|>\n";
  }

  // index of the last real user query (tool responses do not count)
  size_t last_query = n - 1;
  for (size_t k = n; k-- > 0;) {
    if (role(k) != "user") continue;
    const std::string c = trim(content_text(messages[k]["content"]));
    if (!(starts_with(c, "<tool_response>") && ends_with(c, "</tool_response>"))) { last_query = k; break; }
  }

  for (size_t i = 0; i < n; ++i) {
    const Json& m = messages[i];
    const std::string r = role(i);
    if (i < num_sys && (r == "system" || r == "developer")) continue;
    if (r == "system" || r == "developer") continue;  // (the template takes none later: dropped_system() counts them)
    std::string content = trim(content_text(m["content"]));
    if (r == "user") {
      out += "<|im_start|>user\n" + content + "<|im_end|>\n";
    } else if (r == "assistant") {
      std::string reasoning;
      if (m["reasoning_content"].is_string()) reasoning = m["reasoning_content"].as_string();
      else if (m["reasoning"].is_string()) reasoning = m["reasoning"].as_string();
      else if (content.find("</think>") != std::string::npos) {
        std::string before = content.substr(0, content.find("</think>"));
        const size_t t = before.rfind("<think>");
        if (t != std::string::npos) before = before.substr(t + 7);
        reasoning = lstrip_nl(rstrip_nl(before));
        content = lstrip_nl(content.substr(content.rfind("</think>") + 8));
      }
      reasoning = trim(reasoning);
      if (style_q38 || opt.preserve_thinking || i > last_query) out += "<|im_start|>assistant\n<think>\n" + reasoning + "\n</think>\n\n" + content;
      else out += "<|im_start|>assistant\n" + content;
      const Json& tcs = m["tool_calls"];
      if (tcs.is_array())
        for (size_t k = 0; k < tcs.size(); ++k) {
          const Json& fn = tcs[k].has("function") ? tcs[k]["function"] : tcs[k];
          if (k == 0) out += trim(content).empty() ? "<tool_call>\n<function=" : "\n\n<tool_call>\n<function=";
          else out += "\n<tool_call>\n<function=";
          out += fn["name"].str() + ">\n";
          const Json args = arguments_object(tcs[k]);  // keep alive: entries() refers into it
          for (auto& [name, v] : args.entries())
            out += "<parameter=" + name + ">\n" + (v.is_string() ? v.as_string() : v.dump(true)) + "\n</parameter>\n";
          out += "</function>\n</tool_call>";
        }
      out += "<|im_end|>\n";
    } else if (r == "tool") {
      // (as the template's "loop.first or the one before not a tool": a conversation that starts with a tool message
      //  opens its user turn too, audit 2026-11-18)
      if (i == 0 || role(i - 1) != "tool") out += "<|im_start|>user";
      out += "\n<tool_response>\n" + content + "\n</tool_response>";
      if (i + 1 == n || role(i + 1) != "tool") out += "<|im_end|>\n";
    }
  }
  if (opt.add_generation_prompt) {
    out += "<|im_start|>assistant\n";
    out += opt.enable_thinking ? "<think>\n" : "<think>\n\n</think>\n\n";
  }
  return out;
}

// Qwen4's template (Qwen4-35B-A3B's GGUF, 2026-12-04), line by line:
// - a system turn first, always: "Reasoning effort is set to {xhigh | high | low | off}." (high by default; off when
//   thinking is off), then the tools block; the request's system / developer messages are turns of their own after it;
// - user and system text as it is (not trimmed); an assistant turn is "<think>" reasoning "</think>" content, the
//   tool calls right after it, with no newlines between (reasoning and content trimmed);
// - every earlier turn keeps its reasoning unless preserve_thinking is false (then only on and after the last user
//   turn);
// - a tool result is a turn of its own, role "tool", its text then "\n"; a run of tool results is put in the order of
//   the calls when each names a call of the assistant turn before it (tool_call_id) and all are text;
// - the generation prompt opens "<think>" (closed at once when the effort is off).
// opt.reasoning_effort: the request's word ("xhigh" / "high" / "low"; "medium" -> high, "max" -> xhigh; "" -> high).
inline std::string render_qwen4(const Json& messages, const Json& tools, const ChatOptions& opt) {
  const size_t n = messages.size();
  if (n == 0) throw std::runtime_error("No messages provided.");
  std::string effort = "off";
  if (opt.enable_thinking) {
    const std::string& e = opt.reasoning_effort;
    effort = e == "xhigh" || e == "max" ? "xhigh" : e == "low" ? "low" : "high";
  }
  std::string out = "<|im_start|>system\nReasoning effort is set to " + effort + ".";
  if (tools.is_array() && tools.size() > 0) {
    out += "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with "
           "function signatures within <tools></tools> XML tags:\n<tools>\n";
    for (const Json& t : tools.items()) {
      if (t["type"].str() == "function" && t.has("function")) {
        out += t.dump(true);
      } else {
        Json w = Json::object();
        w.set("type", Json("function"));
        w.set("function", t.has("function") ? t["function"] : t);
        out += w.dump(true);
      }
      out += "\n";
    }
    out += "</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n"
           "<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>";
  }
  out += "<|im_end|>\n";

  // tool results in call order (the template's "order" pass): a run of tool messages after an assistant turn is
  // sorted by the position of its tool_call_id among that turn's call ids, when every one resolves and is text
  std::vector<size_t> order;
  {
    std::vector<std::string> call_ids;
    std::vector<std::pair<int, size_t>> pending;
    bool unresolved = false;
    auto flush = [&] {
      if (!unresolved)
        std::stable_sort(pending.begin(), pending.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
      for (auto& p : pending) order.push_back(p.second);
      pending.clear();
      unresolved = false;
    };
    for (size_t i = 0; i < n; ++i) {
      const Json& m = messages[i];
      if (m["role"].str() != "tool") {
        flush();
        if (m["role"].str() == "assistant") {
          call_ids.clear();
          if (m["tool_calls"].is_array())
            for (const Json& c : m["tool_calls"].items())
              if (c.is_object() && c.has("id") && !c["id"].is_null())
                call_ids.push_back(c["id"].is_string() ? c["id"].as_string() : c["id"].dump());
        }
        order.push_back(i);
        continue;
      }
      const Json& c = m["content"];
      if (c.is_array()) {
        for (const Json& part : c.items())
          if (!part.is_string() && !(part.is_object() && part["type"].str() == "text")) unresolved = true;
      } else if (!c.is_null() && !c.is_string()) {
        unresolved = true;
      }
      int pos = -1;
      const Json& cid = m["tool_call_id"];
      if (!cid.is_null()) {
        const std::string id = cid.is_string() ? cid.as_string() : cid.dump();
        for (size_t k = 0; k < call_ids.size(); ++k)
          if (call_ids[k] == id) { pos = (int)k; break; }
      }
      if (pos < 0) unresolved = true;
      pending.push_back({pos, i});
    }
    flush();
  }

  size_t last_user = SIZE_MAX;  // (preserve_thinking false: reasoning only on and after the last user turn)
  if (!opt.preserve_thinking)
    for (size_t k = 0; k < order.size(); ++k)
      if (messages[order[k]]["role"].str() == "user") last_user = k;

  for (size_t k = 0; k < order.size(); ++k) {
    const Json& m = messages[order[k]];
    std::string r = m["role"].str();
    if (r == "developer") r = "system";
    if (r == "system" || r == "user") {
      out += "<|im_start|>" + r + "\n" + content_text(m["content"]) + "<|im_end|>\n";
    } else if (r == "assistant") {
      std::string reasoning;
      if (!opt.preserve_thinking && last_user != SIZE_MAX && k < last_user) reasoning.clear();
      else if (m.has("reasoning_content")) reasoning = content_text(m["reasoning_content"]);
      else if (m.has("reasoning")) reasoning = content_text(m["reasoning"]);
      out += "<|im_start|>assistant\n<think>" + trim(reasoning) + "</think>" + trim(content_text(m["content"]));
      const Json& tcs = m["tool_calls"];
      if (tcs.is_array())
        for (size_t c = 0; c < tcs.size(); ++c) {
          const Json& fn = tcs[c]["function"].is_object() ? tcs[c]["function"] : tcs[c];
          out += "<tool_call>\n<function=" + fn["name"].str() + ">\n";
          const Json args = arguments_object(tcs[c]);  // keep alive: entries() refers into it
          for (auto& [name, v] : args.entries())
            out += "<parameter=" + name + ">\n" + (v.is_string() ? v.as_string() : v.dump(true)) + "\n</parameter>\n";
          out += "</function>\n</tool_call>";
        }
      out += "<|im_end|>\n";
    } else if (r == "tool") {
      out += "<|im_start|>tool\n" + content_text(m["content"]) + "\n<|im_end|>\n";
    } else {
      throw std::runtime_error("Unexpected message role " + m["role"].str() +
                               ". Supported roles are system, developer, user, assistant and tool.");
    }
  }
  if (opt.add_generation_prompt) out += effort == "off" ? "<|im_start|>assistant\n<think></think>" : "<|im_start|>assistant\n<think>";
  return out;
}

// JSON type of a tool parameter from the tool's schema ("" if unknown).
inline std::string param_type(const Json& tools, const std::string& fn, const std::string& param) {
  if (!tools.is_array()) return "";
  for (const Json& t : tools.items()) {
    const Json& f = t.has("function") ? t["function"] : t;
    if (f["name"].str() != fn) continue;
    const Json& p = f["parameters"]["properties"][param];
    if (p["type"].is_string()) return p["type"].as_string();
    if (p["type"].is_array() && p["type"].size() > 0) return p["type"][0].str();
  }
  return "";
}

struct ToolCall {
  std::string name;
  Json arguments = Json::object();
};

// A parameter value as JSON for its schema type: valid JSON as is, a boolean also written Python-style (True /
// False, as Qwen sometimes does); false when it stays a string.
inline bool json_value(const std::string& ty, const std::string& val, Json& out) {
  if (ty == "string") return false;
  if (Json::try_parse(val, out)) return true;
  if (ty == "boolean") {
    const std::string t = trim(val);
    if (t == "True" || t == "TRUE") { out = Json(true); return true; }
    if (t == "False" || t == "FALSE") { out = Json(false); return true; }
  }
  return false;
}

inline bool offers_tool(const Json& tools, const std::string& fn) {
  if (!tools.is_array()) return false;
  for (const Json& t : tools.items())
    if ((t.has("function") ? t["function"] : t)["name"].str() == fn) return true;
  return false;
}
// whether `start` can still become an offered tool's name
inline bool starts_tool(const Json& tools, const std::string& start) {
  if (!tools.is_array()) return false;
  for (const Json& t : tools.items())
    if ((t.has("function") ? t["function"] : t)["name"].str().compare(0, start.size(), start) == 0) return true;
  return false;
}

// The function's name in a call's block ("<tool_call>" and what follows, its close cut off) and where its parameters
// start; false: no name, or one that is not written to its end (closed: </tool_call> was read, which ends it too where
// the format has no sign of its own after the name). A format without a tag before the name (g.func "") has no other
// sign of a call than an offered tool's name: anything else after "<tool_call>" is prose
inline bool call_name(const std::string& block, const CallTags& g, bool closed, const Json& tools, std::string& name,
                      size_t& from) {
  const size_t f = block.find(g.func, 11);
  if (f == std::string::npos) return false;
  const size_t n0 = f + strlen(g.func);
  from = block.find(g.name_end, n0);
  if (from == std::string::npos) {
    if (g.eat_name_end || !closed) return false;
    from = block.size();  // (a call without parameters: its name ends with it)
  }
  name = trim(block.substr(n0, from - n0));
  return *g.func ? g.eat_name_end || !name.empty() : offers_tool(tools, name);
}
// The parameter whose tag starts at p: its name and where its value starts; false: not written that far
inline bool call_param(const std::string& block, const CallTags& g, size_t p, std::string& key, size_t& value) {
  const size_t k0 = p + strlen(g.param), ke = block.find(g.param_end, k0);
  if (ke == std::string::npos) return false;
  key = trim(block.substr(k0, ke - k0));
  value = ke + strlen(g.param_end);
  if (!*g.value) return true;
  value = block.find(g.value, value);
  if (value == std::string::npos) return false;
  value += strlen(g.value);
  return true;
}

// A call quoted inside a parameter's value (a file about tool calls, a test's text): "<function=NAME>", white space
// (or a string's \n, \r, \t escapes), "<parameter=". Its own tags are the value's text, up to "</function>" and the
// "</tool_call>" behind it. Before 2026-12-29 the first "</parameter>" in it ended the value, so such a file was cut.
// The tags are the format's (g). One without a tag before the name (g.func "", Spark-X) has no sign that tells a quoted
// call from the value's text: there the first closing tag ends the value.
// Whether s holds the start of one at p, a g.func
inline bool quotes_call(const std::string& s, size_t p, const CallTags& g) {
  if (!*g.func) return false;
  size_t i = p + strlen(g.func);
  const size_t n0 = i;
  while (i < s.size() && (isalnum((unsigned char)s[i]) || strchr("_-.:", s[i])) && s[i]) ++i;
  if (i == n0 || i >= s.size() || s[i] != g.name_end) return false;
  for (i += g.eat_name_end; i < s.size();) {
    if (s[i] == '\n' || s[i] == '\r' || s[i] == '\t' || s[i] == ' ') ++i;
    else if (s[i] == '\\' && i + 1 < s.size() && strchr("nrt", s[i + 1]) && s[i + 1]) i += 2;
    else break;
  }
  return s.compare(i, strlen(g.param), g.param) == 0;
}
// The g.func_end of the quoted call that starts at p, the calls its own values quote passed over; npos: none yet
inline size_t quote_end(const std::string& s, size_t p, const CallTags& g) {
  int depth = 1;
  for (size_t i = p + strlen(g.func); (i = s.find('<', i)) != std::string::npos; ++i) {
    if (s.compare(i, strlen(g.func_end), g.func_end) == 0) {
      if (--depth == 0) return i;
    } else if (s.compare(i, strlen(g.func), g.func) == 0 && quotes_call(s, i, g)) {
      ++depth;
    }
  }
  return std::string::npos;
}
// Where the parameter value that starts at vs ends: at the first of its closing tags outside the calls it quotes.
struct ValueEnd {
  enum Tag { OPEN, CLOSED, NEXT, CALL } tag = OPEN;  // none yet, </parameter>, <parameter= (no close), </tool_call>
  size_t at = std::string::npos;    // (that tag)
  size_t from = 0;                  // (the last quoted call's end: tags count from here; npos: inside one still open)
};
inline ValueEnd value_end(const std::string& s, size_t vs, const CallTags& g = kQwenTags) {
  ValueEnd e;
  e.from = vs;
  for (size_t i = vs; (i = s.find('<', i)) != std::string::npos; ++i) {
    const auto is = [&](const char* t) { return s.compare(i, strlen(t), t) == 0; };
    if (*g.func && is(g.func) && quotes_call(s, i, g)) {
      const size_t f = quote_end(s, i, g);
      if (f == std::string::npos) {
        e.from = std::string::npos;
        return e;
      }
      size_t k = f + strlen(g.func_end), w = k;
      while (w < s.size() && (s[w] == '\n' || s[w] == ' ' || s[w] == '\r')) ++w;
      while (w + 1 < s.size() && s[w] == '\\' && s[w + 1] == 'n') w += 2;
      if (s.compare(w, 12, "</tool_call>") == 0) k = w + 12;
      e.from = k;
      i = k - 1;
      continue;
    }
    if (is(g.value_end)) e.tag = ValueEnd::CLOSED;
    else if (is(g.param)) e.tag = ValueEnd::NEXT;
    else if (is("</tool_call>")) e.tag = ValueEnd::CALL;
    else continue;
    e.at = i;
    return e;
  }
  return e;
}
// A quoted call that is never closed takes the real call's closing tags for its own, and the value stays open. What
// tells them apart is what follows: nothing, or only further whole calls. Where the first such closing tags from vs on
// start ("</parameter>", "</function>", "</tool_call>", white space between them); npos: none. Behind them every
// "</tool_call>" must have the end or the next call after it, so text that goes on after a quoted call is no run of
// calls. `begun`: s may still grow, and tags that can yet become such ones count too, so that streaming holds them back
inline size_t last_calls(const std::string& s, size_t vs, bool begun, const CallTags& g = kQwenTags) {
  if (!*g.func) return std::string::npos;  // (no quoted calls in this format)
  enum Lit { NO, PART, YES };  // (PART: s ends inside the tag)
  size_t i = 0;
  const auto lit = [&](const char* t) {
    while (i < s.size() && isspace((unsigned char)s[i])) ++i;
    const size_t n = strlen(t), left = s.size() - i;
    if (left < n) return s.compare(i, left, t, left) == 0 ? PART : NO;
    if (s.compare(i, n, t) != 0) return NO;
    i += n;
    return YES;
  };
  const auto ends = [&]() {  // (from i, behind a "</parameter>")
    for (const char* t : {g.func_end, "</tool_call>"})
      if (const Lit l = lit(t); l != YES) return l == PART && begun;
    for (;;) {
      Lit l = lit("<tool_call>");
      if (i == s.size() && l == PART) return true;  // (nothing but white space)
      if (l == YES) l = lit(g.func);
      if (l != YES) return l == PART && begun;
      if ((i = s.find("</tool_call>", i)) == std::string::npos) return begun;
      i += 12;
    }
  };
  const size_t n = strlen(g.value_end);
  for (size_t p = vs; (p = s.find(g.value_end, p)) != std::string::npos; p += n) {
    i = p + n;
    if (ends()) return p;
  }
  return std::string::npos;
}
// The same in a call's text without its "</tool_call>": where the "</parameter>" and "</function>" at its end start
inline size_t closing_tail(const std::string& s, size_t vs, const CallTags& g = kQwenTags) {
  if (!*g.func) return std::string::npos;  // (no quoted calls in this format)
  const size_t p = s.rfind(g.value_end), n = strlen(g.func_end);
  if (p == std::string::npos || p < vs) return std::string::npos;
  size_t i = p + strlen(g.value_end);
  while (i < s.size() && isspace((unsigned char)s[i])) ++i;
  if (s.compare(i, n, g.func_end) != 0) return std::string::npos;
  i += n;
  while (i < s.size() && isspace((unsigned char)s[i])) ++i;
  return i == s.size() ? p : std::string::npos;
}
// Where a value still open (v = value_end(block, vs)) ends in a call's whole text, without its "</tool_call>"
inline size_t open_value_end(const std::string& block, size_t vs, const ValueEnd& v, const CallTags& g = kQwenTags) {
  size_t ve = v.from != std::string::npos ? block.find(g.func_end, v.from) : std::string::npos;
  if (ve == std::string::npos) ve = closing_tail(block, vs, g);
  return ve == std::string::npos ? block.size() : ve;
}
// The "</tool_call>" that ends the call whose text starts at pos (its values' quoted calls passed over); npos: none
// yet. `final`: s will not grow, so a value still open ends where last_calls says
inline size_t call_end(const std::string& s, size_t pos, bool final, const CallTags& g = kQwenTags) {
  if (!*g.func) return s.find("</tool_call>", pos);  // (no quoted calls in this format)
  size_t p = pos;
  for (;;) {
    const size_t end = s.find("</tool_call>", p), q = s.find(g.param, p);
    if (q == std::string::npos || end < q) return end;
    const size_t ke = s.find(g.param_end, q);
    if (ke == std::string::npos || end < ke) return end;
    const size_t vs = ke + strlen(g.param_end);
    const ValueEnd v = value_end(s, vs, g);
    if (v.tag == ValueEnd::OPEN) {
      const size_t t = final ? last_calls(s, vs, false, g) : std::string::npos;
      return t == std::string::npos ? t : s.find("</tool_call>", t);
    }
    if (v.tag == ValueEnd::CALL) return v.at;
    p = v.at;
  }
}

// Parses "<tool_call>\n<function=NAME>\n<parameter=K>\nV\n</parameter>...</function>\n</tool_call>" blocks (or the
// same with a model's other tags, g).
inline std::vector<ToolCall> parse_tool_calls(const std::string& text, const Json& tools,
                                              const CallTags& g = kQwenTags) {
  std::vector<ToolCall> calls;
  size_t pos = 0;
  while ((pos = text.find("<tool_call>", pos)) != std::string::npos) {
    const size_t end = call_end(text, pos, true, g);
    const std::string block = text.substr(pos, end == std::string::npos ? std::string::npos : end - pos);
    pos = end == std::string::npos ? text.size() : end + 12;
    ToolCall tc;
    size_t p = 0, vs = 0;
    if (!call_name(block, g, end != std::string::npos, tools, tc.name, p)) continue;
    std::string key;
    while ((p = block.find(g.param, p)) != std::string::npos) {
      if (!call_param(block, g, p, key, vs)) break;
      if (g.newlines && vs < block.size() && block[vs] == '\n') ++vs;
      const ValueEnd v = value_end(block, vs, g);
      const size_t ve = v.tag == ValueEnd::OPEN ? open_value_end(block, vs, v, g) : v.at;
      std::string val = block.substr(vs, ve - vs);
      if (g.newlines && !val.empty() && val.back() == '\n') val.pop_back();
      const std::string ty = param_type(tools, tc.name, key);
      Json parsed;
      if (json_value(ty, val, parsed)) tc.arguments.set(key, parsed);
      else tc.arguments.set(key, Json(val));
      p = ve;
    }
    calls.push_back(std::move(tc));
  }
  return calls;
}

// A tool call as far as it has been generated, for streaming it as OpenAI deltas: `args` is the part of its arguments
// JSON that later text can no longer change (a prefix of the final string), the whole object once `done`.
struct PartialToolCall {
  std::string name, args;
  bool done = false;
};

// Start of a suffix of s[from, end) that may be the beginning of one of `tags` (end if there is none).
inline size_t hold_tags(const std::string& s, size_t from, size_t end, std::initializer_list<const char*> tags) {
  size_t cut = end;
  for (const char* tag : tags) {
    const size_t n = strlen(tag);
    for (size_t k = std::min(n - 1, end - from); k > 0; --k)
      if (s.compare(end - k, k, tag, k) == 0) { cut = std::min(cut, end - k); break; }
  }
  return cut;
}
// End of the last complete UTF-8 sequence in s[from, to).
inline size_t utf8_end(const std::string& s, size_t from, size_t to) {
  size_t k = to, n = 0;
  while (k > from && n < 3 && ((unsigned char)s[k - 1] & 0xC0) == 0x80) { --k; ++n; }
  if (k == from) return to;
  const unsigned char c = (unsigned char)s[k - 1];
  const size_t need = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 1;
  return to - (k - 1) >= need ? to : k - 1;
}
// s without a UTF-8 character cut at its end (a reply that stopped at max_tokens inside one)
inline std::string whole_utf8(std::string s) {
  s.resize(utf8_end(s, 0, s.size()));
  return s;
}
// The new end of a part that only grows, for streaming it: what follows the `sent` bytes, UTF-8 characters kept whole
// (one split over tokens waits for its last byte).
inline std::string new_end(const std::string& part, size_t& sent) {
  if (part.size() <= sent) return "";
  const size_t from = sent;
  sent = utf8_end(part, from, part.size());
  return part.substr(from, sent - from);
}
// JSON string escaping without the quotes (escaping is per byte, so the escape of a prefix is a prefix).
inline std::string json_str_body(const std::string& s) {
  std::string e;
  Json::escape(e, s);
  return e.substr(1, e.size() - 2);
}

// The longest start of s[from, to) that strict JSON (one value) can continue, cut where the text may be kept as it
// is: not inside an escape, a number, a literal (true / false / null) or a UTF-8 character. `close` turns that start
// into a complete value (closing quotes and brackets, null for a missing value); `complete`: s[from, to) is exactly
// one value, whitespace around it allowed.
struct JsonPrefix {
  size_t end;
  std::string close;
  bool complete;
};
inline JsonPrefix json_prefix(const std::string& s, size_t from, size_t to) {
  // per open container: '[' / '{' and what it expects next
  enum Exp : char { VAL_OR_END, VAL, COMMA_OR_END, KEY_OR_END, KEY, COLON };
  struct Level { char kind; Exp exp; };
  struct State {
    std::vector<Level> stack;
    bool top_done = false, in_str = false;
  } st, safe;
  size_t safe_end = from;
  auto mark = [&](size_t p) { safe = st; safe_end = p; };
  auto value_starts = [&]() {  // the container (or the top) now holds a value
    if (st.stack.empty()) st.top_done = true;
    else st.stack.back().exp = COMMA_OR_END;
  };
  auto expects_value = [&]() {
    return st.stack.empty() ? !st.top_done : (st.stack.back().exp == VAL || st.stack.back().exp == VAL_OR_END);
  };
  bool bad = false;
  size_t i = from;
  while (i < to && !bad) {
    const char c = s[i];
    if (st.in_str) {
      if (c == '"') { st.in_str = false; mark(++i); continue; }
      if ((unsigned char)c < 0x20) { bad = true; break; }
      if (c == '\\') {
        if (i + 1 >= to) break;
        const char e = s[i + 1];
        if (e == 'u') {
          if (i + 6 > to) break;
          for (size_t k = i + 2; k < i + 6; ++k)
            if (!isxdigit((unsigned char)s[k])) bad = true;
          if (bad) break;
          i += 6;
        } else if (strchr("\"\\/bfnrt", e) && e) {
          i += 2;
        } else { bad = true; break; }
        mark(i);
        continue;
      }
      mark(++i);
      continue;
    }
    if (c == ' ' || c == '\t' || c == '\n' || c == '\r') { mark(++i); continue; }
    if (st.top_done && st.stack.empty()) { bad = true; break; }  // something after the value
    Level* top = st.stack.empty() ? nullptr : &st.stack.back();
    if (c == '"') {
      if (top && top->kind == '{' && (top->exp == KEY_OR_END || top->exp == KEY)) top->exp = COLON;  // a key
      else if (expects_value()) value_starts();
      else { bad = true; break; }
      st.in_str = true;
      mark(++i);
    } else if (c == ':') {
      if (!top || top->kind != '{' || top->exp != COLON) { bad = true; break; }
      top->exp = VAL;
      mark(++i);
    } else if (c == ',') {
      if (!top || top->exp != COMMA_OR_END) { bad = true; break; }
      top->exp = top->kind == '{' ? KEY : VAL;
      mark(++i);
    } else if (c == ']' || c == '}') {
      const char open = c == ']' ? '[' : '{';
      if (!top || top->kind != open || !(top->exp == COMMA_OR_END || top->exp == VAL_OR_END || top->exp == KEY_OR_END)) { bad = true; break; }
      st.stack.pop_back();
      mark(++i);
    } else if (c == '[' || c == '{') {
      if (!expects_value()) { bad = true; break; }
      value_starts();
      st.stack.push_back({c, c == '[' ? VAL_OR_END : KEY_OR_END});
      mark(++i);
    } else if (c == '-' || (c >= '0' && c <= '9')) {
      if (!expects_value()) { bad = true; break; }
      size_t j = i;
      while (j < to && strchr("+-.eE0123456789", s[j]) && s[j]) ++j;
      if (j == to) break;  // the number may go on
      // -?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?
      size_t k = i;
      if (s[k] == '-') ++k;
      auto digits = [&](size_t& q) { const size_t q0 = q; while (q < j && isdigit((unsigned char)s[q])) ++q; return q > q0; };
      bool ok = k < j && (s[k] == '0' ? (++k, true) : digits(k));
      if (ok && k < j && s[k] == '.') { ++k; ok = digits(k); }
      if (ok && k < j && (s[k] == 'e' || s[k] == 'E')) { ++k; if (k < j && (s[k] == '+' || s[k] == '-')) ++k; ok = digits(k); }
      if (!ok || k != j) { bad = true; break; }
      value_starts();
      i = j;
      mark(i);
    } else if (c == 't' || c == 'f' || c == 'n') {
      if (!expects_value()) { bad = true; break; }
      const char* lit = c == 't' ? "true" : c == 'f' ? "false" : "null";
      const size_t n = strlen(lit);
      if (s.compare(i, std::min(n, to - i), lit, std::min(n, to - i)) != 0) { bad = true; break; }
      if (i + n > to) break;  // the literal may go on
      value_starts();
      i += n;
      mark(i);
    } else {
      bad = true;
    }
  }
  JsonPrefix r;
  r.end = utf8_end(s, from, safe_end);  // (non-ASCII bytes only occur inside strings: the state stays the same)
  r.complete = !bad && i == to && safe_end == to && safe.top_done && safe.stack.empty() && !safe.in_str;
  if (safe.in_str) r.close += '"';
  for (size_t k = safe.stack.size(); k-- > 0;) {
    const Level& l = safe.stack[k];
    switch (l.exp) {
      case VAL: r.close += "null"; break;
      case KEY: r.close += "\"\":null"; break;
      case COLON: r.close += ":null"; break;
      default: break;
    }
    r.close += l.kind == '[' ? ']' : '}';
  }
  if (safe.stack.empty() && !safe.top_done) r.close += "null";
  return r;
}

// The tool calls of parse_tool_calls as JSON text, incrementally: unless `final`, the text may still grow, and each
// call holds only what cannot change any more. String parameters (by the tool schema) grow while they are generated;
// so do array and object parameters (Pi's edit: its whole change is the `edits` array), as the model's JSON text
// itself, kept as written. Other values appear once their parameter is closed. When an array / object value turns
// out not to be valid JSON, the part already sent is closed (json_prefix) and the parameter is repeated with the
// value parse_tool_calls gives it (the text as a string): JSON readers take the last one, so the client sees what
// a whole-response parse sees. With `final` the arguments equal parse_tool_calls' in the same way (a repeated
// parameter appears twice instead of once with the last value).
inline std::vector<PartialToolCall> partial_tool_calls(const std::string& text, const Json& tools, bool final,
                                                       const CallTags& g = kQwenTags) {
  std::vector<PartialToolCall> calls;
  size_t pos = 0;
  while ((pos = text.find("<tool_call>", pos)) != std::string::npos) {
    const size_t end = call_end(text, pos, final, g);
    const bool done = final || end != std::string::npos;
    std::string block = text.substr(pos, end == std::string::npos ? std::string::npos : end - pos);
    pos = end == std::string::npos ? text.size() : end + 12;
    if (!done) block.resize(hold_tags(block, 0, block.size(), {"</tool_call>"}));
    PartialToolCall tc;
    size_t p = 0, vs = 0;
    if (!call_name(block, g, end != std::string::npos, tools, tc.name, p)) continue;
    tc.done = done;
    tc.args = "{";
    std::string key;
    while ((p = block.find(g.param, p)) != std::string::npos) {
      if (!call_param(block, g, p, key, vs)) break;
      if (!done && vs >= block.size()) break;  // whether a newline follows is not known yet
      if (g.newlines && vs < block.size() && block[vs] == '\n') ++vs;
      const ValueEnd v = value_end(block, vs, g);
      const std::string ty = param_type(tools, tc.name, key);
      const bool structured = ty == "array" || ty == "object";
      const std::string sep = tc.args.size() > 1 ? "," : "";
      if (!done && v.tag == ValueEnd::OPEN) {
        // value still open: it ends at the first of these tags at the earliest, and its last newline may be the one
        // parse_tool_calls drops
        if (ty == "string" || structured) {
          // (inside a call the value quotes every tag is text; the "</tool_call>" behind it is held until whole)
          size_t lim = block.size();
          if (v.from != std::string::npos)
            lim = std::min(block.find(g.func_end, v.from),
                           hold_tags(block, v.from, block.size(), {g.value_end, g.param, g.func_end}));
          // (closing tags with nothing or only whole calls behind them: the quoted call's, or the real ones)
          lim = std::min({lim, last_calls(block, vs, true, g),
                          hold_tags(block, vs, block.size(), {g.value_end})});
          if (g.newlines && lim > vs && block[lim - 1] == '\n') --lim;
          lim = utf8_end(block, vs, lim);
          if (ty == "string") tc.args += sep + Json(key).dump() + ":\"" + json_str_body(block.substr(vs, lim - vs));
          else tc.args += sep + Json(key).dump() + ":" + block.substr(vs, json_prefix(block, vs, lim).end - vs);
        }
        break;
      }
      const size_t ve = v.tag == ValueEnd::OPEN ? open_value_end(block, vs, v, g) : v.at;
      std::string val = block.substr(vs, ve - vs);
      if (g.newlines && !val.empty() && val.back() == '\n') val.pop_back();
      Json parsed;
      const bool ok = json_value(ty, val, parsed);
      if (structured) {
        const JsonPrefix jp = json_prefix(val, 0, val.size());
        if (jp.complete && ok) tc.args += sep + Json(key).dump() + ":" + val;  // as streamed
        else tc.args += sep + Json(key).dump() + ":" + val.substr(0, jp.end) + jp.close + "," + Json(key).dump() + ":" +
                        (ok ? parsed.dump() : Json(val).dump());
      } else if (ok) {
        tc.args += sep + Json(key).dump() + ":" + parsed.dump();
      } else {
        tc.args += sep + Json(key).dump() + ":" + Json(val).dump();
      }
      p = ve;
    }
    if (done) tc.args += "}";
    calls.push_back(std::move(tc));
  }
  return calls;
}

// After the server closed a reasoning itself (the model stopped inside it, or the thinking budget ran out): whether a
// stop the model draws now is refused, so that it goes on to its answer or call (#215, 2026-12-20: a stop right after
// the close left the reply empty, which a harness shows as "Response interrupted"). Refused while the answer after the
// close holds nothing but blanks and the guard has tokens left (guard: the answer's tokens still guarded)
inline bool refuse_early_stop(int guard, const std::string& answer) {
  return guard > 0 && answer.find_first_not_of(" \t\r\n") == std::string::npos;
}

// Where the calls at the end of a reasoning that never closed start (npos: none): complete <tool_call> blocks of
// offered tools, nothing but blanks between and after them. Qwen models sometimes end their answer with a call and no
// </think> before it (#215). A block the reasoning goes on after is reasoning. Unless `final` the text may still
// grow: the start of a run that can still become such calls, so that streaming holds it back.
inline size_t calls_at_end(const std::string& text, const Json& tools, bool final, const CallTags& g = kQwenTags) {
  static const std::string open = "<tool_call>", close = "</tool_call>", think = "</think>";
  const std::string func = g.func;
  if (!tools.is_array() || tools.size() == 0) return std::string::npos;
  const auto blanks = [&](size_t p) {
    while (p < text.size() && (text[p] == '\n' || text[p] == ' ' || text[p] == '\r' || text[p] == '\t')) ++p;
    return p;
  };
  const auto may_become = [&](size_t p, const std::string& tag) {  // (the text ends inside `tag`)
    return !final && text.size() - p < tag.size() && tag.compare(0, text.size() - p, text, p) == 0;
  };
  const auto run = [&](size_t p) {
    for (;;) {
      p = blanks(p + open.size());
      if (may_become(p, func)) return true;
      if (text.compare(p, func.size(), func) != 0) return false;
      const size_t name = p + func.size(), ne = text.find(g.name_end, name);
      // (held back only while it can become a tool's name: reasoning that mentions "<tool_call>" goes on streaming)
      if (ne == std::string::npos) return !final && starts_tool(tools, trim(text.substr(name)));
      if (!offers_tool(tools, trim(text.substr(name, ne - name)))) return false;
      const size_t end = call_end(text, ne, final, g);
      if (end == std::string::npos) return !final;
      p = blanks(end + close.size());
      if (p == text.size() || may_become(p, open) || may_become(p, think)) return true;
      if (text.compare(p, open.size(), open) != 0) return false;
    }
  };
  for (size_t p = 0; (p = text.find(open, p)) != std::string::npos; p += open.size())
    if (run(p)) return p;
  const size_t h = final ? text.size() : hold_tags(text, 0, text.size(), {"<tool_call>"});
  return h < text.size() ? h : std::string::npos;
}

// Interface of the per-model-family output parsers (Qwen here; the others in their chat_*.h).
class OutputParserBase {
 public:
  virtual ~OutputParserBase() = default;
  // Feeds the full generated text so far; returns the new reasoning / content deltas (holding back text that
  // might be the start of a tag).
  virtual void update(const std::string& text, bool final, std::string& d_reason, std::string& d_content) = 0;
  virtual std::string reasoning_text(const std::string& text) const = 0;
  virtual std::string content_text(const std::string& text) const = 0;
  virtual std::vector<ToolCall> tool_calls(const std::string& text) const = 0;
  // Tool calls for streaming (see chat::partial_tool_calls): each call's `args` only grows from one call to the next.
  virtual std::vector<PartialToolCall> partial_tool_calls(const std::string& text, bool final) const = 0;
};

// Splits generated text into reasoning, visible content and tool calls, incrementally for streaming.
class OutputParser : public OutputParserBase {
 public:
  OutputParser(bool thinking, const Json& tools, const CallTags& tags = kQwenTags)
      : in_reasoning_(thinking), tools_(tools), tags_(tags) {}

  void update(const std::string& text, bool final, std::string& d_reason, std::string& d_content) override {
    d_reason.clear();
    d_content.clear();
    if (in_reasoning_) {
      const size_t e = text.find("</think>");
      if (e == std::string::npos) {
        const size_t calls = calls_at_end(text, tools_, final, tags_);
        size_t safe = final ? text.size() : hold_back(text, text.size(), "</think>");
        if (calls < safe) {
          safe = calls;
          while (safe > reason_end_ && (text[safe - 1] == '\n' || text[safe - 1] == ' ')) --safe;
        }
        emit(text, reason_end_, std::max(reason_end_, safe), d_reason);
        return;
      }
      emit(text, reason_end_, e, d_reason);
      in_reasoning_ = false;
      content_start_ = e + 8;
      while (content_start_ < text.size() && text[content_start_] == '\n') ++content_start_;
      content_end_ = content_start_;
      if (content_start_ >= text.size() && !final) return;
    }
    if (content_start_ == std::string::npos) content_start_ = content_end_ = 0;
    if (tool_started_) return;
    if (content_end_ == content_start_) {
      // nothing emitted yet: drop leading whitespace (it may arrive after "</think>" in later tokens)
      while (content_end_ < text.size() && (text[content_end_] == '\n' || text[content_end_] == ' ' || text[content_end_] == '\r'))
        ++content_end_;
      content_start_ = content_end_;
      if (content_end_ >= text.size()) return;
    }
    size_t limit = text.size();
    const size_t tc = text.find("<tool_call>", content_start_);
    if (tc != std::string::npos) {
      tool_started_ = true;
      limit = tc;
      while (limit > content_end_ && (text[limit - 1] == '\n' || text[limit - 1] == ' ')) --limit;
    } else if (!final) {
      limit = hold_back(text, text.size(), "<tool_call>");
    }
    if (limit > content_end_) emit(text, content_end_, limit, d_content);
  }

  std::string reasoning_text(const std::string& text) const override {
    const size_t e = text.find("</think>");
    if (!in_reasoning_start_) return "";
    return trim(text.substr(0, e != std::string::npos ? e : calls_at_end(text, tools_, true, tags_)));
  }
  std::string content_text(const std::string& text) const override {
    size_t s = 0;
    if (in_reasoning_start_) {
      const size_t e = text.find("</think>");
      if (e == std::string::npos) return "";
      s = e + 8;
    }
    std::string c = text.substr(s);
    const size_t tc = c.find("<tool_call>");
    if (tc != std::string::npos) c = c.substr(0, tc);
    return trim(c);
  }
  std::vector<ToolCall> tool_calls(const std::string& text) const override {
    const size_t e = calls_from(text, true);
    if (e == std::string::npos) return {};
    return parse_tool_calls(text.substr(e), tools_, tags_);
  }
  std::vector<PartialToolCall> partial_tool_calls(const std::string& text, bool final) const override {
    const size_t e = calls_from(text, final);
    if (e == std::string::npos) return {};
    return chat::partial_tool_calls(text.substr(e), tools_, final, tags_);
  }

 private:
  bool in_reasoning_, in_reasoning_start_ = in_reasoning_;
  Json tools_;
  CallTags tags_;
  size_t reason_end_ = 0, content_start_ = std::string::npos, content_end_ = 0;
  bool tool_started_ = false;

  // Where calls count from: after the reasoning, or the calls that end one never closed (only known at the end)
  size_t calls_from(const std::string& text, bool final) const {
    if (!in_reasoning_start_) return 0;
    const size_t e = text.find("</think>");
    return e != std::string::npos || !final ? e : calls_at_end(text, tools_, true, tags_);
  }
  // largest prefix end of text[.., end) that cannot be the beginning of `tag`
  static size_t hold_back(const std::string& text, size_t end, const std::string& tag) {
    for (size_t k = std::min(tag.size() - 1, end); k > 0; --k)
      if (text.compare(end - k, k, tag, 0, k) == 0) return end - k;
    return end;
  }
  void emit(const std::string& text, size_t& from, size_t to, std::string& out) {
    if (to <= from) return;
    // do not split a UTF-8 sequence, also not one whose last bytes are still to come (a character split over tokens)
    const size_t t = utf8_end(text, from, to);
    out = text.substr(from, t - from);
    if (&from == &reason_end_ && from == 0) {
      size_t k = 0;
      while (k < out.size() && out[k] == '\n') ++k;
      out = out.substr(k);
    }
    from = t;
  }
};

}  // namespace chat
