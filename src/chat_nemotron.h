// Nemotron-H's chat format (Nemotron 3 Nano, Nemotron-Labs Cascade 3), written out from the template in its GGUF
// (tokenizer.chat_template of Nemotron-Labs-Cascade-3-30B-A3B). The model's output is Qwen's: <think>, then
// <tool_call> / <function=NAME> / <parameter=NAME>, parsed by chat.h.
//
// What differs from Qwen's prompt:
// - a system turn first, always, empty when there is none; the tools follow the system text, described in XML
//   (<function>, <name>, <parameter>), not as JSON; later system messages are turns of their own;
// - an assistant turn is <think>reasoning</think>content, no newlines between, <think></think> when it did not
//   reason; earlier turns keep their reasoning unless preserve_thinking is false (the template's
//   truncate_history_thinking: then only from the last user message on);
// - tool results are a turn of their own, role "tool"; the generation prompt ends in <think> or <think></think>;
// - no start token in the template: the tokenizer adds it (tokenizer.ggml.add_bos_token), here Options::bos.
#pragma once
#include "chat.h"
#include "chat_inkling.h"
#include "json.h"
#include <initializer_list>
#include <stdexcept>
#include <string>

namespace nemotron {

struct Options {
  bool thinking = true, keep_reasoning = true;
  std::string bos;  // (the start token's text; empty: none)
};

// json.dumps(v, ensure_ascii=False): Jinja's tojson in Hugging Face
inline std::string tojson(const Json& v) {
  std::string s;
  inkling::dump_compact(v, false, s, ", ", ": ");
  return s;
}
// Python's repr of a JSON value, as inside a list written by Jinja's `string`
inline std::string py_repr(const Json& v) {
  if (v.is_string()) {
    const std::string& t = v.as_string();
    const char q = t.find('\'') != std::string::npos && t.find('"') == std::string::npos ? '"' : '\'';
    std::string s(1, q);
    for (const char c : t) {
      if (c == '\n') s += "\\n";
      else if (c == '\t') s += "\\t";
      else if (c == '\r') s += "\\r";
      else {
        if (c == q || c == '\\') s += '\\';
        s += c;
      }
    }
    return s + q;
  }
  if (v.is_null()) return "None";
  if (v.is_bool()) return v.as_bool() ? "True" : "False";
  std::string s;
  if (v.is_array()) {
    for (const Json& e : v.items()) s += (s.empty() ? "" : ", ") + py_repr(e);
    return "[" + s + "]";
  }
  if (v.is_object()) {
    for (const auto& [k, e] : v.entries()) s += (s.empty() ? "" : ", ") + py_repr(Json(k)) + ": " + py_repr(e);
    return "{" + s + "}";
  }
  return v.dump();
}
// Jinja's `string`: a string as it is, anything else as Python prints it
inline std::string py_str(const Json& v) { return v.is_string() ? v.as_string() : py_repr(v); }

// the keys of a tool's or a parameter's description the template has no place of its own for
inline std::string extra_keys(const Json& o, std::initializer_list<const char*> handled) {
  std::string s;
  if (!o.is_object()) return s;
  for (const auto& [k, v] : o.entries()) {
    bool done = false;
    for (const char* h : handled) done = done || k == h;
    if (!done) s += "\n<" + k + ">" + (v.is_object() || v.is_array() ? tojson(v) : py_str(v)) + "</" + k + ">";
  }
  return s;
}

inline std::string tools_block(const Json& tools) {
  std::string s = "# Tools\n\nYou have access to the following functions:\n\n<tools>";
  for (const Json& t : tools.items()) {
    const Json& f = t.has("function") ? t["function"] : t;
    s += "\n<function>\n<name>" + f["name"].str() + "</name>";
    if (f.has("description")) s += "\n<description>" + chat::trim(py_str(f["description"])) + "</description>";
    s += "\n<parameters>";
    const Json& par = f["parameters"];
    if (par.is_object() && par["properties"].is_object())
      for (const auto& [name, p] : par["properties"].entries()) {
        s += "\n<parameter>\n<name>" + name + "</name>";
        if (p.is_object()) {
          if (p.has("type")) s += "\n<type>" + py_str(p["type"]) + "</type>";
          if (p.has("description")) s += "\n<description>" + chat::trim(py_str(p["description"])) + "</description>";
          if (p.has("enum")) s += "\n<enum>" + tojson(p["enum"]) + "</enum>";
          s += extra_keys(p, {"name", "type", "description", "enum"});
        }
        s += "\n</parameter>";
      }
    s += extra_keys(par, {"type", "properties", "required"});
    if (par.is_object() && par.has("required")) s += "\n<required>" + tojson(par["required"]) + "</required>";
    s += "\n</parameters>" + extra_keys(f, {"type", "name", "description", "parameters"}) + "\n</function>";
  }
  return s +
         "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
         "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
         "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n"
         "</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the "
         "specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> "
         "XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function "
         "call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, "
         "answer the question like normal with your current knowledge and do not tell the user about function calls\n"
         "</IMPORTANT>";
}

inline std::string render(const Json& messages, const Json& tools, const Options& opt) {
  const size_t n = messages.size();
  if (n == 0) throw std::runtime_error("No messages provided.");
  auto role = [&](size_t i) {
    const std::string r = messages[i]["role"].str();
    return r == "developer" ? std::string("system") : r;
  };
  std::string out = opt.bos + "<|im_start|>system\n";
  const size_t first = role(0) == "system" ? 1 : 0;
  const std::string sys = first ? chat::content_text(messages[0]["content"]) : std::string();
  out += sys;
  if (tools.is_array() && tools.size() > 0) out += (sys.empty() ? "" : "\n\n") + tools_block(tools);
  out += "<|im_end|>\n";

  size_t last_user = 0;  // (reasoning dropped before it, keep_reasoning false)
  for (size_t i = first; i < n; ++i)
    if (role(i) == "user") last_user = i;

  for (size_t i = first; i < n; ++i) {
    const Json& m = messages[i];
    const std::string r = role(i), text = chat::content_text(m["content"]);
    if (r == "user" || r == "system") {
      out += "<|im_start|>" + r + "\n" + text + "<|im_end|>\n";
    } else if (r == "assistant") {
      const std::string why = chat::trim(m["reasoning_content"].is_string() ? m["reasoning_content"].as_string()
                                                                            : m["reasoning"].str());
      std::string c = !why.empty() ? "<think>" + why + "</think>" + chat::trim(text)
                      : text.find("<think>") == std::string::npos && text.find("</think>") == std::string::npos
                          ? "<think></think>" + text
                          : text;
      const Json& calls = m["tool_calls"];
      const bool has_calls = calls.is_array() && calls.size() > 0;
      if (!opt.keep_reasoning && i < last_user) {
        const size_t e = c.rfind("</think>");
        const size_t b = c.find("<think>");
        std::string rest = e != std::string::npos ? c.substr(e + 8) : b != std::string::npos ? c.substr(0, b) : c;
        if (has_calls) c = "<think></think>" + chat::trim(rest);
        else if (e != std::string::npos && b != std::string::npos) c = "<think></think>" + rest;
      }
      out += "<|im_start|>assistant\n" + chat::trim(c);
      if (has_calls) {
        out += "\n";
        for (const Json& tc : calls.items()) {
          const Json& fn = tc.has("function") ? tc["function"] : tc;
          out += "<tool_call>\n<function=" + fn["name"].str() + ">\n";
          const Json args = chat::arguments_object(tc);  // keep alive: entries() refers into it
          for (const auto& [name, v] : args.entries())
            out += "<parameter=" + name + ">\n" + (v.is_object() || v.is_array() ? tojson(v) : py_str(v)) +
                   "\n</parameter>\n";
          out += "</function>\n</tool_call>\n";
        }
      }
      out += "<|im_end|>\n";
    } else if (r == "tool") {
      if (i == first || role(i - 1) != "tool") out += "<|im_start|>tool\n";
      out += "<tool_response>\n" + text + "\n</tool_response>\n";
      if (i + 1 == n || role(i + 1) != "tool") out += "<|im_end|>\n";
    } else {
      throw std::runtime_error("Unexpected message role " + r +
                               ". Supported roles are system, developer, user, assistant and tool.");
    }
  }
  return out + "<|im_start|>assistant\n<think>" + (opt.thinking ? "" : "</think>");
}

}  // namespace nemotron
