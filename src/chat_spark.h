// Spark-X2.6's chat template (native C++ port of XHToken/Spark-X2.6-4B's chat_template.jinja): turns of
// <BOS><|Role|>text<EOS>, a default system line with the thinking effort (high or low), the tools and the first system
// message in it; the reasoning between <think> and </think>, of every turn; tool calls
// <tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value></tool_call> (kArgKeyTags, read by chat::OutputParser).
#pragma once
#include "chat.h"
#include "json.h"
#include <stdexcept>
#include <string>

namespace spark {

// (U+FF5C and U+2581 inside: the file's own tokens 0 and 1)
inline constexpr const char* kBos = "<\xEF\xBD\x9Cstart\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C>";
inline constexpr const char* kEos = "<\xEF\xBD\x9C" "end\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C>";
inline constexpr const char* kSystem = "<|System|>";
inline constexpr const char* kUser = "<|User|>";

// opt.reasoning_effort: "low", or high for any other word (the template knows the two). opt.preserve_thinking is not
// read: the template keeps the reasoning of every turn the client sends it with
inline std::string render(const Json& messages, const Json& tools, const ChatOptions& opt) {
  const std::string bos = kBos, eos = kEos;
  const size_t n = messages.size();
  // (developer: OpenAI's word for system, which the template does not know)
  auto role = [&](size_t i) {
    const std::string r = messages[i]["role"].str();
    return r == "developer" ? std::string("system") : r;
  };
  auto text = [&](size_t i) {
    const Json& c = messages[i]["content"];
    if (c.is_array())
      for (const Json& b : c.items())
        if (b.is_object() && b["type"].str() != "text")
          throw std::runtime_error("Spark-X reads text only: a content part of type " + b["type"].str());
    return chat::content_text(c);
  };
  std::string out = bos + kSystem + "\nyou are a helpful assistant.";
  if (opt.enable_thinking)
    out += std::string("\n`thinking_effort` guides on how much to think in your thinking channel (not including the "
                       "response channel), supported values include `low` and `high`.\nNow the system is invoked with "
                       "`thinking_effort=") + (opt.reasoning_effort == "low" ? "low" : "high") + "`.";
  if (tools.is_array() && tools.size() > 0) {
    out += "\n\n## Tools\nYou have access to the following functions:\n<tools>";
    for (const Json& t : tools.items()) out += "\n" + (t.has("function") ? t["function"] : t).dump();
    out += "\n</tools>";
  }
  if (n > 0 && role(0) == "system")
    if (const std::string s = text(0); !s.empty()) out += "\n\n" + s;
  out += eos;
  for (size_t i = 0; i < n; ++i) {
    const Json& m = messages[i];
    const std::string r = role(i);
    if (r == "system") {
      if (i > 0) out += bos + kSystem + "\n" + text(i) + eos;
    } else if (r == "user") {
      out += bos + kUser + text(i) + eos;
    } else if (r == "assistant") {
      const Json& rc = m[m.has("reasoning_content") ? "reasoning_content" : "reasoning"];
      const std::string think = rc.is_string() ? rc.as_string() : "";
      out += bos + "<|Bot|>" + (think.empty() ? "" : "<think>" + think) + "</think>" + text(i);
      if (m["tool_calls"].is_array())
        for (const Json& tc : m["tool_calls"].items()) {
          out += "<tool_call>" + (tc.has("function") ? tc["function"] : tc)["name"].str();
          const Json args = chat::arguments_object(tc);
          for (const auto& [k, v] : args.entries())
            out += "<arg_key>" + k + "</arg_key><arg_value>" + (v.is_string() ? v.as_string() : v.dump(true)) +
                   "</arg_value>";
          out += "</tool_call>";
        }
      out += eos;
    } else if (r == "tool") {
      if (i == 0 || role(i - 1) != "tool") out += bos + "<|Tool|>";
      out += "<tool_response>" + text(i) + "</tool_response>";
      if (i + 1 == n || role(i + 1) != "tool") out += eos;
    } else {
      throw std::runtime_error("Unsupported message role: " + r);
    }
  }
  if (opt.add_generation_prompt) out += bos + "<|Bot|>" + (opt.enable_thinking ? "<think>" : "</think>");
  return out;
}

}  // namespace spark
