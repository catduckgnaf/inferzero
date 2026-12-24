// Muse Glimmer's chat format, written out from the template in its GGUF (tokenizer.chat_template of
// unsloth/Muse-Glimmer-1.5-30B-GGUF, 17,034 bytes): native, as chat_inkling.h is for Inkling 2, since the template
// uses what minja lacks ({% generation %}, unique / sort with case_sensitive, strftime_now). Rendered the way Hugging
// Face renders it (its tojson: json.dumps with ensure_ascii=False and the default separators), and model output parsed
// back into OpenAI-style reasoning / content / tool calls.
//
// The format: a system message the template builds (who the model is, the knowledge cutoff, the date, the request's
// first system or developer message, the tools, a JSON schema asked for, the reasoning strength, the recipients),
// then each message <|start|>ROLE<|message|>BODY<|eot|>. The model's messages are addressed, <|start|>assistant
// to=RECIPIENT<|message|>BODY, and end with <|eom|> (the turn goes on) or <|eot|> (it ends): to=self is its
// reasoning, to=commentary and to=user what the user sees, to=TOOL a call (an <atem:function_calls> block, one call a
// message). The prompt ends with <|start|>assistant and the model writes its own " to=...". The client's text goes in
// through esc(): "<|" becomes "< |", so no text can write a special token (the server's defuse_specials is not used:
// all 2,048 control tokens of Glimmer's vocabulary start with "<|"; test_glimmer_chat walks them with the model).
#pragma once
#include "chat.h"
#include "chat_inkling.h"
#include "json.h"
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <ctime>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace glimmer {

// the template's placeholder for a picture; the server puts the picture's rows in its place
inline constexpr const char* kImageToken = "<|patch|>";

inline std::string replace_all(std::string s, const std::string& a, const std::string& b) {
  for (size_t p = 0; (p = s.find(a, p)) != std::string::npos; p += b.size()) s.replace(p, a.size(), b);
  return s;
}
// the template's esc, esc_header and esc_attr macros
inline std::string esc(const std::string& v) {
  return replace_all(replace_all(replace_all(v, "<|", "< |"), "<image>", "< image>"), "<video>", "< video>");
}
inline std::string esc_header(const std::string& v) { return replace_all(replace_all(esc(v), "\r", " "), "\n", " "); }
inline std::string esc_attr(const std::string& v) {
  std::string s = replace_all(esc_header(v), "&", "&amp;");
  s = replace_all(replace_all(s, "\"", "&quot;"), "'", "&#39;");
  return replace_all(replace_all(s, "<", "&lt;"), ">", "&gt;");
}
inline std::string unescape_attr(std::string s) {
  s = replace_all(replace_all(replace_all(s, "&quot;", "\""), "&#39;", "'"), "&lt;", "<");
  return replace_all(replace_all(s, "&gt;", ">"), "&amp;", "&");
}
// json.dumps(v, ensure_ascii=False): Jinja's tojson in Hugging Face
inline std::string tojson(const Json& v) {
  std::string s;
  inkling::dump_compact(v, false, s, ", ", ": ");
  return s;
}
// Python's str() of a scalar (Jinja's {{ v }})
inline std::string py_str(const Json& v) { return v.is_string() ? v.as_string() : v.dump(); }
inline bool truthy(const Json& v) { return inkling::truthy(v); }

// render_content: a string through esc(); parts: a picture <|patch|>, a video <|video|>, text through esc()
inline std::string content(const Json& c) {
  if (c.is_string()) return esc(c.as_string());
  std::string out, run;  // (run: the text parts in a row, through esc() as one, so no token forms where two meet)
  if (!c.is_array()) return out;
  const auto flush = [&] { out += esc(run), run.clear(); };
  for (const Json& p : c.items()) {
    if (p.is_string()) {  // (a bare string part: text, as chat::content_text takes it; the template has none)
      run += p.as_string();
      continue;
    }
    const std::string ty = p["type"].str();
    if (ty == "image" || ty == "input_image" || ty == "image_url") flush(), out += kImageToken;
    else if (ty == "video" || ty == "input_video" || ty == "video_url") flush(), out += "<|video|>";
    else if (ty == "text" || ty == "input_text" || ty == "output_text") run += p["text"].str();
  }
  flush();
  return out;
}

// render_atem: one call as an <atem:function_calls> block
inline std::string atem(const std::string& name, const Json& args) {
  std::string out = "<atem:function_calls>\n<atem:invoke name=\"" + esc_attr(name) + "\">\n";
  for (const auto& [k, v] : args.entries()) {
    out += "<atem:parameter name=\"" + esc_attr(k) + "\">";
    if (v.is_bool()) out += v.as_bool() ? "true" : "false";
    else if (v.is_null()) out += "null";
    else if (v.is_object() || v.is_array()) out += esc(tojson(v));
    else out += esc(py_str(v));
    out += "</atem:parameter>\n";
  }
  return out + "</atem:invoke>\n</atem:function_calls>";
}

// fn_line: one function's line, deferred (name and description) or whole ("additionalProperties": false added where
// the schema lacks it, no parameters an empty object schema). The template's default deferred_render_mode
// (tool_name_and_description) only
inline std::string fn_line(const std::string& name, const Json& fn, bool deferred) {
  std::string desc = truthy(fn["description"]) ? py_str(fn["description"]) : "";
  const std::string head = "\n{\"name\": " + esc(tojson(Json(name))) + ", \"description\": ";
  if (deferred) {
    desc += " [deferred: use tool_search to load full schema]";
    return head + esc(tojson(Json(desc))) + ", \"defer_loading\": true}";
  }
  const Json& p = fn["parameters"];
  std::string ps;
  if (!truthy(p) || (p.is_object() && p.size() == 0)) {
    ps = "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}";
  } else if (p.is_object() && !p.has("additionalProperties")) {
    ps = tojson(p);
    ps.pop_back();
    ps += ", \"additionalProperties\": false}";
  } else {
    ps = tojson(p);
  }
  return head + esc(tojson(Json(desc))) + ", \"parameters\": " + esc(ps) + "}";
}

// render_tool_defs: OpenAI function tools, and namespace tools {"type": "namespace", "name", "description",
// "defer_loading", "tools": [...]} (in a deferred namespace, only the functions explicitly not deferred, when others
// are, keep their schema)
inline std::string tool_defs(const Json& tools) {
  std::string out =
      "In this environment you have access to a set of tools you can use to answer the user's question.\n\n"
      "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n"
      "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">"
      "$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n"
      "String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note "
      "that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with "
      "regular expressions.\n"
      "Here are the functions available in JSONSchema format:\n";
  std::string meta, fns;
  bool loose = false;
  for (const Json& tool : tools.items()) {
    if (tool["type"].str() == "namespace") {
      const bool ns_def = truthy(tool["defer_loading"]);
      std::string ns_desc = truthy(tool["description"]) ? py_str(tool["description"]) : "";
      const Json& members = tool["tools"];
      bool any_def = false, any_eager = false;  // (flags.t: not literally false, undefined included; flags.f)
      for (const Json& m : members.items()) {
        const Json& d = (m.has("function") ? m["function"] : m)["defer_loading"];
        const bool lit_false = d.is_bool() && !d.as_bool();
        any_def = any_def || !lit_false;
        any_eager = any_eager || lit_false;
      }
      if (ns_def)
        ns_desc = (ns_desc.empty() ? "" : ns_desc + " ") + "[deferred: use tool_search to discover functions]";
      meta += "\n{\"name\": " + esc(tojson(tool["name"])) + ", \"description\": " + esc(tojson(Json(ns_desc))) +
              (ns_def ? ", \"has_deferred_functions\": true}" : "}");
      for (const Json& m : members.items()) {
        const Json& mfn = m.has("function") ? m["function"] : m;
        const Json& d = mfn["defer_loading"];
        const bool eager = any_def && any_eager && d.is_bool() && !d.as_bool();
        if (!ns_def || eager)
          fns += fn_line(py_str(tool["name"]) + "." + py_str(mfn["name"]), mfn, ns_def ? !eager : truthy(d));
      }
    } else {
      const Json& fn = tool.has("function") ? tool["function"] : tool;
      if (!loose) meta += "\n{\"name\": \"\", \"description\": \"\"}";
      loose = true;
      fns += fn_line(py_str(fn["name"]), fn, truthy(fn["defer_loading"]));
    }
  }
  out += "// Tool metadata" + meta + "\n// Function schemas" + fns + "\n\n";
  out +=
      "Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its "
      "own message (one tool call per message) in consecutive messages, as shown below:\n"
      "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than "
      "`example_tool_name_1.example_function_name_1`)\n\n"
      "to=example_tool_name_1.example_function_name_1\n\n"
      "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n"
      "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n"
      "</atem:invoke>\n</atem:function_calls>\n\n"
      "to=example_tool_name_2.example_function_name_2\n\n"
      "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n"
      "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n"
      "\"multiple\" lines\n</atem:parameter>\n"
      "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n"
      "</atem:invoke>\n</atem:function_calls>\n\n"
      "Tool Use Constraints:\n"
      "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across "
      "separate messages in the same assistant turn, one per message.";
  return out;
}

// render_valid_recipients: self, commentary, the tools (the first function's name as the example, each namespace),
// sorted by code point, then user
inline std::string recipients(const Json& tools) {
  std::vector<std::string> rc = {"\"self\"", "\"commentary\""};
  std::string out =
      "Use the appropriate recipient for each message:\n\n"
      "- \"self\": private reasoning and tool planning.\n"
      "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including "
      "messages sent to the user before or between tool calls.\n";
  if (truthy(tools)) {
    std::set<std::string> names;
    bool first = false;
    for (const Json& t : tools.items()) {
      if (t["type"].str() == "namespace") {
        names.insert(py_str(t["name"]) + ".*");
      } else if (!first) {
        first = true;
        names.insert("[func_name] (e.g., " + py_str((t.has("function") ? t["function"] : t)["name"]) + ")");
      }
    }
    for (const std::string& n : names) rc.push_back("\"" + esc_header(n) + "\"");
    out += "- \"tool\" or \"[tool name]\": the name of the tool to call.\n";
  }
  rc.push_back("\"user\"");
  out += "- \"user\": messages that end the assistant turn, such as a completed response or clarification question "
         "that waits for the user's reply; do not use for pre-tool updates or partial responses.\n";
  out += "\n# Valid recipients: ";
  for (size_t i = 0; i < rc.size(); ++i) out += (i ? ", " : "") + rc[i];
  return out + ".";
}

// strftime_now('%Y-%m-%d'): the local date
inline std::string today() {
  const std::time_t t = std::time(nullptr);
  std::tm tm{};
#ifdef _WIN32
  localtime_s(&tm, &t);
#else
  localtime_r(&t, &tm);
#endif
  char b[16];
  std::strftime(b, sizeof b, "%Y-%m-%d", &tm);
  return b;
}

// The date a chat began with, kept while it goes on. The system message comes first and holds the date, so with the
// clock's date on every request the first one after midnight shared nothing with the held conversation: 248,158 tokens
// were read again (Andr010-lang's log, #239, 2026-12-24).
// date_end: the tokens up to the date's end ("Current date: 2026-12-24."), 0 where there is none near the start; text:
// theirs with the date blanked. piece(id): a token's text
template <class Piece>
size_t date_end(const std::vector<int>& ids, Piece&& piece, std::string& text) {
  static const std::string kDate = "Current date: ";
  text.clear();
  for (size_t i = 0; i < ids.size() && i < 128; ++i) {
    text += piece(ids[i]);
    const size_t p = text.find(kDate);
    if (p == std::string::npos || text.size() < p + kDate.size() + 11) continue;
    text.replace(p + kDate.size(), 10, "YYYY-MM-DD");
    return i + 1;
  }
  return 0;
}
// how many tokens prompt P shares with a held or saved conversation when P takes that one's date (0: they differ in
// more than the date before its end); head: the tokens P then begins with, in place of as many of its own
template <class Piece>
size_t shared_but_date(const std::vector<int>& P, const std::vector<int>& held, Piece&& piece, size_t& head) {
  std::string a, b;
  head = date_end(P, piece, a);
  if (!head || date_end(held, piece, b) != head || a != b) return 0;
  size_t n = head;
  while (n < P.size() && n < held.size() && P[n] == held[n]) ++n;
  return n;
}

struct Options {
  bool add_generation_prompt = true;
  // false: the prompt opens the answer to the user, "<|start|>assistant to=user<|message|>" (the template has no
  // thinking switch; a message to the user with no reasoning before it is one of its turns)
  bool thinking = true;
  std::string effort;             // low / medium / high / xhigh (max: xhigh); empty: the template's xhigh
  std::string current_date;       // empty: today's (strftime_now)
  std::string cutoff_date = "2026-02-28";
  std::string bos;                // the BOS token's text ({{ bos_token }})
};

// The prompt for messages / tools in OpenAI form (tool-call arguments as objects or JSON strings of objects);
// response_format: the request's (a json_schema one goes into the system message)
inline std::string render(const Json& messages, const Json& tools, const Json& response_format, const Options& o) {
  const std::string effort = o.effort.empty() ? "xhigh" : o.effort == "max" ? "xhigh" : o.effort;
  int strength = 0;
  if (effort == "low") strength = 8;
  else if (effort == "medium") strength = 32;
  else if (effort == "high") strength = 256;
  else if (effort == "xhigh") strength = 512;
  else throw std::runtime_error("Unsupported reasoning_effort: " + effort + ". Expected one of: low, medium, high, "
                                "xhigh.");
  std::string out = o.bos;
  size_t k0 = 0;
  std::string instructions;
  if (messages.size()) {
    const std::string r0 = messages[0]["role"].str();
    if (r0 == "system" || r0 == "developer") {
      instructions = content(messages[0]["content"]);
      static const std::pair<const char*, const char*> kWords[] = {{"Reasoning effort", "Reasoning strength"},
                                                                   {"Reasoning Effort", "Reasoning Strength"},
                                                                   {"reasoning effort", "reasoning strength"},
                                                                   {"REASONING EFFORT", "REASONING STRENGTH"}};
      for (const auto& [a, b] : kWords) instructions = replace_all(instructions, a, b);
      k0 = 1;
    }
  }
  std::vector<std::string> parts = {
      "You are an open source large language model trained by Meta Superintelligence Labs",
      "Knowledge cutoff: " + o.cutoff_date + "."};
  parts.push_back("Current date: " + (o.current_date.empty() ? today() : o.current_date) + ".");
  if (!instructions.empty()) parts.push_back(instructions);
  if (truthy(tools)) parts.push_back(chat::trim(tool_defs(tools)));
  const Json& js = response_format["json_schema"];
  if (response_format["type"].str() == "json_schema" && js.is_object() && js["schema"].is_object())
    parts.push_back("In your final response to the user's latest message the output must adhere to the following json "
                    "schema: " + esc(tojson(js["schema"])));
  std::string lower = instructions;
  for (char& c : lower) c = (char)std::tolower((unsigned char)c);
  if (lower.find("reasoning strength:") == std::string::npos)
    parts.push_back("Reasoning strength: " + std::to_string(strength) + ".");
  parts.push_back(chat::trim(recipients(tools)));
  out += "<|start|>system<|message|>";
  for (size_t i = 0; i < parts.size(); ++i) out += (i ? "\n\n" : "") + parts[i];
  out += "<|eot|>";
  for (size_t k = k0; k < messages.size(); ++k) {
    const Json& m = messages[k];
    const std::string role = m["role"].str();
    const std::string end_token =
        k + 1 < messages.size() && messages[k + 1]["role"].str() == role ? "<|eom|>" : "<|eot|>";
    if (role == "system" || role == "developer") {
      out += "<|start|>" + role + "<|message|>" + content(m["content"]) + "<|eot|>";
    } else if (role == "user") {
      out += "<|start|>user<|message|>";
      if (truthy(m["render_timestamp"]) && m["timestamp"].is_string() && truthy(m["timestamp"]))
        out += "[" + esc_header(m["timestamp"].as_string()) + "] ";
      out += content(m["content"]) + "<|eot|>";
    } else if (role == "tool") {
      std::string name = truthy(m["name"]) ? py_str(m["name"]) : "";
      if (name.empty()) {  // (the name of the call with this id, the last one that has it)
        const Json& id = m["tool_call_id"];
        if (truthy(id)) name = py_str(id);
        if (!id.is_null())
          for (const Json& mm : messages.items())
            for (const Json& tc : mm["tool_calls"].items())
              if (tc.has("id") && tc["id"].dump() == id.dump()) name = py_str(tc["function"]["name"]);
      }
      if (name.empty()) throw std::runtime_error("tool message has no name and no matching tool_call_id");
      out += "<|start|>tool " + esc_header(name) + "<|message|><tool_output name=\"" + esc_attr(name) + "\">\n" +
             content(m["content"]) + "\n</tool_output><|eot|>";
    } else if (role == "assistant") {
      const Json& rs = truthy(m["reasoning_content"]) ? m["reasoning_content"] : m["reasoning"];
      const bool has_r = truthy(rs);
      if (has_r)
        out += "<|start|>assistant to=self<|message|>" + esc(rs.is_string() ? rs.as_string() : chat::content_text(rs)) +
               "<|eom|>";
      const std::string body = content(m["content"]);
      const Json& tcs = m["tool_calls"];
      if (truthy(tcs)) {
        if (!body.empty()) out += "<|start|>assistant to=commentary<|message|>" + body + "<|eom|>";
        for (size_t c = 0; c < tcs.size(); ++c) {
          const Json& fn = tcs[c]["function"].is_object() ? tcs[c]["function"] : tcs[c];
          const std::string name = py_str(fn["name"]);
          out += "<|start|>assistant to=" + esc_header(name) + "<|message|>" +
                 atem(name, chat::arguments_object(tcs[c])) + (c + 1 == tcs.size() ? end_token : "<|eom|>");
        }
      } else if (!body.empty() || !has_r) {
        const std::string to = truthy(m["recipient"]) ? py_str(m["recipient"]) : "user";
        const bool end_turn = to == "user" ? true : to == "self" || to == "commentary" ? false : truthy(m["end_turn"]);
        out += "<|start|>assistant to=" + esc_header(to) + "<|message|>" + body + (end_turn ? "<|eot|>" : "<|eom|>");
      }
    }  // (another role: nothing, as in the template)
  }
  if (o.add_generation_prompt) out += o.thinking ? "<|start|>assistant" : "<|start|>assistant to=user<|message|>";
  return out;
}

// ---- model output

// the recipient a message header names ("<|start|>assistant to=X", or the first message's " to=X"); none: user
inline std::string header_recipient(const std::string& head) {
  const size_t to = head.rfind("to=");
  return to == std::string::npos ? "user" : chat::trim(head.substr(to + 3));
}
inline bool is_call(const std::string& to) { return to != "self" && to != "user" && to != "commentary"; }

// The calls of an <atem:function_calls> body: each <atem:invoke name="N"> and its parameters, a value as JSON where
// the tool's schema does not say string (chat::json_value, as Qwen's parameters); a name left out: the recipient's
inline std::vector<chat::ToolCall> parse_atem(const std::string& b, const std::string& to, const Json& tools) {
  static const std::string kInv = "<atem:invoke name=\"", kPar = "<atem:parameter name=\"",
                           kParEnd = "</atem:parameter>", kInvEnd = "</atem:invoke>";
  std::vector<chat::ToolCall> calls;
  for (size_t p = 0; (p = b.find(kInv, p)) != std::string::npos;) {
    const size_t ne = b.find("\">", p + kInv.size());
    if (ne == std::string::npos) break;
    chat::ToolCall tc;
    tc.name = unescape_attr(b.substr(p + kInv.size(), ne - p - kInv.size()));
    if (tc.name.empty()) tc.name = to;
    size_t ie = b.find(kInvEnd, ne);
    if (ie == std::string::npos) ie = b.size();
    for (size_t q = ne; (q = b.find(kPar, q)) != std::string::npos && q < ie;) {
      const size_t ke = b.find("\">", q + kPar.size());
      if (ke == std::string::npos || ke > ie) break;
      const std::string key = unescape_attr(b.substr(q + kPar.size(), ke - q - kPar.size()));
      size_t ve = b.find(kParEnd, ke + 2);
      if (ve == std::string::npos || ve > ie) ve = ie;
      const std::string val = b.substr(ke + 2, ve - ke - 2);
      Json j;
      if (chat::json_value(chat::param_type(tools, tc.name, key), val, j)) tc.arguments.set(key, j);
      else tc.arguments.set(key, Json(val));
      q = ve;
    }
    calls.push_back(std::move(tc));
    p = ie;
  }
  return calls;
}

struct Parsed {
  std::string reasoning, content;
  std::vector<chat::ToolCall> tool_calls;
};

// Model output after the prompt (special tokens as their text). first: the recipient of the message the prompt
// opened ("user" when it ends "to=user<|message|>"), empty when the output starts with the header's rest
// (" to=self<|message|>"). Bodies to self -> reasoning; to commentary or user -> content (two such messages apart by
// a blank line); to a tool -> its calls (a body with none is kept as content, so nothing is lost). A message ends at
// <|eom|>, <|eot|> or the next <|start|>. Streaming (final false): a call still being written gives nothing yet, a
// header nothing until its <|message|>, so every part only grows as the text grows.
inline Parsed parse(const std::string& s, const std::string& first, const Json& tools, bool final = true) {
  static const std::string kMsg = "<|message|>", kStart = "<|start|>", kEom = "<|eom|>", kEot = "<|eot|>";
  Parsed r;
  std::string to = first;
  bool in_body = !first.empty(), content_msg = false;
  size_t i = 0;
  while (i < s.size()) {
    if (!in_body) {
      const size_t m = s.find(kMsg, i);
      if (m == std::string::npos) {  // (a header still being written; at the end, text that is no header: content)
        const std::string rest = chat::trim(s.substr(i));
        if (final && !rest.empty() && !chat::starts_with(rest, "to=") && !chat::starts_with(rest, kStart) &&
            !chat::starts_with(rest, "assistant"))
          r.content += s.substr(i);
        break;
      }
      to = header_recipient(s.substr(i, m - i));
      i = m + kMsg.size();
      in_body = true;
      continue;
    }
    const size_t e = std::min({s.find(kEom, i), s.find(kEot, i), s.find(kStart, i)});
    const std::string body = s.substr(i, e == std::string::npos ? std::string::npos : e - i);
    if (e == std::string::npos && !final && is_call(to)) break;  // (a call still being written)
    if (to == "self") {
      r.reasoning += body;
    } else {
      std::vector<chat::ToolCall> calls;
      if (is_call(to)) calls = parse_atem(body, to, tools);
      if (calls.empty()) {
        if (content_msg && !r.content.empty()) r.content += "\n\n";
        r.content += body;
        content_msg = true;
      } else {
        for (auto& c : calls) r.tool_calls.push_back(std::move(c));
      }
    }
    if (e == std::string::npos) break;
    i = e;
    if (s.compare(e, kEom.size(), kEom) == 0) i += kEom.size();
    else if (s.compare(e, kEot.size(), kEot) == 0) i += kEot.size();  // (<|start|>: the next header reads it)
    in_body = false;
  }
  return r;
}

// Whether the reasoning is over (the server's thinking budget): a message to anyone but self has begun
inline bool past_reasoning(const std::string& s) {
  for (size_t m = 0; (m = s.find("<|message|>", m)) != std::string::npos; m += 11) {
    size_t h = s.rfind("<|start|>", m);
    if (h == std::string::npos) h = 0;
    if (header_recipient(s.substr(h, m - h)) != "self") return true;
  }
  return false;
}

// The server's parser (chat::OutputParserBase) over parse(): the stream sends each part's new end. The format's
// markers are single tokens; a character split over tokens waits for its last byte; a tool call comes whole once its
// message ends.
class OutputParser : public chat::OutputParserBase {
 public:
  OutputParser(std::string first, const Json& tools) : first_(std::move(first)), tools_(tools) {}
  void update(const std::string& text, bool final, std::string& d_reason, std::string& d_content) override {
    const Parsed p = parse(text, first_, tools_, final);
    d_reason = chat::new_end(p.reasoning, sent_r_);
    d_content = chat::new_end(p.content, sent_c_);
  }
  std::string reasoning_text(const std::string& text) const override { return parse(text, first_, tools_).reasoning; }
  std::string content_text(const std::string& text) const override { return parse(text, first_, tools_).content; }
  std::vector<chat::ToolCall> tool_calls(const std::string& text) const override {
    return parse(text, first_, tools_).tool_calls;
  }
  std::vector<chat::PartialToolCall> partial_tool_calls(const std::string& text, bool final) const override {
    std::vector<chat::PartialToolCall> v;
    for (const auto& tc : parse(text, first_, tools_, final).tool_calls) {
      chat::PartialToolCall c;
      c.name = tc.name;
      c.args = tc.arguments.dump();
      c.done = true;
      v.push_back(std::move(c));
    }
    return v;
  }

 private:
  std::string first_;
  Json tools_;
  size_t sent_r_ = 0, sent_c_ = 0;
};

}  // namespace glimmer
