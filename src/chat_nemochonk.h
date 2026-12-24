// NemoChonk's (Mistral 5 Nano) chat format, written out from the template in its GGUF (tokenizer.chat_template of
// unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF, 10,060 bytes), and model output parsed back into OpenAI-style
// reasoning / content / tool calls.
//
// The format: [SYSTEM_PROMPT]..[/SYSTEM_PROMPT], then in front of the first user turn the tools
// ([AVAILABLE_TOOLS][..][/AVAILABLE_TOOLS]) and the settings ([MODEL_SETTINGS]{"reasoning_effort": "high"}
// [/MODEL_SETTINGS], with a JSON schema asked for), [INST]user[/INST], the model's turn
// [THINK]reasoning[/THINK]content[TOOL_CALLS]name[ARGS]{json} ended by </s>, and [TOOL_RESULTS]..[/TOOL_RESULTS].
// Consecutive messages of one role are one turn, their texts a blank line apart. There is no generation prompt: the
// model opens its reasoning itself. The markers are single tokens; a user's or a tool's text cannot write one
// (chatinput::defuse_contents).
#pragma once
#include "chat.h"
#include "chat_inkling.h"
#include "json.h"
#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace nemochonk {

inline constexpr const char* kImageToken = "[IMG]";
inline constexpr const char* kThink = "[THINK]";
inline constexpr const char* kThinkEnd = "[/THINK]";
inline constexpr const char* kCalls = "[TOOL_CALLS]";
inline constexpr const char* kArgs = "[ARGS]";
// the reasoning levels, the web UI's too; the second is the template's default
inline constexpr const char* kEfforts[] = {"low", "high", "max"};

// json.dumps(v, ensure_ascii=False): Jinja's tojson in Hugging Face
inline std::string tojson(const Json& v) {
  std::string s;
  inkling::dump_compact(v, false, s, ", ", ": ");
  return s;
}

struct Options {
  std::string effort;  // "low", "high", "max"; empty or "medium": "high"; "xhigh": "max"
  std::string bos = "<s>", eos = "</s>";
};

// one turn's writer: what the template's namespaces carry from message to message
struct Turn {
  bool text = false;       // (the last thing written was text: the next one starts after a blank line)
  bool img_first = false;  // (the turn's one image was moved to its front)
};

inline bool is_image(const Json& part) {
  const std::string t = part["type"].str();
  return t == "image" || t == "image_url";
}
inline std::string rstrip(std::string s) {
  while (!s.empty() && s.back() == ' ') s.pop_back();
  return s;
}

// a message's content; strip: its last text without the spaces at its end
inline std::string content(const Json& m, Turn& t, bool strip = false) {
  const Json& c = m["content"];
  const std::string role = m["role"].str();
  std::string out, sep = t.text ? "\n\n" : "";
  if (c.is_string()) {
    if (c.as_string().empty()) return out;
    t.text = true;
    return sep + (strip ? rstrip(c.as_string()) : c.as_string());
  }
  if (!c.is_array()) return out;
  auto text_of = [](const Json& p) {
    return p.is_string() ? p.as_string() : p["type"].str() == "text" ? p["text"].str() : std::string();
  };
  size_t last = c.size();
  for (size_t i = 0; i < c.size(); ++i)
    if (!text_of(c[i]).empty()) last = i;
  for (size_t i = 0; i < c.size(); ++i) {
    const Json& p = c[i];
    if (p.is_string() || p["type"].str() == "text") {
      const std::string s = text_of(p);
      if (s.empty()) continue;
      out += sep + (strip && i == last ? rstrip(s) : s);
      sep.clear();
      t.text = true;
    } else if (is_image(p) && (role == "user" || role == "tool")) {
      if (t.img_first) continue;
      out += kImageToken;
      sep.clear();
      t.text = false;
    } else if (p["type"].str() == "thinking" && role == "assistant") {
      out += kThink + p["thinking"].str() + (p["closed"].as_bool(true) ? kThinkEnd : "");
      sep.clear();
      t.text = false;
    } else {
      throw std::runtime_error("Unsupported content for " + role);
    }
  }
  return out;
}

// The prompt for messages / tools in OpenAI form; response_format: the request's (its JSON schema goes into the
// settings). inst: where the first [INST] starts in it, the end of what every conversation of a client shares
inline std::string render(const Json& messages, const Json& tools, const Json& response_format, const Options& o,
                          size_t* inst = nullptr) {
  // (clients send "medium" by default: the common words as Qwen4's, chat::render_qwen4)
  const std::string effort = o.effort.empty() || o.effort == "medium" ? "high" : o.effort == "xhigh" ? "max" : o.effort;
  if (std::find(std::begin(kEfforts), std::end(kEfforts), effort) == std::end(kEfforts))
    throw std::runtime_error("Unsupported reasoning_effort: " + effort + ". Expected one of: low, high, max.");
  auto role_of = [&](size_t k) {
    const std::string r = messages[k]["role"].str();
    return r == "developer" ? std::string("system") : r == "function" ? std::string("tool") : r;
  };
  auto reasoning = [](const Json& m) {
    const Json& r = inkling::truthy(m["reasoning_content"]) ? m["reasoning_content"] : m["reasoning"];
    return r.is_string() ? r.as_string() : inkling::truthy(r) ? chat::content_text(r) : std::string();
  };
  std::string out = o.bos;
  bool first_user = true;
  Turn t;
  size_t strip_at = messages.size();                     // (the message whose last text loses its trailing spaces)
  std::vector<const Json*> calls;                        // (the model's turn's calls, written at its end)
  std::vector<std::pair<std::string, std::string>> res;  // (a run of tool results: their ids and texts)
  for (size_t k = 0; k < messages.size(); ++k) {
    const Json& m = messages[k];
    const std::string role = role_of(k);
    const bool first = k == 0 || role_of(k - 1) != role, last = k + 1 == messages.size() || role_of(k + 1) != role;
    if (first || role == "system") t.text = false;
    if (first && (role == "user" || role == "assistant")) {  // (the run of this role's messages, looked through once)
      int n_img = 0, n_text = 0;
      bool last_img = false, think = false;
      strip_at = messages.size();
      for (size_t q = k; q < messages.size() && role_of(q) == role; ++q) {
        const Json& c = messages[q]["content"];
        think = think || !reasoning(messages[q]).empty();
        if (c.is_string() && !c.as_string().empty()) ++n_text, last_img = false, strip_at = q;
        if (!c.is_array()) continue;
        for (const Json& p : c.items()) {
          if (is_image(p)) ++n_img, last_img = true;
          else if (p["type"].str() == "thinking") think = true;
          else if (p.is_string() ? !p.as_string().empty() : !p["text"].str().empty())
            ++n_text, last_img = false, strip_at = q;
        }
      }
      t.img_first = role == "user" && n_img == 1 && last_img && n_text > 0;
      if (role != "assistant" || think) strip_at = messages.size();
    }
    if (role == "system") {
      out += "[SYSTEM_PROMPT]" + content(m, t) + "[/SYSTEM_PROMPT]";
    } else if (role == "user") {
      if (first_user) {
        first_user = false;
        if (tools.is_array() && tools.size()) {
          out += "[AVAILABLE_TOOLS][";
          for (size_t i = 0; i < tools.size(); ++i) {
            const Json& f = tools[i]["function"].is_object() ? tools[i]["function"] : tools[i];
            Json spec = Json::object(), tool = Json::object();
            spec.set("name", f["name"]);
            spec.set("description", f["description"].str());
            spec.set("parameters", f["parameters"].is_object() ? f["parameters"] : Json::object());
            tool.set("type", "function");
            tool.set("function", spec);
            out += (i ? ", " : "") + tojson(tool);
          }
          out += "][/AVAILABLE_TOOLS]";
        }
        Json settings = Json::object();
        const std::string format = response_format["type"].str();
        if (format == "json_schema" && response_format["json_schema"]["schema"].is_object()) {
          settings.set("json_schema", response_format["json_schema"]["schema"]);
        } else if (format == "json_object") {
          Json any;
          Json::try_parse("{\"anyOf\": [{\"type\": \"object\"}, {\"type\": \"array\"}]}", any);
          settings.set("json_schema", any);
        }
        settings.set("reasoning_effort", effort);
        out += "[MODEL_SETTINGS]" + tojson(settings) + "[/MODEL_SETTINGS]";
        if (inst) *inst = out.size();
      }
      if (first) out += std::string("[INST]") + (t.img_first ? kImageToken : "");
      out += content(m, t);
      if (last) out += "[/INST]";
    } else if (role == "assistant") {
      const std::string r = reasoning(m);
      if (!r.empty()) {
        out += kThink + r + kThinkEnd;
        t.text = false;
      }
      out += content(m, t, k == strip_at);
      if (first) calls.clear();
      for (const Json& c : m["tool_calls"].items()) calls.push_back(&c);
      if (last) {
        for (const Json* c : calls) {
          const Json& f = (*c)["function"].is_object() ? (*c)["function"] : *c;
          const Json& a = f["arguments"];
          out += kCalls + f["name"].str() + kArgs;
          out += a.is_string() && !a.as_string().empty() ? a.as_string() : inkling::truthy(a) ? tojson(a) : "{}";
        }
        if (!m["prefix"].as_bool(false)) out += o.eos;
      }
    } else if (role == "tool") {
      Turn alone;
      res.push_back({m["tool_call_id"].str(), content(m, alone)});
      if (last) {  // (in the order of the calls they answer, then those that answer none)
        auto write = [&](const std::string& s) { out += "[TOOL_RESULTS]" + s + "[/TOOL_RESULTS]"; };
        std::vector<std::string> ids;
        for (const Json* c : calls) ids.push_back((*c)["id"].str());
        for (const std::string& id : ids)
          for (const auto& [rid, s] : res)
            if (!id.empty() && rid == id) write(s);
        for (const auto& [rid, s] : res)
          if (rid.empty() || std::find(ids.begin(), ids.end(), rid) == ids.end()) write(s);
        res.clear();
        calls.clear();
      }
    } else {
      throw std::runtime_error("Unsupported role: " + role);
    }
  }
  return out;
}

// ---- model output

// Whether the answer has begun: the reasoning is closed, or the model opened none
inline bool past_reasoning(const std::string& s) {
  if (s.empty()) return false;
  return s.compare(0, std::char_traits<char>::length(kThink), kThink) != 0 || s.find(kThinkEnd) != std::string::npos;
}
// where the answer starts in the output (npos: not begun)
inline size_t answer_from(const std::string& s) {
  if (!past_reasoning(s)) return std::string::npos;
  const size_t e = s.find(kThinkEnd);
  return e == std::string::npos ? 0 : e + std::char_traits<char>::length(kThinkEnd);
}

// the end of the JSON object or array that starts at s[i] (after its last bracket), npos while it is open
inline size_t json_end(const std::string& s, size_t i) {
  int depth = 0;
  bool str = false;
  for (; i < s.size(); ++i) {
    const char c = s[i];
    if (str) {
      if (c == '\\') ++i;
      else if (c == '"') str = false;
    } else if (c == '"') {
      str = true;
    } else if (c == '{' || c == '[') {
      ++depth;
    } else if ((c == '}' || c == ']') && --depth <= 0) {
      return i + 1;
    }
  }
  return std::string::npos;
}

struct Call {
  std::string name, args;
  bool done = false;
};
struct Parsed {
  std::string reasoning, content;
  std::vector<Call> calls;
};

// Model output after the prompt (special tokens as their text). final false: more may follow
inline Parsed parse(const std::string& s, bool final = true) {
  const size_t nt = std::char_traits<char>::length(kThink), nc = std::char_traits<char>::length(kCalls),
               na = std::char_traits<char>::length(kArgs);
  Parsed r;
  size_t i = 0;
  if (s.compare(0, nt, kThink) == 0) {
    const size_t e = s.find(kThinkEnd);
    r.reasoning = s.substr(nt, e == std::string::npos ? std::string::npos : e - nt);
    if (e == std::string::npos) return r;
    i = e + std::char_traits<char>::length(kThinkEnd);
  }
  const size_t c0 = s.find(kCalls, i);
  r.content = s.substr(i, c0 == std::string::npos ? std::string::npos : c0 - i);
  for (size_t p = c0; p != std::string::npos;) {
    p += nc;
    const size_t a = s.find(kArgs, p);
    if (a == std::string::npos) {  // (the name still being written; at the end: no call, its text kept)
      if (final) r.content += s.substr(p);
      break;
    }
    Call c;
    c.name = chat::trim(s.substr(p, a - p));
    const size_t b = a + na, e = json_end(s, b), next = s.find(kCalls, e == std::string::npos ? b : e);
    c.done = e != std::string::npos || next != std::string::npos || final;
    c.args = s.substr(b, (e != std::string::npos ? e : next) == std::string::npos
                             ? std::string::npos : (e != std::string::npos ? e : next) - b);
    r.calls.push_back(std::move(c));
    p = next;
  }
  return r;
}

// The server's parser (chat::OutputParserBase) over parse(): the stream sends each part's new end, a call's
// arguments as they are written
class OutputParser : public chat::OutputParserBase {
 public:
  void update(const std::string& text, bool final, std::string& d_reason, std::string& d_content) override {
    const Parsed p = parse(text, final);
    d_reason = chat::new_end(p.reasoning, sent_r_);
    d_content = chat::new_end(p.content, sent_c_);
  }
  std::string reasoning_text(const std::string& text) const override { return parse(text).reasoning; }
  std::string content_text(const std::string& text) const override { return parse(text).content; }
  std::vector<chat::ToolCall> tool_calls(const std::string& text) const override {
    std::vector<chat::ToolCall> v;
    for (const Call& c : parse(text).calls) {
      chat::ToolCall tc;
      tc.name = c.name;
      Json a;
      if (Json::try_parse(c.args, a) && a.is_object()) tc.arguments = a;
      v.push_back(std::move(tc));
    }
    return v;
  }
  std::vector<chat::PartialToolCall> partial_tool_calls(const std::string& text, bool final) const override {
    std::vector<chat::PartialToolCall> v;
    for (const Call& c : parse(text, final).calls) {
      chat::PartialToolCall p;
      p.name = c.name;
      // (a character split over tokens waits for its last byte)
      p.args = !c.done ? c.args.substr(0, chat::utf8_end(c.args, 0, c.args.size())) : c.args.empty() ? "{}" : c.args;
      p.done = c.done;
      v.push_back(std::move(p));
    }
    return v;
  }

 private:
  size_t sent_r_ = 0, sent_c_ = 0;
};

}  // namespace nemochonk
