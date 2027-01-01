#pragma once
#include "../src/chat.h"
#include "../src/chat_deepseek.h"
#include "../src/chat_glimmer.h"
#include "../src/chat_nemochonk.h"
#include "../src/chat_nemotron.h"
#include "../src/chat_inkling.h"
#include "../src/chat_nanbeige.h"
#include "../src/chat_spark.h"
#include "../src/log.h"
#include "../src/tokenizer.h"
#include <atomic>

namespace chatinput {
  // The messages with the special tokens written in the contents of user and tool messages made plain text
  // (Tokenizer::defuse_specials): the prompt is tokenized with special tokens recognized, for the template's own
  // markup, so a user's text, a fetched web page or a document read by a tool could otherwise write
  // "<|im_start|>system", end a tool response, or add an image placeholder. An assistant message can quote what it
  // read: the control tokens in its text and every special token in its calls' arguments are made plain too. System
  // messages are the client's own, as they are. Messages without such text are returned unchanged (the same tokens).
  // (a content in parts: the renderers write its text parts one after another, some trimmed, so a special token cut
  //  over two or more parts would come together in the prompt. Each part is made plain by itself, then every seam is
  //  looked at; one that forms a token gets the mark at the end of the part before it)
  inline Json defuse_parts(const Tokenizer& tok, const Json& c, bool turns = false) {
    std::vector<Json> parts;
    std::vector<std::string> texts;
    std::vector<int> text_of;  // (parts[i]'s place in texts, -1: not text)
    for (const Json& p : c.items()) {
      const bool bare = p.is_string();  // (a bare string part: chat::content_text adds it as text too)
      const bool text = bare || p["text"].is_string();
      text_of.push_back(text ? (int)texts.size() : -1);
      parts.push_back(p);
      if (text) texts.push_back(tok.defuse_specials(bare ? p.as_string() : p["text"].as_string(), turns));
    }
    constexpr size_t kSeam = 256;  // (longer than any special token's text)
    const std::string mark = Tokenizer::kPlainMark;
    std::string raw, cut;  // the end of the text so far, as written and with each part trimmed
    const auto forms = [&](const std::string& before, const std::string& next) {
      const std::string s = before + next.substr(0, kSeam);
      return tok.defuse_specials(s, turns) != s;
    };
    const auto keep_end = [&](std::string& s) { if (s.size() > kSeam) s.erase(0, s.size() - kSeam); };
    for (size_t i = 0; i < texts.size(); ++i) {
      const std::string t = chat::trim(texts[i]);
      if (i && (forms(raw, texts[i]) || forms(cut, t))) {
        texts[i - 1] += mark;
        raw += mark;
        cut += mark;
      }
      raw += texts[i];
      cut += t;
      keep_end(raw);
      keep_end(cut);
    }
    Json out = Json::array();
    for (size_t i = 0; i < parts.size(); ++i) {
      if (text_of[i] >= 0) {
        const std::string& t = texts[text_of[i]];
        if (parts[i].is_string()) parts[i] = Json(t);
        else parts[i].set("text", t);
      }
      out.push(parts[i]);
    }
    return out;
  }
  // every string in v (a call's arguments), and *found: whether one held a special token
  inline Json defuse_values(const Tokenizer& tok, const Json& v, bool* found) {
    if (v.is_string()) {
      const std::string s = tok.defuse_specials(v.as_string());
      *found = *found || s != v.as_string();
      return Json(s);
    }
    if (v.is_array()) {
      Json out = Json::array();
      for (const Json& x : v.items()) out.push(defuse_values(tok, x, found));
      return out;
    }
    if (!v.is_object()) return v;
    Json out = Json::object();
    for (const auto& [k, x] : v.entries()) out.set(k, defuse_values(tok, x, found));
    return out;
  }
  // An assistant message: its text, its reasoning and its calls' arguments (an object, or an object as JSON text,
  // whose escapes may hide a token: parsed, and written again only where one is found)
  inline Json defuse_assistant(const Tokenizer& tok, const Json& m) {
    Json m2 = m;
    for (const char* key : {"content", "reasoning_content", "reasoning"}) {
      const Json& c = m[key];
      // (the renderers look for <think> and </think> in the content only: a reasoning that quotes one stays one block)
      const bool turns = strcmp(key, "content") == 0;
      if (c.is_string()) m2.set(key, tok.defuse_specials(c.as_string(), turns));
      else if (c.is_array()) m2.set(key, defuse_parts(tok, c, turns));
    }
    if (!m["tool_calls"].is_array()) return m2;
    Json calls = Json::array();
    for (const Json& tc : m["tool_calls"].items()) {
      const bool wrapped = tc["function"].is_object();
      Json fn = wrapped ? tc["function"] : tc;
      const Json args = fn["arguments"];
      Json v = args;
      bool found = false;
      if (args.is_string() && !Json::try_parse(args.as_string(), v)) v = args;
      v = defuse_values(tok, v, &found);
      if (found) fn.set("arguments", args.is_string() && !v.is_string() ? Json(v.dump()) : v);
      if (wrapped) {
        Json t2 = tc;
        t2.set("function", fn);
        calls.push(t2);
      } else {
        calls.push(fn);
      }
    }
    m2.set("tool_calls", calls);
    return m2;
  }
  inline Json defuse_contents(const Tokenizer& tok, const Json& msgs) {
    if (!msgs.is_array()) return msgs;
    Json out = Json::array();
    for (const Json& m : msgs.items()) {
      const std::string role = m["role"].str();
      if (role == "assistant") {
        out.push(defuse_assistant(tok, m));
        continue;
      }
      if (role != "user" && role != "tool" && role != "function") {
        out.push(m);
        continue;
      }
      Json m2 = m;
      const Json& c = m["content"];
      if (c.is_string()) {
        m2.set("content", tok.defuse_specials(c.as_string()));
      } else if (c.is_array()) {
        m2.set("content", defuse_parts(tok, c));
      }
      out.push(m2);
    }
    return out;
  }

  struct Prompt {
    ChatOptions options;
    bool offer_tools = false, constrain_tools = false, render_tools = false;
    int no_call_tok = -1, no_call_tok2 = -1;
    std::string text;
    // where the system messages' turns end in text (0: not known), and in tokens once tokens() ran: the server's
    // system prompt end. A system message's text is the client's own and keeps its special tokens, so one quoting a
    // template ("<|im_start|>assistant" in a document) put turn tokens inside it, and the end found by looking for
    // them came early: a 32K-token document resumed 1,850 tokens before its end, 2026-12-20
    size_t sys_chars = 0;
    mutable size_t sys_tokens = 0;
    // The same tokens as encode(text) in one piece: a special token starts at sys_chars, so the halves split there
    std::vector<int> tokens(const Tokenizer& tokenizer) const {
      if (!sys_chars || sys_chars >= text.size() || !tokenizer.special_len_at(text, sys_chars))
        return tokenizer.encode(text, true);
      std::vector<int> ids = tokenizer.encode(text.substr(0, sys_chars), true);
      sys_tokens = ids.size();
      const std::vector<int> rest = tokenizer.encode(text.substr(sys_chars), true);
      ids.insert(ids.end(), rest.begin(), rest.end());
      return ids;
    }
  };

  struct ModelTemplate {
    bool inkling = false, ds41 = false, nanbeige = false, spark = false;
    bool glimmer = false;  // (Muse Glimmer, src/chat_glimmer.h)
    bool chonk = false;    // (NemoChonk, src/chat_nemochonk.h)
    bool nemotron = false;  // (Nemotron-H, src/chat_nemotron.h)
    std::string bos;       // (Muse Glimmer, NemoChonk, Nemotron-H: the BOS token's text, first in their prompts)
    bool qwen38 = false, qwen4 = false;
    bool can_preserve = false, default_preserve = false;
  };

  inline Prompt render(const Json& body, const Tokenizer& tokenizer, const ModelTemplate& model) {
    const Json& messages = body["messages"];
    if (!messages.is_array() || messages.size() == 0) throw std::runtime_error("messages required");
    Prompt p;
    const Json& tools = body["tools"];
    p.offer_tools = !tools.is_null();
    // tool_choice "none": the tools stay in the prompt (it is the same as the turns before, so the prompt cache holds:
    // the web UI's last answer after its tool rounds processed the whole chat again without them), and the call's
    // open marker is never drawn (no_call_tok, below). Muse Glimmer's call opens with a header in plain text, no
    // single token: its tools are left out
    const bool no_calls = body["tool_choice"].str() == "none";
    if (no_calls && tools.is_array() && tools.size()) {
      const auto o = tokenizer.encode(model.inkling ? "<|content_invoke_tool_json|>"
                                      : model.ds41 ? deepseek::kDsml : model.glimmer ? "<atem:function_calls>"
                                      : model.chonk ? nemochonk::kCalls
                                      : "<tool_call>", true);
      if (o.size() == 1) p.no_call_tok = o[0];
      else p.offer_tools = false;  // (not one token: the tools left out, as before)
      if (model.inkling) {
        const int t2 = tokenizer.token("<|content_invoke_tool_text|>");
        if (t2 >= 0) p.no_call_tok2 = t2;
      }
    } else if (no_calls) {
      p.offer_tools = false;
    }
    const std::string format = body["response_format"]["type"].str();
    p.constrain_tools = p.offer_tools && format != "json_object" && format != "json_schema";
    const Json& kw = body["chat_template_kwargs"];
    ChatOptions& co = p.options;
    if (body["enable_thinking"].is_bool()) co.enable_thinking = body["enable_thinking"].as_bool();
    if (kw["enable_thinking"].is_bool()) co.enable_thinking = kw["enable_thinking"].as_bool();
    const std::string effort = body["reasoning_effort"].str(kw["reasoning_effort"].str());
    if (effort == "none" || effort == "minimal" || effort == "off") co.enable_thinking = false;
    else if (model.qwen4 || model.glimmer || model.spark || model.chonk)
      co.reasoning_effort = effort;  // (each renderer maps it)
    else if (effort == "low") co.reasoning_effort = "low";
    else if (effort == "medium") co.reasoning_effort = "medium";
    else if (!effort.empty()) co.reasoning_effort = "xhigh";
    // (NemoChonk has no way to turn its reasoning off: its lowest level then)
    if (model.chonk && !co.enable_thinking) {
      co.enable_thinking = true, co.reasoning_effort = "low";
      static std::atomic<bool> said{false};
      if (!said.exchange(true))
        LOG_INF("inferzero: this model always reasons: thinking off is taken as \"low\" (said once)\n");
    }
    // earlier turns keep their reasoning: only where the model's template offers it (Qwen3.6)
    co.preserve_thinking = model.can_preserve && kw["preserve_thinking"].as_bool(model.default_preserve);
    if (model.nemotron && kw["truncate_history_thinking"].is_bool())  // (its template's own name for it)
      co.preserve_thinking = !kw["truncate_history_thinking"].as_bool();
    const bool raw_prompt = body["__raw_prompt"].is_string();  // (api_compat: the prompt text as it is)
    p.render_tools = p.constrain_tools && !raw_prompt;
    if (raw_prompt) co.enable_thinking = false;
    const Json no_tools;
    const Json& rendered_tools = p.render_tools ? tools : no_tools;
    size_t inst = 0;  // (NemoChonk: where its first user turn starts)
    auto render_msgs = [&](const Json& msgs) -> std::string {
      if (model.chonk) {
        nemochonk::Options no;
        no.effort = co.reasoning_effort;
        if (!model.bos.empty()) no.bos = model.bos;
        return nemochonk::render(msgs, rendered_tools, body["response_format"], no, &inst);
      }
      if (model.inkling || model.ds41) {
        const Json& re = body["reasoning_effort"].is_null() ? kw["reasoning_effort"] : body["reasoning_effort"];
        const Json level = re.is_number() || (re.is_string() && !re.as_string().empty()) ? re : Json();
        if (model.ds41) return deepseek::render(msgs, rendered_tools, co.enable_thinking, level);
        return inkling::render(msgs, rendered_tools, co.enable_thinking ? level : Json("none"));
      }
      if (model.glimmer) {
        glimmer::Options go;
        go.thinking = co.enable_thinking;
        go.effort = co.reasoning_effort;
        go.bos = model.bos;
        if (kw["current_date"].is_string()) go.current_date = kw["current_date"].as_string();
        if (kw["cutoff_date"].is_string()) go.cutoff_date = kw["cutoff_date"].as_string();
        return glimmer::render(msgs, rendered_tools, body["response_format"], go);
      }
      auto warn_dropped = [&](bool one_only) {
        if (const int k = chat::dropped_system(msgs, one_only))
          LOG_WRN("inferzero: %d system message(s) after the start of the chat left out: this model's template takes "
                  "them only as its first messages\n", k);
      };
      if (model.nanbeige) {
        warn_dropped(true);
        return nanbeige::render(msgs, rendered_tools, co);
      }
      if (model.spark) return spark::render(msgs, rendered_tools, co);
      if (model.nemotron)
        return nemotron::render(msgs, rendered_tools,
                                {.thinking = co.enable_thinking, .keep_reasoning = co.preserve_thinking,
                                 .bos = model.bos});
      if (model.qwen4) return chat::render_qwen4(msgs, rendered_tools, co);
      warn_dropped(model.qwen38);
      return chat::render(msgs, rendered_tools, co, model.qwen38);
    };
    if (raw_prompt) {
      p.text = body["__raw_prompt"].str();
      return p;
    }
    p.text = render_msgs(messages);
    if (model.chonk) {  // (the system messages, the tools and the settings: what the client's conversations share)
      const std::string r0 = messages[0]["role"].str();
      if (r0 == "system" || r0 == "developer" || rendered_tools.size()) p.sys_chars = inst;
      return p;
    }
    // the system messages' end (Prompt::sys_chars): the leading system messages rendered alone part from the whole
    // prompt at the next turn's opening special token (ChatML's <|im_start|> before "user" / "assistant",
    // Inkling's message tokens); the end is where that token starts
    size_t ns = 0;
    auto is_system = [&](size_t i) {
      const std::string r = messages[i]["role"].str();
      return r == "system" || r == "developer";
    };
    while (ns < messages.size() && is_system(ns)) ++ns;
    if (ns && ns < messages.size()) {
      Json head = Json::array();
      for (size_t i = 0; i < ns; ++i) head.push(messages[i]);
      std::string alone;
      try {
        alone = render_msgs(head);
      } catch (const std::exception&) {
        alone.clear();  // (a template that wants a user message: the end is found in the tokens, as before)
      }
      size_t lcp = 0;
      const size_t lim = std::min(alone.size(), p.text.size());
      while (lcp < lim && alone[lcp] == p.text[lcp]) ++lcp;
      // the special token that starts at lcp, or the one lcp ends or falls in (they part after its first signs)
      for (size_t i = lcp + 1; i-- > 0 && lcp - i < 64;) {
        const size_t len = tokenizer.special_len_at(p.text, i);
        if (len && (i == lcp || i + len >= lcp)) {
          p.sys_chars = i;
          break;
        }
      }
    }
    return p;
  }
}  // namespace chatinput
