// The web UI's chats on several devices at once (tools/server.cpp, files_api). An answer the page asks for with the
// headers X-Chat-Id and X-Page-Id is a turn of that chat: it runs in a thread of its own into a buffer, and every page
// that shows the chat reads the buffer from its start, the page that asked included. So a page that closes, a phone
// that locks or a laptop put to sleep does not end the answer; Stop does (POST /v1/chats/<id>/stop).
//
// One page owns a chat while it answers (it runs the tool rounds and saves the chat); the others watch, and queue what
// is typed there. The owner answers each heartbeat of its event stream; one that stopped answering loses the chat once
// the turn under way has ended, and the server then writes that turn into the saved chat itself. With no page open on
// any device for 30 minutes the turn is stopped, and what was written is saved.
//
//   GET  /v1/chats/live?page=P            events: hello, live, idle, saved, deleted, stop, beat (a heartbeat)
//   POST /v1/chats/live/beat?page=P       the owner's answer: {"status": {"<chat>": "model|tools|waiting|asking"}}
//   POST /v1/chats/<id>/claim?page=P&rev=N  before a message: 409 when another page has it or the chat is newer than N
//   POST /v1/chats/<id>/release?page=P    the answer is saved
//   POST /v1/chats/<id>/stop[?n=N]        stops the chat's answer (with n: only that turn)
//   GET  /v1/chats/<id>/turn?n=N&at=B     turn N's stream from byte B on, then as it is written
//
// A saved chat has a number, "rev", one higher at each save: a save that is not newer than the file is refused (409),
// so a page that slept does not overwrite what another device wrote meanwhile. The number is read from the file each
// time, under a lock file, as two servers may share the chats folder. Who answers a chat is known to each server alone:
// with two of them on one chat, the first to save wins and the other's page shows what it wrote.
#pragma once
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>

#include "../src/http.h"
#include "../src/json.h"
#include "server_files.h"

namespace livechat {
using clk = std::chrono::steady_clock;

// what a call without a result gets (the web UI's closedCalls writes the same, and offers Continue after it)
static constexpr const char* kInterrupted = "error: not finished (the answer was interrupted)";

inline std::string arg(const HttpRequest& rq, const std::string& k) {
  const std::string q = "&" + rq.query + "&";
  const size_t p = q.find("&" + k + "=");
  if (p == std::string::npos) return "";
  const size_t a = p + k.size() + 2;
  return q.substr(a, q.find('&', a) - a);
}
inline int64_t number(const std::string& s) {
  int64_t v = 0;
  if (s.size() > 16) return 0;
  for (char c : s) {
    if (c < '0' || c > '9') return 0;
    v = v * 10 + (c - '0');
  }
  return v;
}
inline int64_t now_ms() {
  using namespace std::chrono;
  return duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count();
}
inline void fail(HttpResponse& rs, int code, const std::string& m, const char* why = "") {
  Json e = Json::object(), r = Json::object();
  e.set("message", m);
  if (*why) e.set("code", why);
  r.set("error", e);
  rs.send(code, "application/json", r.dump());
}

struct Turn {  // one request to the model
  int64_t n = 0;
  std::atomic<bool> stop{false};
  std::mutex mu;  // (the rest; never held while another lock is taken or anything is sent)
  std::condition_variable cv;
  std::string buf;  // the event stream as the pages get it
  bool started = false, done = false;
  int status = 0;  // a complete reply instead of a stream (an error), with its body
  std::string body;
  clk::time_point ended;

  void add(const std::string& s) {
    std::lock_guard<std::mutex> g(mu);
    buf += s;
    started = true;
    cv.notify_all();
  }
  bool over() {
    std::lock_guard<std::mutex> g(mu);
    return done;
  }
};

// a turn's stream as the message it adds to the chat; false: nothing was written
inline bool answer_of(const std::string& buf, Json& msg) {
  std::string text, think;
  struct Call { std::string id, name, args; };
  std::map<int, Call> calls;
  for (size_t p = 0, e; (e = buf.find("\n\n", p)) != std::string::npos; p = e + 2) {
    if (buf.compare(p, 6, "data: ") != 0) continue;
    Json j;
    if (!Json::try_parse(buf.substr(p + 6, e - p - 6), j)) continue;
    const Json& d = j["choices"][0]["delta"];
    text += d["content"].str();
    think += d["reasoning_content"].str();
    for (const Json& tc : d["tool_calls"].items()) {
      Call& c = calls[(int)tc["index"].as_number((double)calls.size())];
      if (!tc["id"].str().empty()) c.id = tc["id"].str();
      if (!tc["function"]["name"].str().empty()) c.name = tc["function"]["name"].str();
      c.args += tc["function"]["arguments"].str();
    }
  }
  if (text.empty() && think.empty() && calls.empty()) return false;
  msg = Json::object();
  msg.set("role", "assistant");
  msg.set("content", text);
  msg.set("reasoning_content", think);
  if (!calls.empty()) {
    Json a = Json::array();
    for (auto& [i, c] : calls) {
      Json f = Json::object(), t = Json::object();
      f.set("name", c.name);
      f.set("arguments", c.args);
      t.set("id", c.id.empty() ? "call_" + std::to_string(i) : c.id);
      t.set("type", "function");
      t.set("function", f);
      a.push(t);
    }
    msg.set("tool_calls", a);
  }
  msg.set("at", (double)now_ms());
  return true;
}

class Hub {
 public:
  using Handler = std::function<void(const HttpRequest&, HttpResponse&)>;
  // (shorter in the test)
  std::chrono::milliseconds lease_time{35000}, bye_time{6000}, beat_time{10000}, grace{5000};
  std::chrono::milliseconds remote_time{60000};  // a remote session's stream ends after this; the page asks again
  std::chrono::milliseconds alone_time{30 * 60 * 1000};  // an answer with no page open anywhere is stopped after this

  Hub() {
    turns_ = now_ms();  // (turn numbers of an earlier run of the server are never used again)
    std::thread([this] {
      while (true) {
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
        try { tick(); } catch (...) {}
      }
    }).detach();
  }

  // The chat's saved number, from its file (0: a file without one; -1: no file).
  static int64_t rev(const std::string& id) {
    std::string t;
    Json c;
    if (!files::store().chat_find(id, t)) return -1;
    return Json::try_parse(t, c) ? (int64_t)c["rev"].as_number(0) : 0;
  }

  // PUT /v1/chats/<id>
  void save(const std::string& id, const std::string& body, const std::string& page, HttpResponse& rs) {
    Json c;
    if (!Json::try_parse(body, c) || !c.is_object()) return fail(rs, 400, "a chat is a JSON object");
    int64_t now = 0;
    {
      std::lock_guard<std::recursive_mutex> g(mu_);
      FolderLock lock;
      if (gone_.count(id)) return fail(rs, 410, "this chat was deleted", "chat_deleted");
      const int64_t cur = rev(id);
      auto it = chats_.find(id);
      if (c["rev"].is_number()) {
        if (it != chats_.end() && it->second.page != page)
          return fail(rs, 409, "this chat is answering on another device", "chat_busy");
        if (cur < 0 && c["rev"].as_number() > 1)  // (by another server)
          return fail(rs, 410, "this chat was deleted", "chat_deleted");
        now = (int64_t)c["rev"].as_number();
        const auto w = wrote_.find(id);
        if (now == cur && !page.empty() && w != wrote_.end() && w->second == std::pair(page, cur)) {
          // (the page's own save, whose reply was lost on the way: it counts on from there)
          c.set("rev", (double)(now = cur + 1));
          store(id, c, c.dump(), page);
        } else if (now <= cur) {
          return fail(rs, 409, "this chat was changed on another device", "chat_newer");
        } else {
          store(id, c, body, page);
        }
      } else {  // (a client that does not number its saves)
        now = std::max<int64_t>(cur, 0) + 1;
        c.set("rev", (double)now);
        store(id, c, c.dump(), page);
      }
      if (it != chats_.end() && it->second.page == page && it->second.turn && it->second.turn->over() &&
          !it->second.saved) {
        it->second.saved = true;
        emit(live(id, it->second));
      }
    }
    Json r = Json::object();
    r.set("saved", true);
    r.set("rev", (double)now);
    rs.send(200, "application/json", r.dump());
  }

  // Deletes chats: del (the store's part) runs while no save can come in between; the ids it returns are gone.
  void remove(const std::string& page, const std::function<std::vector<std::string>()>& del) {
    std::lock_guard<std::recursive_mutex> g(mu_);
    FolderLock lock;
    for (const std::string& id : del()) {
      gone_.insert(id);
      if (auto it = chats_.find(id); it != chats_.end()) {
        if (it->second.turn) it->second.turn->stop = true;
        chats_.erase(it);
      }
      Json e = event("deleted", id);
      e.set("page", page);
      emit(e);
    }
  }

  // POST /v1/chat/completions of a chat: the turn's thread, and its stream to this page
  void start(const std::string& id, const std::string& page, const HttpRequest& rq, HttpResponse& rs, Handler run) {
    if (!files::valid_id(id) || !files::valid_id(page)) return fail(rs, 400, "bad chat or page id");
    std::shared_ptr<Turn> t = std::make_shared<Turn>(), before;
    {
      std::lock_guard<std::recursive_mutex> g(mu_);
      if (auto it = chats_.find(id); it != chats_.end() && it->second.page == page) before = it->second.turn;
    }
    if (before) {  // (stopped a moment ago: its last step first)
      std::unique_lock<std::mutex> g(before->mu);
      before->cv.wait_for(g, std::chrono::seconds(before->stop ? 60 : 0), [&] { return before->done; });
    }
    {
      std::lock_guard<std::recursive_mutex> g(mu_);
      if (gone_.count(id)) return fail(rs, 410, "this chat was deleted", "chat_deleted");
      Chat& c = chats_[id];
      if ((!c.page.empty() && c.page != page) || (c.turn && !c.turn->over()))
        return fail(rs, 409, "this chat is already answering", "chat_busy");
      touch(page);
      t->n = ++turns_;
      t->buf = ": turn " + std::to_string(t->n) + "\n\n";
      c.page = page;
      c.turn = t;
      c.saved = false;
      c.status = "model";
      Json b;
      if (Json::try_parse(rq.body, b)) c.model = b["model"].str();
      emit(live(id, c));
    }
    try {
      std::thread([t, rq, run] { work(*t, rq, run); }).detach();
    } catch (const std::exception&) {  // (no thread to be had)
      finish(*t, 503, "the server is out of threads: try again");
    }
    follow(*t, 0, rq.remote, rs);
  }

  // The requests under /v1/chats/live and /v1/chats/<id>/...; false: not one of them.
  bool api(const HttpRequest& rq, HttpResponse& rs) {
    const std::string rest = rq.path.substr(std::min<size_t>(rq.path.size(), 10));  // (after "/v1/chats/")
    const std::string page = arg(rq, "page");
    if (rest == "live" || rest == "live/beat") {
      if (!files::valid_id(page)) return fail(rs, 400, "page required"), true;
      if (rest == "live" && rq.method == "GET") return events(page, rq.remote, rs), true;
      if (rest == "live/beat" && rq.method == "POST") return beat(page, rq.body, rs), true;
      return fail(rs, 405, "method not allowed"), true;
    }
    const size_t s = rest.find('/');
    if (s == std::string::npos) return false;
    const std::string id = rest.substr(0, s), what = rest.substr(s + 1);
    if (!files::valid_id(id)) return fail(rs, 400, "bad chat id"), true;
    if (what == "turn" && rq.method == "GET")
      return turn(id, number(arg(rq, "n")), number(arg(rq, "at")), rq.remote, rs), true;
    if (rq.method != "POST") return fail(rs, 405, "method not allowed"), true;
    if (what == "stop") return stop(id, number(arg(rq, "n")), rs), true;
    if (what != "claim" && what != "release") return fail(rs, 404, "not found"), true;
    if (!files::valid_id(page)) return fail(rs, 400, "page required"), true;
    if (what == "claim") claim(id, page, number(arg(rq, "rev")), rs);
    else release(id, page, rs);
    return true;
  }

 private:
  struct Chat {  // a chat that is answering
    std::string page, status, model;
    std::shared_ptr<Turn> turn;  // the last one
    bool saved = true;           // that turn is in the saved chat
  };
  struct FolderLock {  // (another server on the same chats folder; after 3 s it goes on without the lock)
    static std::filesystem::path file() {
      const std::filesystem::path d = std::filesystem::path(app_dir()) / "chats";
      std::error_code ec;
      std::filesystem::create_directories(d, ec);
      return d / ".lock";
    }
    plat::FileLock l{file(), 3000};
    FolderLock() {
      if (!l.held()) LOG_WRN("chats: %s is not to be had; saving without it\n", file().string().c_str());
    }
  };
  struct Page {
    clk::time_point until;
    int streams = 0;
  };
  mutable std::recursive_mutex mu_;
  std::condition_variable_any cv_;
  std::map<std::string, Chat> chats_;
  std::map<std::string, Page> pages_;
  std::set<std::string> gone_;
  std::map<std::string, std::pair<std::string, int64_t>> wrote_;  // chat -> the page of its last save here, its number
  std::deque<std::string> events_;  // (the latest; seq_: the number of the newest)
  uint64_t seq_ = 0;
  int64_t turns_ = 0;
  clk::time_point seen_ = clk::now();  // a page was there

  static Json event(const char* type, const std::string& id) {
    Json e = Json::object();
    e.set("type", type);
    e.set("id", id);
    return e;
  }
  Json live(const std::string& id, const Chat& c) const {
    Json e = event("live", id);
    e.set("page", c.page);
    e.set("status", c.status.empty() ? "model" : c.status);
    e.set("model", c.model);
    e.set("turn", c.turn && !c.saved ? (double)c.turn->n : 0.0);  // (0: nothing to read that the file does not have)
    return e;
  }
  void emit(const Json& e) {
    events_.push_back(e.dump());
    ++seq_;
    if (events_.size() > 500) events_.pop_front();
    cv_.notify_all();
  }
  void touch(const std::string& page) { pages_[page].until = clk::now() + lease_time; }
  bool alive(const std::string& page) const {
    auto it = pages_.find(page);
    return it != pages_.end() && clk::now() < it->second.until;
  }

  void store(const std::string& id, const Json& c, const std::string& body, const std::string& page) {
    files::store().chat_put(id, body);  // (throws when it cannot write: the number stays)
    wrote_[id] = {page, (int64_t)c["rev"].as_number(0)};
    Json e = event("saved", id);
    e.set("page", page);
    for (const char* k : {"rev", "title", "at", "model", "snippet", "project"})
      if (!c[k].is_null()) e.set(k, c[k]);
    emit(e);
  }

  // a turn whose page is gone, into the saved chat (which waits for an answer: its last message is a question or a
  // tool's result)
  void commit(const std::string& id, Chat& c) {
    if (c.saved || !c.turn) return;
    c.saved = true;
    std::string buf, text;
    {
      std::lock_guard<std::mutex> g(c.turn->mu);
      buf = c.turn->buf;
    }
    Json msg, chat;
    FolderLock lock;
    if (!answer_of(buf, msg) || !files::store().chat_find(id, text) || !Json::try_parse(text, chat)) return;
    Json h = chat["history"];
    const std::string last = h.size() ? h[h.size() - 1]["role"].str() : "";
    if (last != "user" && last != "tool") return;
    h.push(msg);
    for (const Json& tc : msg["tool_calls"].items()) {
      Json r = Json::object();
      r.set("role", "tool");
      r.set("tool_call_id", tc["id"]);
      r.set("name", tc["function"]["name"]);
      r.set("content", kInterrupted);
      h.push(r);
    }
    chat.set("history", h);
    chat.set("at", msg["at"]);
    chat.set("rev", chat["rev"].as_number(0) + 1);
    store(id, chat, chat.dump(), "");
  }

  void tick() {
    std::lock_guard<std::recursive_mutex> g(mu_);
    for (const auto& [page, p] : pages_)
      if (clk::now() < p.until) seen_ = clk::now();
    if (clk::now() - seen_ > alone_time)
      for (auto& [id, c] : chats_)
        if (c.turn && !c.turn->over() && !c.turn->stop.exchange(true))
          LOG_INF("chat %s: its answer stopped, no page was open for %d minutes\n", id.c_str(),
                  (int)std::chrono::duration_cast<std::chrono::minutes>(alone_time).count());
    for (auto it = chats_.begin(); it != chats_.end();) {
      Chat& c = it->second;
      bool ended = !alive(c.page);
      if (ended && c.turn) {
        std::lock_guard<std::mutex> tg(c.turn->mu);
        // (a moment more: a page that was only busy answers its heartbeat then)
        ended = c.turn->done && clk::now() - c.turn->ended > grace;
      }
      if (!ended) { ++it; continue; }
      const std::string id = it->first;
      try { commit(id, c); } catch (const std::exception& e) {
        LOG_WRN("chat %s: its answer could not be saved: %s\n", id.c_str(), e.what());
      }
      it = chats_.erase(it);
      emit(event("idle", id));
    }
    for (auto it = pages_.begin(); it != pages_.end();)
      if (!it->second.streams && clk::now() > it->second.until + std::chrono::minutes(1)) it = pages_.erase(it);
      else ++it;
  }

  static void finish(Turn& t, int status, const std::string& why) {
    std::lock_guard<std::mutex> g(t.mu);
    if (status) {
      Json e = Json::object(), r = Json::object();
      e.set("message", why);
      r.set("error", e);
      if (t.started) t.buf += "data: " + r.dump() + "\n\n";
      else if (!t.status) t.status = status, t.body = r.dump();
    }
    if (t.stop) t.buf += ": stopped\n\n";
    t.buf += ": end\n\n";
    t.done = true;
    t.ended = clk::now();
    t.cv.notify_all();
  }

  static void work(Turn& t, const HttpRequest& rq, const Handler& run) {
    try {
      HttpResponse in(plat::kNoSocket);
      in.on_send = [&](int st, const std::string& b) {
        std::lock_guard<std::mutex> g(t.mu);
        t.status = st, t.body = b;
      };
      in.on_event = [&](const std::string& d) { t.add("data: " + d + "\n\n"); return !t.stop; };
      in.on_comment = [&](const std::string& s) { t.add(": " + s + "\n\n"); return !t.stop; };
      in.gone_hook = [&] { return t.stop.load(); };
      run(rq, in);
      finish(t, 0, "");
    } catch (const std::exception& e) {
      finish(t, 500, e.what());
    } catch (...) {
      finish(t, 500, "server error");
    }
  }

  // the turn's stream to one page, from byte `at` on (this connection's thread: a page that does not read holds up
  // nobody else)
  void follow(Turn& t, size_t at, bool remote, HttpResponse& rs) const {
    const auto t0 = clk::now();
    {
      std::unique_lock<std::mutex> g(t.mu);
      while (!t.cv.wait_for(g, std::chrono::seconds(1), [&] { return t.started || t.done; })) {
        g.unlock();
        if (rs.client_gone()) return;
        g.lock();
      }
      if (t.status && !t.started) {
        const int st = t.status;
        const std::string b = t.body;
        g.unlock();
        return rs.send(st, "application/json", b);
      }
    }
    rs.sse_begin();
    while (rs.alive()) {
      std::string piece;
      bool end;
      {
        std::unique_lock<std::mutex> g(t.mu);
        t.cv.wait_for(g, std::chrono::seconds(1), [&] { return t.buf.size() > at || t.done; });
        if (t.buf.size() > at) piece = t.buf.substr(at, 1 << 18);
        end = t.done && at + piece.size() >= t.buf.size();
      }
      at += piece.size();
      if (!piece.empty()) rs.write(piece);
      else if (!end && rs.client_gone()) return;
      if (end || (remote && clk::now() - t0 > remote_time)) return rs.sse_end();
    }
  }

  void turn(const std::string& id, int64_t n, int64_t at, bool remote, HttpResponse& rs) const {
    std::shared_ptr<Turn> t;
    {
      std::lock_guard<std::recursive_mutex> g(mu_);
      if (auto it = chats_.find(id); it != chats_.end()) t = it->second.turn;
    }
    if (!t || (n && t->n != n)) return fail(rs, 404, "this answer is over");
    follow(*t, (size_t)at, remote, rs);
  }

  void claim(const std::string& id, const std::string& page, int64_t have, HttpResponse& rs) {
    {
      std::lock_guard<std::recursive_mutex> g(mu_);
      if (gone_.count(id)) return fail(rs, 410, "this chat was deleted", "chat_deleted");
      auto it = chats_.find(id);
      if (it != chats_.end() && it->second.page != page)
        return fail(rs, 409, "this chat is answering on another device", "chat_busy");
      const int64_t cur = rev(id);
      if (cur < 0 && have > 0) return fail(rs, 410, "this chat was deleted", "chat_deleted");
      if (cur > have) return fail(rs, 409, "this chat was changed on another device", "chat_newer");
      touch(page);
      Chat& c = chats_[id];
      c.page = page;
      emit(live(id, c));
    }
    rs.send(200, "application/json", "{\"claimed\":true}");
  }

  void release(const std::string& id, const std::string& page, HttpResponse& rs) {
    {
      std::lock_guard<std::recursive_mutex> g(mu_);
      auto it = chats_.find(id);
      if (it != chats_.end() && it->second.page == page) {
        if (it->second.turn && !it->second.turn->over()) it->second.turn->stop = true;
        else commit(id, it->second);  // (nothing to do unless the page could not save it)
        chats_.erase(it);
        emit(event("idle", id));
      }
    }
    rs.send(200, "application/json", "{\"released\":true}");
  }

  void stop(const std::string& id, int64_t n, HttpResponse& rs) {
    {
      std::lock_guard<std::recursive_mutex> g(mu_);
      auto it = chats_.find(id);
      if (it != chats_.end()) {
        Chat& c = it->second;
        if (c.turn && (!n || c.turn->n == n)) c.turn->stop = true;
        if (!n) {  // (from another device: the owner ends its tool rounds too)
          Json e = event("stop", id);
          e.set("page", c.page);
          emit(e);
        }
      }
    }
    rs.send(200, "application/json", "{\"stopped\":true}");
  }

  void beat(const std::string& page, const std::string& body, HttpResponse& rs) {
    Json b;
    Json::try_parse(body, b);
    {
      std::lock_guard<std::recursive_mutex> g(mu_);
      touch(page);
      for (auto& [id, c] : chats_) {
        const std::string s = b["status"][id].str();
        if (c.page != page || s.empty() || s == c.status) continue;
        c.status = s.substr(0, 16);
        emit(live(id, c));
      }
    }
    rs.send(200, "application/json", "{}");
  }

  std::string hello() const {
    Json a = Json::array(), e = Json::object();
    for (const auto& [id, c] : chats_) a.push(live(id, c));
    e.set("type", "hello");
    e.set("live", a);
    return e.dump();
  }

  void events(const std::string& page, bool remote, HttpResponse& rs) {
    struct Stream {  // (a page's streams counted: its old one, closed after a new one opened, does not end its lease)
      Hub& h;
      const std::string& page;
      Stream(Hub& hub, const std::string& p) : h(hub), page(p) {
        std::lock_guard<std::recursive_mutex> g(h.mu_);
        ++h.pages_[page].streams;
        h.touch(page);
      }
      ~Stream() {
        std::lock_guard<std::recursive_mutex> g(h.mu_);
        Page& p = h.pages_[page];
        if (--p.streams == 0) p.until = std::min(p.until, clk::now() + h.bye_time);
      }
    } stream{*this, page};
    uint64_t seen;
    std::string first;
    {
      std::lock_guard<std::recursive_mutex> g(mu_);
      seen = seq_;
      first = hello();
    }
    rs.sse_begin();
    rs.write("retry: 500\n\n");  // (how soon the browser connects again)
    rs.sse_event(first);
    const auto t0 = clk::now();
    auto beat_at = t0 + beat_time;
    while (rs.alive() && !rs.client_gone() && !(remote && clk::now() - t0 > remote_time)) {
      std::vector<std::string> out;
      {
        std::unique_lock<std::recursive_mutex> g(mu_);
        cv_.wait_for(g, std::min(beat_time, std::chrono::milliseconds(1000)), [&] { return seq_ != seen; });
        if (seq_ - seen > events_.size()) out.push_back(hello());  // (too far behind: from the start)
        else
          for (size_t i = events_.size() - (size_t)(seq_ - seen); i < events_.size(); ++i) out.push_back(events_[i]);
        seen = seq_;
      }
      if (clk::now() >= beat_at) {
        out.push_back("{\"type\":\"beat\"}");
        beat_at = clk::now() + beat_time;
      }
      for (const std::string& e : out) rs.sse_event(e);
    }
  }
};

inline Hub& hub() {
  static Hub* h = new Hub;  // (never destroyed: its threads outlive main's end)
  return *h;
}
}  // namespace livechat
