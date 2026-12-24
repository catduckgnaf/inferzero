// CPU-only check of the web UI's chats on several devices (tools/server_live_chats.h): a stand-in model writes an
// answer slowly while pages come and go. usage: test_live_chats [port] (default 8094)
#include "../tools/server_live_chats.h"

#include <cstdio>

static int fails = 0;
static void check(const char* name, bool ok, const std::string& got = "") {
  printf("%-66s %s\n", name, ok ? "ok" : ("FAIL " + got.substr(0, 300)).c_str());
  fails += !ok;
}

struct Client {  // a request, its reply read bit by bit
  plat::socket_t s;
  std::string out;
  Client(int port, const std::string& method, const std::string& path, const std::string& body = "",
         const std::string& more = "") {
    s = plat::sock_open(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons((uint16_t)port);
    inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
    if (!plat::sock_connect(s, (sockaddr*)&a, sizeof a)) out = "<no connection>";
    plat::sock_recv_timeout(s, 8000);
    const std::string rq = method + " " + path + " HTTP/1.1\r\nConnection: close\r\n" + more +
                           "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
    plat::sock_send(s, rq.data(), (int)rq.size());
  }
  ~Client() { close(); }
  void close() {
    if (s != plat::kNoSocket) plat::sock_close(s);
    s = plat::kNoSocket;
  }
  bool until(const std::string& what) {  // (false: the reply ended, or 8 s without a byte)
    char buf[4096];
    while (out.find(what) == std::string::npos) {
      const int n = plat::sock_recv(s, buf, sizeof buf);
      if (n <= 0) return false;
      out.append(buf, n);
    }
    return true;
  }
  const std::string& all() { until("\x01"); return out; }
};

static std::string chat(int64_t rev, const std::string& last = "") {
  std::string h = R"({"role":"user","content":"hi"})";
  if (!last.empty()) h += R"(,{"role":"assistant","content":")" + last + "\"}";
  return R"({"title":"T","rev":)" + std::to_string(rev) + R"(,"at":1,"model":"m","history":[)" + h + "]}";
}

int main(int argc, char** argv) {
  const int port = argc > 1 ? atoi(argv[1]) : 8094;
  // (its chats in a temporary folder of its own)
  const std::filesystem::path dir =
      std::filesystem::temp_directory_path() / ("iz_live_chats_" + std::to_string(livechat::now_ms()));
  std::filesystem::create_directories(dir);
#ifdef _WIN32
  _putenv_s("ARC_DATA_DIR", dir.string().c_str());
#else
  setenv("ARC_DATA_DIR", dir.string().c_str(), 1);
#endif
  using namespace std::chrono_literals;
  auto& hub = livechat::hub();
  hub.lease_time = 1500ms, hub.bye_time = 300ms, hub.beat_time = 500ms, hub.grace = 200ms;

  // the stand-in model: "w0 w1 ..." 20 words, one every 50 ms; a body with "tool" ends with a call, "bad" is refused
  HttpServer srv;
  srv.handler = [&](const HttpRequest& in, HttpResponse& rs) {
    HttpRequest rq = in;
    if (rq.headers.count("x-test-remote")) rq.remote = true;
    if (rq.path == "/v1/chat/completions" && rq.headers.count("x-chat-id")) {
      HttpRequest q = rq;
      q.headers.erase("x-chat-id");
      return livechat::hub().start(rq.header("x-chat-id"), rq.header("x-page-id"), q, rs, srv.handler);
    }
    if (rq.path == "/v1/chat/completions") {
      if (rq.body.find("bad") != std::string::npos) return livechat::fail(rs, 400, "refused");
      if (rq.body.find("throw") != std::string::npos) throw 42;
      rs.sse_begin();
      rs.sse_comment("prefill 1/1");
      for (int i = 0; i < (rq.body.find("long") != std::string::npos ? 60 : 20) && !rs.client_gone(); ++i) {
        rs.sse_event(R"({"choices":[{"delta":{"content":"w)" + std::to_string(i) + R"( "}}]})");
        std::this_thread::sleep_for(50ms);
      }
      if (rq.body.find("tool") != std::string::npos)
        rs.sse_event(R"({"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1",)"
                     R"("function":{"name":"f","arguments":"{}"}}]}}]})");
      rs.sse_event("[DONE]");
      return rs.sse_end();
    }
    if (rq.method == "PUT") return livechat::hub().save(rq.path.substr(10), rq.body, livechat::arg(rq, "page"), rs);
    if (rq.method == "GET" && rq.path.find('/', 10) == std::string::npos && rq.path != "/v1/chats/live") {
      std::string t;
      if (!files::store().chat_get(rq.path.substr(10), t)) return livechat::fail(rs, 404, "none");
      return rs.send(200, "application/json", t);
    }
    if (rq.method == "DELETE") {
      livechat::hub().remove("", [&] {
        files::store().chat_remove(rq.path.substr(10));
        return std::vector<std::string>{rq.path.substr(10)};
      });
      return rs.send(200, "application/json", "{}");
    }
    if (!livechat::hub().api(rq, rs)) livechat::fail(rs, 404, "none");
  };
  if (!srv.listen("127.0.0.1", port)) { printf("cannot listen on %d\n", port); return 1; }
  std::thread([&] { srv.run(); }).detach();

  auto ask = [&](const char* m, const std::string& p, const std::string& b = "") { return Client(port, m, p, b).all();
      };
  auto run = [&](const std::string& id, const std::string& page, const std::string& b = R"({"model":"m"})") {
    return std::make_unique<Client>(port, "POST", "/v1/chat/completions", b,
        "X-Chat-Id: " + id + "\r\nX-Page-Id: " + page + "\r\n");
  };
  auto has = [](const std::string& s, const char* w) { return s.find(w) != std::string::npos; };

  {  // two pages on one answer
    Client phone(port, "GET", "/v1/chats/live?page=phone");
    check("events start with hello", phone.until("\"hello\""), phone.out);
    check("claim", has(ask("POST", "/v1/chats/a/claim?page=laptop&rev=0"), "claimed"));
    check("another page's claim refused", has(ask("POST", "/v1/chats/a/claim?page=phone&rev=0"), "chat_busy"));
    check("save", has(ask("PUT", "/v1/chats/a?page=laptop", chat(1)), "saved"));
    check("another page's save refused", has(ask("PUT", "/v1/chats/a?page=phone", chat(2)), "chat_busy"));
    auto lap = run("a", "laptop");
    check("the page gets its answer", lap->until("w3 "), lap->out);
    check("the other page hears of it", phone.until("\"turn\":1"), phone.out);
    Client w(port, "GET", "/v1/chats/a/turn");
    check("the other page reads it from the start", w.until("w0 ") && w.until(": end"), w.out);
    check("whole, to the last word", has(w.out, "w19 ") && has(w.out, "[DONE]"));
    lap->until(": end");
    const std::string a = lap->out.substr(lap->out.find(": turn")), b = w.out.substr(w.out.find(": turn"));
    check("both got the same bytes", a == b);
    Client part(port, "GET", "/v1/chats/a/turn?at=" + std::to_string(a.size() - 9));
    check("from a byte on", part.until(": end") && !has(part.out, "w19"), part.out);
    check("save after the answer", has(ask("PUT", "/v1/chats/a?page=laptop", chat(2, "done")), "saved"));
    check("the other page hears of the save", phone.until("\"rev\":2"), phone.out);
    ask("POST", "/v1/chats/a/release?page=laptop");
    check("and of the end", phone.until("\"idle\""), phone.out);
    check("a claim with an old copy refused", has(ask("POST", "/v1/chats/a/claim?page=phone&rev=1"), "chat_newer"));
    check("an old save refused", has(ask("PUT", "/v1/chats/a?page=phone", chat(2, "old")), "chat_newer"));
    check("the other page goes on", has(ask("POST", "/v1/chats/a/claim?page=phone&rev=2"), "claimed"));
    ask("POST", "/v1/chats/a/release?page=phone");
    check("a client without numbers saves", has(ask("PUT", "/v1/chats/a", R"({"title":"T","history":[]})"), "saved"));
    check("and gets one", has(ask("GET", "/v1/chats/a"), "\"rev\":3"));
  }
  {  // the page goes away: the answer goes on and is saved
    ask("PUT", "/v1/chats/b?page=laptop", chat(1));
    auto lap = run("b", "laptop");
    lap->until("w1 ");
    lap->close();
    Client w(port, "GET", "/v1/chats/b/turn");
    check("page gone: the answer goes on", w.until("w19 "), w.out);
    std::this_thread::sleep_for(3s);
    const std::string t = ask("GET", "/v1/chats/b");
    check("page gone: the server saved it", has(t, "w0 w1 w2 ") && has(t, "w19 ") && has(t, "\"rev\":2"), t);
    check("the page that comes back does not overwrite it", has(ask("PUT", "/v1/chats/b?page=laptop", chat(2, "cut")),
        "chat_newer"));
  }
  {  // gone before its tool ran
    ask("PUT", "/v1/chats/c?page=laptop", chat(1));
    run("c", "laptop", "tool")->until("w1 ");
    std::this_thread::sleep_for(4s);
    const std::string t = ask("GET", "/v1/chats/c");
    check("a call without its page: marked as not finished", has(t, "\"tool_calls\"") && has(t,
        livechat::kInterrupted), t);
  }
  {  // nobody comes back
    hub.lease_time = 200ms, hub.alone_time = 100ms;
    ask("PUT", "/v1/chats/h?page=laptop", chat(1));
    run("h", "laptop", "long")->until("w1 ");
    std::this_thread::sleep_for(4s);
    const std::string t = ask("GET", "/v1/chats/h");
    check("no page anywhere: stopped, and saved so far", has(t, "w0 w1 ") && !has(t, "w59 "), t);
    hub.lease_time = 1500ms, hub.alone_time = 30min;
  }
  {  // a page that answers its heartbeats keeps the chat
    ask("PUT", "/v1/chats/d?page=laptop", chat(1));
    auto lap = run("d", "laptop");
    lap->until(": end");
    for (int i = 0; i < 6; ++i) {
      ask("POST", "/v1/chats/live/beat?page=laptop", R"({"status":{"d":"tools"}})");
      std::this_thread::sleep_for(500ms);
    }
    check("a busy page keeps its chat", has(ask("POST", "/v1/chats/d/claim?page=phone&rev=9"), "chat_busy"));
    ask("POST", "/v1/chats/d/release?page=laptop");
  }
  {  // Stop from another device
    Client events(port, "GET", "/v1/chats/live?page=laptop");
    events.until("hello");
    ask("PUT", "/v1/chats/e?page=laptop", chat(1));
    auto lap = run("e", "laptop");
    lap->until("w1 ");
    ask("POST", "/v1/chats/e/stop?n=5");
    check("a stop for another turn does nothing", lap->until("w4 "), lap->out);
    ask("POST", "/v1/chats/e/stop");
    check("stopped from another device", lap->until(": stopped") && lap->until(": end") && !has(lap->out, "w15 "),
        lap->out);
    check("the page that runs it is told", events.until("\"type\":\"stop\""), events.out);
    auto again = run("e", "laptop");
    check("the next answer starts at once", again->until("w0 "), again->out);
    check("a second one in the same chat refused", has(run("e", "laptop")->all(), "chat_busy"));
    ask("DELETE", "/v1/chats/e");
    check("deleted: its answer stops", again->until(": stopped"), again->out);
    check("deleted: a late save refused", has(ask("PUT", "/v1/chats/e?page=laptop", chat(2)), "chat_deleted"));
  }
  {  // a save whose reply was lost: the page sends the next one with the same number
    std::string reply;
    auto save = [&](int64_t rev, const char* text, const char* page) {
      HttpResponse r(plat::kNoSocket);
      int st = 0;
      r.on_send = [&](int s, const std::string& b) { st = s, reply = b; };
      hub.save("lost", chat(rev, text), page, r);
      return st;
    };
    std::string t;
    check("lost reply: saved", save(1, "one", "pA") == 200);
    check("lost reply: the same page goes on", save(1, "one more", "pA") == 200);
    check("lost reply: one number up", has(reply, "\"rev\":2"), reply);
    check("lost reply: with its new text", files::store().chat_get("lost", t) && has(t, "one more"), t);
    check("lost reply: another page with that number is refused", save(2, "STALE", "pB") == 409);
    check("lost reply: so is the page's older number", save(1, "STALE", "pA") == 409);
    check("lost reply: after another page's save too", save(3, "B", "pB") == 200 && save(3, "STALE", "pA") == 409);
  }
  {  // two servers on one chats folder
    livechat::Hub& other = *new livechat::Hub;
    auto code = [](const std::function<void(HttpResponse&)>& f) {
      HttpResponse r(plat::kNoSocket);
      int st = 0;
      r.on_send = [&](int s, const std::string&) { st = s; };
      f(r);
      return st;
    };
    auto save = [&](livechat::Hub& h, int64_t rev, const char* text, const std::string& page = "p") {
      return code([&](HttpResponse& r) { h.save("two", chat(rev, text), page, r); });
    };
    check("two servers: both save in turns", save(hub, 1, "one") == 200 && save(hub, 2, "two") == 200 &&
                                                 save(other, 3, "three") == 200 && save(other, 4, "four") == 200);
    check("two servers: a page that slept does not overwrite", save(hub, 3, "STALE") == 409);
    HttpRequest q;
    q.method = "POST", q.path = "/v1/chats/two/claim", q.query = "page=p&rev=4";
    check("two servers: the newest copy is accepted", code([&](HttpResponse& r) { hub.api(q, r); }) == 200);
    std::atomic<int> won{0};
    std::vector<std::thread> v;
    for (int i = 0; i < 8; ++i)
      v.emplace_back([&, i] { won += save(i % 2 ? hub : other, 5, "race", "p" + std::to_string(i)) == 200; });
    for (auto& t : v) t.join();
    check("two servers: of eight equal saves one wins", won == 1, std::to_string(won.load()));
    other.remove("", [] {
      files::store().chat_remove("two");
      return std::vector<std::string>{"two"};
    });
    q.query = "page=p&rev=5";
    check("two servers: deleted on the other one", save(hub, 6, "late") == 410 &&
                                                       code([&](HttpResponse& r) { hub.api(q, r); }) == 410);
  }
  {  // a remote session's streams end, and go on where they stopped
    hub.remote_time = 400ms;
    const std::string away = "X-Test-Remote: 1\r\n";
    Client e(port, "GET", "/v1/chats/live?page=far", "", away);
    check("remote: the events end after a while", !e.until("\x01") && has(e.out, "hello"), e.out);
    auto lap = run("r", "laptop");
    lap->until("w1 ");
    Client w(port, "GET", "/v1/chats/r/turn", "", away);
    check("remote: an answer's stream ends too", !w.until(": end") && has(w.out, "w1 "), w.out);
    const size_t at = w.out.size() - w.out.find(": turn");
    Client next(port, "GET", "/v1/chats/r/turn?at=" + std::to_string(at));
    check("remote: and goes on where it stopped", next.until(": end"), next.out);
    lap->until(": end");
    const std::string whole = lap->out.substr(lap->out.find(": turn"));
    check("remote: nothing missing or twice",
          w.out.substr(w.out.find(": turn")) + next.out.substr(next.out.find("\r\n\r\n") + 4) == whole);
  }
  check("the model's refusal passes with its status", has(run("f", "laptop", "bad")->all(), "400"));
  check("a crash in the answer ends only that answer", has(run("g", "laptop", "throw")->all(), "500"));
  check("bad ids refused", has(ask("GET", "/v1/chats/live?page=..%2f"), "400") && has(ask("POST",
      "/v1/chats/a.b/claim?page=x"), "400"));
  check("still alive", has(ask("GET", "/v1/chats/b"), "200 OK"));
  printf(fails ? "test_live_chats: %d failed\n" : "test_live_chats: all passed\n", fails);
  fflush(stdout);
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
  return fails ? 1 : 0;
}
