// CPU-only check of the HTTP server (src/http.h) against malformed requests: each must get its 400 / 413 (or a
// closed connection) and the server must keep answering afterwards. usage: test_http [port] (default 8093)
#include "../src/http.h"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <string>
#include <thread>

static std::string exchange(int port, const std::string& req) {
  plat::socket_t s = plat::sock_open(AF_INET, SOCK_STREAM, IPPROTO_TCP);
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons((uint16_t)port);
  inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
  if (!plat::sock_connect(s, (sockaddr*)&a, sizeof a)) { plat::sock_close(s); return "<no connection>"; }
  plat::sock_recv_timeout(s, 5000);
  plat::sock_send(s, req.data(), (int)req.size());
  plat::sock_shutdown_send(s);
  std::string out;
  char buf[4096];
  int n;
  while ((n = plat::sock_recv(s, buf, sizeof buf)) > 0) out.append(buf, n);
  plat::sock_close(s);
  return out;
}

// a client that reads nothing for 2 s: the handler must not wait for it, and it gets every byte once it reads
static std::atomic<int> stalled_ms{-1};
static bool stalled_client(int port) {
  plat::socket_t s = plat::sock_open(AF_INET, SOCK_STREAM, IPPROTO_TCP);
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons((uint16_t)port);
  inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
  if (!plat::sock_connect(s, (sockaddr*)&a, sizeof a)) { plat::sock_close(s); return false; }
  plat::sock_recv_timeout(s, 5000);
  const std::string req = "GET /stalled HTTP/1.1\r\n\r\n";
  plat::sock_send(s, req.data(), (int)req.size());
  std::this_thread::sleep_for(std::chrono::seconds(2));
  const int ms = stalled_ms;  // (-1: the handler still waits)
  std::string out, buf(1 << 16, '\0');
  int n;
  while ((n = plat::sock_recv(s, buf.data(), (int)buf.size())) > 0) out.append(buf.data(), n);
  plat::sock_close(s);
  const size_t head = out.find("\r\n\r\n") + 4, want = 512 * (65536 + 8) + 14;
  printf("a client that reads nothing        handler %d ms, %zu of %zu bytes\n", ms, out.size() - head, want);
  return ms >= 0 && ms < 1500 && out.size() - head == want;
}

int main(int argc, char** argv) {
  const int port = argc > 1 ? atoi(argv[1]) : 8093;
  HttpServer srv;
  srv.handler = [](const HttpRequest& rq, HttpResponse& rs) {
    if (rq.path == "/throw") throw 42;  // (not a std::exception)
    if (rq.path == "/stalled") {  // (32 MB of events, far more than the socket's buffers hold)
      const auto t0 = std::chrono::steady_clock::now();
      rs.sse_begin(true);
      for (int i = 0; i < 512; ++i) rs.sse_event(std::string(65536, 'x'));
      stalled_ms = (int)std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
      rs.sse_event("[DONE]");
      return rs.sse_end();
    }
    rs.send(200, "text/plain", "ok:" + std::to_string(rq.body.size()));
  };
  if (!srv.listen("127.0.0.1", port)) { fprintf(stderr, "cannot listen on %d\n", port); return 1; }
  std::thread([&] { srv.run(); }).detach();

  struct Case { const char* name; std::string req, expect; };
  const std::string big = std::to_string((size_t)1 << 40);
  const Case cases[] = {
      {"plain POST", "POST /x HTTP/1.1\r\nContent-Length: 3\r\n\r\nabc", "200 OK"},
      {"Content-Length abc", "POST /x HTTP/1.1\r\nContent-Length: abc\r\n\r\n", "400"},
      {"Content-Length -1", "POST /x HTTP/1.1\r\nContent-Length: -1\r\n\r\n", "400"},
      {"Content-Length overflow", "POST /x HTTP/1.1\r\nContent-Length: 99999999999999999999999\r\n\r\n", "400"},
      {"Content-Length 1 TB", "POST /x HTTP/1.1\r\nContent-Length: " + big + "\r\n\r\n", "413"},
      {"chunked", "POST /x HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n3\r\nabc\r\n2;ext=1\r\nde\r\n0\r\n\r\n", "ok:5"},
      {"chunked with a trailer", "POST /x HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n3\r\nabc\r\n0\r\nX-T: 1\r\n\r\n", "ok:3"},
      {"chunk size line of 5000 bytes", "POST /x HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n" + std::string(5000, '1'), "400"},
      {"chunk size zz","POST /x HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\nzz\r\nabc\r\n0\r\n\r\n", "400"},
      {"chunk 1 TB", "POST /x HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n10000000000\r\n", "413"},
      {"chunked and a length (smuggling)", "POST /x HTTP/1.1\r\nTransfer-Encoding: chunked\r\nContent-Length: 3\r\n\r\n3\r\nabc\r\n0\r\n\r\n", "400"},
      {"two different lengths", "POST /x HTTP/1.1\r\nContent-Length: 3\r\nContent-Length: 5\r\n\r\nabcde", "400"},
      {"the same length twice", "POST /x HTTP/1.1\r\nContent-Length: 3\r\nContent-Length: 3\r\n\r\nabc", "ok:3"},
      {"request line without spaces", "GARBAGE\r\n\r\n", "400"},
      {"handler throws a non-exception", "GET /throw HTTP/1.1\r\n\r\n", ""},
      {"Origin of a local page", "GET /x HTTP/1.1\r\nOrigin: http://localhost:3000\r\n\r\n", "200 OK"},
      {"Host 127.0.0.1 with its own Origin", "GET /x HTTP/1.1\r\nHost: 127.0.0.1:8093\r\nOrigin: http://127.0.0.1:8093\r\n\r\n", "200 OK"},
      {"Host localhost", "GET /x HTTP/1.1\r\nHost: localhost:8093\r\n\r\n", "200 OK"},
      {"Host [::1]", "GET /x HTTP/1.1\r\nHost: [::1]:8093\r\n\r\n", "200 OK"},
      // (DNS rebinding: another site's name resolving to 127.0.0.1, sent as Host and Origin, on a loopback server)
      {"rebinding: Origin = Host of another name", "GET /x HTTP/1.1\r\nHost: evil.example:8093\r\nOrigin: http://evil.example:8093\r\n\r\n", "403"},
      {"Host of another machine on a loopback server", "GET /x HTTP/1.1\r\nHost: 192.168.1.5:8090\r\nOrigin: http://192.168.1.5:8090\r\n\r\n", "403"},
      {"Origin of another site", "GET /x HTTP/1.1\r\nOrigin: https://evil.example\r\n\r\n", "403"},
      {"Origin != Host", "GET /x HTTP/1.1\r\nHost: 127.0.0.1:8093\r\nOrigin: http://127.0.0.2:8093\r\n\r\n", "403"},
      // (a name that only starts like this machine's address: another site's, whose DNS can point here)
      {"rebinding: a name starting with 127.0.0.1.", "GET /x HTTP/1.1\r\nHost: 127.0.0.1.evil.example:8093\r\nOrigin: http://127.0.0.1.evil.example:8093\r\n\r\n", "403"},
      {"Host 127.5.6.7 (all of 127/8 is this machine)", "GET /x HTTP/1.1\r\nHost: 127.5.6.7:8093\r\n\r\n", "200 OK"},
      {"Host 127.0.0.256 (no address)", "GET /x HTTP/1.1\r\nHost: 127.0.0.256:8093\r\n\r\n", "403"},
      {"still alive", "GET /x HTTP/1.1\r\n\r\n", "200 OK"},
  };
  int fails = 0;
  for (const Case& c : cases) {
    const std::string r = exchange(port, c.req);
    const bool ok = c.expect.empty() ? r.find("200 OK") == std::string::npos : r.find(c.expect) != std::string::npos;
    printf("%-34s %s\n", c.name, ok ? "ok" : ("FAIL: " + r.substr(0, 60)).c_str());
    fails += !ok;
  }
  fails += !stalled_client(port);
  printf(fails ? "test_http: %d failed\n" : "test_http: all passed\n", fails);
  return fails ? 1 : 0;
}
