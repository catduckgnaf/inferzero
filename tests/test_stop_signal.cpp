// A stop (src/stop_signal.h) against a child process of this program: what runs before the end, how long it may take,
// a second stop, and the exit status. Linux: SIGTERM and SIGINT. Windows: the launcher's event and its exit code,
// Ctrl+Break.
//   build:  .\build.ps1 tests\test_stop_signal.cpp   |   ./build.sh test_stop_signal      run: no arguments
#include <chrono>
#include <cstdio>
#include <string>
#include <thread>

#include "../src/stop_signal.h"
#ifndef _WIN32
#include <sys/wait.h>
#endif

using clk = std::chrono::steady_clock;
static int fails = 0;
static void check(bool ok, const char* what, const std::string& got) {
  printf("%s %s: %s\n", ok ? "ok  " : "FAIL", what, got.c_str());
  fails += !ok;
}
static void nap_ms(int ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); }

// the child: says it is ready, waits to be stopped
static int child(const std::string& mode, const char* mark) {
  stopsig::start();
  static const std::function<bool()> f = [=] {
    if (mode == "throw") throw std::runtime_error("no space");
    nap_ms(mode == "hang" ? 60000 : mode == "slow" ? 2500 : 200);
    if (FILE* o = fopen(mark, "wb")) fclose(o);
    return mode != "lost";
  };
  if (mode != "none") stopsig::last = &f;
  printf("ready\n");
  fflush(stdout);
  nap_ms(30000);
  return 99;
}

struct Run {
  int status = -1;  // (Linux: the signal that ended it, or 1000 + the exit code; Windows: the exit code)
  double s = 0;
  bool saved = false;
};
static std::string say(const Run& r) {
  char b[96];
  snprintf(b, sizeof b, "status %d after %.1f s, %s", r.status, r.s, r.saved ? "saved" : "not saved");
  return b;
}

// starts a child, stops it, and again after each of `more` ms
static Run stop(const char* self, const std::string& mode, int sig, std::initializer_list<int> more = {}) {
  const std::string mark = std::string(self) + "." + mode + ".mark";
  remove(mark.c_str());
  Run r;
#ifdef _WIN32
  SECURITY_ATTRIBUTES sa{sizeof sa, nullptr, TRUE};
  HANDLE rd, wr;
  CreatePipe(&rd, &wr, &sa, 0);
  STARTUPINFOA si{};
  si.cb = sizeof si;
  si.dwFlags = STARTF_USESTDHANDLES;
  si.hStdOutput = wr;
  si.hStdError = GetStdHandle(STD_ERROR_HANDLE);
  PROCESS_INFORMATION pi{};
  std::string cmd = "\"" + std::string(self) + "\" child " + mode + " \"" + mark + "\"";
  if (!CreateProcessA(nullptr, cmd.data(), nullptr, nullptr, TRUE, CREATE_NEW_PROCESS_GROUP, nullptr, nullptr, &si,
                      &pi))
    return r;
  CloseHandle(wr);
  char c;
  DWORD n;
  ReadFile(rd, &c, 1, &n, nullptr);  // (ready)
  const std::string name = "Local\\inferzero-stop-" + std::to_string(pi.dwProcessId);
  const HANDLE ev = OpenEventA(EVENT_MODIFY_STATE, FALSE, name.c_str());
  const auto t0 = clk::now();
  auto send = [&] {
    if (sig) GenerateConsoleCtrlEvent(CTRL_BREAK_EVENT, pi.dwProcessId);
    else if (ev) SetEvent(ev);
  };
  send();
  for (int ms : more) nap_ms(ms), send();
  if (WaitForSingleObject(pi.hProcess, 20000) != WAIT_OBJECT_0) TerminateProcess(pi.hProcess, 98);
  WaitForSingleObject(pi.hProcess, INFINITE);
  DWORD code = 0;
  GetExitCodeProcess(pi.hProcess, &code);
  r.status = (int)code;
#else
  int fd[2];
  if (pipe(fd)) return r;
  const pid_t p = fork();
  if (p == 0) {
    dup2(fd[1], 1);
    execl(self, self, "child", mode.c_str(), mark.c_str(), (char*)nullptr);
    _exit(97);
  }
  close(fd[1]);
  char c;
  if (read(fd[0], &c, 1) != 1) return r;  // (ready)
  const auto t0 = clk::now();
  kill(p, sig);
  for (int ms : more) nap_ms(ms), kill(p, sig);
  int st = 0;
  waitpid(p, &st, 0);
  close(fd[0]);
  r.status = WIFSIGNALED(st) ? WTERMSIG(st) : 1000 + WEXITSTATUS(st);
#endif
  r.s = std::chrono::duration<double>(clk::now() - t0).count();
  if (FILE* o = fopen(mark.c_str(), "rb")) fclose(o), r.saved = true;
  remove(mark.c_str());
  return r;
}

int main(int argc, char** argv) {
  if (argc == 4 && std::string(argv[1]) == "child") return child(argv[2], argv[3]);
#ifdef _WIN32
  char path[MAX_PATH];
  GetModuleFileNameA(nullptr, path, MAX_PATH);
  const char* self = path;
  const int sig = 0, good = 0, bad = stopsig::kNotSaved;
#else
  const char* self = argv[0];
  const int sig = SIGTERM, good = SIGTERM, bad = SIGTERM;
#endif
  Run r = stop(self, "ok", sig);
  check(r.saved && r.status == good && r.s < 2, "a stop saves first", say(r));
  r = stop(self, "slow", sig);
  check(r.saved && r.status == good && r.s > 2 && r.s < 5, "a slow save is waited for", say(r));
  r = stop(self, "none", sig);
  check(!r.saved && r.status == good && r.s < 1, "nothing to save: ends at once", say(r));
  r = stop(self, "lost", sig);
  check(r.status == bad && r.s < 2, "a chat that was lost", say(r));
  r = stop(self, "throw", sig);
  check(!r.saved && r.status == bad && r.s < 2, "a save that throws", say(r));
  r = stop(self, "hang", sig);
  check(!r.saved && r.status == bad && r.s > 7.5 && r.s < 9.5, "a save that hangs ends in time", say(r));
#ifdef _WIN32
  if (!GetConsoleWindow() && !GetConsoleCP()) {
    printf("no console: Ctrl+Break not tested; %d failed\n", fails);
    return fails != 0;
  }
  const int key = 1, key_end = (int)STATUS_CONTROL_C_EXIT;
#else
  const int key = SIGINT, key_end = SIGINT;
#endif
  r = stop(self, "ok", key);
  check(r.saved && r.status == key_end, "Ctrl+C", say(r));
  r = stop(self, "slow", key, {100});
  check(r.saved && r.status == key_end && r.s > 2, "the same stop twice (a launcher passes it on)", say(r));
  r = stop(self, "hang", key, {1500});
  check(!r.saved && r.status == key_end && r.s < 2.5, "a second stop ends it at once", say(r));
  printf(fails ? "%d FAILED\n" : "ALL OK\n", fails);
  return fails ? 1 : 0;
}
