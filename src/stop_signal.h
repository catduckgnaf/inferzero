// A stop (SIGTERM, Ctrl+C's SIGINT) on Linux, received by a thread of our own.
//
// The graphics driver's compiler (IGC) puts handlers of its own on these signals while it compiles a kernel, for the
// whole process, and several compiles at once put them back in the wrong order. A server told to stop during its first
// start then ended with "IGC: Internal Compiler Error: Termination request sent to the program" and error -11, or went
// on running (1 of 14 tries, 2026-12-25). Here both signals are blocked in every thread, so no handler ever runs, and
// one thread waits for them (sigwait) and ends the process as the signal would. Programs the server starts get an empty
// mask (posix_spawnattr_setsigmask).
//
// Before the end the server saves the chat it holds (`last`; a stop lost it until 2026-12-26). That runs on a thread
// of its own and has kSaveS seconds: a GPU that hangs, a full or slow disk or a second stop never keeps the process.
// Windows has no SIGTERM: Ctrl+C and a closed console come to a handler, and zero-server.ps1 sets an event named after
// the process (kStopEvent) and reads from the exit code whether the chat was saved.
#pragma once
#include <atomic>
#include <chrono>
#include <csignal>
#include <functional>
#include <memory>
#include <thread>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <pthread.h>
#include <unistd.h>
#endif

namespace stopsig {

constexpr double kSaveS = 8;    // (docker stop kills after 10)
constexpr double kCloseS = 4;   // (Windows ends the process ~5 s after its console is closed, or at a shutdown)
constexpr double kRepeatS = 1;  // (a stop again sooner is the same one: Ctrl+C reaches a launcher and its server)

// what runs before a stop ends the process: false, something was lost. Null: nothing (the server sets it once it
// answers, so a stop during the load ends at once)
inline std::atomic<const std::function<bool()>*> last{nullptr};

// Runs `last` for up to `secs`; again() waits a moment and says whether to give up. False: not done, or not all saved
template <class F>
bool save_first(double secs, F&& again) {
  const std::function<bool()>* const f = last.load();
  if (!f) return true;
  struct State { std::atomic<bool> done{false}, ok{false}; };
  const auto st = std::make_shared<State>();
  try {
    std::thread([f, st] {
      try {
        st->ok = (*f)();
      } catch (const std::exception& e) {
        LOG_WRN("the stop: the chat was not saved: %s\n", e.what());
      } catch (...) {
      }
      st->done = true;
    }).detach();
  } catch (...) {
    return false;  // (no thread to be had)
  }
  const auto end = std::chrono::steady_clock::now() + std::chrono::duration<double>(secs);
  while (!st->done) {
    if (std::chrono::steady_clock::now() >= end) {
      LOG_WRN("the stop: the chat was not saved within %.0f s\n", secs);
      return false;
    }
    if (again()) return false;
  }
  return st->ok;
}

#ifdef _WIN32
constexpr int kNotSaved = 10;  // (the exit code of a stop by the event that lost a chat; scripts/zero-server.ps1)

inline void nap() { Sleep(20); }
inline BOOL WINAPI on_console(DWORD what) {
  static std::atomic<ULONGLONG> first{0};
  if (!last.load()) return FALSE;  // (the next handler: the default one ends the process, as before)
  if (what != CTRL_C_EVENT && what != CTRL_BREAK_EVENT) {  // (the process ends when this returns)
    save_first(kCloseS, [] { return nap(), false; });
    return FALSE;
  }
  ULONGLONG none = 0;
  const ULONGLONG now = GetTickCount64();
  if (!first.compare_exchange_strong(none, now)) return now - none < kRepeatS * 1000;
  try {  // (not here: the next Ctrl+C would wait for this one's handler)
    std::thread([] {
      save_first(kSaveS, [] { return nap(), false; });
      ExitProcess((UINT)STATUS_CONTROL_C_EXIT);  // (as the default handler)
    }).detach();
  } catch (...) {
    return FALSE;
  }
  return TRUE;
}
// First in main: a handler added later (an expert file being written, std::signal) is asked before this one
inline void start() {
  SetConsoleCtrlHandler(on_console, TRUE);
  const std::wstring name = L"Local\\inferzero-stop-" + std::to_wstring(GetCurrentProcessId());
  const HANDLE ev = CreateEventW(nullptr, TRUE, FALSE, name.c_str());  // (the user's own default security)
  if (!ev) return;
  if (GetLastError() == ERROR_ALREADY_EXISTS) {  // (somebody else's: not listened to)
    CloseHandle(ev);
    return;
  }
  try {
    std::thread([ev] {
      if (WaitForSingleObject(ev, INFINITE) != WAIT_OBJECT_0) return;
      const bool ok = save_first(kSaveS, [] { return nap(), false; });
      TerminateProcess(GetCurrentProcess(), ok ? 0 : kNotSaved);  // (as the launcher's Stop-Process did)
    }).detach();
  } catch (...) {
    CloseHandle(ev);
  }
}
#else

// asked before a signal ends the process: true, somebody else sees to it (a file being written, zero/expert_store.h)
inline std::atomic<bool (*)(int)> taken{nullptr};
inline bool on = false;  // (start() ran: set before any other thread exists)

// Ends the process as signal s does by default. As a container's first process, PID 1, a signal has no default action
// (#102): exit status 128 + s
[[noreturn]] inline void end(int s) {
  if (getpid() != 1) {
    std::signal(s, SIG_DFL);
    sigset_t one;
    sigemptyset(&one);
    sigaddset(&one, s);
    pthread_sigmask(SIG_UNBLOCK, &one, nullptr);
    std::raise(s);
  }
  _exit(128 + s);
}

// First in main, before any thread: they inherit the mask. A signal the process ignores (nohup's or a background
// shell's SIGINT) stays ignored
inline void start() {
  sigset_t set;
  sigemptyset(&set);
  bool any = false;
  for (int s : {SIGTERM, SIGINT}) {
    struct sigaction was{};
    if (sigaction(s, nullptr, &was) == 0 && was.sa_handler != SIG_IGN) sigaddset(&set, s), any = true;
  }
  if (!any || pthread_sigmask(SIG_BLOCK, &set, nullptr) != 0) return;
  try {
    std::thread([set] {
      for (int s = 0;;) {
        if (sigwait(&set, &s) != 0) continue;
        bool (*const f)(int) = taken.load();
        if (f && f(s)) continue;
        const auto t0 = std::chrono::steady_clock::now();
        save_first(kSaveS, [&] {  // (a second stop ends it at once)
          const timespec ms20{0, 20'000'000};
          return sigtimedwait(&set, nullptr, &ms20) > 0 &&
                 std::chrono::steady_clock::now() - t0 > std::chrono::duration<double>(kRepeatS);
        });
        end(s);
      }
    }).detach();
    on = true;
  } catch (...) {
    pthread_sigmask(SIG_UNBLOCK, &set, nullptr);  // (no thread to be had: the default action, as before)
  }
}

// both signals let through on this thread, for a popen (its child inherits the mask)
struct Unblocked {
  sigset_t was;
  Unblocked() {
    sigset_t set;
    sigemptyset(&set);
    sigaddset(&set, SIGTERM);
    sigaddset(&set, SIGINT);
    pthread_sigmask(SIG_UNBLOCK, &set, &was);
  }
  ~Unblocked() { pthread_sigmask(SIG_SETMASK, &was, nullptr); }
  Unblocked(const Unblocked&) = delete;
  Unblocked& operator=(const Unblocked&) = delete;
};
#endif

}  // namespace stopsig
