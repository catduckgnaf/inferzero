// The GPU failsafe (docs/gpu-failsafe.md, 2026-11-23, after a hung kernel froze the development laptop's screen
// twice): the one way out after a GPU fault, and the hang marker that keeps one hang to one.
//
// - gpu_fatal(kind, detail): one error line (the kind, the detail, the last kernel launched, the program), the marker
//   for a hang or a lost device, then _Exit with the kind's code: 3 a hang (a wait past ARC_GPU_WAIT_S), 4 a lost
//   device, 5 another Level Zero failure mid-work (1 stays an error as before). No GPU call after the fault: the
//   driver's cleanup can hang, so no exit(), no destructors, no diagnostics that ask the GPU.
// - The marker, %USERPROFILE%\.inferzero\gpu_hang.txt (~/.inferzero on Linux; the data folder, ARC_DATA_DIR when
//   set): key=value lines with this boot's id. Every program on clrt.h checks it before it starts the GPU and
//   refuses with code 3 while it is from this boot; a marker from an older boot is deleted. runz --clear-hang deletes
//   it, ARC_IGNORE_HANG=1 runs anyway. A marker that cannot be read is ignored with a warning, never taken for a hang.
#pragma once
#include "platform.h"
#include "stop_signal.h"
#include "app_dir.h"
#include <atomic>
#include <chrono>
#include <thread>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <map>
#include <string>
#ifndef _WIN32
#include <unistd.h>
#endif

namespace gpufail {
enum Kind { Hang = 3, Lost = 4, Other = 5 };
inline const char* kind_name(Kind k) { return k == Hang ? "hang" : k == Lost ? "lost" : "error"; }

// the name of the last kernel launched in this process (any thread, any GPU: one store a launch, no copy; cleared
// when that kernel is released, so it never points at a freed name)
inline std::atomic<const char*> last_kernel{nullptr};

inline std::filesystem::path marker_path() { return app_dir() / "gpu_hang.txt"; }
inline std::string marker_path_text() { return plat::path_utf8(marker_path()); }

// this program's file name (for the marker and the messages; no GPU)
inline std::string program() {
  std::string p;
#ifdef _WIN32
  char b[MAX_PATH];
  const DWORD n = GetModuleFileNameA(nullptr, b, MAX_PATH);
  if (n > 0 && n < MAX_PATH) p.assign(b, n);
#else
  char b[4096];
  const ssize_t n = readlink("/proc/self/exe", b, sizeof b - 1);
  if (n > 0) p.assign(b, (size_t)n);
#endif
  const size_t s = p.find_last_of("/\\");
  if (s != std::string::npos) p = p.substr(s + 1);
  if (p.size() > 4 && (p.compare(p.size() - 4, 4, ".exe") == 0 || p.compare(p.size() - 4, 4, ".EXE") == 0)) p.resize(p.size() - 4);
  return p.empty() ? "inferzero" : p;
}

// this boot's id: Linux's boot_id; on Windows the boot time in seconds since 1970 (now minus the time since boot),
// the same boot within 2 minutes
inline std::string boot_id() {
#ifdef _WIN32
  return std::to_string((long long)std::time(nullptr) - (long long)(GetTickCount64() / 1000));
#else
  std::ifstream f("/proc/sys/kernel/random/boot_id");
  std::string s;
  std::getline(f, s);
  return s;
#endif
}
inline bool same_boot(const std::string& a, const std::string& b) {
  if (a.empty() || b.empty()) return false;
#ifdef _WIN32
  char* e1 = nullptr;
  char* e2 = nullptr;
  const long long x = strtoll(a.c_str(), &e1, 10), y = strtoll(b.c_str(), &e2, 10);
  if (*e1 || *e2) return false;
  return (x > y ? x - y : y - x) <= 120;
#else
  return a == b;
#endif
}

// the marker's time= (YYYY-MM-DDTHH:MM:SSZ) in seconds since 1970; -1 if it is not one
inline long long parse_utc(const std::string& s) {
  std::tm t{};
  if (sscanf(s.c_str(), "%4d-%2d-%2dT%2d:%2d:%2dZ", &t.tm_year, &t.tm_mon, &t.tm_mday, &t.tm_hour, &t.tm_min, &t.tm_sec) != 6)
    return -1;
  t.tm_year -= 1900;
  t.tm_mon -= 1;
#ifdef _WIN32
  return (long long)_mkgmtime(&t);
#else
  return (long long)timegm(&t);
#endif
}
// (a marker older than this counts as stale: Windows' Fast Startup keeps the time since boot over a "Shut down",
//  so only a Restart would clear the marker otherwise)
constexpr long long kStaleS = 12 * 3600;

inline std::string utc_now() {
  std::tm t{};
  if (!plat::utc_time(std::time(nullptr), t)) return "";
  char b[32];
  strftime(b, sizeof b, "%Y-%m-%dT%H:%M:%SZ", &t);
  return b;
}

// the GPU's name, set when the device is opened (for the marker; never asked of the GPU after a fault)
inline char gpu_name[256] = "";

// (#114, 2026-11-30: the marker says what ran, so a rare hang can be read from it alone. What the launch path already
//  knows, stored as it goes: the layer and its rows (one store a layer, Engine::run_layer), the launch's bytes when its
//  code set them (Engine::run). The grid, the local size and the GPU's PCI address and kind come from launch_detail,
//  set by the runtime (zero/clrt.h), which reads what it kept of the last launch: no GPU call)
inline std::atomic<int> last_layer{-1}, last_rows{0};
inline std::atomic<uint64_t> last_bytes{0};
// (the marker's queued= lines, 2026-12-22: the kernels appended to a GPU's list since its last host sync that
//  finished, the newest kQueued of them with the layer and rows queued then (zero/clrt.h Dev::qk, one note a launch).
//  kernel= names only the last, and a fault shows at a later wait. A copy of each name: a released kernel leaves no
//  dangling pointer)
constexpr int kQueued = 64;
struct Queued {
  char name[40];
  int layer, rows;
};
inline void queued_note(Queued& q, const std::string& name) {
  const size_t n = name.size() < sizeof q.name - 1 ? name.size() : sizeof q.name - 1;
  memcpy(q.name, name.data(), n);
  q.name[n] = 0;
  q.layer = last_layer.load(std::memory_order_relaxed), q.rows = last_rows.load(std::memory_order_relaxed);
}
// "queued=N\nqueued_kernels=a@layer/rows,b@...": n notes in all (since the sync), the ring's newest, oldest first
inline std::string queued_lines(const Queued* qk, uint32_t n) {
  const uint32_t m = n < (uint32_t)kQueued ? n : (uint32_t)kQueued;
  std::string r = "queued=" + std::to_string(n) + "\nqueued_kernels=";
  for (uint32_t i = n - m; i < n; ++i) {
    const Queued& q = qk[i % kQueued];
    char e[96];
    snprintf(e, sizeof e, "%s%.39s@%d/%d", i > n - m ? "," : "", q.name, q.layer, q.rows);
    r += e;
  }
  return r;
}
inline std::string (*launch_detail)() = nullptr;  // ("grid=...\nlocal=...\npci=...\nintegrated=0|1" lines, or "")
inline const std::chrono::steady_clock::time_point started = std::chrono::steady_clock::now();

// the marker written atomically (a temporary file, then a rename); false when it could not be written
inline bool write_marker(Kind k, const char* kernel, const char* extra = nullptr) {
  const std::filesystem::path p = marker_path();
  std::filesystem::path tmp = p;
  tmp += ".";
  tmp += std::to_string(plat::process_id()) + ".tmp";
  FILE* f = plat::fopen_path(tmp, "wb");
  if (!f) return false;
  fprintf(f, "time=%s\nprogram=%s\nkernel=%s\nkind=%s\ngpu=%s\nboot=%s\n", utc_now().c_str(), program().c_str(),
          kernel && *kernel ? kernel : "(none)", kind_name(k), gpu_name, boot_id().c_str());
  if (*zlog::default_log_path()) fprintf(f, "log=%s\n", zlog::default_log_path());  // (the server's log of that run)
  // (the last launch queued: its grid and local size, the last layer queued and its rows (-1: none yet), its bytes
  //  when known, the GPU's PCI address and kind, the seconds since the process started. Queued, not running: the
  //  launches are asynchronous, so the kernel that hung may be an earlier one of the same pass)
  if (launch_detail) {
    const std::string d = launch_detail();
    if (!d.empty()) fprintf(f, "%s\n", d.c_str());
  }
  fprintf(f, "layer=%d\nrows=%d\n", last_layer.load(), last_rows.load());
  if (const uint64_t b = last_bytes.load()) fprintf(f, "bytes=%llu\n", (unsigned long long)b);
  fprintf(f, "elapsed_s=%.1f\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count());
  if (extra) fprintf(f, "%s\n", extra);
  const bool ok = fclose(f) == 0;
  if (!ok || !plat::replace_file(tmp, p)) {
    plat::remove_file(tmp);
    return false;
  }
  return true;
}

// the marker's lines; false when there is none or it cannot be read
inline bool read_marker(std::map<std::string, std::string>& kv) {
  std::ifstream f(marker_path(), std::ios::binary);
  if (!f) return false;
  std::string line;
  while (std::getline(f, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    const size_t e = line.find('=');
    if (e != std::string::npos) kv[line.substr(0, e)] = line.substr(e + 1);
  }
  return true;
}

// deletes the marker; true when there was one
inline bool clear_marker() {
  std::ifstream f(marker_path());
  if (!f) return false;
  f.close();
  plat::remove_file(marker_path());
  return true;
}

// a marker that check_marker would refuse on (this boot, under 12 hours old, ARC_IGNORE_HANG not set): the server's
// log is then not rotated, so the run the marker names is kept (src/server_log.h; a refused start under systemd's
// restarts rotated it out after 10 tries)
inline bool marker_live() {
  std::map<std::string, std::string> kv;
  if (!read_marker(kv) || !kv.count("boot") || !kv.count("kind") || !same_boot(kv["boot"], boot_id())) return false;
  const char* ign = getenv("ARC_IGNORE_HANG");
  if (ign && atoi(ign) != 0) return false;
  const long long at = parse_utc(kv["time"]);
  return !(at > 0 && (long long)std::time(nullptr) - at > kStaleS);
}
// (#114, the user 2026-11-30, "probe and clear": a discrete card under Linux whose hang or lost device the driver
//  recovered (xe's engine reset: metalchef1's B60 ran llama.cpp minutes later while the marker asked for a restart)
//  may be tested instead of refused. Pure: the marker's lines and the OS in, whether a probe may decide. Only a marker
//  that names the card (pci=) and says it is discrete (integrated=0): an iGPU keeps requiring a restart (a hung iGPU
//  can freeze the screen), Windows stays as it is, and an older marker without those lines is refused as before)
inline bool probe_allowed(const std::map<std::string, std::string>& kv, bool linux_os) {
  auto get = [&](const char* k) { auto it = kv.find(k); return it == kv.end() ? std::string() : it->second; };
  const std::string kind = get("kind");
  return linux_os && (kind == "hang" || kind == "lost") && get("integrated") == "0" && !get("pci").empty();
}
// the start's verdict after a probe (pure): cleared only where a probe was allowed and passed
inline bool probe_clears(bool allowed, bool probe_ok) { return allowed && probe_ok; }
// (the marker's card is not among this process's GPUs: hidden by ZE_AFFINITY_MASK, so this process cannot touch it and
//  goes on with its own; an A770's marker refused the B580 beside it, 2026-12-24. Without a mask the card is gone from
//  the computer after its fault: refused as before)
inline bool marker_elsewhere(bool card_found, const char* mask) { return !card_found && mask && *mask; }
constexpr bool kLinux =
#ifdef _WIN32
    false;
#else
    true;
#endif
// a marker the runtime is to probe before refusing (check_marker sets it; zero/clrt.h's ze_start runs the probe on
// the card pci= names and then calls probe_done)
inline std::map<std::string, std::string> pending_probe;
// (#252, MaineTim: the server's log file, left closed while the marker was live (src/server_log.h open_default), opened
//  once probe_done clears it; returns where the earlier run's log was kept, empty if none. Unset in the other programs)
inline std::string (*on_marker_cleared)() = nullptr;
// after the probe: clear the marker with one warning line, or refuse as check_marker would have (code 3)
// (why: what became of the test, said when it refuses)
inline void probe_done(bool ok, const char* why = "did not run correctly") {
  std::map<std::string, std::string>& kv = pending_probe;
  if (probe_clears(probe_allowed(kv, kLinux), ok)) {
    plat::remove_file(marker_path());
    const std::string kept = on_marker_cleared ? on_marker_cleared() : std::string();
    LOG_WRN("inferzero: the GPU (%s) was reset by the driver after %s in %s at %s; a test fill and copy on it ran correctly, "
            "so the marker was cleared\n", kv["pci"].c_str(), kv["kind"] == "lost" ? "a lost device" : "a hang",
            kv["kernel"].c_str(), kv["time"].c_str());
    if (!kept.empty()) LOG_WRN("inferzero: the log of the run before is kept as %s\n", kept.c_str());
    kv.clear();
    return;
  }
  LOG_ERR("inferzero: a GPU %s at %s in %s (%s), and a test on that GPU (%s) %s: restart the computer before "
          "using the GPU again (or delete %s, run runz --clear-hang, or set ARC_IGNORE_HANG=1)\n",
          kv["kind"].c_str(), kv["time"].c_str(), kv["kernel"].c_str(), kv["program"].c_str(), kv["pci"].c_str(), why,
          marker_path_text().c_str());
  if (!kv["log"].empty()) LOG_ERR("inferzero: the log of that run: %s\n", kv["log"].c_str());
  fflush(stderr);
  _Exit(Hang);
}
// the marker names a card this process does not see (marker_elsewhere): a warning, and the marker stays for that card
inline void probe_skipped() {
  std::map<std::string, std::string>& kv = pending_probe;
  LOG_WRN("inferzero: the GPU %s is not one of this process's (ZE_AFFINITY_MASK): going on without it; "
          "its marker stays\n",
          kv["pci"].c_str());
  const std::string kept = on_marker_cleared ? on_marker_cleared() : std::string();
  if (!kept.empty()) LOG_WRN("inferzero: the log of the run before is kept as %s\n", kept.c_str());
  kv.clear();
}
// Before a program starts the GPU: a marker from this boot ends it with code 3 (ARC_IGNORE_HANG=1: a warning only),
// but one a probe may decide (probe_allowed: pending_probe set, the runtime probes the card next); one from an older
// boot is deleted with an info line; one that cannot be read is ignored with a warning
inline void check_marker() {
  std::map<std::string, std::string> kv;
  if (!read_marker(kv)) return;
  const std::string path = marker_path_text();
  if (!kv.count("boot") || !kv.count("kind")) {
    LOG_WRN("inferzero: %s cannot be read as a GPU hang marker: ignored (delete it to drop this warning)\n", path.c_str());
    return;
  }
  if (!same_boot(kv["boot"], boot_id())) {
    plat::remove_file(path.c_str());
    LOG_INF("inferzero: a GPU %s marker from an earlier start of the computer (%s, %s in %s) deleted\n", kv["kind"].c_str(),
            kv["time"].c_str(), kv["kernel"].c_str(), kv["program"].c_str());
    return;
  }
  const long long at = parse_utc(kv["time"]);
  if (at > 0 && (long long)std::time(nullptr) - at > kStaleS) {
    plat::remove_file(path.c_str());
    LOG_INF("inferzero: a GPU %s marker more than 12 hours old (%s, %s in %s) deleted\n", kv["kind"].c_str(),
            kv["time"].c_str(), kv["kernel"].c_str(), kv["program"].c_str());
    return;
  }
  std::string when = kv["time"];
  if (when.size() >= 16) when = when.substr(11, 5) + " UTC";
  const char* ign = getenv("ARC_IGNORE_HANG");
  if (ign && atoi(ign) != 0) {
    LOG_WRN("inferzero: a GPU %s at %s in %s (%s) since this computer started; ARC_IGNORE_HANG is set: running anyway\n",
            kv["kind"].c_str(), when.c_str(), kv["kernel"].c_str(), kv["program"].c_str());
    return;
  }
  if (probe_allowed(kv, kLinux)) {  // (a discrete card under Linux: tested on it before anything else, probe_done)
    LOG_WRN("inferzero: a GPU %s at %s in %s (%s) on %s since this computer started: testing that GPU before refusing\n",
            kv["kind"].c_str(), when.c_str(), kv["kernel"].c_str(), kv["program"].c_str(), kv["pci"].c_str());
    pending_probe = kv;
    return;
  }
  LOG_ERR("inferzero: a GPU %s at %s in %s (%s): restart the computer (Restart, not Shut down) before using the GPU again (or delete %s, run "
          "runz --clear-hang, or set ARC_IGNORE_HANG=1)\n",
          kv["kind"].c_str(), when.c_str(), kv["kernel"].c_str(), kv["program"].c_str(), path.c_str());
  if (!kv["log"].empty()) LOG_ERR("inferzero: the log of that run: %s\n", kv["log"].c_str());
  fflush(stderr);
  _Exit(Hang);
}

// (Linux, after a hang or a lost device: the kernel's last lines into the log, best effort. The xe / i915 driver's
//  "job timedout" or "GT reset" tell a timeout from a fault. Not where the journal or dmesg are not permitted: then
//  nothing, quietly. A child process, no GPU call)
inline void kernel_lines() {
#ifndef _WIN32
  const stopsig::Unblocked let_through;  // (timeout ends them with a SIGTERM)
  // (journalctl gives an unprivileged user nothing with exit code 0: dmesg then)
  FILE* p = popen("{ o=$(timeout 5 journalctl -k -n 30 --no-pager -q 2>/dev/null); if [ -n \"$o\" ]; then printf '%s\\n' \"$o\"; "
                  "else timeout 5 dmesg 2>/dev/null | tail -n 30; fi; } 2>/dev/null", "r");
  if (!p) return;
  char line[512];
  int n = 0;
  while (fgets(line, sizeof line, p)) {
    if (!n++) LOG_ERR("inferzero: the kernel's last lines (journalctl -k / dmesg):\n");
    zlog::raw("  %s", line);
  }
  pclose(p);
#endif
}

// The one way out after a GPU fault (see the top). detail: what was being waited for or done
[[noreturn]] inline void gpu_fatal(Kind k, const std::string& detail) {
  // (one thread does it: a split model's shards both lost reached here together and wrote one .tmp, so no marker or a
  //  garbled one; the others wait for its _Exit, audit 2026-11-23 M4)
  static std::atomic<bool> busy{false};
  if (busy.exchange(true)) {
    for (;;) std::this_thread::sleep_for(std::chrono::seconds(1));
  }
  const char* kn = last_kernel.load();
  const std::string prog = program();
  LOG_ERR("inferzero: GPU %s: %s (the last kernel launched: %s, in %s)\n", kind_name(k), detail.c_str(), kn ? kn : "none",
          prog.c_str());
  if (k == Hang || k == Lost) {
    if (write_marker(k, kn))
      LOG_ERR("inferzero: no GPU work starts again until the computer restarts (marker %s; runz --clear-hang deletes it)\n",
              marker_path_text().c_str());
    else
      LOG_ERR("inferzero: the hang marker %s could not be written\n", marker_path_text().c_str());
    kernel_lines();
  }
  fflush(stdout);
  fflush(stderr);
  if (FILE* f = zlog::cfg().dfile) fflush(f);  // (the server's log file: every line flushed already; once more)
  _Exit(k);
}
// the marker's log= line moved with the log it names (src/server_log.h's rotation at the next start)
inline void marker_log_moved(const std::filesystem::path& from, const std::filesystem::path& to) {
  std::map<std::string, std::string> kv;
  if (!read_marker(kv) || kv["log"] != plat::path_utf8(from)) return;
  std::ifstream in(marker_path(), std::ios::binary);
  std::string s, line;
  while (std::getline(in, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    s += (line.rfind("log=", 0) == 0 ? "log=" + plat::path_utf8(to) : line) + "\n";
  }
  in.close();
  const std::filesystem::path p = marker_path();
  std::filesystem::path tmp = p;
  tmp += ".";
  tmp += std::to_string(plat::process_id()) + ".tmp";
  if (FILE* f = plat::fopen_path(tmp, "wb")) {
    const bool ok = fwrite(s.data(), 1, s.size(), f) == s.size();
    if (fclose(f) == 0 && ok) plat::replace_file(tmp, p);
    else plat::remove_file(tmp);
  }
}

// A Level Zero result that ends the process: a lost device (code 4) or another failure (code 5)
[[noreturn]] inline void ze_exit(uint32_t r, const std::string& detail) {
  gpu_fatal(r == 0x70000001u ? Lost : Other, detail);
}

// ARC_GPU_FAULT_TEST=hang / lost (tests of this path without a real fault): the first GPU wait acts as if the limit
// passed, or as if the device was lost. 0: off, else the Kind
inline int fault_test() {
  static const int t = [] {
    const char* v = getenv("ARC_GPU_FAULT_TEST");
    if (!v) return 0;
    const std::string s = v;
    return s == "hang" ? (int)Hang : s == "lost" ? (int)Lost : 0;
  }();
  return t;
}
}  // namespace gpufail
