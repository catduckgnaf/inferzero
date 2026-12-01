// The hang marker's probe decision (src/gpu_fail.h probe_allowed / probe_clears, #114), host only: which markers a
// probe may clear (a hang or a lost device on a discrete card under Linux, the card named), and that a failed probe
// never clears; and the marker's bytes= line, written in a temporary data folder. The probe itself needs a discrete
// card under Linux (zero/clrt.h hang_probe): proven by a user's run.
// Build: .\build.ps1 tests\test_hang_probe.cpp   Run: .\bin\test_hang_probe.exe   (prints ALL OK)
#include "../src/log.h"
#include "../src/gpu_fail.h"
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <string>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

int main() {
  using gpufail::probe_allowed;
  using gpufail::probe_clears;
  using M = std::map<std::string, std::string>;
  // metalchef1's case (#114): a lost device in decode_w8_sb on a B60 under Linux, the new marker's lines
  const M b60{{"kind", "lost"}, {"kernel", "decode_w8_sb"}, {"integrated", "0"}, {"pci", "0000:03:00.0"}};
  CHECK(probe_allowed(b60, true));
  CHECK(probe_clears(probe_allowed(b60, true), true));    // (the probe ran right: cleared)
  CHECK(!probe_clears(probe_allowed(b60, true), false));  // (it did not: refused, code 3)
  // a hang too
  M hang = b60;
  hang["kind"] = "hang";
  CHECK(probe_allowed(hang, true));
  // Windows: as before, refused (the user: Windows stays as it is)
  CHECK(!probe_allowed(b60, false));
  CHECK(!probe_clears(probe_allowed(b60, false), true));
  // an iGPU (the laptop's 125H, the 140T): a restart, whatever the probe would say (a hung iGPU can freeze the screen)
  M igpu = b60;
  igpu["integrated"] = "1";
  CHECK(!probe_allowed(igpu, true));
  CHECK(!probe_clears(probe_allowed(igpu, true), true));
  // the kind not known ("?": GPU 0's not read before the fault): refused
  M unknown = b60;
  unknown["integrated"] = "?";
  CHECK(!probe_allowed(unknown, true));
  // an older marker, without integrated= or pci=: refused as before
  CHECK(!probe_allowed(M{{"kind", "lost"}, {"kernel", "decode_w8_sb"}}, true));
  M nopci = b60;
  nopci.erase("pci");
  CHECK(!probe_allowed(nopci, true));
  M emptypci = b60;
  emptypci["pci"] = "";
  CHECK(!probe_allowed(emptypci, true));
  // another kind of failure ("error", code 5) writes no marker; were one there, it is not probed
  M other = b60;
  other["kind"] = "error";
  CHECK(!probe_allowed(other, true));

  // the marker's bytes= (Engine::run stores each launch's bytes, 0 when unknown): written when known, absent when 0.
  // In a data folder of its own (ARC_DATA_DIR, set before the first app_dir call), never the user's marker
  namespace fs = std::filesystem;
  const fs::path dir = fs::temp_directory_path() / ("iz-test-hang-" + std::to_string(plat::process_id()));
  fs::create_directories(dir);
#ifdef _WIN32
  _putenv_s("ARC_DATA_DIR", dir.string().c_str());
#else
  setenv("ARC_DATA_DIR", dir.string().c_str(), 1);
#endif
  CHECK(fs::path(gpufail::marker_path()).parent_path() == dir);
  M kv;
  gpufail::last_bytes.store(62691328);
  CHECK(gpufail::write_marker(gpufail::Hang, "gemm_up"));
  CHECK(gpufail::read_marker(kv) && kv["bytes"] == "62691328" && kv["kernel"] == "gemm_up");
  kv.clear();
  gpufail::last_bytes.store(0);  // (a launch whose bytes are not known: no stale figure)
  CHECK(gpufail::write_marker(gpufail::Lost, "attn_decode"));
  CHECK(gpufail::read_marker(kv) && !kv.count("bytes") && kv["kind"] == "lost");
  std::error_code ec;
  fs::remove_all(dir, ec);
  if (fails) { printf("%d failed\n", fails); return 1; }
  printf("ALL OK\n");
  return 0;
}
