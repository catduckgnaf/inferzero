// A GPU's PCI Express link from sysfs (src/pcie_link.h), host only: the test box's two cards and iGPU rebuilt as
// folders in a temporary place, an AMD computer, a card without a bridge, a card at rest, and missing files.
// Build: .\build.ps1 tests\test_pcie_link.cpp   Run: .\bin\test_pcie_link.exe   (prints ALL OK)
#include "../src/pcie_link.h"
#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

namespace fs = std::filesystem;
static void put(const fs::path& d, const char* name, const std::string& s) { std::ofstream(d / name) << s << "\n"; }
static fs::path dev(const fs::path& up, const char* name, const char* vendor, const char* cls, const char* gt,
                    const char* w, const char* max_gt, const char* max_w) {
  std::string n = name;
  std::replace(n.begin(), n.end(), ':', '-');  // (Windows allows no ':' in a folder's name)
  const fs::path d = up / n;
  fs::create_directories(d);
  put(d, "vendor", vendor), put(d, "class", cls), put(d, "current_link_speed", gt), put(d, "current_link_width", w);
  put(d, "max_link_speed", max_gt), put(d, "max_link_width", max_w);
  return d;
}
static bool is(const pcie::Link& l, int g, int w, int mg, int mw) {
  return l.gen == g && l.width == w && l.max_gen == mg && l.max_width == mw;
}

int main() {
  const fs::path t = fs::temp_directory_path() / "iz_pcie_link_test";
  std::error_code ec;
  fs::remove_all(t, ec);
  const char *I = "0x8086", *A = "0x1022", *B = "0x060400", *V = "0x030000";
  const char *g1 = "2.5 GT/s PCIe", *g4 = "16.0 GT/s PCIe", *g5 = "32.0 GT/s PCIe";
  // one card: the computer's port, the card's bridge, the port inside it, the GPU
  auto card = [&](const char* root, const char* maker, const char* gt, const char* w, const char* cmax,
                  const char* cw, const char* pmax, const char* pw) {
    fs::path p = dev(t / root, "0000:00:06.0", maker, B, gt, w, pmax, pw);
    p = dev(p, "0000:02:00.0", I, B, gt, w, cmax, cw);
    p = dev(p, "0000:03:01.0", I, B, g1, "1", g1, "1");
    return dev(p, "0000:04:00.0", I, V, g1, "1", g1, "1");
  };
  // the test box: the B580 in a x16 slot, the A770 behind a x4 port
  CHECK(is(pcie::read(card("b580", I, g4, "8", g4, "8", g5, "16")), 4, 8, 4, 8));
  CHECK(is(pcie::read(card("a770", I, g4, "4", g4, "16", g4, "4")), 4, 4, 4, 4));
  // an AMD computer: its port is no Intel bridge, the card's is found all the same
  CHECK(is(pcie::read(card("amd", A, g5, "16", g5, "16", g5, "16")), 5, 16, 5, 16));
  // a card at rest: the generation now, and what it can do
  CHECK(is(pcie::read(card("rest", I, g1, "8", g4, "8", g4, "16")), 1, 8, 4, 8));
  // no bridge on the card: the GPU's own entry
  CHECK(is(pcie::read(dev(dev(t / "bare", "0000:00:01.0", I, B, g4, "16", g4, "16"), "0000:01:00.0", I, V, g4, "16",
                          g4, "16")), 4, 16, 4, 16));
  // behind more than its own bridges: a switch of another maker on the board, a Thunderbolt dock's Intel ones
  auto behind = [&](const char* root, const char* maker) {
    fs::path p = dev(t / root, "0000:00:06.0", I, B, g4, "4", g4, "4");
    p = dev(p, "0000:01:00.0", maker, B, g4, "4", g4, "4");
    p = dev(p, "0000:02:01.0", maker, B, g4, "16", g4, "16");
    p = dev(p, "0000:03:00.0", I, B, g4, "16", g4, "16");
    p = dev(p, "0000:04:01.0", I, B, g1, "1", g1, "1");
    return dev(p, "0000:05:00.0", I, V, g1, "1", g1, "1");
  };
  CHECK(is(pcie::read(behind("switch", "0x10b5")), 0, 0, 0, 0));
  CHECK(is(pcie::read(behind("dock", I)), 0, 0, 0, 0));
  // an integrated GPU, a folder without the files, none
  CHECK(is(pcie::read(dev(t / "igpu", "0000:00:02.0", I, V, "Unknown", "0", "Unknown", "255")), 0, 0, 0, 0));
  fs::create_directories(t / "empty");
  CHECK(is(pcie::read(t / "empty"), 0, 0, 0, 0));
  CHECK(is(pcie::read(t / "none"), 0, 0, 0, 0));
  CHECK(pcie::gen_of("8.0 GT/s PCIe") == 3 && pcie::gen_of("") == 0 && pcie::gen_of("7 GT/s") == 0);
  CHECK(pcie::gb_per_s(4, 8) > 15.7 && pcie::gb_per_s(4, 8) < 15.8 && pcie::gb_per_s(0, 8) == 0);
  fs::remove_all(t, ec);
  printf(fails ? "%d FAILED\n" : "ALL OK\n", fails);
  return fails ? 1 : 0;
}
