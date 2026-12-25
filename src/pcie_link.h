// A GPU's PCI Express link as Linux says it (/sys/bus/pci), for the launchers' list of GPUs (serverz --list-gpus,
// docs/launcher-design.md); host only, the folder given, so a test makes its own (tests/test_pcie_link.cpp).
// An Arc card has a bridge of its own: the GPU's entry and the port above it say "2.5 GT/s x1", the link inside the
// card. The card's link to the computer is the topmost bridge on the card. An Intel computer's own port is an Intel
// bridge too, so the maker does not tell the two apart; that port has no PCI device above it, the card's bridge has.
// A card behind something else (a switch on the board, a Thunderbolt or M.2 adapter with a bridge) has more PCI devices
// above it than its own two bridges and the port: its narrowest link may be any of them, so none is told.
// On the test box (2026-12-24, xe):  B580: root port 8086:ae4d (x8 of x16) > 8086:e2ff (16 GT/s x8) > e2f0 (2.5 x1) >
// the GPU (2.5 x1);  A770: root port 8086:7f3c (x4) > 8086:4fa0 (16 GT/s x4, at most x16) > 4fa4 > the GPU.
#pragma once
#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

namespace pcie {

struct Link {
  int gen = 0, width = 0;          // the link now: PCI Express generation and lanes; 0: not known
  int max_gen = 0, max_width = 0;  // the most the card and its slot can both do; 0: not known
};

// "16.0 GT/s PCIe" -> 4; 0 for anything else ("Unknown", an empty file)
inline int gen_of(const std::string& s) {
  const double gt = atof(s.c_str());
  const double at[] = {2.5, 5, 8, 16, 32, 64};
  for (int g = 0; g < 6; ++g)
    if (gt == at[g]) return g + 1;
  return 0;
}
inline std::string line_of(const std::filesystem::path& p) {
  std::ifstream f(p);
  std::string s;
  std::getline(f, s);
  return s;
}
inline int lanes_of(const std::string& s) {
  const int w = atoi(s.c_str());
  return w >= 1 && w <= 32 ? w : 0;  // (an iGPU says 255 at most, 0 now: no link)
}
// GB/s one way, before the protocol's own cost: 0.25 a lane at generation 1, 0.5, 0.985, 1.97, 3.94, 7.56 after
inline double gb_per_s(int gen, int width) {
  const double lane[] = {0, 0.25, 0.5, 0.985, 1.969, 3.938, 7.563};
  return gen >= 1 && gen <= 6 && width > 0 ? lane[gen] * width : 0;
}

// the link of the GPU whose sysfs folder is dev (/sys/bus/pci/devices/0000:04:00.0); all 0 where it has none
inline Link read(const std::filesystem::path& dev) {
  namespace fs = std::filesystem;
  Link l;
  std::error_code ec;
  const fs::path gpu = fs::canonical(dev, ec);
  if (ec) return l;
  auto is_dev = [&](const fs::path& p) { return fs::exists(p / "vendor", ec); };
  auto bridge = [&](const fs::path& p) {
    return is_dev(p) && line_of(p / "vendor") == "0x8086" && line_of(p / "class").rfind("0x0604", 0) == 0;
  };
  fs::path card = gpu;
  int own = 0;  // (the bridges between the GPU and the computer's port: two at most on a card)
  for (; bridge(card.parent_path()) && is_dev(card.parent_path().parent_path()); card = card.parent_path()) ++own;
  if (own > 2 || (is_dev(card.parent_path()) && is_dev(card.parent_path().parent_path()))) return l;
  l.gen = gen_of(line_of(card / "current_link_speed")), l.width = lanes_of(line_of(card / "current_link_width"));
  l.max_gen = gen_of(line_of(card / "max_link_speed")), l.max_width = lanes_of(line_of(card / "max_link_width"));
  const fs::path port = card.parent_path();
  if (is_dev(port)) {
    const int g = gen_of(line_of(port / "max_link_speed")), w = lanes_of(line_of(port / "max_link_width"));
    if (g && l.max_gen) l.max_gen = std::min(l.max_gen, g);
    if (w && l.max_width) l.max_width = std::min(l.max_width, w);
  }
  if (!l.gen || !l.width) return Link{};
  return l;
}

}  // namespace pcie
