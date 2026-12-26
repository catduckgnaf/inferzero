// The GPU kinds of the shared GEMM layer (design 6.0a point 4) and the kind of a GPU from its hardware: the PCI device
// ID first, the traits only for an ID not known here. A plain header without the runtime, so tests/test_gemm_kind.cpp
// checks the table on any PC. The kind is the hardware: whether XMX is usable (ARC_NO_XMX, a driver without the DPAS
// extension) is a filter on the catalog's XMX routes, not a kind of its own (review of 2026-12-03).
#pragma once
#include <cstdint>

namespace gemm {

// one list everywhere; the names are the kit's and scripts/options.tsv's labels
enum class Kind : int {
  XeLP,       // Iris Xe / UHD (Tiger, Alder, Raptor Lake; DG1)
  XeLPG,      // Meteor Lake, Arrow Lake-S / U without XMX (the laptop's 125H)
  XeLPGPlus,  // Arrow Lake-H's Arc 140T / 130T: 8-lane XMX
  Xe2LPG,     // Lunar Lake's Arc 140V / 130V
  Xe3LPG,     // Panther Lake's Arc B390 / B370
  XeHPG,      // Alchemist (A770, A750, A380, A-series Pro)
  Xe2HPG,     // Battlemage (B580, B570, Pro B50 / B60 / B65 / B70)
  XeHPC,      // Data Center GPU Max
  Count
};
// The kernel driver Linux runs a GPU with (zrt::kmd_of, zero/clrt.h); Other: Windows, or a driver not known
enum class Kmd : int { Other, I915, Xe };
inline const char* kind_name(Kind k) {
  switch (k) {
    case Kind::XeLP: return "igpu-xe-lp";
    case Kind::XeLPG: return "igpu-xe-lpg";
    case Kind::XeLPGPlus: return "igpu-140t";
    case Kind::Xe2LPG: return "igpu-xe2";
    case Kind::Xe3LPG: return "igpu-xe3";
    case Kind::XeHPG: return "alchemist";
    case Kind::Xe2HPG: return "b-series";
    case Kind::XeHPC: return "xe-hpc";
    default: return "?";
  }
}

// A GPU's kind. id: Level Zero's deviceId (the PCI device ID); integrated, xehpc, sg8 (8-lane sub-groups): the traits,
// read only when the ID is none of the ranges below
inline Kind kind_of(uint32_t id, bool integrated, bool xehpc, bool sg8) {
  if (xehpc || (id >= 0x0BD0 && id <= 0x0BDB)) return Kind::XeHPC;  // (Ponte Vecchio)
  if (id >= 0x4905 && id <= 0x4908) return Kind::XeLP;               // (DG1: discrete, but Xe-LP)
  if ((id & 0xFF00) == 0x5600) return Kind::XeHPG;                   // (Alchemist: A770 0x56A0, A380 0x56A5, ...)
  if ((id & 0xFF00) == 0xE200) return Kind::Xe2HPG;                  // (Battlemage: B580 0xE20B, B70 0xE223, ...)
  if (id >= 0xB080 && id <= 0xB0BF) return Kind::Xe3LPG;             // (Panther Lake's B390 / B370)
  if ((id & 0xFF00) == 0x6400) return Kind::Xe2LPG;                  // (Lunar Lake's 140V 0x64A0, 130V 0x6420)
  if (id == 0x7D51 || id == 0x7DD1) return Kind::XeLPGPlus;          // (Arrow Lake-H's 140T / 130T, before 0x7Dxx)
  if ((id & 0xFF00) == 0x7D00) return Kind::XeLPG;                   // (Meteor Lake 0x7D55, Arrow Lake-S / U)
  if (integrated) return Kind::XeLP;  // (Tiger / Alder / Raptor Lake's Iris Xe and UHD: 0x9Axx, 0x46xx, 0xA7xx, ...)
  return sg8 ? Kind::XeHPG : Kind::Xe2HPG;  // (a discrete ID not known here: Alchemist has 8 lanes, Xe2 does not)
}

// True when two PCI device IDs share the same discrete Battlemage die and kernel target, so a tensor split on one
// Level Zero driver can combine them (BMG-G21: B580 0xE20B, B570 0xE20C, Pro B60 0xE211, Pro B50 0xE212;
// BMG-G31: Pro B65 0xE222, Pro B70 0xE223).
inline bool same_tp_die(uint32_t a, uint32_t b) {
  if (a == b) return true;
  const bool g21_a = a >= 0xE200 && a <= 0xE21F, g21_b = b >= 0xE200 && b <= 0xE21F;
  if (g21_a && g21_b) return true;
  const bool g31_a = a >= 0xE220 && a <= 0xE22F, g31_b = b >= 0xE220 && b <= 0xE22F;
  return g31_a && g31_b;
}

}  // namespace gemm
