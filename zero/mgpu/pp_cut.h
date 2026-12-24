// Where a layer split (zero/mgpu/engine_pp.h) may not cut a model: layers that read another layer's K / V must be on
// that layer's GPU. Pure, no runtime: tests/test_pp_cut.cpp.
#pragma once
#include <algorithm>
#include <vector>

namespace pp_cut {

// Gemma 4's last stage starts at this layer or before it. Its last `shared` layers (E2B / E4B) read the caches of the
// two layers before them, the last sliding and the last global one that own a cache; the drafter reads the same two
// (without shared layers: the model's last two)
inline int gemma4_tail(int n_layer, int shared) { return n_layer - std::max(0, shared) - 2; }

// The cuts c (stage r: layers [c[r], c[r + 1])) moved so that the last stage starts at `tail` or before it, each stage
// before it keeping at least one layer; false: no room for that many stages
inline bool last_stage_from(std::vector<int>& c, int tail) {
  const int n = (int)c.size() - 1;
  if (n < 2) return true;
  if (tail < n - 1) return false;
  for (int r = n - 1; r > 0; --r) c[r] = std::min(c[r], tail - (n - 1 - r));
  return true;
}

}  // namespace pp_cut
