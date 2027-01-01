// What a layer split (--split layer) lends out for one short pass (ARC_HYBRID, issue #341): the large dense products of
// a reply, by the tensor's name, and how. The tensor split's rules (tp_rules.h) say how a weight is divided for good;
// these say which products the GPU that owns a layer may share for a pass of 1-8 rows, the weights held a second time
// in slices. A tensor without a rule stays with its owner. A new model's names go in here, not into the engine's code.
// Pure data and arithmetic, no GPU: tests/test_lend_rules.cpp.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <string>
#include <vector>

namespace lend_rules {

enum class How {
  Rows,    // the rows cut over all GPUs, each computes its rows on the same input
  Beside,  // the whole product on one other GPU, while the owner runs the routed experts
};

struct Rule {
  const char* suffix;  // the tensor's name after "blk.N.", or the whole name outside the blocks
  How how;
  int unit;  // rows a cut keeps together (a kernel's work-group of rows)
};

inline constexpr Rule kRules[] = {
    {"attn_qkv.weight", How::Rows, 128},  // DeltaNet's input products: Qwen's in one matrix, NemoChonk's in three
    {"attn_q.weight", How::Rows, 128},
    {"attn_k.weight", How::Rows, 128},
    {"attn_v.weight", How::Rows, 128},
    {"attn_gate.weight", How::Rows, 128},
    {"ffn_gate.weight", How::Rows, 128},  // a dense FFN
    {"ffn_up.weight", How::Rows, 128},
    {"ffn_down.weight", How::Rows, 128},
    {"output.weight", How::Rows, 256},  // the head
    {"ffn_gate_shexp.weight", How::Beside, 0},  // the shared expert
    {"ffn_up_shexp.weight", How::Beside, 0},
    {"ffn_down_shexp.weight", How::Beside, 0},
};

// a tensor's rule by its full name ("blk.7.attn_q.weight", "output.weight"), or null: it stays with its owner
inline const Rule* find(const std::string& name) {
  std::string s = name;
  if (name.rfind("blk.", 0) == 0) {
    const size_t dot = name.find('.', 4);
    if (dot == std::string::npos) return nullptr;
    s = name.substr(dot + 1);
    if (s == "output.weight") return nullptr;  // (the head is no block's)
  }
  for (const Rule& r : kRules)
    if (s == r.suffix) return &r;
  return nullptr;
}

// N rows over the GPUs by their shares, in whole units: GPU i has rows [c[i], c[i + 1]). A share of 0, or one below
// half a unit, has none. Empty: no share above 0, or a share that is no number
inline std::vector<int> cut(int N, const std::vector<double>& shares, int unit) {
  double sum = 0, acc = 0;
  for (double x : shares) {
    if (!std::isfinite(x)) return {};
    sum += std::max(0.0, x);
  }
  if (N <= 0 || unit <= 0 || !(sum > 0)) return {};
  size_t last = 0;
  for (size_t i = 0; i < shares.size(); ++i)
    if (shares[i] > 0) last = i;
  std::vector<int> c(shares.size() + 1, 0);
  for (size_t i = 0; i < shares.size(); ++i) {
    acc += std::max(0.0, shares[i]);
    c[i + 1] = i >= last ? N : std::max(c[i], std::min(N, (int)(N * acc / sum / unit + 0.5) * unit));
  }
  return c;
}

// whether lending pays: the time the owner saves on a product of `bytes`, at its own `gb_s`, above what an exchange
// costs it beyond the product. own: the part of the rows it keeps (0..1)
inline bool pays(size_t bytes, double gb_s, double own, double exchange_us) {
  if (!(gb_s > 0) || !(own >= 0) || own >= 1) return false;
  return bytes / (gb_s * 1e3) * (1 - own) > exchange_us;
}

}  // namespace lend_rules
