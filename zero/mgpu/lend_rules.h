// What a layer split (--split layer) lends out for one short pass (ARC_HYBRID, issue #341): the large dense products of
// a reply, by the tensor's name, and how. The tensor split's rules (tp_rules.h) say how a weight is divided for good;
// these say which products the GPU that owns a layer may share for a pass of 1-8 rows, the weights held a second time
// in slices (ARC_HYBRID), and which weights are cut over the GPUs for good and held once (ARC_EXPERT_SPLIT). A
// tensor without a rule stays with its owner. A new model's names go in here, not into the engine's code.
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
  Slices,  // the routed experts (ARC_EXPERT_SPLIT): every GPU holds the same hidden rows of every expert of every
           // layer, for prompts and replies, and no GPU holds a whole one. Sums in the GPUs' order: not bit for bit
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
    {"ffn_up_exps.weight", How::Slices, 256},  // the routed experts: hidden rows in superblocks of 256
    {"ffn_down_exps.weight", How::Slices, 256},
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

// ---- the routed experts in slices (How::Slices)
// One layer's routed experts as the file holds them
struct Experts {
  int latent = 0, hidden = 0, count = 0;  // (an expert's input and output width, its hidden rows, the experts)
  bool gate = false;                      // (a gate matrix beside up and down)
  bool mxfp4 = false;                     // (up and down both in MXFP4)
};
// why this layer's experts cannot be cut into slices, or null: they can. The first version takes latent experts
// without a gate in MXFP4 (NemoChonk's); a model with any other layer runs as without the switch
inline const char* slices_why(const Experts& x) {
  if (x.count < 1 || x.hidden < 1) return "no routed experts";
  if (x.latent <= 0) return "experts without a latent space: not yet";
  if (x.gate) return "experts with a gate matrix: not yet";
  if (!x.mxfp4) return "experts in another weight type than MXFP4: not yet";
  if (x.latent % 256 || x.hidden % 256) return "expert widths that are no multiple of 256";
  return nullptr;
}
// the superblocks of 256 hidden rows each GPU holds, by its share: `fs` in all. A GPU may hold none. Empty: no share
// above 0, or one that is no number
inline std::vector<int> slices(int fs, const std::vector<double>& shares) {
  const std::vector<int> c = cut(fs, shares, 1);
  std::vector<int> sb;
  for (size_t i = 0; i + 1 < c.size(); ++i) sb.push_back(c[i + 1] - c[i]);
  return sb;
}
// the bytes of one GPU's slices of a layer: `count` records of sb superblocks of up rows (latent / 256 blocks of
// `block` bytes a row of 256) and the matching down columns, each record rounded up to 4 KiB, and its table
inline size_t slice_bytes(const Experts& x, int sb, int block) {
  const size_t up = (size_t)sb * 256 * (x.latent / 256) * block, down = (size_t)x.latent * sb * block;
  return sb > 0 ? ((up + down + 4095) / 4096 * 4096 + 8) * (size_t)x.count : 0;
}

}  // namespace lend_rules
