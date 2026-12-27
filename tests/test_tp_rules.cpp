// The tensor split's rules by block kind (zero/mgpu/tp_rules.h), host only: each block kind names a tensor once, the
// lookups find Qwen's tensors where the if-chain of Engine::T split them, and nothing else is cut.
// Build: .\build.ps1 tests\test_tp_rules.cpp   Run: .\bin\test_tp_rules.exe   (prints ALL OK)
#include "../zero/mgpu/tp_rules.h"
#include <cstdio>
#include <string>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

int main() {
  using tp_rules::Block;
  using tp_rules::Unit;
  // each block kind names a suffix at most once (find returns the first: a second would never be read)
  for (const tp_rules::Rule& a : tp_rules::kRules)
    for (const tp_rules::Rule& b : tp_rules::kRules)
      if (&a != &b) CHECK(!(a.block == b.block && std::string(a.suffix) == b.suffix));
  // Qwen's tensors as the if-chain cut them: axis and unit
  const tp_rules::Rule* r = tp_rules::find(Block::DeltaNet, "attn_qkv.weight");
  CHECK(r && !r->cols && r->unit == Unit::KQkv);
  r = tp_rules::find(Block::DeltaNet, "ssm_out.weight");
  CHECK(r && r->cols && r->unit == Unit::VHeads && r->per == tp_rules::Per::State);
  r = tp_rules::find(Block::DeltaNet, "ssm_a");
  CHECK(r && r->cols && !r->planned);
  r = tp_rules::find(Block::Attention, "attn_q.weight");
  CHECK(r && !r->cols && r->unit == Unit::QHeads);
  r = tp_rules::find(Block::Attention, "attn_output.weight");
  CHECK(r && r->cols && r->unit == Unit::QCols);
  r = tp_rules::find(Block::SharedExpert, "ffn_down_shexp.weight");
  CHECK(r && r->cols && r->unit == Unit::ShFfn);
  r = tp_rules::find(Block::DenseFfn, "ffn_gate.weight");
  CHECK(r && !r->cols && r->unit == Unit::Ffn);
  // Muse Glimmer's output gate of its own: rows by q-head, planned; not in Attention's rules (Qwen's gate is in q)
  r = tp_rules::find(Block::AttnGate, "attn_gate.weight");
  CHECK(r && !r->cols && r->unit == Unit::QHeads && r->per == tp_rules::Per::One && r->planned);
  CHECK(!tp_rules::find(Block::Attention, "attn_gate.weight"));
  // Spark-X's fused q | k | v of a full-attention layer: rows by its heads, not DeltaNet's k-heads
  r = tp_rules::find(Block::Attention, "attn_qkv.weight");
  CHECK(r && !r->cols && r->unit == Unit::HeadQkv && r->per == tp_rules::Per::Head && r->planned);
  // NemoChonk's DeltaNet: q by its heads, k / v / beta by the heads of each update, the conv's channels in all parts
  r = tp_rules::find(Block::DeltaNetSteps, "attn_q.weight");
  CHECK(r && !r->cols && r->unit == Unit::KHeads && r->per == tp_rules::Per::State);
  r = tp_rules::find(Block::DeltaNetSteps, "attn_v.weight");
  CHECK(r && !r->cols && r->unit == Unit::StepHeads && r->per == tp_rules::Per::Value);
  r = tp_rules::find(Block::DeltaNetSteps, "ssm_conv1d.weight");
  CHECK(r && !r->cols && r->unit == Unit::StepConv);
  r = tp_rules::find(Block::DeltaNetSteps, "attn_output.weight");
  CHECK(r && r->cols && r->unit == Unit::KHeads && r->per == tp_rules::Per::Value);
  // a tensor in another block kind's rules, or in none, is whole
  CHECK(!tp_rules::find(Block::DeltaNet, "attn_q.weight"));
  CHECK(!tp_rules::find(Block::DenseFfn, "ffn_gate_exps.weight"));
  CHECK(!tp_rules::find(Block::Attention, "attn_norm.weight"));
  int n = 0;
  for (const tp_rules::Rule& x : tp_rules::kRules) n += x.block == Block::DeltaNet;
  CHECK(n == 8);
  printf(fails ? "%d FAILED\n" : "ALL OK\n", fails);
  return fails ? 1 : 0;
}
