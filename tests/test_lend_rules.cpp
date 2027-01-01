// zero/mgpu/lend_rules.h: which products a layer split lends out, how rows are cut, when it pays. No GPU.
// Build: .\build.ps1 tests\test_lend_rules.cpp   Run: .\bin\test_lend_rules.exe   (prints ALL OK)
#include <cstdio>
#include <limits>

#include "../zero/mgpu/lend_rules.h"

static int bad = 0;
#define CHECK(x) \
  do { if (!(x)) printf("FAIL line %d: %s\n", __LINE__, #x), ++bad; } while (0)

int main() {
  using namespace lend_rules;
  using V = std::vector<int>;
  CHECK(find("blk.7.attn_q.weight") && find("blk.7.attn_q.weight")->how == How::Rows);
  CHECK(find("blk.31.attn_qkv.weight") && find("output.weight"));
  CHECK(find("blk.2.ffn_up_shexp.weight") && find("blk.2.ffn_up_shexp.weight")->how == How::Beside);
  // (not lent: states, output projections, routed experts, norms, and names that only look like a rule's)
  for (const char* n : {"blk.3.ssm_out.weight", "blk.3.attn_output.weight", "blk.3.ffn_gate_exps.weight",
                        "output_norm.weight", "blk.3.attn_q_norm.weight", "blk.3.output.weight", "token_embd.weight",
                        "blk.3", "attn_q.weightx", ""})
    CHECK(!find(n));
  // the routed experts: slices for good (ARC_EXPERT_SPLIT), never lent for a pass
  for (const char* n : {"blk.3.ffn_up_exps.weight", "blk.3.ffn_down_exps.weight"})
    CHECK(find(n) && find(n)->how == How::Slices && find(n)->unit == 256);
  CHECK(!slices_why({1024, 4096, 128, false, true}));
  CHECK(slices_why({0, 4096, 128, false, true}) && slices_why({1024, 4096, 128, true, true}));
  CHECK(slices_why({1024, 4096, 128, false, false}) && slices_why({1024, 4000, 128, false, true}));
  CHECK(slices_why({1024, 4096, 0, false, true}));
  CHECK((slices(16, {1, 1, 1, 1, 1}) == V{3, 3, 4, 3, 3}) && (slices(16, {1, 0, 3}) == V{4, 0, 12}));
  CHECK((slices(2, {1, 1, 1}) == V{1, 0, 1}) && slices(16, {0, 0}).empty());
  for (int fs : {1, 7, 16, 64})
    for (int g = 1; g <= 8; ++g) {
      int sum = 0;
      for (int x : slices(fs, std::vector<double>(g, 1.0))) {
        sum += x;
        CHECK(x >= 0);
      }
      CHECK(sum == fs);
    }
  // (3 superblocks of 16: 3 x 256 up rows of 4 blocks of 24 bytes, 1024 down rows of 3 blocks; a record in 4 KiB)
  CHECK(slice_bytes({1024, 4096, 128, false, true}, 3, 24) == (size_t)(147456 + 8) * 128);
  CHECK(slice_bytes({1024, 4096, 128, false, true}, 0, 24) == 0);
  // cuts: every row once, whole units, the last GPU with a share takes the rest
  CHECK((cut(18432, {1.15, 1.15, 0.9, 0.8, 2}, 128) == V{0, 3584, 7040, 9856, 12288, 18432}));
  CHECK((cut(1000, {1, 1}, 128) == V{0, 512, 1000}));
  CHECK((cut(1000, {1, 0, 1, 0}, 128) == V{0, 512, 512, 1000, 1000}));
  CHECK((cut(100, {1, 1, 1}, 128) == V{0, 0, 100, 100}));
  CHECK((cut(256, {1}, 128) == V{0, 256}));
  CHECK(cut(256, {0, 0}, 128).empty() && cut(256, {}, 128).empty() && cut(0, {1}, 128).empty());
  CHECK(cut(256, {1, std::numeric_limits<double>::quiet_NaN()}, 128).empty());
  for (int N : {1, 127, 4096, 18432, 262144})
    for (int g = 1; g <= 8; ++g) {
      std::vector<double> s;
      for (int i = 0; i < g; ++i) s.push_back(1 + i % 3);
      const V c = cut(N, s, 128);
      CHECK((int)c.size() == g + 1 && c.front() == 0 && c.back() == N);
      for (int i = 0; i < g; ++i) CHECK(c[i] <= c[i + 1] && (c[i] % 128 == 0 || c[i] == N));
    }
  // (60 MB at 184 GB/s, a fifth kept: 261 us saved against 75; 13 MB: 57; everything kept, no bandwidth: never)
  CHECK(pays(60000000, 184, 0.2, 75) && !pays(13000000, 184, 0.2, 75));
  CHECK(!pays(60000000, 184, 1, 0) && !pays(60000000, 0, 0.2, 75));
  if (bad) printf("%d failed\n", bad);
  else printf("ALL OK\n");
  return bad != 0;
}
