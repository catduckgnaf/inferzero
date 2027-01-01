// The float attention's plan (zero/gemm/float_attn.h) against the two attentions it replaced: the
// one with a sliding window and heads of up to 512, and Qwen3 dense's (engine_qwen.h layer_qwen3_attn), their choices
// copied below as they were (main 05ed98d): the kernel, its build options, its grid and its splits, for real shapes and
// others, 1 to 4,096 rows, shallow and deep positions, f16 and f32 K rows, and each ARC_FA_* switch.
// And the form over two key sets (float_attn_sets.h) against DeepSeek-V4.1's 16-head kernel: the same grid for heads of
// 512, and no form where the kernel has none. No GPU needed.
//   .\build.ps1 tests\test_float_attn.cpp; .\bin\test_float_attn.exe   (ALL OK)
#include "../zero/gemm/float_attn_sets.h"
#include <cstdio>
#include <vector>

static int fails = 0, cases = 0;

struct Old {
  std::string name, defs;
  int ns = 0;
  size_t gws[3] = {}, lws[3] = {};
};
static int gq_div(int hpg, int cap) {
  for (int g = std::min(hpg, cap); g > 1; --g)
    if (hpg % g == 0) return g;
  return 1;
}
static void grid(Old& o, std::vector<size_t> g, std::vector<size_t> l) {
  for (int i = 0; i < 3; ++i) o.gws[i] = g[i], o.lws[i] = l[i];
}

static Old windowed(const gemm::FloatAttn& a, int n, int p0, const gemm::FloatAttnEnv& e) {
  const int hd = a.hd, nh = a.nh, nkv = a.nkv, hpg = nh / nkv, win = a.window;
  const int fa_rows = e.rows, fa_gq = e.gq, fa_fs_env = e.fs, fa_gr_env = e.gr, fa_kb_env = e.kb;
  const std::string kdef = a.kf16 ? " -DK_F16" : "";
  Old o;
  if (e.split && n <= 8) {
    const int gq = gq_div(hpg, fa_gq ? fa_gq : hd >= 512 ? 2 : 4);
    o.name = "attn_fa_g";
    o.defs = "-cl-intel-256-GRF-per-thread -DFA_G -DFA_SPLIT -DHD=" + std::to_string(hd) +
             " -DGQ=" + std::to_string(gq) + kdef;
    const int hi = p0 + n - 1, lo0 = win > 0 ? std::max(0, p0 - win + 1) : 0;
    const int nb = hi / 16 - lo0 / 16 + 1, ns = std::min(64, (nb + 7) / 8);
    o.ns = ns;
    grid(o, {16, (size_t)(nh / gq), (size_t)n * ns}, {16, 1, 1});
    return o;
  }
  const int fa_fs = fa_fs_env ? fa_fs_env : hd >= 512 ? 8 : hd >= 256 ? 4 : 2;
  if (e.gh && n > 8 && hd >= 128 && hpg * (hd / fa_fs / 16) <= 64 && hd % (fa_fs * 16) == 0 &&
      (hd / fa_fs / 16 == 4 || hd / fa_fs / 16 == 8 || hd / fa_fs / 16 == 16)) {
    const int fa_gr = fa_gr_env ? fa_gr_env : std::clamp(64 / (hpg * (hd / fa_fs / 16)), 1, 4);
    const int fa_kb = fa_kb_env ? fa_kb_env : hd < 512 && hpg * fa_gr <= 8 ? 2 : 1;
    const int fa_hl = e.hl > 0 && e.hl < hpg && hpg % e.hl == 0 ? e.hl : hpg;
    const int fa_qb = fa_kb == 1 && (e.qb == 2 || e.qb == 4) ? e.qb : 1;
    o.name = "attn_fa_gh";
    o.defs = "-cl-intel-256-GRF-per-thread -DFA_GH -DHD=" + std::to_string(hd) + " -DHPG=" + std::to_string(hpg) +
             " -DFS=" + std::to_string(fa_fs) + " -DGR=" + std::to_string(fa_gr) +
             (fa_hl < hpg ? " -DHL=" + std::to_string(fa_hl) : std::string()) + " -DKB=" + std::to_string(fa_kb) +
             (fa_qb > 1 ? " -DFA_QB=" + std::to_string(fa_qb) : std::string()) + kdef;
    grid(o, {(size_t)16 * fa_fs, (size_t)nkv * (hpg / fa_hl), (size_t)(n + fa_gr - 1) / fa_gr},
         {(size_t)16 * fa_fs, 1, 1});
    return o;
  }
  const int gq = gq_div(hpg, fa_gq ? fa_gq : hd >= 512 ? 2 : 4);
  const int R = n <= 8 || a.kf16 ? 1 : fa_rows ? fa_rows : hd >= 512 ? 1 : 32;
  o.name = "attn_fa_g";
  o.defs = "-cl-intel-256-GRF-per-thread -DFA_G -DHD=" + std::to_string(hd) + " -DGQ=" + std::to_string(gq) +
           (R > 1 ? " -DFA_ROWS=" + std::to_string(R) : std::string()) + kdef;
  grid(o, {16, (size_t)(nh / gq), (size_t)(n + R - 1) / R * R}, {16, 1, (size_t)R});
  return o;
}

// (its attn_fa_gh options had -DK_F16 before -DHD: the same defines, so the same kernel; put last here)
static Old qwen3(const gemm::FloatAttn& a, int n, int p0) {
  const int hd = a.hd, nh = a.nh, nkv = a.nkv, hpg = nh / nkv;
  const std::string kdef = a.kf16 ? " -DK_F16" : "";
  Old o;
  if (n <= 8) {
    const int gq = gq_div(hpg, 4);
    o.name = "attn_fa_g";
    o.defs = "-cl-intel-256-GRF-per-thread -DFA_G -DFA_SPLIT -DHD=" + std::to_string(hd) +
             " -DGQ=" + std::to_string(gq) + kdef;
    const int nb = (p0 + n - 1) / 16 + 1;
    o.ns = std::min(64, (nb + 7) / 8);
    grid(o, {16, (size_t)(nh / gq), (size_t)n * o.ns}, {16, 1, 1});
    return o;
  }
  const int fs = 2, gr = std::clamp(64 / (hpg * (hd / fs / 16)), 1, 4), kb = hpg * gr <= 8 ? 2 : 1;
  o.name = "attn_fa_gh";
  o.defs = "-cl-intel-256-GRF-per-thread -DFA_GH -DHD=" + std::to_string(hd) + " -DHPG=" + std::to_string(hpg) +
           " -DFS=" + std::to_string(fs) + " -DGR=" + std::to_string(gr) + " -DKB=" + std::to_string(kb) + kdef;
  grid(o, {(size_t)16 * fs, (size_t)nkv, (size_t)(n + gr - 1) / gr}, {(size_t)16 * fs, 1, 1});
  return o;
}

static void same(const char* what, const gemm::FloatAttn& a, int n, int p0, const Old& o, const gemm::FloatLaunch& l) {
  ++cases;
  const std::string name = l.form == gemm::FloatForm::Shared ? "attn_fa_gh" : "attn_fa_g";
  bool ok = o.name == name && o.defs == l.defs && o.ns == l.splits;
  for (int i = 0; i < 3; ++i) ok = ok && o.gws[i] == l.gws[i] && o.lws[i] == l.lws[i];
  if (ok) return;
  if (++fails <= 10)
    printf("FAIL %s: %d q / %d kv heads of %d, window %d, %d rows at %d\n  was %s [%s] %d splits, grid %zu %zu %zu\n"
           "  is  %s [%s] %d splits, grid %zu %zu %zu\n",
           what, a.nh, a.nkv, a.hd, a.window, n, p0, o.name.c_str(), o.defs.c_str(), o.ns, o.gws[0], o.gws[1],
           o.gws[2], name.c_str(), l.defs.c_str(), l.splits, l.gws[0], l.gws[1], l.gws[2]);
}

int main() {
  const std::vector<int> rows = {1, 2, 5, 8, 9, 16, 31, 512, 1000, 2048, 4096};
  const std::vector<int> at = {0, 1, 15, 16, 127, 1023, 1024, 4096, 40000, 262000};
  struct Shape { int nh, nkv, hd, window; };
  // (sliding and global layers, heads of 256 and 512; then other ratios and sizes)
  const std::vector<Shape> shapes = {{16, 8, 256, 1024}, {16, 1, 512, 0},  {32, 16, 256, 1024}, {32, 4, 512, 0},
                                     {8, 8, 256, 1024},  {16, 2, 512, 0},  {8, 2, 256, 512},    {8, 2, 512, 0},
                                     {8, 1, 256, 512},   {8, 1, 512, 0},   {10, 2, 256, 512},   {32, 1, 512, 0},
                                     {12, 4, 128, 0},    {16, 4, 64, 256}};
  std::vector<gemm::FloatAttnEnv> envs(1);
  auto with = [&](auto set) { envs.emplace_back(); set(envs.back()); };
  for (int v : {1, 8, 32}) with([&](gemm::FloatAttnEnv& e) { e.rows = v; });
  for (int v : {1, 2, 8}) with([&](gemm::FloatAttnEnv& e) { e.gq = v; });
  for (int v : {1, 4, 8}) with([&](gemm::FloatAttnEnv& e) { e.fs = v; });
  for (int v : {1, 2}) with([&](gemm::FloatAttnEnv& e) { e.gr = v; });
  for (int v : {1, 2}) with([&](gemm::FloatAttnEnv& e) { e.kb = v; });
  for (int v : {3, 4, 8}) with([&](gemm::FloatAttnEnv& e) { e.hl = v; });
  for (int v : {0, 2, 3, 4}) with([&](gemm::FloatAttnEnv& e) { e.qb = v; });
  with([](gemm::FloatAttnEnv& e) { e.gh = false; });
  with([](gemm::FloatAttnEnv& e) { e.split = false; });
  with([](gemm::FloatAttnEnv& e) { e.gh = false, e.split = false, e.rows = 16; });
  for (const Shape& g : shapes)
    for (bool f16 : {true, false})
      for (int n : rows)
        for (int p0 : at)
          for (const auto& e : envs) {
            const gemm::FloatAttn a{g.nh, g.nkv, g.hd, 262144, g.window, f16};
            same("windowed", a, n, p0, windowed(a, n, p0, e), gemm::plan_float_attn(a, n, p0, e));
          }
  // (Qwen3 0.6B to 32B, and Qwen3-ASR's text model: heads of 128)
  for (const Shape& q : {Shape{16, 8, 128, 0}, Shape{12, 2, 128, 0}, Shape{20, 8, 128, 0}, Shape{32, 8, 128, 0},
                         Shape{40, 8, 128, 0}, Shape{64, 8, 128, 0}, Shape{16, 2, 128, 0}, Shape{16, 1, 128, 0},
                         Shape{48, 8, 128, 0}, Shape{24, 4, 128, 0}}) {  // (the last two: Nanbeige4.3's, real and tiny)
    if (q.nh % q.nkv) continue;
    for (bool f16 : {true, false})
      for (int n : rows)
        for (int p0 : at) {
          const gemm::FloatAttn a{q.nh, q.nkv, q.hd, 262144, 0, f16};
          same("Qwen3", a, n, p0, qwen3(a, n, p0), gemm::plan_float_attn(a, n, p0, {}));
        }
  }
  // (DeepSeek-V4.1: 64 heads, its test models 8 and 16; one kv head)
  for (int nh : {8, 16, 32, 48, 64, 128})
    for (int n : rows)
      for (bool f16 : {true, false}) {
        const gemm::FloatLaunch l = gemm::plan_float_attn_sets({nh, 1, 512, 128, 128, f16}, n, {});
        const int heads = std::min(nh, 16);
        const size_t g[3] = {128, (size_t)nh / heads, (size_t)n}, w[3] = {128, 1, 1};
        ++cases;
        bool ok = l.form == gemm::FloatForm::Shared && (l.defs.find(" -DK_F16") != std::string::npos) == f16 &&
                  (l.defs.find(" -DHL=16") != std::string::npos) == (nh > 16);
        for (int i = 0; i < 3; ++i) ok = ok && l.gws[i] == g[i] && l.lws[i] == w[i];
        if (!ok && ++fails <= 10) printf("FAIL two key sets: %d heads, %d rows [%s]\n", nh, n, l.defs.c_str());
      }
  // (up to 8 rows: every key block of the longest list in a split, at most kSetSplits of them)
  for (int nh : {8, 16, 64})
    for (int n : {1, 3, 8})
      for (int most : {1, 16, 128, 136, 640, 5000}) {
        const gemm::FloatLaunch l = gemm::plan_float_attn_sets({nh, 1, 512, 128, 128, true}, n, {}, {most, most > 200});
        const int nb = (most + 15) / 16, per = (nb + l.splits - 1) / std::max(1, l.splits);
        ++cases;
        const bool ok = l.form == gemm::FloatForm::Split && l.splits >= 1 && l.splits <= gemm::kSetSplits &&
                        per * l.splits >= nb && l.gws[1] == (size_t)nh / 2 && l.gws[2] == (size_t)n * l.splits &&
                        (l.defs.find(" -DK_I8") != std::string::npos) == (most > 200);
        if (!ok && ++fails <= 10) printf("FAIL two key sets, split: %d heads, %d rows, %d keys\n", nh, n, most);
      }
  // (the DFlash2 drafter's block and DSpark's: every kv head's rows, 2-16 of them, in the split form)
  for (int nkv : {1, 2, 4, 8})
    for (int n : {2, 8, 9, 16, -7, -16}) {
      const bool spark = n < 0;  // (heads of 256, the block's window, a gate a head)
      if (spark) n = -n;
      const gemm::FloatLaunch l = gemm::plan_float_attn_sets({nkv * 4, nkv, spark ? 256 : 128, 1088, 1024, false}, n,
                                                             {}, {1023 + n, false, true, spark, spark});
      ++cases;
      const bool ok = l.form == gemm::FloatForm::Split && l.splits == gemm::kSetSplits && l.gws[1] == (size_t)nkv &&
                      l.gws[2] == (size_t)n * l.splits && l.defs.find(" -DFA_KV") != std::string::npos &&
                      (l.defs.find(" -DFA_BLOCK_WIN -DFA_GATE") != std::string::npos) == spark;
      if (!ok && ++fails <= 10) printf("FAIL a drafter's block: %d kv heads, %d rows\n", nkv, n);
    }
  ++cases;
  if (gemm::plan_float_attn_sets({8, 1, 96, 128, 128, true}, 16, {}).form == gemm::FloatForm::Shared) {
    ++fails;
    printf("FAIL two key sets: a form for heads of 96\n");
  }
  printf("%d cases, %d failed: %s\n", cases, fails, fails ? "FAILED" : "ALL OK");
  return fails ? 1 : 0;
}
