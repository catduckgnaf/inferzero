// zero/mgpu/pp_cut.h: a layer split never puts Gemma 4's shared K / V, or the two layers its drafter reads, on two
// GPUs. Pure, no GPU. Prints ALL OK.
#include <cstdio>
#include <vector>
#include "../zero/mgpu/pp_cut.h"

static int bad = 0;
#define CHECK(x) \
  do { if (!(x)) printf("FAILED line %d: %s\n", __LINE__, #x), ++bad; } while (0)

int main() {
  using V = std::vector<int>;
  // E4B: 42 layers, the last 18 without a cache of their own; the 12B: 48, all with one
  CHECK(pp_cut::gemma4_tail(42, 18) == 22);
  CHECK(pp_cut::gemma4_tail(48, 0) == 46);

  V c{0, 21, 42};  // (already there: unchanged)
  CHECK(pp_cut::last_stage_from(c, 22) && (c == V{0, 21, 42}));
  c = {0, 14, 28, 42};
  CHECK(pp_cut::last_stage_from(c, 22) && (c == V{0, 14, 22, 42}));
  c = {0, 31, 32, 42};
  CHECK(pp_cut::last_stage_from(c, 22) && (c == V{0, 21, 22, 42}));
  c = {0, 1};
  CHECK(pp_cut::last_stage_from(c, 0) && (c == V{0, 1}));
  c = {0, 1, 2, 3, 6};
  CHECK(!pp_cut::last_stage_from(c, 2) && (c == V{0, 1, 2, 3, 6}));  // (3 stages before layer 2: one would be empty)

  // every split of every size: the tail whole on the last stage, each stage a layer or more, cuts only moved down
  long cases = 0;
  for (int nl = 4; nl <= 62; ++nl)
    for (int shared : {0, 1, 7, 18, 20})
      for (int n = 2; n <= 6; ++n) {
        const int tail = pp_cut::gemma4_tail(nl, shared);
        if (nl < n || tail < 1) continue;
        for (int skew = 0; skew <= nl - n; ++skew) {
          V a{0};
          for (int r = 1; r < n; ++r) a.push_back(skew + r);
          a.push_back(nl);
          V b = a;
          ++cases;
          const bool ok = pp_cut::last_stage_from(b, tail);
          CHECK(ok == (tail >= n - 1));
          if (!ok) continue;
          CHECK(b.front() == 0 && b.back() == nl && b[n - 1] <= tail);
          for (int r = 0; r < n; ++r) CHECK(b[r] < b[r + 1] && b[r] <= a[r]);
        }
      }
  printf("%ld splits checked\n%s\n", cases, bad ? "FAILED" : "ALL OK");
  return bad != 0;
}
