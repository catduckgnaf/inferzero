// ReadPool (zero/read_pool.h): every index once, on threads of its own number, two callers at once, an exception in
// the caller with no call left running, and the pool as good after it. No GPU, no file.
#include <initializer_list>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include "../zero/read_pool.h"

static int bad = 0;
static void check(bool ok, const char* what) {
  printf("%s %s\n", ok ? "ok  " : "FAIL", what);
  bad += !ok;
}

int main() {
  ReadPool p;
  const auto nap = [] { std::this_thread::sleep_for(std::chrono::microseconds(50)); };
  for (const int helpers : {0, 1, 7})
    for (const size_t n : {(size_t)0, (size_t)1, (size_t)2, (size_t)500}) {
      std::vector<std::atomic<int>> seen(n);
      std::vector<std::atomic<int>> in(8);
      std::atomic<bool> shared{false};
      p.run(n, helpers, [&](size_t i, int w) {
        if (in[w]++) shared = true;
        nap();
        ++seen[i];
        --in[w];
      });
      bool once = true;
      for (const auto& s : seen) once = once && s == 1;
      check(once && !shared, "each index once, one call a thread number");
    }
  {
    std::atomic<int> sum{0};
    const auto call = [&] { for (int k = 0; k < 200; ++k) p.run(20, 7, [&](size_t, int) { ++sum; }); };
    std::thread a(call), b(call);
    a.join(), b.join();
    check(sum == 2 * 200 * 20, "two callers at once");
  }
  for (int k = 0; k < 50; ++k) {
    std::atomic<int> in{0};
    bool threw = false;
    try {
      p.run(100, 7, [&](size_t i, int) {
        ++in;
        nap();
        --in;
        if (i == 10) throw std::runtime_error("x");
      });
    } catch (const std::runtime_error&) {
      threw = in == 0;
    }
    if (!threw || k == 49) check(threw, "an exception: thrown in the caller, no call left running");
  }
  std::atomic<int> n{0};
  p.run(64, 7, [&](size_t, int) { ++n; });
  check(n == 64, "the pool after an exception");
  puts(bad ? "FAILED" : "ALL OK");
  return bad != 0;
}
