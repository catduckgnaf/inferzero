// The experts kept in ordinary RAM (zero/plain_tier.h): what is there, its cap, two threads on the same keys, the
// copies' bytes. Host only.
// Build: .\build.ps1 tests\test_plain_tier.cpp   Run: .\bin\test_plain_tier.exe   (prints ALL OK)
#include <cstdio>

#include "../zero/plain_tier.h"

static int fails = 0;
#define CHECK(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

static char byte_of(size_t key, size_t i) { return (char)(key * 31 + i * 7 + (i >> 12)); }

int main() {
  {  // off until init; a key past the end is never there
    PlainTier t;
    CHECK(!t.on() && !t.find(0) && !t.take(0, 8));
    t.init(4, 1000, 1);
    t.piece_bytes = 600;
    CHECK(t.room() == 1000 && !t.take(0, 400));  // (closed while the load fills the cache)
    t.open();
    CHECK(t.on() && !t.find(0) && !t.find(9) && !t.take(9, 8));
    char* a = t.take(0, 400);
    CHECK(a && !t.find(0) && !t.take(0, 400));  // (being filled: neither there nor free)
    t.publish(0, a);
    CHECK(t.find(0) == a && !t.take(0, 400));
    char* b = t.take(1, 400);  // (a second piece)
    CHECK(b && b != a && t.bytes() == 800);
    CHECK(!t.take(2, 400) && t.take(3, 200) && t.bytes() == 1000 && t.room() == 0);
    // (over the cap; a smaller one still fits)
    CHECK(!t.take(2, 1));
  }
  // records of an odd size through two readers at once, as the prompt's reads and the prefetch's
  const size_t keys = 24, n = ((size_t)9 << 20) + 13;
  PlainTier t;
  t.init(keys, 20 * n, 4);
  t.open();
  std::atomic<uint64_t> want_out{0};
  t.piece_bytes = 3 * n + 5;
  std::atomic<int> bad{0};
  const auto reader = [&](int seed) {
    std::vector<char> out(2 * n);
    for (int round = 0; round < 60; ++round) {
      const size_t k[2] = {(size_t)(round * 5 + seed) % keys, (size_t)(round * 11 + 3 * seed + 1) % keys};
      if (k[0] == k[1]) continue;
      std::vector<PlainTier::Copy> hit, add;
      char* home[2] = {};
      for (int j = 0; j < 2; ++j) {
        char* to = out.data() + j * n;
        if (const char* p = t.find(k[j])) { hit.push_back({to, p, n}); continue; }
        for (size_t i = 0; i < n; ++i) to[i] = byte_of(k[j], i);  // (the file's read)
        if ((home[j] = t.take(k[j], n))) add.push_back({home[j], to, n});
      }
      t.copy(hit, t.out);
      t.copy(add, t.in);
      want_out += hit.size() * n;
      for (int j = 0; j < 2; ++j) {
        if (home[j]) t.publish(k[j], home[j]);
        for (size_t i = 0; i < n; ++i)
          if (out[j * n + i] != byte_of(k[j], i)) { ++bad; break; }
      }
    }
  };
  std::thread other(reader, 2);
  reader(1);
  other.join();
  CHECK(bad == 0);
  int there = 0;
  for (size_t k = 0; k < keys; ++k) there += t.find(k) != nullptr;
  CHECK(there == 20 && t.bytes() == 20 * n);
  CHECK(t.out.bytes == want_out && t.in.bytes == 20 * n && t.out.ns > 0);
  const uint64_t ns = t.out.ns;
  t.copy({}, t.out);
  CHECK(t.out.ns == ns);
  printf(fails ? "%d FAILED\n" : "ALL OK\n", fails);
  return fails ? 1 : 0;
}
