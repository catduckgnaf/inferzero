// The server's choice for several chats, drafting or plain steps (src/chats_pace.h), host only, with the rates
// measured on an A770 and a B580 (Qwen3.6 35B-A3B, 2026-12-29).
// Build: .\build.ps1 tests\test_chats_pace.cpp   Run: .\bin\test_chats_pace.exe   (prints ALL OK)
#include "../src/chats_pace.h"
#include <cstdio>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

struct Run {
  double rate = 0;  // tokens/s of all chats
  int drafted = 0, plain = 0, changes = 0;
};
// `chats` chats write `each` tokens apiece: a drafted step commits `n` tokens of one chat, a plain one 1 of each, at
// `d` and `p` tokens/s of all chats
static Run answer(ChatsPace& g, double& now, int chats, int each, double d, double p, bool quiet = true, int n = 4) {
  Run r;
  const double t0 = now;
  int left = chats * each;
  size_t wrote[ChatsPace::kChats] = {};
  while (left > 0) {
    for (int c = 0; c < chats; ++c) {
      r.changes += g.step(chats, quiet, now, wrote[c]);
      wrote[c] = g.draft() ? n : 1;
      left -= (int)wrote[c];
      now += (double)wrote[c] * 1000 / (g.draft() ? d : p);
      ++(g.draft() ? r.drafted : r.plain);
    }
  }
  r.rate = chats * each * 1000.0 / (now - t0);
  return r;
}

int main() {
  double now = 1000;
  {
    ChatsPace g;
    g.experts = true;
    CHECK(g.draft());  // (one chat, and the first steps of several)
    // code, then prose, then code: near the faster form each time, the first window of the other included
    const Run a = answer(g, now, 3, 200, 122, 98);
    const Run b = answer(g, now, 4, 200, 94, 149, true, 2);
    const Run c = answer(g, now, 3, 200, 96, 127, true, 2);
    const Run d = answer(g, now, 2, 200, 132, 90);
    for (const Run& r : {a, b, c, d})
      printf("%.1f tokens/s, %d drafted and %d plain steps, %d changes\n", r.rate, r.drafted, r.plain, r.changes);
    CHECK(a.rate > 122 * 0.95);
    CHECK(b.rate > 149 * 0.93);
    CHECK(c.rate > 127 * 0.93);
    CHECK(d.rate > 132 * 0.93);
    // long answers: the tries of the slower form cost little
    const Run e = answer(g, now, 3, 4000, 122, 98);
    const Run f = answer(g, now, 4, 4000, 94, 149);
    printf("long: %.1f and %.1f tokens/s, %d and %d changes\n", e.rate, f.rate, e.changes, f.changes);
    CHECK(e.rate > 122 * 0.985 && f.rate > 149 * 0.985);
  }
  {  // experts (the 35B on a B580 and an A770): two and three code chats draft all through a short answer
    ChatsPace g;
    g.experts = true;
    for (int k = 0; k < 2; ++k) {
      const Run a = answer(g, now, 2, 200, 132, 80), b = answer(g, now, 3, 200, 122, 98);
      const Run c = answer(g, now, 4, 200, 105, 113);
      printf("experts, code: %.1f, %.1f and %.1f tokens/s\n", a.rate, b.rate, c.rate);
      CHECK(a.rate > 132 * 0.99 && b.rate > 122 * 0.99 && c.rate > 105);
      CHECK(a.plain == 0 && b.plain == 0);
      answer(g, now, 1, 200, 105, 60);
    }
    // prose after it: code's plain figure does not hold it back
    const Run p2 = answer(g, now, 2, 200, 106, 128, true, 2);
    const Run p3 = answer(g, now, 3, 200, 105, 152, true, 2);
    const Run p4 = answer(g, now, 4, 200, 103, 163, true, 2);
    printf("experts, prose: %.1f, %.1f and %.1f tokens/s\n", p2.rate, p3.rate, p4.rate);
    CHECK(p2.rate > 128 * 0.95 && p3.rate > 152 * 0.93 && p4.rate > 163 * 0.93);
    // code that turns into prose in the middle
    answer(g, now, 1, 200, 105, 60);
    answer(g, now, 2, 200, 132, 80);
    const Run t = answer(g, now, 2, 400, 106, 128, true, 2);
    printf("experts, code turning into prose: %.1f tokens/s from there\n", t.rate);
    CHECK(!g.draft() && t.rate > 128 * 0.95);
    // a long code answer: tried, and it costs little
    answer(g, now, 1, 200, 105, 60);
    const Run l = answer(g, now, 2, 4000, 132, 80);
    CHECK(l.plain > 0 && l.rate > 132 * 0.985);
  }
  {  // no experts: the plain figure is kept, so the second time code and prose go straight to the faster form
    ChatsPace g;
    answer(g, now, 3, 200, 108, 119);
    answer(g, now, 1, 200, 98, 60);
    const Run a = answer(g, now, 3, 200, 75, 119, true, 2);
    answer(g, now, 2, 200, 110, 80);
    answer(g, now, 1, 200, 98, 60);
    const Run b = answer(g, now, 2, 200, 110, 80);
    printf("known plain figure: %.1f and %.1f tokens/s\n", a.rate, b.rate);
    CHECK(a.rate > 119 * 0.93 && b.rate > 110 * 0.99 && b.plain == 0);
  }
  {  // a text that starts to draft badly in the middle: compared again at once
    ChatsPace g;
    answer(g, now, 3, 400, 122, 98);
    CHECK(g.draft());
    const Run r = answer(g, now, 3, 400, 80, 98);
    printf("drafts refused from the middle on: %.1f tokens/s\n", r.rate);
    CHECK(!g.draft() && r.rate > 98 * 0.94);
  }
  {  // equal forms: no flipping to and fro
    ChatsPace g;
    const Run r = answer(g, now, 3, 4000, 100, 100);
    printf("equal forms: %d changes\n", r.changes);
    CHECK(r.changes <= 24);
  }
  {  // a prompt beside the chats: nothing measured, the form kept
    ChatsPace g;
    const Run r = answer(g, now, 3, 400, 60, 120, false);
    CHECK(r.changes == 0 && g.draft() && g.rate(true) == 0);
  }
  {  // one chat is DraftGuard's
    ChatsPace g;
    CHECK(answer(g, now, 1, 400, 50, 100).changes == 0);
  }
  printf(fails ? "%d FAILED\n" : "ALL OK\n", fails);
  return fails != 0;
}
