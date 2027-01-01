// Copy drafting's search (src/copy_draft.h), host only: the search as it was, and ARC_COPY_FOLLOW's place.
// Build: .\build.ps1 tests\test_copy_follow.cpp   Run: .\bin\test_copy_follow.exe   (prints ALL OK)
#include "../src/copy_draft.h"
#include <cstdio>
#include <random>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

// the search as the engine had it before it moved to src/copy_draft.h, kept here word for word
static std::vector<int> old_lookup(const std::vector<int>& h, int tok, int max_drafts, int ng, int nmin) {
  const int L = (int)h.size() + 1;
  auto s = [&](int i) { return i == L - 1 ? tok : h[i]; };
  for (int n = std::min(ng, L - 1); n >= nmin; --n) {
    for (int j = L - 2; j >= n - 1; --j) {
      int k = 0;
      while (k < n && s(j - k) == s(L - 1 - k)) ++k;
      if (k < n) continue;
      std::vector<int> d;
      for (int i = j + 1; i < L && (int)d.size() < max_drafts; ++i) d.push_back(s(i));
      return d;
    }
  }
  return {};
}

// A reply written token by token with copy drafting, as the server steps: the drafts of each step, then as many
// tokens as were right plus the model's own. Returns drafts made and drafts accepted.
struct Tally {
  int drafted = 0, accepted = 0, passes = 0;
};
static Tally write_reply(const std::vector<int>& prompt, const std::vector<int>& reply, bool follow, int max_drafts) {
  Tally t;
  copy_draft::Follow f;
  std::vector<int> h = prompt;
  size_t i = 0;  // reply[i]: the token of this step, not yet in h
  while (i + 1 < reply.size()) {
    const std::vector<int> d = copy_draft::lookup(h, reply[i], max_drafts, 8, 4, follow ? &f : nullptr);
    size_t a = 0;
    while (a < d.size() && i + 1 + a < reply.size() && d[a] == reply[i + 1 + a]) ++a;
    if (!d.empty()) ++t.passes, t.drafted += (int)d.size(), t.accepted += (int)a;
    // (a pass gives the accepted drafts and the model's own next token; a step without drafts gives one token)
    const size_t adv = d.empty() ? 1 : std::min(a + 1, reply.size() - 1 - i);
    for (size_t k = 0; k < adv; ++k) h.push_back(reply[i + k]);
    i += adv;
  }
  return t;
}

int main() {
  // 1. Without ARC_COPY_FOLLOW the drafts are the old search's, on random contexts of a small alphabet (many matches)
  {
    std::mt19937 rng(12345);
    for (int it = 0; it < 4000; ++it) {
      const int n = 1 + (int)(rng() % 120), al = 2 + (int)(rng() % 6);
      std::vector<int> h(n);
      for (int& x : h) x = (int)(rng() % al);
      const int tok = (int)(rng() % al), md = 1 + (int)(rng() % 7);
      const int ng = 1 + (int)(rng() % 16), nmin = 1 + (int)(rng() % ng);
      CHECK(copy_draft::lookup(h, tok, md, ng, nmin, nullptr) == old_lookup(h, tok, md, ng, nmin));
    }
    const std::vector<int> none;
    CHECK(copy_draft::lookup(none, 5, 3, 8, 4, nullptr).empty());
  }
  // 2. Following: two blocks that end in the same 8 tokens and go on differently. The reply rewrites the first one;
  //    the most recent match is the second one's, so the plain search drafts the wrong tokens after the shared run.
  {
    std::vector<int> a, b, shared;
    for (int i = 0; i < 40; ++i) a.push_back(100 + i);
    for (int i = 0; i < 12; ++i) shared.push_back(900 + i);
    for (int i = 0; i < 40; ++i) b.push_back(300 + i);
    std::vector<int> prompt;
    // block one: a, shared, 500.. ; block two: b, shared, 700..
    prompt.insert(prompt.end(), a.begin(), a.end());
    prompt.insert(prompt.end(), shared.begin(), shared.end());
    for (int i = 0; i < 30; ++i) prompt.push_back(500 + i);
    prompt.insert(prompt.end(), b.begin(), b.end());
    prompt.insert(prompt.end(), shared.begin(), shared.end());
    for (int i = 0; i < 30; ++i) prompt.push_back(700 + i);
    const std::vector<int> reply(prompt.begin(), prompt.begin() + 82);  // block one again
    const Tally off = write_reply(prompt, reply, false, 5), on = write_reply(prompt, reply, true, 5);
    CHECK(off.accepted < off.drafted);  // (the plain search leaves block one at the shared run)
    CHECK(on.drafted - on.accepted < off.drafted - off.accepted);  // (fewer drafts checked for nothing)
    CHECK(on.passes < off.passes);
    // with following, only the reply's last pass can draft past its end
    CHECK(on.drafted - on.accepted <= 5);
  }
  // 3. A place that stops agreeing is left: the reply copies, then writes something new, then copies elsewhere
  {
    std::vector<int> prompt;
    for (int i = 0; i < 60; ++i) prompt.push_back(10 + i);
    for (int i = 0; i < 60; ++i) prompt.push_back(200 + i);
    std::vector<int> reply;
    for (int i = 0; i < 20; ++i) reply.push_back(10 + i);
    for (int i = 0; i < 6; ++i) reply.push_back(9000 + i);  // new text
    for (int i = 0; i < 30; ++i) reply.push_back(200 + i);  // another place
    const Tally off = write_reply(prompt, reply, false, 5), on = write_reply(prompt, reply, true, 5);
    CHECK(on.accepted >= off.accepted);
    CHECK(on.accepted >= 30);
  }
  // 4. The state of one context does not draft into another one (another chat, a rewind): next() compares tokens
  {
    std::vector<int> h1, h2;
    for (int i = 0; i < 50; ++i) h1.push_back(i % 25);
    for (int i = 0; i < 50; ++i) h2.push_back(1000 + i);
    copy_draft::Follow f;
    CHECK(!copy_draft::lookup(h1, 0, 5, 8, 4, &f).empty());
    CHECK(f.src >= 0);
    CHECK(copy_draft::lookup(h2, 2000, 5, 8, 4, &f).empty());  // (nothing to copy there, and nothing followed)
    CHECK(f.src < 0);
    // a shorter context than at the last copy: no following, the search as without the switch
    copy_draft::Follow g;
    copy_draft::lookup(h1, 0, 5, 8, 4, &g);
    const std::vector<int> cut(h1.begin(), h1.begin() + 30);
    CHECK(copy_draft::lookup(cut, 5, 5, 8, 4, &g) == old_lookup(cut, 5, 5, 8, 4));
  }
  // 5. Whatever the place, the drafts are tokens of the context right after a real match of nmin tokens or more
  {
    std::mt19937 rng(777);
    for (int it = 0; it < 300; ++it) {
      const int al = 3 + (int)(rng() % 5);
      std::vector<int> h(30 + rng() % 60);
      for (int& x : h) x = (int)(rng() % al);
      copy_draft::Follow f;
      for (int step = 0; step < 40; ++step) {
        const int tok = (int)(rng() % al);
        const std::vector<int> d = copy_draft::lookup(h, tok, 5, 8, 4, &f);
        if (!d.empty()) {
          CHECK(f.src >= 3 && f.src < (int)h.size());
          CHECK(copy_draft::back(h, tok, f.src, 4) == 4);
          for (size_t k = 0; k < d.size(); ++k) {
            const int at = f.src + 1 + (int)k;
            CHECK(d[k] == (at == (int)h.size() ? tok : h[at]));
          }
        }
        h.push_back(tok);
      }
    }
  }
  printf(fails ? "%d FAILED\n" : "ALL OK\n", fails);
  return fails != 0;
}
