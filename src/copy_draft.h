// Copy drafting's lookup (R1), host only: where in the context the drafts are copied from. No engine, no GPU
// (tests/test_copy_follow.cpp). The drafts are checked by the model as any others, so the text does not depend on
// the place chosen; only how many drafts are accepted does.
#pragma once
#include <algorithm>
#include <vector>

namespace copy_draft {

// The context s = h + [tok], L tokens. How many of the tokens ending at j equal those ending at L - 1, up to cap
inline int back(const std::vector<int>& h, int tok, int j, int cap) {
  const int L = (int)h.size() + 1;  // (s[L - 1] = tok)
  auto s = [&](int i) { return i == L - 1 ? tok : h[i]; };
  int k = 0;
  while (k < cap && j - k >= 0 && s(j - k) == s(L - 1 - k)) ++k;
  return k;
}

// The most recent earlier place where s's last n tokens appear, the longest n first (ng down to nmin): the last token
// of that match (the drafts are s[j + 1 ..]), or -1. A pass over the context from its end per n (~0.1 ms each at 100K
// tokens)
// (the 4B, 256 tokens, MTP 42.0 tok/s on a code edit, 29.4 on a summary: longest first from 8 down to 4 58.5 /
//  30.2, from 4 to 2 56.8 / 28.7 (the summary's 2-token matches 27 % right); 3 to 2 51.6 / 28.1)
inline int find(const std::vector<int>& h, int tok, int ng, int nmin) {
  const int L = (int)h.size() + 1;
  auto s = [&](int i) { return i == L - 1 ? tok : h[i]; };
  for (int n = std::min(ng, L - 1); n >= nmin; --n) {
    for (int j = L - 2; j >= n - 1; --j) {
      int k = 0;
      while (k < n && s(j - k) == s(L - 1 - k)) ++k;
      if (k < n) continue;
      return j;
    }
  }
  return -1;
}

// ARC_COPY_FOLLOW=1: the place the last copy was read from, and the context's length then. While the tokens written
// since are the ones that follow there, the next copy reads on from the same place, not from the most recent match:
// in a file being rewritten the most recent match of 8 tokens is often a line that only looks the same (a replay of
// 40 edits of this repository's files, 309,190 tokens in a stand-in tokenizer: 91.4 % of the copied drafts accepted
// without, 98.7 % with; on GPUs an edit +6 %, code and prose 3-4 % lower: CHANGELOG.md).
struct Follow {
  int src = -1;  // the last token of the match the last copy used (an index in s), -1: none
  int len = 0;   // L at that lookup
  void clear() { src = -1, len = 0; }
  // The place to read on from, or -1: the context grew by 1 .. 16 tokens since, and all of them (nmin at least) equal
  // the tokens after src. A context that is another one (another chat, a rewind) fails the comparison.
  int next(const std::vector<int>& h, int tok, int nmin) const {
    const int L = (int)h.size() + 1;
    const int adv = L - len;
    if (src < 0 || adv < 1 || adv > 16) return -1;
    const int j = src + adv;
    if (j >= L - 1) return -1;
    const int need = std::max(nmin, adv);
    if (j < need - 1) return -1;
    return back(h, tok, j, need) >= need ? j : -1;
  }
};

// Up to max_drafts tokens after the place found; nothing found: empty. f: null without ARC_COPY_FOLLOW
inline std::vector<int> lookup(const std::vector<int>& h, int tok, int max_drafts, int ng, int nmin, Follow* f) {
  const int L = (int)h.size() + 1;
  auto s = [&](int i) { return i == L - 1 ? tok : h[i]; };
  int j = f ? f->next(h, tok, nmin) : -1;
  if (j < 0) j = find(h, tok, ng, nmin);
  if (f) f->src = j, f->len = L;
  std::vector<int> d;
  if (j < 0) return d;
  for (int i = j + 1; i < L && (int)d.size() < max_drafts; ++i) d.push_back(s(i));
  return d;
}

}  // namespace copy_draft
