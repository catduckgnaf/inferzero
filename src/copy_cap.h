// The cap on copy drafts a step (--copy-drafts N, ARC_COPY_DRAFTS=N), host only: tests/test_copy_cap.cpp.
// 0 is "not set": copy drafting takes as many drafts as the MTP's (--mtp-drafts), as it did before the cap.
#pragma once
#include <algorithm>
#include <cstdlib>

namespace copydraft {

// ARC_COPY_DRAFTS: a whole number from 1, at most `hi`; anything else (unset, empty, 0, negative, text) is 0
inline int cap_from_env(const char* s, int hi = 7) {
  if (!s || !*s) return 0;
  char* end = nullptr;
  const long v = strtol(s, &end, 10);
  if (end == s || *end) return 0;
  return v < 1 ? 0 : (int)std::min<long>(v, hi);
}

// the option when it is given (0 too: as many as the MTP's, whatever the variable says; -1 = not given), else the
// variable's
inline int cap(int opt, int env, int hi = 7) { return std::clamp(opt >= 0 ? opt : env, 0, hi); }

}  // namespace copydraft
