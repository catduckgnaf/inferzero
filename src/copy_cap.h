// The cap on copy drafts a step (--copy-drafts N, ARC_COPY_DRAFTS=N), host only: tests/test_copy_cap.cpp.
// 0 is "not set": copy drafting takes as many drafts as the MTP's (--mtp-drafts), as it did before the cap.
#pragma once
#include <algorithm>
#include <cstdlib>
#include <string>
#include <vector>

namespace copydraft {

// ARC_COPY_DRAFTS is usable when it is a whole number 0 to `hi`; unset and empty count as unset
inline bool env_valid(const char* s, int hi = 7) {
  if (!s || !*s) return true;
  char* end = nullptr;
  const long v = strtol(s, &end, 10);
  return end != s && !*end && v >= 0 && v <= hi;
}

// ARC_COPY_DRAFTS: a whole number 1 to `hi`; anything else (unset, empty, 0, negative, text, above `hi`) is 0
inline int cap_from_env(const char* s, int hi = 7) {
  if (!s || !*s || !env_valid(s, hi)) return 0;
  return (int)strtol(s, nullptr, 10);
}

// the option when it is given (0 too: as many as the MTP's, whatever the variable says; -1 = not given), else the
// variable's
inline int cap(int opt, int env, int hi = 7) { return std::clamp(opt >= 0 ? opt : env, 0, hi); }

// the cap that applies to a start from its options, as ctx_key and the warnings see it (copy drafting on or not)
inline int cap_of(bool on, int opt, const char* env, int hi = 7) {
  return on ? cap(opt, cap_from_env(env, hi), hi) : 0;
}

// ctx_key's part (tools/server_catalog.h): the memory plan sizes its draft buffers by the larger of the MTP drafts and
// the cap, so a plan made with a cap is another plan. Empty when no cap is set: the keys of before stay as they were
inline std::string key_part(bool on, int opt, const char* env, int hi = 7) {
  const int c = cap_of(on, opt, env, hi);
  return c > 0 ? "cd" + std::to_string(c) + "|" : std::string();
}

// what to say at the start about the cap, one line each (the engine logs them as warnings): a cap given without copy
// drafting, and a variable that is not 0 to `hi`
inline std::vector<std::string> warnings(bool on, int opt, const char* env, int hi = 7) {
  std::vector<std::string> w;
  if (!env_valid(env, hi))
    w.push_back(std::string("ARC_COPY_DRAFTS=") + env + ": expected 0 to " + std::to_string(hi) + "; ignored");
  if (!on) {
    if (opt > 0) w.push_back("--copy-drafts " + std::to_string(opt) + " has no effect without --copy-draft");
    else if (opt < 0 && cap_from_env(env, hi) > 0)
      w.push_back("ARC_COPY_DRAFTS has no effect without --copy-draft (or ARC_COPY_DRAFT=1)");
  }
  return w;
}

// the start line when a cap is in use (`cap` as the engine resolved it, 0 = none)
inline std::string start_line(int cap) {
  return cap > 0 ? "copy drafting: at most " + std::to_string(cap) + (cap == 1 ? " draft" : " drafts") + " a step"
                 : std::string();
}

}  // namespace copydraft
