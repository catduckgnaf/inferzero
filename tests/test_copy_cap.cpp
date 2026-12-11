// The cap on copy drafts (src/copy_cap.h): the variable's values, the option over the variable, 0 (not set) staying
// 0, which is how copy drafting took the MTP's draft count before the cap; the memory plan's key part (set only when
// a cap applies, so the keys of before stay), and the start's warnings and line. No GPU needed.
//   .\build.ps1 tests\test_copy_cap.cpp; .\bin\test_copy_cap.exe   (ALL OK)
#include "../src/copy_cap.h"
#include <cstdio>
#include <string>

static int fails = 0;

static void check(bool ok, const std::string& what) {
  if (!ok) {
    ++fails;
    printf("FAIL %s\n", what.c_str());
  }
}

int main() {
  using namespace copydraft;
  check(cap_from_env(nullptr) == 0, "unset: 0");
  check(cap_from_env("") == 0, "empty: 0");
  check(cap_from_env("0") == 0, "0: not set");
  check(cap_from_env("-2") == 0, "negative: not set");
  check(cap_from_env("abc") == 0, "text: not set");
  check(cap_from_env("2x") == 0, "trailing text: not set");
  check(cap_from_env("1") == 1, "1");
  check(cap_from_env("3") == 3, "3");
  check(cap_from_env("7") == 7, "7");
  check(cap_from_env("9") == 0, "above the most: ignored, with a warning");
  check(cap_from_env("99999999999999999999") == 0, "a huge number: ignored");
  check(env_valid(nullptr) && env_valid("") && env_valid("0") && env_valid("7"), "valid values");
  check(!env_valid("abc") && !env_valid("9") && !env_valid("-1") && !env_valid("2x") && !env_valid("1.5"),
        "invalid values");
  check(cap(-1, 0) == 0, "neither set: 0 (the MTP's count, as before)");
  check(cap(-1, 4) == 4, "the variable alone");
  check(cap(0, 4) == 0, "an explicit 0 wins over the variable");
  check(cap(0, 0) == 0, "0 and 0");
  check(cap(2, 0) == 2, "the option alone");
  check(cap(2, 4) == 2, "the option wins over the variable");
  check(cap(9, 0) == 7, "an option above the most: the most");
  check(cap(-1, 5) == 5, "not given: the variable");

  // the memory plan's key: only where a cap applies
  check(key_part(true, -1, nullptr).empty(), "key: no cap, the key of before");
  check(key_part(true, 0, "5").empty(), "key: an explicit 0 over the variable, the key of before");
  check(key_part(true, -1, "abc").empty() && key_part(true, -1, "9").empty(), "key: a bad variable, the key of before");
  check(key_part(false, 5, "3").empty(), "key: copy drafting off, the key of before");
  check(key_part(true, 5, nullptr) == "cd5|", "key: the option");
  check(key_part(true, -1, "7") == "cd7|", "key: the variable");
  check(key_part(true, 3, "7") == "cd3|", "key: the option over the variable");
  check(key_part(true, 5, nullptr) != key_part(true, 7, nullptr), "key: a cap of 5 and of 7 are other plans");

  // the start's warnings and line
  check(warnings(true, -1, nullptr).empty() && warnings(true, 3, "5").empty(), "no warning: on, nothing wrong");
  check(warnings(false, -1, nullptr).empty() && warnings(false, 0, nullptr).empty(), "no warning: off, no cap");
  auto w4 = warnings(false, 4, nullptr);
  check(w4.size() == 1 && w4[0].find("--copy-draft") != std::string::npos,
        "warning: --copy-drafts without --copy-draft");
  check(warnings(false, -1, "5").size() == 1, "warning: ARC_COPY_DRAFTS without copy drafting");
  check(warnings(false, 0, "5").empty(), "no warning: an explicit 0 over the variable, off");
  check(warnings(true, -1, "abc").size() == 1 && warnings(true, -1, "abc")[0].find("abc") != std::string::npos,
        "warning: ARC_COPY_DRAFTS=abc");
  check(warnings(true, -1, "9").size() == 1, "warning: ARC_COPY_DRAFTS=9");
  check(warnings(false, -1, "9").size() == 1, "warning: ARC_COPY_DRAFTS=9, copy drafting off: the bad value only");
  check(warnings(false, 2, "abc").size() == 2, "warnings: both");
  check(start_line(5) == "copy drafting: at most 5 drafts a step", "start line");
  check(start_line(1) == "copy drafting: at most 1 draft a step", "start line, one");
  check(start_line(0).empty(), "no start line without a cap");

  if (fails) {
    printf("%d failed\n", fails);
    return 1;
  }
  printf("ALL OK\n");
  return 0;
}
