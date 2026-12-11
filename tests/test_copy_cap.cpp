// The cap on copy drafts (src/copy_cap.h): the variable's values, the option over the variable, and 0 (not set) staying
// 0, which is how copy drafting took the MTP's draft count before the cap. No GPU needed.
//   .\\build.ps1 tests\\test_copy_cap.cpp; .\\bin\\test_copy_cap.exe   (ALL OK)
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
  check(cap_from_env("12") == 7, "above the most: the most");
  check(cap_from_env("99999999999999999999") == 7, "a huge number: the most");
  check(cap(-1, 0) == 0, "neither set: 0 (the MTP's count, as before)");
  check(cap(-1, 4) == 4, "the variable alone");
  check(cap(0, 4) == 0, "an explicit 0 wins over the variable");
  check(cap(0, 0) == 0, "0 and 0");
  check(cap(2, 0) == 2, "the option alone");
  check(cap(2, 4) == 2, "the option wins over the variable");
  check(cap(9, 0) == 7, "an option above the most: the most");
  check(cap(-1, 5) == 5, "not given: the variable");
  if (fails) {
    printf("%d failed\n", fails);
    return 1;
  }
  printf("ALL OK\n");
  return 0;
}
