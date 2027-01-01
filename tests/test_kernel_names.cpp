// The kernels a source defines (src/kernel_names.h), host only: attributes between "__kernel" and "void", and every
// kernel file of zero/kernels: each line that starts with "__kernel" gives a name. A name that is missed compiles the
// whole set of ops files for one small kernel (the logits' compaction, ~19 s on a 125H, until 2026-12-27).
// Build: .\build.ps1 tests\test_kernel_names.cpp   Run: .\bin\test_kernel_names.exe   (from the repository; ALL OK)
// Linux: g++ -std=c++20 -O1 tests/test_kernel_names.cpp -o /tmp/test_kernel_names && /tmp/test_kernel_names
#include "../src/kernel_names.h"
#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

int main() {
  using V = std::vector<std::string>;
  CHECK(knames::find("__kernel void a(int x) {}\n__kernel  void\nb (int y) {}") == (V{"a", "b"}));
  CHECK(knames::find("__kernel __attribute__((reqd_work_group_size(256, 1, 1)))\nvoid c(int x) {}") == V{"c"});
  CHECK(knames::find("__kernel __attribute__((x(1))) __attribute__((y(16)))\nvoid d(") == V{"d"});
  CHECK(knames::find("// a __kernel of its own\n__kernel void e(") == V{"e"});
  CHECK(knames::find("").empty());
  CHECK(knames::find("__kernel").empty());
  CHECK(knames::find("__kernel __attribute__((never closed").empty());
  CHECK(knames::find("__kernel void").empty());

  size_t files = 0, all = 0;
  bool lg = false, dfl = false;
  for (const auto& e : std::filesystem::recursive_directory_iterator("zero/kernels")) {
    if (e.path().extension() != ".cl") continue;
    std::ifstream f(e.path(), std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string src = ss.str();
    const V names = knames::find(src);
    size_t lines = src.rfind("__kernel", 0) == 0 ? 1 : 0;
    for (size_t i = src.find("\n__kernel"); i != std::string::npos; i = src.find("\n__kernel", i + 1)) ++lines;
    if (names.size() < lines) {
      printf("FAIL %s: %zu lines start with __kernel, %zu names\n", e.path().string().c_str(), lines, names.size());
      ++fails;
    }
    const std::string file = e.path().filename().string();
    auto has = [&](const char* n) { return std::find(names.begin(), names.end(), n) != names.end(); };
    if (file == "ops.cl") lg = has("lg_max") && has("lg_hist") && has("lg_compact");
    if (file == "ops_dflash.cl") dfl = has("dfl_norm_rope");
    ++files, all += names.size();
  }
  CHECK(files > 0);
  CHECK(lg);
  CHECK(dfl);
  printf("%zu kernels in %zu files\n", all, files);
  printf(fails ? "%d FAILED\n" : "ALL OK\n", fails);
  return fails ? 1 : 0;
}
