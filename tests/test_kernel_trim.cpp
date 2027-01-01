// A source with every kernel but one taken out (src/kernel_trim.h), host only: small sources, then every kernel of the
// engine's own files as KernelParts and Engine::kernel_source put them together: the same number of lines, the same
// preprocessor lines but the loop pragmas, the kernel itself unchanged, and nothing cut but whole kernels.
// Build: .\build.ps1 tests\test_kernel_trim.cpp   Run: .\bin\test_kernel_trim.exe   (from the repository; ALL OK)
// Linux: g++ -std=c++20 -O1 tests/test_kernel_trim.cpp -o /tmp/test_kernel_trim && /tmp/test_kernel_trim
// With arguments KERNEL FILE...: the files as one source, trimmed to KERNEL, on stdout (to compile with ocloc).
#include "../src/kernel_trim.h"
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

static std::string read(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}
static long lines(const std::string& s) { return (long)std::count(s.begin(), s.end(), '\n'); }
// the preprocessor lines, without the loop pragmas
static std::string directives(const std::string& s) {
  const std::string c = ktrim::blank_comments(s);
  std::string out;
  for (size_t i = 0; i < c.size();) {
    size_t w = i;
    while (w < c.size() && (c[w] == ' ' || c[w] == '\t')) ++w;
    if (w < c.size() && c[w] == '#') {
      const size_t e = ktrim::directive_end(c, w);
      const std::string t = c.substr(w, e - w);
      if (t.find("#pragma unroll") == std::string::npos) out += t;
      i = e;
    } else {
      const size_t nl = c.find('\n', i);
      i = nl == std::string::npos ? c.size() : nl + 1;
    }
  }
  return out;
}

int main(int argc, char** argv) {
  if (argc > 2) {
    std::string s;
    for (int i = 2; i < argc; ++i) s += read(argv[i]) + (i + 1 < argc ? "\n" : "");
    const std::string t = ktrim::keep_one(s, argv[1]);
    fwrite(t.data(), 1, t.size(), stdout);
    return 0;
  }
  using ktrim::keep_one;
  int n = 0;
  // two kernels and a helper; attributes in front, or between the words
  CHECK(keep_one("int h() { return 1; }\n__kernel void a(int x) {\n  h();\n}\n__kernel void b() { }\n", "b", &n) ==
        "int h() { return 1; }\n\n\n\n__kernel void b() { }\n" && n == 1);
  CHECK(keep_one("__attribute__((intel_reqd_sub_group_size(16)))\n__kernel void a() {}\nint k;\n__kernel void b() {}",
                 "b") == "\n\nint k;\n__kernel void b() {}");
  CHECK(keep_one("__kernel __attribute__((x(1, 1)))\nvoid a() {}\n__kernel void b() {}", "b") ==
        "\n\n__kernel void b() {}");
  // a kernel not there: nothing taken out
  CHECK(keep_one("__kernel void a() {}\n", "c", &n) == "__kernel void a() {}\n" && n == 0);
  // preprocessor lines in a body stay, continued ones whole; the loop pragmas go
  CHECK(keep_one("__kernel void a() {\n#define M(x) \\\n  { x; }\n#pragma unroll\n  for (;;) M(1)\n"
                 "#undef M\n}\n__kernel void b() {}", "b") ==
        "\n#define M(x) \\\n  { x; }\n\n\n#undef M\n\n__kernel void b() {}");
  // the branches of an #if in the argument list, each with its own brace; a brace of one branch only: kept
  CHECK(keep_one("__kernel void a(int x\n#if A\n  , int y) {\n#else\n"
                 "  ) {\n#endif\n}\n__kernel void b() {}", "b", &n) ==
        "\n#if A\n\n#else\n\n#endif\n\n__kernel void b() {}" && n == 1);
  keep_one("__kernel void a() {\n#if A\n  if (x) {\n#endif\n"
           "  y;\n#if A\n  }\n#endif\n}\n__kernel void b() {}", "b", &n);
  CHECK(n == 0);
  // inside a loop: braces opened and closed under the same condition, it goes; closed under another one, kept
  keep_one("__kernel void a() {\n  for (;;) {\n#ifdef A\n  if (x) {\n#endif\n"
           "  y;\n#ifdef A\n  }\n#endif\n  }\n}\n__kernel void b() {}", "b", &n);
  CHECK(n == 1);
  keep_one("__kernel void a() {\n#ifdef A\n  if (x) {\n#endif\n"
           "  y;\n#ifdef B\n  }\n#endif\n}\n__kernel void b() {}", "b", &n);
  CHECK(n == 0);
  // an #if that crosses its bounds: kept
  keep_one("#if A\n__kernel void a(int x)\n#else\n__kernel void a(long x)\n#endif\n{ }\n__kernel void b() {}", "b", &n);
  CHECK(n == 0);
  // a kernel in a branch goes, the branch stays; both forms of one name
  CHECK(keep_one("#if A\n__kernel void a() { 1; }\n#else\n__kernel void a() { 2; }\n"
                 "#endif\n__kernel void b() {}", "b", &n) ==
        "#if A\n\n#else\n\n#endif\n__kernel void b() {}" && n == 2);
  CHECK(keep_one("#if A\n__kernel void a() { 1; }\n#else\n__kernel void a() { 2; }\n"
                 "#endif\n__kernel void b() {}", "a", &n) ==
        "#if A\n__kernel void a() { 1; }\n#else\n__kernel void a() { 2; }\n"
                 "#endif\n" && n == 1);
  // called by another kernel or a macro: kept; named in a comment only: not
  keep_one("__kernel void a() {}\n__kernel void b() { a(); }", "b", &n);
  CHECK(n == 0);
  keep_one("// a() is first\n__kernel void a() { /* } */ char c = '}'; }\n__kernel void b() {}", "b", &n);
  CHECK(n == 1);
  // a macro's use in front of it (it may make helpers): kept
  keep_one("DEF(f)\n__kernel void a() {}\n__kernel void b() {}", "b", &n);
  CHECK(n == 0);

  // the engine's own files, put together as the engine does (KernelParts::kOps / kDecode; the others alone)
  const std::string d = "zero/kernels/";
  const std::vector<std::vector<const char*>> sets = {
      {"ops.cl", "gemm/tile.h.cl", "ops_attn.cl", "ops_attn_g.cl", "ops_vit.cl", "ops_flashnext.cl", "ops_dflash.cl",
       "ops_gdn.cl", "ops_mamba.cl", "ops_ds41.cl", "ink_conv.h.cl", "ops_inkling.cl"},
      {"ink_conv.h.cl", "decode.cl", "decode_moe.cl"},
      {"gemm/tile.h.cl", "attn_x.cl", "ops.cl", "gemm/tile.h.cl", "ops_attn.cl"},
      {"gemm/tile.h.cl", "gdn_x.cl"}, {"gemm/tile.h.cl", "gdn_ahead.cl"}, {"gdn_xm.cl"},
      {"rot.cl", "gdn_xm.cl"}, {"gemm/tile.h.cl", "hc_x.cl"},
      {"gemm/tile.h.cl", "gemm_w8x.cl"}, {"gemm/tile.h.cl", "vit_x.cl"}, {"gemm/tile.h.cl", "ink_attn_x8.cl"},
      {"gemm.cl"}, {"gemm_x16.cl"}, {"gemm_x8.cl"}, {"gemm_xw.cl"}, {"gemm_xw8.cl"}, {"moe.cl"}, {"moe_one.cl"},
      {"moe_xm.cl"}, {"moe_xe.cl"}, {"hc_xm.cl"},
      {"rot.cl", "h8.cl"}, {"tp.cl"}, {"whisper.cl"}, {"asr.cl"}};
  ktrim::Trimmer trimmer;
  double ms = 0;
  int calls = 0;
  for (const auto& set : sets) {
    std::string src;
    for (const char* f : set) {
      const std::string t = read(d + f);
      CHECK(!t.empty());
      src += t;
    }
    const ktrim::Scan sc = ktrim::scan(src);
    size_t defs = 0;
    for (const auto& kv : sc.kernels) defs += (size_t)kv.second;
    std::string kept;
    for (const auto& kv : sc.kernels) {
      const auto t0 = std::chrono::steady_clock::now();
      int cut = 0;
      const std::string t = trimmer.keep(src, kv.first);
      ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      ++calls;
      if (keep_one(src, sc, kv.first, &cut) != t)
        printf("FAIL %s: another text from the kept scan\n", kv.first.c_str()), ++fails;
      const ktrim::Scan st = ktrim::scan(t);
      size_t left = 0;
      for (const auto& k : st.kernels) left += (size_t)k.second;
      bool ok = lines(t) == lines(src) && directives(t) == directives(src) && st.kernels.count(kv.first) &&
                st.kernels.at(kv.first) == kv.second && left + (size_t)cut == defs;
      for (const auto& a : sc.defs)  // (its own text, unchanged)
        if (a.name == kv.first && t.find(src.substr(a.a, a.b - a.a)) == std::string::npos) ok = false;
      if (!ok) printf("FAIL %s, kernel %s\n", set.back(), kv.first.c_str()), ++fails;
    }
    // (kernels the trim cannot take out: each costs its compile time in every build of its file)
    std::unordered_map<std::string, int> sure;
    for (const auto& a : sc.defs) ++sure[a.name];
    for (const auto& kv : sc.kernels)
      if (sure[kv.first] != kv.second) kept += " " + kv.first;
    printf("%-18s %3zu kernels, bounds not certain:%s\n", set.back(), defs, kept.empty() ? " none" : kept.c_str());
  }
  printf("%d sources trimmed, %.2f ms each\n", calls, ms / calls);
  printf(fails ? "%d FAILED\n" : "ALL OK\n", fails);
  return fails ? 1 : 0;
}
