// The HC mixer rows' form (zero/hc_rows.h, issue #217) against the way it was chosen before: the whole matrix in f32,
// requantized, read back and compared. Also the bytes a load on paper counts against the bytes the conversions make.
// CPU only. Build: .\build.ps1 tests\test_hc_rows.cpp   Run: .\bin\test_hc_rows.exe   (prints ALL OK)
// test_hc_rows FILE.gguf: every HC mixer of a Flash Next / Qwen4 file, with both times
#include "../zero/hc_rows.h"
#include <chrono>
#include <cstdio>
#include <random>
#include <string>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)
using hcrows::Form;

// as Engine::hc_mixer_weight chose until 2026-12-16, with Q4_K's own form (Q4S) since 2026-12-22
static Form before(const hcrows::Src& src, int N, int K, bool q8ok) {
  std::vector<float> v((size_t)N * K, 0.0f);
  size_t n0 = 0;
  bool own = true;
  for (const GgufTensor* t : src) {
    if (!t) continue;
    const size_t n = (size_t)t->dims[1], kt = (size_t)t->dims[0];
    std::vector<float> a(n * kt);
    dequant_row(t->type, t->data, (int)a.size(), a.data());
    for (size_t i = 0; i < n; ++i) memcpy(&v[(n0 + i) * K], &a[i * kt], kt * 4);
    own = own && t->type == GGML_Q8_0;
    n0 += n;
  }
  if (hcrows::bf16_exact(v.data(), v.size())) return Form::BF16;
  if (!q8ok) return Form::F32;
  if (own) return Form::Q8;  // (its own blocks give the same values: the same function on the same bytes)
  const auto q = quantize_rows_q8_0(v.data(), N, K);
  std::vector<float> r(v.size());
  dequant_row(GGML_Q8_0, q.data(), (int)r.size(), r.data());
  if (memcmp(r.data(), v.data(), v.size() * 4) == 0) return Form::Q8;
  if (src.size() != 1 || src[0]->dims[0] != (uint64_t)K || K % 256) return Form::F32;
  DecodedSB o;
  if (src[0]->type == GGML_Q4_K) {
    for (size_t s = 0; s < v.size() / 256; ++s) {
      decode_sb(GGML_Q4_K, src[0]->data + s * gguf_sb_bytes(GGML_Q4_K), o);
      for (int e = 0; e < 256; ++e) {
        const float back = o.d * (float)o.sc[e / 32] * (float)o.q[e] - o.dmin * (float)o.mn[e / 32];
        if (memcmp(&back, &v[s * 256 + e], 4) != 0) return Form::F32;
      }
    }
    return Form::Q4S;
  }
  if (src[0]->type != GGML_Q6_K) return Form::F32;
  for (size_t s = 0; s < v.size() / 256; ++s) {
    decode_sb(GGML_Q6_K, src[0]->data + s * gguf_sb_bytes(GGML_Q6_K), o);
    for (int e = 0; e < 256; ++e) {
      const float sc = o.d * o.sc6[e / 16], back = sc * (float)(o.q[e] - 32);
      if (memcmp(&back, &v[s * 256 + e], 4) != 0) return Form::F32;
    }
  }
  return Form::Q8S;
}

struct Mat {
  std::vector<uint8_t> b;
  GgufTensor t;
};
static std::mt19937 rng(7);
// a matrix of random blocks with a usable scale (floats: random values; exact: ones that BF16 holds)
static Mat make(uint32_t type, int N, int K, bool exact = false) {
  Mat m;
  int blk = 0, bytes = 0;
  ggml_block_info(type, blk, bytes);
  m.b.resize((size_t)N * K / blk * bytes);
  for (auto& x : m.b) x = (uint8_t)rng();
  const size_t nb = m.b.size() / bytes;
  const uint16_t half = f32_to_fp16(0.0123f);
  for (size_t i = 0; i < nb; ++i) {
    uint8_t* p = m.b.data() + i * bytes;
    if (type == GGML_F32) {
      const float f = exact ? (float)((int)(rng() % 255) - 127) / 64.0f : (float)(rng() % 100000) * 1.2345e-5f;
      memcpy(p, &f, 4);
    } else if (type == GGML_F16) {
      const uint16_t h = f32_to_fp16((float)(rng() % 1000) * 0.00137f);
      memcpy(p, &h, 2);
    } else if (type == GGML_BF16) {
      const uint16_t h = (uint16_t)(0x3c00 + rng() % 512);
      memcpy(p, &h, 2);
    } else if (type == GGML_Q6_K) {
      memcpy(p + 208, &half, 2);
    } else if (type == GGML_Q8_0) {
      memcpy(p, &half, 2);
    } else if (type == GGML_Q5_K || type == GGML_Q4_K) {
      memcpy(p, &half, 2);
      memcpy(p + 2, &half, 2);
    }
  }
  m.t.name = ggml_type_name(type);
  m.t.type = type;
  m.t.dims = {(uint64_t)K, (uint64_t)N};
  m.t.nbytes = m.b.size();
  return m;
}
static const GgufTensor* at(Mat& m) {
  m.t.data = m.b.data();
  return &m.t;
}
static Form same(const hcrows::Src& src, int N, int K) {
  for (bool q8 : {false, true}) {
    const Form a = hcrows::form(src, N, K, q8), b = before(src, N, K, q8);
    if (a == b) continue;
    printf("FAIL %s [%d][%d] q8 %d: form %d, before %d\n", src[0]->name.c_str(), N, K, q8, (int)a, (int)b);
    ++fails;
  }
  return hcrows::form(src, N, K, true);
}

static void file(const char* path) {
  const GgufFile f(path);
  auto ms = [](auto d) { return std::chrono::duration<double, std::milli>(d).count(); };
  double t_new = 0, t_old = 0;
  int n[5] = {}, all = 0;
  for (const GgufTensor& t : f.tensors) {
    if (t.name.find("hc_") == std::string::npos || t.dims.size() != 2 || t.dims[1] < 2) continue;
    const int K = (int)t.dims[0], N = (int)t.dims[1];
    const auto t0 = std::chrono::steady_clock::now();
    const Form a = hcrows::form({&t}, N, K, true);
    const auto t1 = std::chrono::steady_clock::now();
    const Form b = before({&t}, N, K, true);
    t_new += ms(t1 - t0);
    t_old += ms(std::chrono::steady_clock::now() - t1);
    if (a != b) printf("FAIL %s: form %d, before %d\n", t.name.c_str(), (int)a, (int)b), ++fails;
    ++n[(int)a], ++all;
  }
  printf("%d mixer tensors: %d Q8_0, %d Q8 with Q6_K's scales, %d Q4_K's steps, %d BF16, %d f32; chosen in %.0f ms, "
         "before %.0f ms\n", all, n[0], n[1], n[4], n[2], n[3], t_new, t_old);
}

static void forms() {
  const int N = 160, K = 512;
  Mat bf = make(GGML_BF16, N, K), q8 = make(GGML_Q8_0, N, K), q6 = make(GGML_Q6_K, N, K), q5 = make(GGML_Q5_K, N, K);
  Mat q4 = make(GGML_Q4_K, N, K);
  Mat f16 = make(GGML_F16, N, K), f32 = make(GGML_F32, N, K), fex = make(GGML_F32, N, K, true);
  CHECK(same({at(bf)}, N, K) == Form::BF16);
  CHECK(same({at(q8)}, N, K) == Form::Q8);
  CHECK(same({at(q6)}, N, K) == Form::Q8S);
  CHECK(same({at(q5)}, N, K) == Form::F32);
  CHECK(same({at(q4)}, N, K) == Form::Q4S);
  CHECK(same({at(q4), nullptr}, N, K) == Form::F32);  // (Q4S, as Q8S, for a matrix of one tensor only)
  CHECK(same({at(f32)}, N, K) == Form::F32);
  CHECK(same({at(fex)}, N, K) == Form::BF16);
  same({at(f16)}, N, K);
  // only the last value decides
  const float odd = 0.1f;
  memcpy(fex.b.data() + fex.b.size() - 4, &odd, 4);
  CHECK(same({at(fex)}, N, K) == Form::F32);
  // two tensors one below the other with zero rows under them, as load_hc_down makes them; a padded row length
  Mat inj = make(GGML_Q8_0, 4, K), inj5 = make(GGML_Q5_K, 4, K), injb = make(GGML_BF16, 4, K);
  Mat nar = make(GGML_Q8_0, N, 320);
  CHECK(same({at(q8), at(inj)}, 176, K) == Form::Q8);
  CHECK(same({at(q8), nullptr}, 160, K) == Form::Q8);
  CHECK(same({at(q8), at(inj5)}, 176, K) == Form::F32);
  CHECK(same({at(bf), at(injb)}, 176, K) == Form::BF16);
  CHECK(same({at(bf), at(inj)}, 176, K) == Form::F32);
  CHECK(same({at(q6), nullptr}, 160, K) == Form::F32);  // (as before: Q8S for a matrix of one tensor only)
  CHECK(same({at(nar)}, N, K) == Form::Q8);
  // f32 values that Q8_0 blocks gave: requantizing may bring every one back
  Mat m = make(GGML_F32, N, K);
  std::vector<float> src((size_t)N * K), v(src.size());
  for (size_t i = 0; i < src.size(); ++i)
    src[i] = (i % 32 ? (float)((int)(rng() % 255) - 127) : 127.0f) * 0.00390625f * 1.0009765625f;
  const auto q = quantize_rows_q8_0(src.data(), N, K);
  dequant_row(GGML_Q8_0, q.data(), N * K, v.data());
  memcpy(m.b.data(), v.data(), m.b.size());
  CHECK(same({at(m)}, N, K) == Form::Q8);
  // the Q8S bytes: the size counted, and the values back
  std::vector<uint8_t> out;
  CHECK(hcrows::exact_rows(*at(q6), &out) && out.size() == (size_t)N * (K / 256) * hcrows::kQ8sBytes);
  dequant_row(GGML_Q6_K, q6.b.data(), N * K, v.data());
  bool eq = true;
  for (size_t i = 0; i < v.size(); ++i) {
    float sc;
    memcpy(&sc, &out[i / 256 * 320 + i % 256 / 16 * 4], 4);
    eq = eq && sc * (float)(int8_t)out[i / 256 * 320 + 64 + i % 256] == v[i];
  }
  CHECK(eq);
  // the Q6S bytes (ARC_HC_Q6S): the size, and every value back bit for bit as the kernels compute it (d x sc x q)
  hcrows::q6s_rows(*at(q6), out);
  CHECK(out.size() == (size_t)N * (K / 256) * hcrows::kQ6sBytes);
  eq = true;
  for (size_t i = 0; i < v.size(); ++i) {
    const uint8_t* p = &out[i / 256 * 224];
    const int g = (int)(i % 256 / 16), h = (int)(i % 16 / 4), j = (int)(i % 4);
    float d;
    uint32_t w[3];
    memcpy(&d, p, 4);
    memcpy(w, p + 32 + 12 * g, 12);
    const int q = (int)((w[h / 2] >> (8 * j + 4 * (h % 2)) & 15) | (w[2] >> (8 * j + 2 * h) & 3) << 4) - 32;
    const float back = d * (float)(int8_t)p[16 + g] * (float)q;
    eq = eq && memcmp(&back, &v[i], 4) == 0;
  }
  CHECK(eq);
  // the Arc 140T / 130T (f32 rows refused): what loads requantized, and which route a prompt chunk's mixer takes
  for (int i = 0; i < 5; ++i) {
    const Form f = (Form)i;
    for (int m = 0; m < 4; ++m) {
      const bool exact = m & 1, can = m & 2;
      CHECK(!hcrows::requantized(f, false, exact, can));  // (the other kinds: never)
      CHECK(hcrows::requantized(f, true, exact, can) == (f == Form::F32 || (f == Form::Q4S && !(exact && can))));
    }
  }
  for (int on = 0; on < 2; ++on) {
    CHECK(hcrows::int8_route(true, on != 0, true));  // (Q4S there: the int8 GEMMs, ARC_HC_W8=0 included)
    CHECK(hcrows::int8_route(true, on != 0, false) == (on != 0));
    CHECK(!hcrows::int8_route(false, on != 0, false));
  }
  // the Q4S bytes: the size, and every value back bit for bit as the kernels compute it (s x q - m)
  CHECK(hcrows::exact_rows(*at(q4), &out) && out.size() == (size_t)N * (K / 256) * hcrows::kQ4sBytes);
  dequant_row(GGML_Q4_K, q4.b.data(), N * K, v.data());
  eq = true;
  int mins = 0;
  for (size_t i = 0; i < v.size(); ++i) {
    const uint8_t* p = &out[i / 256 * 192];
    const int e = (int)(i % 256);
    float s, m;
    memcpy(&s, p + e / 32 * 4, 4);
    memcpy(&m, p + 32 + e / 32 * 4, 4);
    const float back = s * (float)((p[64 + e / 2] >> (4 * (e % 2))) & 0xF) - m;
    eq = eq && memcmp(&back, &v[i], 4) == 0;
    mins += m != 0.0f;
  }
  CHECK(eq && mins > 0);
}

// the sizes a load on paper counts (src/quants.h) against the rows the conversions make
static void sizes() {
  for (int n : {16, 48, 1040})
    for (int k : {256, 512, 768}) {
      const Mat m = make(GGML_F16, n, k);
      const std::vector<float> v((size_t)n * k, 0.5f);
      CHECK(requant_rows_q8_0(GGML_F16, m.b.data(), (size_t)k * 2, n, k).size() == matrix_bytes(GGML_Q8_0, n, k));
      CHECK(requant_rows(GGML_Q4_0, GGML_F16, m.b.data(), (size_t)k * 2, n, k).size() ==
            matrix_bytes(GGML_Q4_0, n, k));
      CHECK(quantize_rows_q8_0(v.data(), n, k).size() == matrix_bytes(GGML_Q8_0, n, k));
      CHECK(quantize_rows_q4_0(v.data(), n, k).size() == matrix_bytes(GGML_Q4_0, n, k));
      CHECK(quantize_rows_q5_0(v.data(), n, k).size() == matrix_bytes(GGML_Q5_0, n, k));
      const Mat q = make(GGML_Q8_0, n, k);
      RepackedWeight r;
      repack_rows(GGML_Q8_0, q.b.data(), k, 0, n, r);
      const RepackedWords w = repacked_words(GGML_Q8_0, n, k);
      CHECK(r.wq.size() == w.q && r.wh.size() == w.h);
    }
}

int main(int argc, char** argv) {
  if (argc > 1) {
    file(argv[1]);
  } else {
    forms();
    sizes();
  }
  printf(fails ? "%d FAILED\n" : "ALL OK\n", fails);
  return fails ? 1 : 0;
}
