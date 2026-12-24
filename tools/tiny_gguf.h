// The tiny synthetic models' shared parts (tools/make_tiny_inkling2.cpp, _glimmer.cpp, _gemma4.cpp): random numbers,
// an encoder for every GGUF type the engine reads (real quantizers for Q4_K / Q6_K / IQ4_XS / Q8_0 / IQ4_NL / NVFP4,
// random codes at the block's rms for the others), and the GGUF writer. Moved out of make_tiny_inkling2 on 2026-12-21,
// its files byte for byte the same.
#pragma once
#include "../src/log.h"  // (zlog: first, as gguf_pack.h's headers use it)
#include "../zero/gguf_pack.h"  // (zpack::Writer / put_kv)
#include "../src/quants.h"  // (f32_to_fp16, nvfp4_scale, dequant_row)
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tiny_gguf {

inline const uint32_t kNoType = 0xFFFFFFFFu;  // (no type option given: F32 is type 0)

// ---- random numbers: xoshiro256** seeded through splitmix64; normals by Box-Muller (as make_tiny_deepseek41)
struct Rng {
  uint64_t s[4];
  bool have = false;
  double spare = 0;
  explicit Rng(uint64_t seed) {
    for (auto& x : s) {
      seed += 0x9E3779B97F4A7C15ull;
      uint64_t z = seed;
      z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
      z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
      x = z ^ (z >> 31);
    }
  }
  static uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
  uint64_t next() {
    const uint64_t r = rotl(s[1] * 5, 7) * 9, t = s[1] << 17;
    s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t; s[3] = rotl(s[3], 45);
    return r;
  }
  double uniform() { return (double)(next() >> 11) * (1.0 / 9007199254740992.0); }
  double normal() {
    if (have) { have = false; return spare; }
    double u1;
    do u1 = uniform(); while (u1 <= 0);
    const double u2 = uniform(), r = std::sqrt(-2.0 * std::log(u1)), a = 6.283185307179586 * u2;
    spare = r * std::sin(a);
    have = true;
    return r * std::cos(a);
  }
};

typedef std::vector<float> F;

inline uint16_t f2bf(float f) {  // round to nearest even
  uint32_t u;
  memcpy(&u, &f, 4);
  return (uint16_t)((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
}
template <typename T> inline void put(std::vector<uint8_t>& o, T v) {
  const size_t n = o.size();
  o.resize(n + sizeof v);
  memcpy(&o[n], &v, sizeof v);
}

inline bool g_nvfp4_equal = false;  // (make_tiny_inkling2 --nvfp4-equal)

// NVFP4 (ggml type 40): per 16 values a UE4M3 scale s (value = kvalues_mxfp4[code] x s, s = ggml_ue4m3_to_fp32),
// chosen as the representable s nearest to amax / 12 (the largest code 12 then reaches about amax), the codes the
// nearest values; --nvfp4-equal: one scale for the whole 64-block, from its largest magnitude
inline void encode_nvfp4(const float* v, std::vector<uint8_t>& o) {
  static const int8_t kv[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
  auto pick_scale = [](double want) {  // the byte (0x00..0x7E) whose scale is nearest to want
    int best = 0;
    double bd = INFINITY;
    for (int c = 0; c < 0x7F; ++c) {
      const double d = std::fabs(nvfp4_scale((uint8_t)c) - want);
      if (d < bd) bd = d, best = c;
    }
    return (uint8_t)best;
  };
  uint8_t sc[4];
  double amax_all = 0;
  for (int i = 0; i < 64; ++i) amax_all = std::max(amax_all, (double)std::fabs(v[i]));
  for (int s = 0; s < 4; ++s) {
    double amax = 0;
    for (int i = 0; i < 16; ++i) amax = std::max(amax, (double)std::fabs(v[16 * s + i]));
    sc[s] = pick_scale((g_nvfp4_equal ? amax_all : amax) / 12.0);
  }
  for (int s = 0; s < 4; ++s) put<uint8_t>(o, sc[s]);
  for (int s = 0; s < 4; ++s) {
    const double d = nvfp4_scale(sc[s]);
    uint8_t q[16];
    for (int i = 0; i < 16; ++i) {
      const double y = d > 0 ? v[16 * s + i] / d : 0.0;
      int best = 0;
      double bd = INFINITY;
      for (int c = 0; c < 16; ++c) {
        const double dd = std::fabs(y - kv[c]);
        if (dd < bd) bd = dd, best = c;
      }
      q[i] = (uint8_t)best;
    }
    for (int j = 0; j < 8; ++j) put<uint8_t>(o, (uint8_t)(q[j] | (q[j + 8] << 4)));
  }
}

// (--exps-type: K-quant and IQ4_XS superblocks of 256, simple quantizers (not ggml's search): a valid file of the
//  type, the test being the engine against ref_forward on the same bytes; each superblock checked through the
//  engine's own dequant_row, so a layout slip stops here)
inline void encode_q4k(const float* v, std::vector<uint8_t>& o) {
  float sc[8], mn[8];
  for (int j = 0; j < 8; ++j) {
    float lo = 0, hi = 0;
    for (int i = 0; i < 32; ++i) lo = std::min(lo, v[32 * j + i]), hi = std::max(hi, v[32 * j + i]);
    sc[j] = (hi - lo) / 15.0f;
    mn[j] = -lo;
  }
  float msc = 0, mmn = 0;
  for (int j = 0; j < 8; ++j) msc = std::max(msc, sc[j]), mmn = std::max(mmn, mn[j]);
  const uint16_t dh = f32_to_fp16(msc / 63.0f), mh = f32_to_fp16(mmn / 63.0f);
  const float d = fp16_to_f32(dh), dmin = fp16_to_f32(mh);
  uint8_t ls[8], lm[8];
  for (int j = 0; j < 8; ++j) {
    ls[j] = (uint8_t)std::clamp((int)std::lround(d > 0 ? sc[j] / d : 0.0f), 0, 63);
    lm[j] = (uint8_t)std::clamp((int)std::lround(dmin > 0 ? mn[j] / dmin : 0.0f), 0, 63);
  }
  uint8_t s12[12] = {};
  for (int j = 0; j < 4; ++j) {
    s12[j] = (uint8_t)(ls[j] | ((ls[j + 4] >> 4) << 6));
    s12[j + 4] = (uint8_t)(lm[j] | ((lm[j + 4] >> 4) << 6));
    s12[j + 8] = (uint8_t)((ls[j + 4] & 15) | ((lm[j + 4] & 15) << 4));
  }
  put<uint16_t>(o, dh);
  put<uint16_t>(o, mh);
  for (uint8_t b : s12) put<uint8_t>(o, b);
  auto q = [&](int j, int i) {
    const float s = d * ls[j];
    return std::clamp((int)std::lround(s > 0 ? (v[32 * j + i] + dmin * lm[j]) / s : 0.0f), 0, 15);
  };
  for (int c = 0; c < 4; ++c)
    for (int i = 0; i < 32; ++i) put<uint8_t>(o, (uint8_t)(q(2 * c, i) | (q(2 * c + 1, i) << 4)));
}
inline void encode_q6k(const float* v, std::vector<uint8_t>& o) {
  float sc[16], ms = 0;
  for (int s = 0; s < 16; ++s) {
    float a = 0;
    for (int i = 0; i < 16; ++i) a = std::max(a, std::fabs(v[16 * s + i]));
    sc[s] = a / 31.0f;
    ms = std::max(ms, sc[s]);
  }
  const uint16_t dh = f32_to_fp16(ms / 127.0f);
  const float d = fp16_to_f32(dh);
  int8_t is[16];
  for (int s = 0; s < 16; ++s) is[s] = (int8_t)std::clamp((int)std::lround(d > 0 ? sc[s] / d : 0.0f), -127, 127);
  uint8_t q[256];
  for (int e = 0; e < 256; ++e) {
    const float st = d * is[e / 16];
    q[e] = (uint8_t)(std::clamp((int)std::lround(st != 0 ? v[e] / st : 0.0f), -32, 31) + 32);
  }
  uint8_t ql[128], qh[64] = {};
  for (int n = 0; n < 2; ++n)  // (ggml's dequantize_row_q6_K order: halves of 128, four runs of 32)
    for (int l = 0; l < 32; ++l) {
      const uint8_t* y = q + 128 * n;
      ql[64 * n + l] = (uint8_t)((y[l] & 15) | ((y[l + 64] & 15) << 4));
      ql[64 * n + l + 32] = (uint8_t)((y[l + 32] & 15) | ((y[l + 96] & 15) << 4));
      qh[32 * n + l] = (uint8_t)((y[l] >> 4) | ((y[l + 32] >> 4) << 2) | ((y[l + 64] >> 4) << 4) | ((y[l + 96] >> 4) << 6));
    }
  for (uint8_t b : ql) put<uint8_t>(o, b);
  for (uint8_t b : qh) put<uint8_t>(o, b);
  for (int8_t b : is) put<int8_t>(o, b);
  put<uint16_t>(o, dh);
}
inline void encode_iq4xs(const float* v, std::vector<uint8_t>& o) {
  float sc[8], ms = 0;
  for (int j = 0; j < 8; ++j) {
    float a = 0;
    for (int i = 0; i < 32; ++i) a = std::max(a, std::fabs(v[32 * j + i]));
    sc[j] = a / 127.0f;
    ms = std::max(ms, sc[j]);
  }
  const uint16_t dh = f32_to_fp16(ms / 31.0f);
  const float d = fp16_to_f32(dh);
  uint8_t ls[8];
  uint16_t sh = 0;
  uint8_t sl[4] = {};
  for (int j = 0; j < 8; ++j) {
    ls[j] = (uint8_t)std::clamp((int)std::lround(d > 0 ? sc[j] / d : 0.0f) + 32, 0, 63);
    sl[j / 2] |= (uint8_t)((ls[j] & 15) << (4 * (j % 2)));
    sh |= (uint16_t)((ls[j] >> 4) << (2 * j));
  }
  put<uint16_t>(o, dh);
  put<uint16_t>(o, sh);
  for (uint8_t b : sl) put<uint8_t>(o, b);
  for (int j = 0; j < 8; ++j) {
    const float dl = d * (ls[j] - 32);
    uint8_t q[32];
    for (int i = 0; i < 32; ++i) {
      int best = 0;
      float bd = INFINITY;
      for (int c = 0; c < 16; ++c) {
        const float dd = std::fabs(v[32 * j + i] - dl * (float)kvalues_iq4nl[c]);
        if (dd < bd) bd = dd, best = c;
      }
      q[i] = (uint8_t)best;
    }
    for (int i = 0; i < 16; ++i) put<uint8_t>(o, (uint8_t)(q[i] | (q[i + 16] << 4)));
  }
}

// a type by its GGUF name, any case (q4_k, IQ2_XXS, mxfp4, f16, f32, ...); kNoType when unknown
inline uint32_t type_by_name(std::string s) {
  for (char& c : s) c = (char)toupper((unsigned char)c);
  for (uint32_t t = 0; t < 64; ++t)
    if (s == ggml_type_name(t)) return t;
  return kNoType;
}
// (--exps-type / --mats-type, the types with no quantizer here (the IQ1 / IQ2 / IQ3 grids, Q2_K / Q3_K / Q5_K, the
//  32-blocks, MXFP4): random code bytes, the block's scale fields set so that its values have the rms of x's block
//  (value linear in the scale; a second offset field, Q4_1's m or a K-quant's dmin, zero); a valid file of the type, the
//  test being the engine against ref_forward on the same bytes. Kinds: 'd' f16 scale, 'z' f16 zeroed, 'e' MXFP4's E8M0
//  exponent, 'm' IQ1_M's scale in the top nibbles of its 4 scale words)
struct ScaleAt { int off; char kind; };
inline std::vector<ScaleAt> scale_fields(uint32_t t) {
  switch (t) {
    case GGML_Q4_0: case GGML_Q5_0: case GGML_Q8_0: case GGML_IQ4_NL: case GGML_Q2_0: case GGML_IQ2_XXS: case GGML_IQ2_XS:
    case GGML_IQ2_S: case GGML_IQ3_XXS: case GGML_IQ3_S: case GGML_IQ1_S: case GGML_IQ4_XS: return {{0, 'd'}};
    case GGML_Q4_1: case GGML_Q5_1: case GGML_Q8_1: case GGML_Q4_K: case GGML_Q5_K: return {{0, 'd'}, {2, 'z'}};
    case GGML_Q2_K: return {{80, 'd'}, {82, 'z'}};
    case GGML_Q3_K: return {{108, 'd'}};
    case GGML_Q6_K: return {{208, 'd'}};
    case GGML_IQ1_M: return {{48, 'm'}};
    case GGML_MXFP4: return {{0, 'e'}};
    default: return {};
  }
}
inline void put_scale(uint8_t* b, const std::vector<ScaleAt>& fs, float d, int e, float zf = 0.0f) {
  for (const ScaleAt& s : fs) {
    if (s.kind == 'z') { const uint16_t z = f32_to_fp16(zf); memcpy(b + s.off, &z, 2); }
    if (s.kind == 'd') { const uint16_t h = f32_to_fp16(d); memcpy(b + s.off, &h, 2); }
    if (s.kind == 'e') b[s.off] = (uint8_t)std::clamp(e, 1, 254);
    if (s.kind == 'm') {
      const uint16_t h = f32_to_fp16(d);
      for (int i = 0; i < 4; ++i) {
        uint16_t w;
        memcpy(&w, b + s.off + 2 * i, 2);
        w = (uint16_t)((w & 0x0FFF) | (((h >> (4 * i)) & 15) << 12));
        memcpy(b + s.off + 2 * i, &w, 2);
      }
    }
  }
}
inline std::vector<uint8_t> encode_random(const F& x, uint32_t type) {
  int blk = 0, bytes = 0;
  ggml_block_info(type, blk, bytes);
  const std::vector<ScaleAt> fs = scale_fields(type);
  if (fs.empty() || blk <= 0) throw std::runtime_error(std::string("encode: no generic form for ") + ggml_type_name(type));
  if (x.size() % blk) throw std::runtime_error(std::string("encode: ") + ggml_type_name(type) + " needs whole blocks");
  static Rng rng(0xC0DE5EEDull);
  std::vector<uint8_t> o(x.size() / blk * bytes);
  std::vector<float> back(blk);
  for (size_t b = 0; b < x.size() / blk; ++b) {
    uint8_t* p = o.data() + b * bytes;
    for (int i = 0; i < bytes; ++i) p[i] = (uint8_t)(rng.next() >> 56);
    // (Q2_0's values q - 1 in {-1, 0, 1, 2}: uniform codes have a mean of 0.41 of their rms, more than the scale's sign
    //  below hides (15 distinct top tokens of 200); its codes drawn instead with p 0.4 / 0.3 / 0.2 / 0.1, mean 0 and
    //  variance 1, every code used, from a hash of the block and the element (the random numbers as before))
    if (type == GGML_Q2_0) {
      for (int j = 0; j < blk; ++j) {
        uint64_t h = ((uint64_t)b * 64 + (uint64_t)j + 1) * 0x9E3779B97F4A7C15ull;
        h ^= h >> 29;
        h *= 0xBF58476D1CE4E5B9ull;
        h ^= h >> 32;
        const int u = (int)(h % 10), q = u < 4 ? 0 : u < 7 ? 1 : u < 9 ? 2 : 3;
        uint8_t& c = p[2 + j / 4];
        c = (uint8_t)((c & ~(3 << (2 * (j % 4)))) | (q << (2 * (j % 4))));
      }
    }
    double want = 0;
    for (int i = 0; i < blk; ++i) want += (double)x[b * blk + i] * x[b * blk + i];
    want = std::sqrt(want / blk) + 1e-6;
    put_scale(p, fs, 1.0f, 127);  // (unit scale: the codes' own rms, then the scale that gives want)
    dequant_row(type, p, blk, back.data());
    double got = 0;
    for (float v : back) got += (double)v * v;
    got = std::sqrt(got / blk);
    if (!(got > 1e-12) || !std::isfinite(got)) {  // (all codes zero: a fixed pattern instead)
      for (int i = 0; i < bytes; ++i) p[i] = (uint8_t)(0x5A + 37 * i);
      put_scale(p, fs, 1.0f, 127);
      dequant_row(type, p, blk, back.data());
      got = 0;
      for (float v : back) got += (double)v * v;
      got = std::sqrt(got / blk) + 1e-12;
    }
    // (the offset field (Q4_1 / Q5_1's m, a K-quant's dmin): the one that makes the block's mean zero, values being
    //  linear in it; with it 0 every value had one sign, the matrices biased and the tiny model flat)
    float zc = 0.0f;
    bool hz = false;
    for (const ScaleAt& s : fs) hz = hz || s.kind == 'z';
    if (hz) {
      std::vector<float> v1(blk);
      put_scale(p, fs, 1.0f, 127, 0.0f);
      dequant_row(type, p, blk, back.data());
      put_scale(p, fs, 1.0f, 127, 1.0f);
      dequant_row(type, p, blk, v1.data());
      double m0 = 0, dm = 0;
      for (int i = 0; i < blk; ++i) m0 += back[i], dm += v1[i] - back[i];
      if (std::fabs(dm) > 1e-9) zc = (float)(-m0 / dm);
      put_scale(p, fs, 1.0f, 127, zc);
      dequant_row(type, p, blk, back.data());
      got = 0;
      for (float v : back) got += (double)v * v;
      got = std::sqrt(got / blk) + 1e-12;
    }
    // (the blocks with one scale and codes stored with an offset (Q4_0's q - 8, Q5_0's q - 16, Q2_0's q - 1): random
    //  codes have a mean of half a step off zero, the same sign in every row, and that shared part grew layer by layer
    //  until the tiny model's output no longer depended on its input (Glimmer's Q2_0 / Q4_0 / Q5_0 files: 1 / 3 / 29
    //  distinct top tokens over 200 positions, 115-133 for the other types; 2026-12-21). The scale's sign from a hash
    //  of the block's index makes that part random from row to row; the random numbers are not drawn, the other
    //  types' blocks the same)
    float sg = 1.0f;
    if (type == GGML_Q4_0 || type == GGML_Q5_0 || type == GGML_Q2_0) {
      uint64_t h = (uint64_t)b * 0x9E3779B97F4A7C15ull;
      h ^= h >> 31;
      h *= 0xBF58476D1CE4E5B9ull;
      sg = (h >> 40) & 1 ? -1.0f : 1.0f;
    }
    put_scale(p, fs, sg * (float)(want / got), 127 + (int)std::lround(std::log2(want / got)), (float)(zc * want / got));
    dequant_row(type, p, blk, back.data());
    for (float v : back)
      if (!std::isfinite(v)) throw std::runtime_error(std::string("encode: ") + ggml_type_name(type) + " gave a non-finite value");
  }
  return o;
}

inline std::vector<uint8_t> encode(const F& x, uint32_t type) {
  std::vector<uint8_t> o;
  if (type == GGML_F16) {
    for (float v : x) put<uint16_t>(o, f32_to_fp16(v));
    return o;
  }
  if (!scale_fields(type).empty() && type != GGML_Q4_K && type != GGML_Q6_K && type != GGML_IQ4_XS &&
      type != GGML_Q8_0 && type != GGML_IQ4_NL)
    return encode_random(x, type);
  if (type == GGML_Q4_K || type == GGML_Q6_K || type == GGML_IQ4_XS) {
    if (x.size() % 256) throw std::runtime_error("K-quants / IQ4_XS need a multiple of 256 values");
    const size_t sb = type == GGML_Q4_K ? 144 : type == GGML_Q6_K ? 210 : 136;
    float back[256];
    for (size_t b = 0; b < x.size() / 256; ++b) {
      const size_t at = o.size();
      if (type == GGML_Q4_K) encode_q4k(&x[b * 256], o);
      else if (type == GGML_Q6_K) encode_q6k(&x[b * 256], o);
      else encode_iq4xs(&x[b * 256], o);
      if (o.size() - at != sb) throw std::runtime_error("encode: superblock size");
      dequant_row(type, o.data() + at, 256, back);
      double err = 0, ref = 0;
      for (int i = 0; i < 256; ++i) err += (back[i] - x[b * 256 + i]) * (back[i] - x[b * 256 + i]), ref += x[b * 256 + i] * x[b * 256 + i];
      if (err > 0.05 * ref + 1e-12) throw std::runtime_error("encode: type " + std::to_string(type) + " round trip off (" +
                                                             std::to_string(std::sqrt(err / (ref + 1e-30))) + ")");
    }
    return o;
  }
  if (type == GGML_F32) {
    o.resize(x.size() * 4);
    memcpy(o.data(), x.data(), o.size());
  } else if (type == GGML_BF16) {
    for (float v : x) put<uint16_t>(o, f2bf(v));
  } else if (type == GGML_NVFP4) {
    if (x.size() % 64) throw std::runtime_error("NVFP4 needs a multiple of 64 values");
    for (size_t b = 0; b < x.size() / 64; ++b) encode_nvfp4(&x[b * 64], o);
  } else if (type == GGML_Q8_0 || type == GGML_IQ4_NL) {
    // (--ggml-org: blocks of 32, an f16 scale then 32 int8 (Q8_0) or 16 bytes of 4-bit codes into kvalues_iq4nl, value j
    //  in byte j's low nibble and value j + 16 in its high one (IQ4_NL); nearest values, the scale as stored)
    if (x.size() % 32) throw std::runtime_error("Q8_0 / IQ4_NL need a multiple of 32 values");
    for (size_t b = 0; b < x.size() / 32; ++b) {
      const float* v = &x[b * 32];
      float amax = 0;
      for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(v[i]));
      const uint16_t dh = f32_to_fp16(amax / 127.0f);
      const float d = fp16_to_f32(dh);
      put<uint16_t>(o, dh);
      if (type == GGML_Q8_0) {
        for (int i = 0; i < 32; ++i)
          put<int8_t>(o, (int8_t)std::clamp((int)std::lround(d > 0 ? v[i] / d : 0.0f), -127, 127));
      } else {
        uint8_t q[32];
        for (int i = 0; i < 32; ++i) {
          int best = 0;
          float bd = INFINITY;
          for (int c = 0; c < 16; ++c) {
            const float dd = std::fabs(v[i] - d * (float)kvalues_iq4nl[c]);
            if (dd < bd) bd = dd, best = c;
          }
          q[i] = (uint8_t)best;
        }
        for (int j = 0; j < 16; ++j) put<uint8_t>(o, (uint8_t)(q[j] | (q[j + 16] << 4)));
      }
    }
  } else {
    throw std::runtime_error("encode: type " + std::to_string(type));
  }
  return o;
}

// (--mats-type T and --tensor-type SUBSTR=T, a maker's own types: a 2D matrix of type T where its rows are whole blocks
//  of it; experts: a MoE tensor's 3D matrices too, for the types an expert kernel reads. The norms stay F32)
struct MatTypes {
  uint32_t all = kNoType;                                 // (--mats-type)
  std::vector<std::pair<std::string, uint32_t>> by_name;  // (--tensor-type, in order, the last match wins)
  bool experts = false;
  // one command-line option and its value; false: not one of these two. err: what was wrong with the value
  bool option(const std::string& a, const char* val, std::string& err) {
    if (!val || (a != "--mats-type" && a != "--tensor-type")) return false;
    const std::string v = val;
    if (a == "--mats-type") {
      all = type_by_name(v);
      if (all == kNoType) err = "--mats-type: a GGUF type name (q4_k, iq2_xxs, mxfp4, f16, ...)";
      return true;
    }
    const size_t eq = v.find('=');
    const uint32_t t = eq == std::string::npos ? kNoType : type_by_name(v.substr(eq + 1));
    if (t == kNoType || eq == 0) err = "--tensor-type: SUBSTR=T, T a GGUF type name";
    else by_name.push_back({v.substr(0, eq), t});
    return true;
  }
  uint32_t type(const std::string& name, uint32_t t, const std::vector<uint64_t>& shape) const {
    const bool exps = experts && shape.size() == 3;
    if (t == GGML_F32 || (shape.size() != 2 && !exps)) return t;
    auto fits = [&](uint32_t x) {
      int blk = 0, bytes = 0;
      ggml_block_info(x, blk, bytes);
      return blk > 0 && shape.back() % (uint64_t)blk == 0 && (!exps || blk > 1);
    };
    if (all != kNoType && fits(all)) t = all;
    for (const auto& n : by_name)
      if (name.find(n.first) != std::string::npos && fits(n.second)) t = n.second;
    return t;
  }
};

struct Kv { std::string key; uint32_t t, et; GgufValue v; };
struct Tensor {
  std::string name;
  std::vector<uint64_t> dims;  // (ne0 first)
  uint32_t type;
  std::vector<uint8_t> data;
};

struct Model {
  std::vector<Kv> kv;
  std::vector<Tensor> ts;
  void u32(const std::string& k, int64_t v) { kv.push_back({k, 4, 0, v}); }
  void f32(const std::string& k, double v) { kv.push_back({k, 6, 0, v}); }
  void b(const std::string& k, bool v) { kv.push_back({k, 7, 0, v}); }
  void str(const std::string& k, const std::string& v) { kv.push_back({k, 8, 0, v}); }
  void arr(const std::string& k, uint32_t et, const GgufValue& v) { kv.push_back({k, 9, et, v}); }
  // data in row-major [.., ne1, ne0]; shape outermost first
  // (a maker's own type rules, e.g. make_tiny_inkling2's --ggml-org / --mats-type: the tensor's type from its name,
  //  the type asked for and its shape, outermost first)
  std::function<uint32_t(const std::string&, uint32_t, const std::vector<uint64_t>&)> retype;
  void tensor(const std::string& name, const F& data, uint32_t type, std::vector<uint64_t> shape) {
    if (retype) type = retype(name, type, shape);
    Tensor t;
    t.name = name;
    t.dims.assign(shape.rbegin(), shape.rend());
    t.type = type;
    t.data = encode(data, type);
    ts.push_back(std::move(t));
  }
  void write(const std::string& path) {
    zpack::Writer w(path);
    w.put(std::string("GGUF").data(), 4);
    w.put<uint32_t>(3);
    w.put<uint64_t>(ts.size());
    w.put<uint64_t>(kv.size());
    for (auto& k : kv) zpack::put_kv(w, k.key, k.t, k.et, k.v);
    uint64_t off = 0;
    for (auto& t : ts) {
      w.str(t.name);
      w.put<uint32_t>((uint32_t)t.dims.size());
      for (uint64_t d : t.dims) w.put<uint64_t>(d);
      w.put<uint32_t>(t.type);
      w.put<uint64_t>(off);
      off = (off + t.data.size() + 31) / 32 * 32;
    }
    w.pad(32);
    for (auto& t : ts) {
      w.put(t.data.data(), t.data.size());
      w.pad(32);
    }
    w.close();
  }
};


// A token list for a tiny model's tokenizer: nv - specials.size() plain tokens ("t0", "t1", ...), then the specials
// (type 3). byte_vocab: the first 256 named as GPT-2's byte-level characters, as src/tokenizer.h maps them, so any text
// encodes byte by byte and decodes back (serverz tests); the weights are the same either way
inline void vocab_tokens(int nv, const std::vector<std::string>& specials, bool byte_vocab,
                         std::vector<std::string>& toks, std::vector<int64_t>& ttype) {
  const int nsp = (int)specials.size();
  for (int i = 0, n = 0; i < nv - nsp; ++i) {
    std::string s = "t" + std::to_string(i);
    if (byte_vocab && i < 256) {
      const bool pr = (i >= 33 && i <= 126) || (i >= 161 && i <= 172) || (i >= 174 && i <= 255);
      const uint32_t cp = pr ? (uint32_t)i : 256u + (uint32_t)n++;
      s.clear();
      if (cp < 0x80) s.push_back((char)cp);
      else { s.push_back((char)(0xC0 | (cp >> 6))); s.push_back((char)(0x80 | (cp & 0x3F))); }
    }
    toks.push_back(s);
    ttype.push_back(1);
  }
  for (int i = 0; i < nsp; ++i) { toks.push_back(specials[i]); ttype.push_back(3); }
}

}  // namespace tiny_gguf
