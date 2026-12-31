// The CPU experts' K-quant dot products (zero/cpu/cpu_experts.h dot_kq, ARC_XCPU, #146) against src/quants.h's
// dequant_row in double: Q2_K / Q3_K / Q4_K / Q5_K / Q6_K rows of random superblocks, random int8 activations with a
// scale per 32, in the GGUF layout and the GPU raw form (gpu_raw_sb: the same results, bit for bit); Q5_0 / Q5_1 rows
// of any block count, d of both signs (#220); every other type an expert can have. Model-free.
// usage: test_cpu_kquants   (prints "test_cpu_kquants: all passed")
#include "../zero/cpu/cpu_experts.h"
#include <cstdio>
#include <random>
#include <vector>

int main() {
  std::mt19937 rng(12345);
  std::uniform_int_distribution<int> byte(0, 255), act(-127, 127);
  std::uniform_real_distribution<float> scale(0.001f, 0.05f);
  const uint32_t types[] = {GGML_Q2_K, GGML_Q3_K, GGML_Q4_K, GGML_Q5_K, GGML_Q6_K};
  int fails = 0, checked = 0;
  for (uint32_t t : types) {
    const size_t bb = gguf_sb_bytes(t), bp = raw_padded_sb_bytes(t);
    const cpux::Kern kg = cpux::kern(t, false), kr = cpux::kern(t, true);
    if (!kg.dot || !kr.dot || kg.sb != bb || kr.sb != bp || kg.blk != 256) {
      printf("%s: kernel missing or wrong sizes (sb %zu / %zu, want %zu / %zu)\n", ggml_type_name(t), kg.sb, kr.sb, bb, bp);
      ++fails;
      continue;
    }
    for (int K : {256, 512, 2048}) {
      for (int rep = 0; rep < 50; ++rep) {
        const int ns = K / 256;
        std::vector<uint8_t> row(ns * bb), raw(ns * bp);
        for (auto& b : row) b = (uint8_t)byte(rng);
        for (int s = 0; s < ns; ++s) {  // (the f16 d / dmin fields: finite values)
          uint8_t* x = row.data() + s * bb;
          const uint16_t d = f32_to_fp16(scale(rng)), m = f32_to_fp16(scale(rng));
          switch (t) {
            case GGML_Q2_K: memcpy(x + 80, &d, 2); memcpy(x + 82, &m, 2); break;
            case GGML_Q3_K: memcpy(x + 108, &d, 2); break;
            case GGML_Q4_K: case GGML_Q5_K: memcpy(x, &d, 2); memcpy(x + 2, &m, 2); break;
            case GGML_Q6_K: memcpy(x + 208, &d, 2); break;
          }
          gpu_raw_sb(t, x, raw.data() + s * bp);
        }
        std::vector<int8_t> aq(K);
        std::vector<float> as(K / 32), w(K);
        for (auto& a : aq) a = (int8_t)act(rng);
        for (auto& s : as) s = scale(rng);
        dequant_row(t, row.data(), K, w.data());
        double ref = 0, mag = 0;
        for (int i = 0; i < K; ++i) {
          const double term = (double)w[i] * aq[i] * as[i / 32];
          ref += term;
          mag += std::fabs(term);
        }
        const float got = kg.dot(K, row.data(), aq.data(), as.data());
        const float gotr = kr.dot(K, raw.data(), aq.data(), as.data());
        const double err = std::fabs(got - ref);
        ++checked;
        if (!(err <= 1e-5 * mag + 1e-6) || got != gotr) {
          if (fails < 10)
            printf("%s K %d: got %.7g (raw form %.7g), reference %.7g, error %.3g of %.3g\n", ggml_type_name(t), K, got,
                   gotr, ref, err, mag);
          ++fails;
        }
      }
    }
  }
  // (2026-12-18, #220) the small blocks with a 5th bit, Q5_0 and Q5_1: rows of any number of blocks (odd counts and
  // Flash Next's K = 640 included), d of both signs (Unsloth writes negative ones in about half the blocks); the GPU
  // raw form is the GGUF layout for both, so it is checked on whole superblocks. Q1_0 the same way: blocks of 128, a
  // raw form of its own
  for (uint32_t t : {GGML_Q5_0, GGML_Q5_1, GGML_Q1_0}) {
    const int blk = t == GGML_Q1_0 ? 128 : 32;
    const size_t bb = gguf_sb_bytes(t), bp = raw_padded_sb_bytes(t), blkb = bb / (256 / blk);
    const cpux::Kern kg = cpux::kern(t, false), kr = cpux::kern(t, true);
    if (!kg.dot || !kr.dot || kg.sb != bb || kr.sb != bp || kg.blk != blk) {
      printf("%s: kernel missing or wrong sizes (sb %zu / %zu, want %zu)\n", ggml_type_name(t), kg.sb, kr.sb, bb);
      ++fails;
      continue;
    }
    std::uniform_int_distribution<int> sign(0, 1);
    for (int K : {32, 96, 160, 256, 640, 2016, 2048}) {
      for (int rep = 0; rep < 50; ++rep) {
        if (K % blk) break;
        const int nb = K / blk;
        std::vector<uint8_t> row(nb * blkb), raw(K / 256 * bp);
        for (auto& b : row) b = (uint8_t)byte(rng);
        for (int b = 0; b < nb; ++b) {  // (the f16 d, and Q5_1's m: finite, either sign)
          uint8_t* x = row.data() + b * blkb;
          const uint16_t d = f32_to_fp16(sign(rng) ? -scale(rng) : scale(rng));
          const uint16_t m = f32_to_fp16(sign(rng) ? -scale(rng) : scale(rng));
          memcpy(x, &d, 2);
          if (t == GGML_Q5_1) memcpy(x + 2, &m, 2);
        }
        for (int s = 0; s < K / 256; ++s) gpu_raw_sb(t, row.data() + s * bb, raw.data() + s * bp);
        std::vector<int8_t> aq(K);
        std::vector<float> as(K / 32), w(K);
        for (auto& a : aq) a = (int8_t)act(rng);
        for (auto& s : as) s = scale(rng);
        dequant_row(t, row.data(), K, w.data());
        double ref = 0, mag = 0;
        for (int i = 0; i < K; ++i) {
          const double term = (double)w[i] * aq[i] * as[i / 32];
          ref += term;
          mag += std::fabs(term);
        }
        const float got = kg.dot(K, row.data(), aq.data(), as.data());
        const bool whole = K % 256 == 0;
        const float gotr = whole ? kr.dot(K, raw.data(), aq.data(), as.data()) : got;
        const double err = std::fabs(got - ref);
        ++checked;
        if (!(err <= 1e-5 * mag + 1e-6) || got != gotr) {
          if (fails < 10)
            printf("%s K %d: got %.7g (raw form %.7g), reference %.7g, error %.3g of %.3g\n", ggml_type_name(t), K, got,
                   gotr, ref, err, mag);
          ++fails;
        }
      }
    }
  }
  // (2026-12-25) every other type an expert can have: the codebook types and the small blocks, whole superblocks in
  // both layouts, and rows of an odd count of blocks where a block is less than a superblock
  for (uint32_t t : {GGML_IQ1_S, GGML_IQ1_M, GGML_IQ2_XXS, GGML_IQ2_XS, GGML_IQ2_S, GGML_IQ3_XXS, GGML_IQ3_S,
                     GGML_IQ4_XS, GGML_IQ4_NL, GGML_Q2_0, GGML_Q4_0, GGML_Q4_1, GGML_Q8_0, GGML_Q8_1,
                     GGML_MXFP4, GGML_NVFP4}) {
    int blk = 0, bytes = 0;
    ggml_block_info(t, blk, bytes);
    const size_t bb = gguf_sb_bytes(t), bp = raw_padded_sb_bytes(t);
    const cpux::Kern kg = cpux::kern(t, false), kr = cpux::kern(t, true);
    if (!kg.dot || !kr.dot || kr.sb != bp || kg.blk != blk || (size_t)bytes * (256 / blk) != bb) {
      printf("%s: kernel missing or wrong sizes (raw sb %zu, want %zu; block %d, want %d)\n", ggml_type_name(t), kr.sb,
             bp, kg.blk, blk);
      ++fails;
      continue;
    }
    for (int K : {blk, 3 * blk, 256, 768, 4096}) {
      for (int rep = 0; rep < 50; ++rep) {
        const int nb = K / blk;
        std::vector<uint8_t> row((size_t)nb * bytes), raw((size_t)(K + 255) / 256 * bp);
        for (auto& b : row) b = (uint8_t)byte(rng);
        for (int b = 0; b < nb; ++b) {  // (the scales: finite and of like size)
          uint8_t* x = row.data() + (size_t)b * bytes;
          const uint16_t d = f32_to_fp16(rep % 2 ? -scale(rng) : scale(rng)), m = f32_to_fp16(scale(rng));
          if (t == GGML_IQ1_M) {
            for (int i = 0; i < 4; ++i)
              x[49 + 2 * i] = (uint8_t)((x[49 + 2 * i] & 0x0f) | (((d >> (4 * i)) & 15) << 4));
          } else if (t == GGML_MXFP4) {
            x[0] = (uint8_t)(118 + byte(rng) % 8);
          } else if (t == GGML_NVFP4) {
            for (int i = 0; i < 4; ++i) x[i] = (uint8_t)(16 + byte(rng) % 64);
          } else {
            memcpy(x, &d, 2);
            if (t == GGML_Q4_1) memcpy(x + 2, &m, 2);
          }
        }
        const bool whole = K % 256 == 0;
        for (int s = 0; whole && s < K / 256; ++s) gpu_raw_sb(t, row.data() + s * bb, raw.data() + s * bp);
        std::vector<int8_t> aq(K);
        std::vector<float> as((size_t)(K + 31) / 32), w(K);
        for (auto& a : aq) a = (int8_t)(rep % 5 ? act(rng) : 127 - 254 * (rng() & 1));  // (the largest sums too)
        for (auto& s : as) s = scale(rng);
        dequant_row(t, row.data(), K, w.data());
        double ref = 0, mag = 0;
        for (int i = 0; i < K; ++i) {
          const double term = (double)w[i] * aq[i] * as[i / 32];
          ref += term;
          mag += std::fabs(term);
        }
        const float got = kg.dot(K, row.data(), aq.data(), as.data());
        const float gotr = whole ? kr.dot(K, raw.data(), aq.data(), as.data()) : got;
        const double err = std::fabs(got - ref);
        ++checked;
        if (!(err <= 1e-5 * mag + 1e-6) || got != gotr) {
          if (fails < 10)
            printf("%s K %d: got %.7g (raw form %.7g), reference %.7g, error %.3g of %.3g\n", ggml_type_name(t), K, got,
                   gotr, ref, err, mag);
          ++fails;
        }
      }
    }
  }
  if (fails) {
    printf("test_cpu_kquants: %d of %d FAILED\n", fails, checked);
    return 1;
  }
  printf("test_cpu_kquants: all passed (%d rows)\n", checked);
  return 0;
}
