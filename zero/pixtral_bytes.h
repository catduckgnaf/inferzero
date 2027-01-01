// The GPU bytes of NemoChonk's image encoder (zero/vision_pixtral.h), from its mmproj's header alone: what the plan
// keeps free at the start (plan) and what the first picture asks for (weights + rows x row) read the same functions.
// Until 2026-12-28 the plan counted int8 rows, which only ARC_VIT_Q2=1 uploads: the real mmproj's f16 weights are
// twice that, the expert cache had the difference, gave it back at the first picture and stayed small (#283).
// No GPU: tests/test_encoder_room.cpp.
#pragma once
#include "../src/gguf.h"
#include <algorithm>

namespace pixtral {
constexpr int kMerge = 2;  // (patches a side of a token's group)

// the weights as the encoder uploads them, `int8` as VisionPixtral::int8() (chunk: the engine's prompt chunk). The
// break's embedding stays on the host
inline size_t weights(const GgufFile& g, bool int8, size_t chunk) {
  const size_t f16 = enc_weight_bytes(g, {"v.", "mm."}, {"v.token_embd.img_break"});
  if (!int8) return f16;
  // (Q8_0 matrices, and the two passes' activations and scales: 2.5 bytes a value)
  const size_t E = g.get_int("clip.vision.embedding_length", 0), F = g.get_int("clip.vision.feed_forward_length", 0);
  const size_t rows = (chunk + 127) / 128 * 128, K = std::max(4 * E, F);
  return f16 - enc_q8_saved(g, {"v.blk.", "mm."}) + rows * ((K + 255) / 256 * 256) * 5 / 2;
}
// the buffers of VisionPixtral::reserve() for one patch row
inline size_t row(const GgufFile& g) {
  const size_t E = g.get_int("clip.vision.embedding_length", 0), F = g.get_int("clip.vision.feed_forward_length", 0);
  const size_t P = g.get_int("clip.vision.patch_size", 0), mm1 = g.get("mm.1.weight").dims.back();
  const size_t out = g.get("mm.2.weight").dims.back(), K0 = (3 * P * P + 15) / 16 * 16;
  return K0 * 4 + 8 + 2 * E * 4 + std::max({3 * E, 2 * F, out}) * 4 + F * 4 + std::max(E, mm1) * 4 + 3 * E * 2;
}
// a picture of `tokens` tokens: its patch rows, padded
inline size_t rows(size_t tokens) { return (tokens * kMerge * kMerge + 127) / 128 * 128; }
// pictures of up to max_tokens, the weights in the larger of the two forms: the engine takes f16 even with
// ARC_VIT_Q2=1 where it runs two int8 passes itself, which is not known before the load
inline size_t plan(const GgufFile& g, int max_tokens) {
  return std::max(weights(g, false, 0), weights(g, true, 4096)) + rows(max_tokens) * row(g);
}
}  // namespace pixtral
