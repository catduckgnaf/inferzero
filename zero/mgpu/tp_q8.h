// The split's prompt sums with 8-bit parts (ARC_TP_PARTS=q8, opt-in): the wire format's sizes and the switch's value,
// apart from the engine so tests/test_tp_q8.cpp can check them on the host. The kernels are zero/kernels/tp_q8.cl, the
// sums zero/mgpu/engine_tp.h (tp_reduce_rs_pipe). Why: on a split whose slowest link is a PCIe x4 slot the prompt waits
// on the sums' bytes (#131: 3 Pro B50, 1.33 f16 parts a sum over the x4 card's ~1.9 GB/s); 8 bits and a scale a block
// of 32 are 36 bytes where f16 takes 64.
#pragma once
#include <cstddef>
#include <cstring>

constexpr size_t kTpQ8Block = 32;  // values a scale
constexpr size_t kTpQ8Bytes = 36;  // bytes a block: 32 signed bytes, then the scale as an f32
// the wire's bytes before value v (a multiple of 32: every piece of rows is, n_embd being one)
inline size_t tp_q8_off(size_t v) { return v / kTpQ8Block * kTpQ8Bytes; }

// ARC_TP_PARTS: unset, "" or "f16" the f16 parts (the default); "q8" the 8-bit blocks; anything else is said and f16
enum class TpParts { f16, q8, bad };
inline TpParts tp_parts_parse(const char* e) {
  if (!e || !*e || !strcmp(e, "f16")) return TpParts::f16;
  return !strcmp(e, "q8") ? TpParts::q8 : TpParts::bad;
}
