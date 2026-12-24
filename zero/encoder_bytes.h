// The GPU bytes of a model's image / audio encoders with their kernels and slack: what a load keeps free for them
// (EngineOptions::stream_reserve, --ctx auto), as they are uploaded on the first image or clip. The server's and
// vision_testz's.
#pragma once
#include "audio_gemma4a.h"
#include "vision_gemma4v.h"
#include "vision_glimmer.h"
#include "vision_inkling2.h"
#include "vision_pixtral.h"
#include "vision_qwen3vl.h"

// (arch: the text model's; g: its mmproj; img_max: the most tokens of a picture, 0: the encoder's own default. 0 when
//  the model has no encoder on the GPU: Gemma 4 12B's run on the CPU)
inline size_t encoder_gpu_bytes(const std::string& arch, const GgufFile& g, int img_max) {
  size_t b = 0;
  // (qwen4exp: Qwen4-35B-A3B and Flash Next read images too. Without it their reserve was 0, the expert cache took
  //  the room, and the first image request put the encoder past Windows' budget: generation 11 -> 2.8 tok/s, and
  //  after a saved conversation was switched in, a GPU hang in moe_gateup_q on the laptop's 125H, 2026-12-04)
  if ((arch == "qwen35" || arch == "qwen35moe" || arch == "qwen4exp") && VisionQwen3VL::usable(g))
    b += VisionQwen3VL::gpu_bytes(g, img_max > 0 ? img_max : 2048);
  if ((arch == "inkling2" || arch == "inkling2_loop") && VisionInkling2::usable(g))
    b += VisionInkling2::gpu_bytes(g, img_max > 0 ? img_max : 2048);
  if (arch == "muse-glimmer" && VisionGlimmer::usable(g))
    b += VisionGlimmer::gpu_bytes(g, img_max > 0 ? img_max : 1024);
  if (arch == "nemochonk" && VisionPixtral::usable(g)) b += VisionPixtral::gpu_bytes(g, img_max > 0 ? img_max : 2048);
  if (arch == "gemma4") {
    if (g.get_str("clip.vision.projector_type", "") == "gemma4v")
      b += VisionGemma4V::gpu_bytes(g, img_max > 0 ? img_max : 1120);
    if (g.get_str("clip.audio.projector_type", "") == "gemma4a") b += AudioGemma4A::gpu_bytes(g);
  }
  return b ? b + ((size_t)64 << 20) : 0;  // (+ kernels and slack)
}
