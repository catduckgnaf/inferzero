// The check before an encoder's upload (src/encoder_room.h), and the driver watcher's limit (src/driver_watch.h) as
// ARC_GPU_WAIT_S gives it: test_encoder_room <limit expected>; and what the plan keeps for NemoChonk's image encoder
// against what it uploads. No GPU.
#include "../src/driver_watch.h"
#include "../src/encoder_room.h"
#include "../tools/tiny_gguf.h"
#include "../zero/pixtral_bytes.h"
#include <chrono>
#include <cstdio>
#include <filesystem>

// NemoChonk's image encoder: the plan's reserve holds what the first picture uploads, in either form of the weights
// (f16, the default, was counted as int8 until 2026-12-28, #283)
template <class Check> static void pixtral_plan(const Check& check) {
  constexpr uint64_t E = 256, F = 512, P = 14, kOut = 512;
  const auto n = std::chrono::steady_clock::now().time_since_epoch().count();
  const std::filesystem::path p = std::filesystem::temp_directory_path() / ("iz_px_" + std::to_string(n) + ".gguf");
  const auto zeros = [](uint64_t v) { return std::vector<float>(v, 0.0f); };
  uint64_t f16 = 0;  // (counted here by hand: 2 bytes a matrix value, 4 a vector's)
  {
    tiny_gguf::Model m;
    m.str("general.architecture", "clip");
    m.u32("clip.vision.embedding_length", E);
    m.u32("clip.vision.feed_forward_length", F);
    m.u32("clip.vision.patch_size", P);
    const auto mat = [&](const std::string& name, uint64_t rows, uint64_t cols) {
      m.tensor(name, zeros(rows * cols), GGML_F16, std::vector<uint64_t>{rows, cols});
      f16 += rows * cols * 2;
    };
    mat("v.patch_embd.weight", E, 3 * P * P);
    for (int il = 0; il < 8; ++il) {
      const std::string b = "v.blk." + std::to_string(il) + ".";
      for (const char* t : {"attn_q", "attn_k", "attn_v", "attn_out"}) mat(b + t + ".weight", E, E);
      mat(b + "ffn_gate.weight", F, E);
      mat(b + "ffn_up.weight", F, E);
      mat(b + "ffn_down.weight", E, F);
    }
    mat("mm.patch_merger.weight", E, 4 * E);
    mat("mm.1.weight", kOut, E);
    mat("mm.2.weight", kOut, kOut);
    m.tensor("v.pre_ln.weight", zeros(E), GGML_F32, std::vector<uint64_t>{E});
    f16 += E * 4;
    m.tensor("v.token_embd.img_break", zeros(kOut), GGML_F32, std::vector<uint64_t>{kOut});  // (host)
    m.write(p.string());
  }
  {
    const GgufFile g(p.string());
    check(pixtral::weights(g, false, 4096) == f16, "the encoder's f16 weights counted as uploaded");
    for (const int tokens : {64, 1024, 2048}) {
      const size_t buffers = pixtral::rows(tokens) * pixtral::row(g), plan = pixtral::plan(g, tokens);
      check(plan >= f16 + buffers, "the plan holds the f16 weights and the largest picture");
      for (const size_t chunk : {512, 2048, 4096})
        check(plan >= pixtral::weights(g, true, chunk) + buffers, "the plan holds the int8 form");
    }
    check(pixtral::rows(2048) == 8192 && pixtral::rows(1) == 128, "four patch rows a token, padded to 128");
  }
  std::error_code ec;
  std::filesystem::remove(p, ec);
}

int main(int argc, char** argv) {
  const uint64_t G = 1ull << 30;
  int bad = 0;
  const auto check = [&](bool ok, const char* what) {
    if (!ok) printf("FAIL %s\n", what), ++bad;
  };
  check(encoder_room_error(G, 2 * G, "image").empty(), "it fits");
  check(encoder_room_error(G, G, "image").empty(), "it just fits");
  check(encoder_room_error(0, 0, "image").empty(), "nothing to upload on a full card");
  const std::string e = encoder_room_error(G + G / 2, G / 4, "image");
  check(e.find("1.50 GiB more, 0.25 GiB") != std::string::npos, "both figures in the message");
  pixtral_plan(check);
  check(gpufail::call_limit_s() == (argc > 1 ? atof(argv[1]) : 180.0), "the watcher's limit");
  printf("test_encoder_room: %s\n", bad ? "FAILED" : "ALL OK");
  return bad != 0;
}
