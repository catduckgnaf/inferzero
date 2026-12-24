// inferzero: the Qwen3-VL vision encoder (once a copy of the OpenCL engine's src/vision_qwen3vl.h, removed 2026-10-20), built on zero/engine.h (Level Zero).
// Qwen3-VL vision encoder (mmproj projector type qwen3vl_merger: Qwen3.5 / 3.6 / 3.8 with vision) on the GPU.
// A ViT over 16x16 patches (two temporal patch kernels summed, as for a still image), learned position embeddings
// resized bilinearly (align corners) to the patch grid, 2-D rotary positions in every attention layer, then a
// LayerNorm and a 2x2 merger MLP into the language model's embedding space: one token per 32x32 pixels.
// Matches llama.cpp tools/mtmd (models/qwen3vl.cpp, bicubic dyn-size preprocessing); no deepstack layers.
//
// The CPU only decodes, resizes and lays out the image (milliseconds). The matrix products: dense models on the
// engine's int8 GEMM in two passes (Q8_0 weights, activations plus their rounding residual; see i8_), the 35B and
// Flash Next in floating point (the mmproj's f16 weights, f32 activations and accumulation: zero/kernels/ops.cl
// vit_gemm_f16). One int8 pass is not enough: the encoder's output drifted 10-23 % from the f32 reference on photos,
// in f16 0.6-1.8 %. Attention f16 q / K / V with f32 math, norms and activations f32.
// Weights are uploaded on the first image, buffers grow with the largest image seen.
#pragma once
#include "encoder.h"
#include "../src/image.h"
#include <chrono>
#include <cmath>
#include <string>
#include <vector>

class VisionQwen3VL : public ImageGridEncoder {
 public:
  int patch = 16, merge = 2, side = 0, hd_ = 64;
  // merged tokens per image (32x32 pixels each): smaller images are scaled up to min_tokens, 256 (the 4B misread short
  // text at ~240 tokens with some questions), larger ones down to max_tokens, 2048 (small text in large images: a
  // 6750-px logo misread at 1024); llama.cpp allows 8..4096

  VisionQwen3VL(const std::string& path, Engine& eng)
      : ImageGridEncoder(path, eng, {"the vision encoder (Qwen3-VL)", "vit_gemm", "vit_attn", "vit_ln",
                                     "vit_bias_act", "vit_add", 1}) {
    min_tokens = 256;
    if (f_.get_str("clip.projector_type") != "qwen3vl_merger")
      throw std::runtime_error("mmproj: not a Qwen3-VL vision projector (qwen3vl_merger)");
    n_embd = (int)f_.get_int("clip.vision.embedding_length", 0);
    n_ff = (int)f_.get_int("clip.vision.feed_forward_length", 0);
    n_layer = (int)f_.get_int("clip.vision.block_count", 0);
    n_head = (int)f_.get_int("clip.vision.attention.head_count", 16);
    patch = (int)f_.get_int("clip.vision.patch_size", 16);
    merge = (int)f_.get_int("clip.vision.spatial_merge_size", 2);
    n_out = (int)f_.get_int("clip.vision.projection_dim", 0);
    eps = (float)f_.get_float("clip.vision.attention.layer_norm_epsilon", 1e-6);
    if (const auto* ds = f_.get_ints("clip.vision.is_deepstack_layers"))
      for (int64_t d : *ds)
        if (d) throw std::runtime_error("mmproj: Qwen3-VL deepstack layers are not supported");
    if (const auto* m = f_.get_floats("clip.vision.image_mean"))
      for (int c = 0; c < 3 && c < (int)m->size(); ++c) mean_[c] = (float)(*m)[c];
    if (const auto* s = f_.get_floats("clip.vision.image_std"))
      for (int c = 0; c < 3 && c < (int)s->size(); ++c) std_[c] = (float)(*s)[c];
    // the GPU kernels want 16-multiples, heads of 64 (4B) or 72 dims (9B: 8 SIMD lanes of 9)
    hd_ = n_head > 0 ? n_embd / n_head : 0;
    if (n_head <= 0 || n_embd % 16 || n_ff % 16 || n_embd % n_head || (hd_ != 64 && hd_ != 72) || merge != 2 || 3 * patch * patch % 16)
      throw std::runtime_error("mmproj: this Qwen3-VL vision shape is not supported on the GPU yet (embedding " +
                               std::to_string(n_embd) + ", heads " + std::to_string(n_head) + ")");
    const GgufTensor& pe = f_.get("v.position_embd.weight");
    // (a square table n_embd wide: a count that rounds up (2400 -> 49) read past pos_table_, audit 2026-11-18; the
    //  rank checked before dims[1] is read, self audit 2026-11-19)
    side = pe.dims.size() < 2 ? 0 : (int)std::lround(std::sqrt((double)pe.dims[1]));
    if (pe.dims.size() < 2 || (int)pe.dims[0] != n_embd || (int64_t)side * side != (int64_t)pe.dims[1])
      throw std::runtime_error("mmproj: the Qwen3-VL position table is not a square of " + std::to_string(n_embd) + "-wide rows");
  }

  // Whether this mmproj is a Qwen3-VL projector these kernels run (the shape checks of the constructor).
  static bool usable(const GgufFile& g) {
    if (g.get_str("clip.projector_type") != "qwen3vl_merger") return false;
    const int64_t e = g.get_int("clip.vision.embedding_length", 0), h = g.get_int("clip.vision.attention.head_count", 16);
    if (const auto* ds = g.get_ints("clip.vision.is_deepstack_layers"))
      for (int64_t d : *ds)
        if (d) return false;
    return e > 0 && e % 16 == 0 && h > 0 && e % h == 0 && (e / h == 64 || e / h == 72) &&
           g.get_int("clip.vision.spatial_merge_size", 2) == 2;
  }

  // GPU memory the encoder takes for images of up to max_tokens (weights + the buffers of reserve()).
  static size_t gpu_bytes(const GgufFile& g, int max_tokens) {
    return weight_bytes(g) + ((size_t)max_tokens * 4 + 127) / 128 * 128 * row_bytes(g);
  }
  // (the patch kernel's two temporal halves are summed into one; the position table stays on the host)
  static size_t weight_bytes(const GgufFile& g) {
    return enc_weight_bytes(g, {"v.", "mm."}, {"v.patch_embd.weight.1", "v.position_embd.weight"});
  }
  // (the buffers of reserve() for one patch row)
  static size_t row_bytes(const GgufFile& g) {
    const size_t E = g.get_int("clip.vision.embedding_length", 0), F = g.get_int("clip.vision.feed_forward_length", 0);
    const size_t P = g.get_int("clip.vision.patch_size", 16), nh = g.get_int("clip.vision.attention.head_count", 16);
    const size_t out = g.get_int("clip.vision.projection_dim", 0), mm0 = 4 * E, K0 = 3 * P * P;
    return K0 * 4 + E * 4 + 8 + E * 4 + E * 4 + std::max(std::max(3 * E, F), mm0) * 4 +
           std::max(E, out) * 4 + 3 * E * 2 + 3 * nh * 4;
  }

  // Merged tokens an image of this size becomes, and the resized size (multiples of 32 pixels).
  int plan(int w, int h, int& W, int& H) const override {
    const int unit = patch * merge;
    img::fit_size(w, h, unit, (int64_t)min_tokens * unit * unit, (int64_t)max_tokens * unit * unit, W, H);
    return (W / unit) * (H / unit);
  }

  // Image -> n_tok x n_out embeddings (row-major), merged tokens in row-major order over a gw x gh grid.
  std::vector<float> encode(const ImageRGB& im, int& n_tok, int& gw, int& gh) override {
    int W, H;
    n_tok = plan(im.w, im.h, W, H);
    e_.encoder_room(bytes_to_add((W / patch * (H / patch) + 127) / 128 * 128), "image", !loaded_);
    const zrt::OomThrows oom;  // (no GPU memory: this request's error; it ended the server before 2026-12-24)
    load_whole([&] { load(); });
    const ImageRGB r = img::resize_bicubic(im, W, H);
    const int px = W / patch, py = H / patch, N = px * py, E = n_embd, K0 = 3 * patch * patch;
    gw = px / 2;
    gh = py / 2;
    const int Mp = (N + 127) / 128 * 128;
    reserve(Mp);
    // patches in the merger's order (2x2 groups contiguous), each as (channel, row, column) normalized pixels; the
    // patch bias plus the position embedding (bilinear, align corners) per patch; the rotary (row, column)
    std::vector<float> P((size_t)Mp * K0, 0.0f), A((size_t)N * E);
    std::vector<int> pos((size_t)Mp * 2, 0);
    const std::vector<float>& pb = patch_b_host_;
#pragma omp parallel for
    for (int g = 0; g < N / 4; ++g) {
      const int by = g / gw, bx = g % gw;
      for (int d = 0; d < 4; ++d) {
        const int p = g * 4 + d, y = 2 * by + d / 2, x = 2 * bx + d % 2;
        float* a = &P[(size_t)p * K0];
        for (int c = 0; c < 3; ++c)
          for (int ky = 0; ky < patch; ++ky)
            for (int kx = 0; kx < patch; ++kx)
              a[(c * patch + ky) * patch + kx] =
                  (r.px[((size_t)(y * patch + ky) * W + x * patch + kx) * 3 + c] / 255.0f - mean_[c]) / std_[c];
        const float sy = py > 1 ? (float)y * (side - 1) / (py - 1) : 0.0f, sx = px > 1 ? (float)x * (side - 1) / (px - 1) : 0.0f;
        const int y0 = (int)sy, x0 = (int)sx, y1 = std::min(y0 + 1, side - 1), x1 = std::min(x0 + 1, side - 1);
        const float fy = sy - y0, fx = sx - x0;
        const float* t00 = &pos_table_[((size_t)y0 * side + x0) * E];
        const float* t01 = &pos_table_[((size_t)y0 * side + x1) * E];
        const float* t10 = &pos_table_[((size_t)y1 * side + x0) * E];
        const float* t11 = &pos_table_[((size_t)y1 * side + x1) * E];
        float* o = &A[(size_t)p * E];
        for (int i = 0; i < E; ++i)
          o[i] = pb[i] + (1 - fy) * ((1 - fx) * t00[i] + fx * t01[i]) + fy * ((1 - fx) * t10[i] + fx * t11[i]);
        pos[2 * p] = y;
        pos[2 * p + 1] = x;
      }
    }
    const auto t0 = std::chrono::steady_clock::now();
    auto& q = e_.cl_.queue;
    CL_CHECK(clEnqueueWriteBuffer(q, bin_, CL_FALSE, 0, P.size() * 4, P.data(), 0, nullptr, nullptr));
    CL_CHECK(clEnqueueWriteBuffer(q, badd_, CL_FALSE, 0, A.size() * 4, A.data(), 0, nullptr, nullptr));
    CL_CHECK(clEnqueueWriteBuffer(q, bpos_, CL_FALSE, 0, pos.size() * 4, pos.data(), 0, nullptr, nullptr));

    gemm(bin_, K0, patch_w_, x_, E, 0, false, Mp, N);
    add(x_, E, badd_, true, N);
    // (heads of 72 dims (Qwen3.5 9B, Qwen3.8 27B): the softmax over 8 keys a step, attention -3 to -7 %, KL against 4
    //  keys <= 0.0006, 31-32 / 32 tokens; not with Flash Next (hc), whose model turns the same rounding difference into
    //  KL 0.015; heads of 64 (4B) no faster)
    run_layers(Mp, N, {{0, N}}, hd_ == 72 && !e_.hp.hc ? 8 : 4);
    // post-norm per patch, then 4 patches side by side (the same memory) through the merger
    ln(x_, post_w_, post_b_, N, o_);
    const int Mq = Mp / 4, nq = N / 4, E4 = 4 * E;
    gemm(o_, E4, mm0_, h_, mm0_.N, 0, false, Mq, nq);
    bias_act(h_, mm0_.N, mm0_b_, 1, nq);
    gemm(h_, mm0_.N, mm2_, o_, n_out, 0, false, Mq, nq);
    bias_act(o_, n_out, mm2_b_, 0, nq);
    std::vector<float> out((size_t)nq * n_out);
    CL_CHECK(clEnqueueReadBuffer(q, o_, CL_TRUE, 0, out.size() * 4, out.data(), 0, nullptr, nullptr));
    encode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    e_.collect_profile();
    return out;
  }

 private:
  float mean_[3] = {0.5f, 0.5f, 0.5f}, std_[3] = {0.5f, 0.5f, 0.5f};
  // (i8_, the matrix products on the engine's int8 GEMM in two passes, zero/encoder.h: on for the dense models (4B, 9B,
  //  27B), the encoder 22-30 % faster, the model's KL against the f16 encoder 0.0004-0.0024 on 5 images (32
  //  tokens, 31-32 / 32 the same; 2026-10-27). Not the 35B
  //  or Flash Next: those models turn any rounding difference on small text into KL ~0.01 (the 35B 0.003-0.011,
  //  int8 on a single matrix kind as much as on all). ARC_VIT_Q2=0 / 1: off / on for any model)
  bool loaded_ = false;
  FW patch_w_, mm0_, mm2_;
  cl_mem post_w_ = nullptr, post_b_ = nullptr, mm0_b_ = nullptr, mm2_b_ = nullptr;
  std::vector<float> pos_table_, patch_b_host_;
  int cap_ = 0;  // rows the buffers hold
  cl_mem bin_ = nullptr, badd_ = nullptr, bpos_ = nullptr;

  // bias, 2-D rotary, f16 q / K / V (f32 attention: an int8 one was 7-9 % off on photos, f32 0.2-0.5 %)
  void heads(const Layer& l, int Mp, int N) override {
    cl_kernel k = kern("vit_qkv_rope", "-DQD=" + std::to_string(hd_));
    int nh = n_head, mp = Mp;
    const float log2_base = (float)std::log2(10000.0);
    set_args(k, 0, h_, l.qkv_b, bpos_, nh, log2_base, mp, q_, k_, v_);
    size_t g[2] = {(size_t)n_head * hd_ / 2, (size_t)N};
    e_.run("vit_qkv_rope", k, 2, g, nullptr);
  }
  // the GPU kind's default for the XMX forms holds here, but not with Flash Next, which magnifies the encoder's
  // rounding (tiles of 8 keys alone: KL 0.015, encode()) and has not been compared with them
  bool kind_xmx() const override { return !e_.hp.hc || e_.hp.qwen4; }
  // what encode() still has to put on the GPU for Mp patch rows
  size_t bytes_to_add(int Mp) const {
    size_t b = Mp > cap_ ? (size_t)(Mp - cap_) * row_bytes(f_) : 0;
    if (loaded_) return b;
    b += weight_bytes(f_);
    if (int8()) {  // (Q8_0 matrices, and the two passes' activations and scales: 2.5 bytes a value)
      const size_t rows = (e_.max_chunk + 127) / 128 * 128, K = std::max(4 * n_embd, n_ff);
      b = b - enc_q8_saved(f_, {"v.blk.", "mm."}) + rows * ((K + 255) / 256 * 256) * 5 / 2;
    }
    return b;
  }
  bool int8() const {
    if (e_.q2mm_) return false;  // (two int8 passes of the engine's own: see load)
    return getenv("ARC_VIT_Q2") ? atoi(getenv("ARC_VIT_Q2")) != 0 : !e_.hp.moe && !e_.hp.hc;
  }
  void drop_load() override {
    drop_layers();
    drop({&patch_w_, &mm0_, &mm2_}, {&post_w_, &post_b_, &mm0_b_, &mm2_b_});
  }
  void load() {
    if (loaded_) return;
    i8_ = int8();
    // (not where the engine runs two int8 passes of its own (q2mm_): its -DQ2_AQ comes after this encoder's in every
    //  ops build, so vit_quant_pad wrote the residual at the engine's offset, past vaq_, and the GEMM ran a third
    //  pass; audio_qwen3a.h takes the engine's layout instead. Audit 2026-11-18: Flash Next --precise with
    //  ARC_VIT_Q2=1, and every model with hp.qwen3 (the qwen3 and qwen3vl architectures, so every dense Qwen3-VL
    //  model) unless ARC_Q3_Q2=0; not the Qwen3.5 / 3.6 / 3.8 models)
    // the two temporal patch kernels see the same frame: their sum is the 2-D patch embedding
    {
      std::vector<float> w = host("v.patch_embd.weight"), w1 = host("v.patch_embd.weight.1");
      // (both n_embd x 3*patch*patch, as f16() and the sum read them; self audit 2026-11-19)
      if (w.size() != (size_t)n_embd * 3 * patch * patch || w1.size() != w.size())
        throw std::runtime_error("mmproj: the Qwen3-VL patch embedding is not " + std::to_string(n_embd) + " x 3x" +
                                 std::to_string(patch) + "x" + std::to_string(patch));
      for (size_t i = 0; i < w.size(); ++i) w[i] += w1[i];
      patch_w_ = f16(w, n_embd, 3 * patch * patch, i8_);
    }
    patch_b_host_ = host("v.patch_embd.bias");
    pos_table_ = host("v.position_embd.weight");
    for (int il = 0; il < n_layer; ++il) load_layer("v", il);
    post_w_ = f32("v.post_ln.weight");
    post_b_ = f32("v.post_ln.bias");
    mm0_ = f16("mm.0.weight");
    mm0_b_ = f32("mm.0.bias");
    mm2_ = f16("mm.2.weight");
    mm2_b_ = f32("mm.2.bias");
    if (mm0_.K != 4 * n_embd || mm2_.N != n_out || mm0_.N % 16 || n_out % 16)
      throw std::runtime_error("mmproj: unexpected Qwen3-VL merger shapes");
    if (i8_) int8_buffers();
    loaded_ = true;
  }
  // buffers for Mp patch rows (grown as needed: the smaller set released first)
  void reserve(int Mp) {
    if (Mp <= cap_) return;
    const size_t E = n_embd, F = std::max<size_t>(std::max<size_t>(3 * E, n_ff), mm0_.N), K0 = 3 * patch * patch;
    cap_ = 0;  // (none held until all are made: a smaller picture or clip after a failed one took freed buffers)
    for (cl_mem* m : {&bin_, &badd_, &bpos_, &x_, &hn_, &h_, &o_, &q_, &k_, &v_}) e_.free_buf(*m);
    bin_ = e_.buf((size_t)Mp * K0 * 4);
    badd_ = e_.buf((size_t)Mp * E * 4);
    bpos_ = e_.buf((size_t)Mp * 8);
    x_ = e_.buf((size_t)Mp * E * 4);
    hn_ = e_.buf((size_t)Mp * E * 4);
    h_ = e_.buf((size_t)Mp * F * 4);
    o_ = e_.buf((size_t)Mp * std::max<size_t>(E, n_out) * 4);
    q_ = e_.buf((size_t)Mp * E * 2 + 64);  // (+64: the attention kernels read a block past the last row)
    k_ = e_.buf((size_t)Mp * E * 2 + 64);
    v_ = e_.buf((size_t)Mp * E * 2 + 64);
    cap_ = Mp;
  }
};
