// Inkling 2's image encoder (mmproj projector type inkling2v) on the GPU: a ViT over 20x20 patches with a class token,
// a learned 32x32 position table resized bilinearly (half-pixel centres), 2-D rotary positions, output scales per
// block, then 2x2 patches side by side through two matrices into the language model's space: one token per 40x40
// pixels. The layers are the shared ones (zero/encoder.h).
//
// The picture is not stretched: padded at the right and at the bottom to a multiple of 40 pixels, with the pixel value
// -1 that the model's own code uses. Only a picture of more than max_tokens is made smaller (and one of less than
// min_tokens, 0 unless the user sets it, larger).
// The f32 reference: tools/inkling2v_ref.cpp.
#pragma once
#include "encoder.h"
#include "../src/image.h"
#include <chrono>
#include <cmath>
#include <string>
#include <vector>

class VisionInkling2 : public ImageGridEncoder {
 public:
  static constexpr int kMerge = 2, kHead = 64;
  int patch = 20, side = 0;

  VisionInkling2(const std::string& path, Engine& eng)
      : ImageGridEncoder(path, eng, {"the vision encoder (Inkling 2)", "vit_gemm", "vit_attn", "vit_ln",
                                     "vit_bias_act", "vit_add", 2, false, true}) {
    if (!usable(f_)) throw std::runtime_error("mmproj: this Inkling 2 vision projector's shape is not supported");
    n_embd = (int)f_.get_int("clip.vision.embedding_length", 0);
    n_ff = (int)f_.get_int("clip.vision.feed_forward_length", 0);
    n_layer = (int)f_.get_int("clip.vision.block_count", 0);
    n_head = (int)f_.get_int("clip.vision.attention.head_count", 0);
    patch = (int)f_.get_int("clip.vision.patch_size", 0);
    eps = (float)f_.get_float("clip.vision.attention.layer_norm_epsilon", 1e-5);
    const GgufTensor& pe = f_.get("v.position_embd.weight");
    side = pe.dims.size() < 2 ? 0 : (int)std::lround(std::sqrt((double)pe.dims[1]));
    if (side < 1 || (int)pe.dims[0] != n_embd || (int64_t)side * side != (int64_t)pe.dims[1])
      throw std::runtime_error("mmproj: the Inkling 2 position table is not a square of " + std::to_string(n_embd) +
                               "-wide rows");
    n_out = (int)f_.get("mm.2.weight").dims.back();
    if (n_out % 16) throw std::runtime_error("mmproj: unexpected Inkling 2 projector width " + std::to_string(n_out));
    for (int c = 0; c < 3; ++c) {
      const auto *m = f_.get_floats("clip.vision.image_mean"), *s = f_.get_floats("clip.vision.image_std");
      if (m && c < (int)m->size()) mean_[c] = (float)(*m)[c];
      if (s && c < (int)s->size()) std_[c] = (float)(*s)[c];
    }
  }

  // whether this mmproj is an Inkling 2 projector that these kernels run
  static bool usable(const GgufFile& g) {
    if (g.get_str("clip.vision.projector_type") != "inkling2v") return false;
    const int64_t e = g.get_int("clip.vision.embedding_length", 0);
    const int64_t h = g.get_int("clip.vision.attention.head_count", 0);
    const int64_t p = g.get_int("clip.vision.patch_size", 0), f = g.get_int("clip.vision.feed_forward_length", 0);
    return e > 0 && h > 0 && e == h * kHead && f > 0 && f % 16 == 0 && p > 0 && 3 * p * p % 16 == 0 &&
           g.get_int("clip.vision.spatial_merge_size", 2) == kMerge;
  }

  // GPU memory the encoder takes for pictures of up to max_tokens (weights + the buffers of reserve())
  static size_t gpu_bytes(const GgufFile& g, int max_tokens) {
    return weight_bytes(g) + ((size_t)max_tokens * kMerge * kMerge + 1 + 127) / 128 * 128 * row_bytes(g);
  }
  // (the position table and the class token stay on the host)
  static size_t weight_bytes(const GgufFile& g) {
    return enc_weight_bytes(g, {"v.", "mm."}, {"v.position_embd.weight"});
  }
  // (the buffers of reserve() for one patch row)
  static size_t row_bytes(const GgufFile& g) {
    const size_t E = g.get_int("clip.vision.embedding_length", 0), F = g.get_int("clip.vision.feed_forward_length", 0);
    const size_t P = g.get_int("clip.vision.patch_size", 0), mm1 = g.get("mm.1.weight").dims.back();
    const size_t out = g.get("mm.2.weight").dims.back(), K0 = 3 * P * P;
    return K0 * 4 + 8 + 3 * E * 4 + std::max({3 * E, F, mm1}) * 4 + std::max(E, out) * 4 + 3 * E * 2;
  }

  // the size a picture is drawn at (its own, or smaller where it would pass max_tokens) and its tokens' grid
  int plan(int w, int h, int& W, int& H, int& gw, int& gh) const {
    const int unit = patch * kMerge;
    auto cells = [&](int n) { return (n + unit - 1) / unit; };
    W = w, H = h;
    const int64_t n = (int64_t)cells(w) * cells(h);
    if (n > max_tokens || n < min_tokens)
      img::fit_size(w, h, unit, (int64_t)min_tokens * unit * unit, (int64_t)max_tokens * unit * unit, W, H);
    gw = cells(W), gh = cells(H);
    return gw * gh;
  }

  int plan(int w, int h, int& W, int& H) const override {
    int gw, gh;
    return plan(w, h, W, H, gw, gh);
  }

  // Image -> n_tok x n_out embeddings (row-major), the tokens row by row over a gw x gh grid
  std::vector<float> encode(const ImageRGB& im, int& n_tok, int& gw, int& gh) override {
    int W, H;
    n_tok = plan(im.w, im.h, W, H, gw, gh);
    const int px = gw * kMerge, py = gh * kMerge, n4 = kMerge * kMerge, N = px * py + 1, E = n_embd;
    const int K0 = 3 * patch * patch, Mp = (N + 127) / 128 * 128;
    e_.encoder_room((Mp > cap_ ? (size_t)(Mp - cap_) * row_bytes(f_) : 0) + (loaded_ ? 0 : weight_bytes(f_)), "image",
                    !loaded_);
    const zrt::OomThrows oom;  // (no GPU memory: this request's error; it ended the server before 2026-12-24)
    load_whole([&] { load(); });
    const ImageRGB r = W == im.w && H == im.h ? im : img::resize_bicubic(im, W, H);
    reserve(Mp);
    // patches in the projector's order (2x2 groups side by side), each as (channel, row, column), and the class token
    // as the last row: its patch is zero, its embedding in the added rows
    std::vector<float> P((size_t)Mp * K0, 0.0f), A((size_t)N * E);
    std::vector<int> pos((size_t)Mp * 2, 0);
#pragma omp parallel for
    for (int p = 0; p < N - 1; ++p) {
      const int g = p / n4, d = p % n4, y = g / gw * kMerge + d / kMerge, x = g % gw * kMerge + d % kMerge;
      float* a = &P[(size_t)p * K0];
      for (int c = 0; c < 3; ++c)
        for (int ky = 0; ky < patch; ++ky)
          for (int kx = 0; kx < patch; ++kx) {
            const int iy = y * patch + ky, ix = x * patch + kx;
            const float v = iy < H && ix < W ? (float)r.px[((size_t)iy * W + ix) * 3 + c] : -1.0f;
            a[(c * patch + ky) * patch + kx] = (v / 255.0f - mean_[c]) / std_[c];
          }
      position(x, px, y, py, &A[(size_t)p * E]);
      pos[2 * p] = x + 1;  // (the class token is at 0, 0)
      pos[2 * p + 1] = y + 1;
    }
    std::copy(cls_.begin(), cls_.end(), &A[(size_t)(N - 1) * E]);
    const auto t0 = std::chrono::steady_clock::now();
    auto& q = e_.cl_.queue;
    CL_CHECK(clEnqueueWriteBuffer(q, bin_, CL_FALSE, 0, P.size() * 4, P.data(), 0, nullptr, nullptr));
    CL_CHECK(clEnqueueWriteBuffer(q, badd_, CL_FALSE, 0, A.size() * 4, A.data(), 0, nullptr, nullptr));
    CL_CHECK(clEnqueueWriteBuffer(q, bpos_, CL_FALSE, 0, pos.size() * 4, pos.data(), 0, nullptr, nullptr));
    gemm(bin_, K0, patch_w_, o_, E, 0, false, Mp, N);
    add(o_, E, badd_, true, N);
    ln(o_, pre_w_, pre_b_, N, x_);
    run_layers(Mp, N, {{0, N}}, 4);
    // 4 patches side by side (the same memory) through the projector; the class token's row is left out
    const int Mq = (n_tok + 15) / 16 * 16;
    gemm(x_, n4 * E, mm1_, h_, mm1_.N, 0, false, Mq, n_tok);
    bias_act(h_, mm1_.N, zero_, d_.act, n_tok);
    gemm(h_, mm1_.N, mm2_, o_, n_out, 0, false, Mq, n_tok);
    std::vector<float> out((size_t)n_tok * n_out);
    CL_CHECK(clEnqueueReadBuffer(q, o_, CL_TRUE, 0, out.size() * 4, out.data(), 0, nullptr, nullptr));
    encode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    e_.collect_profile();
    return out;
  }

 private:
  // the GPU kind's default for the XMX forms (products and attention) holds here as for Qwen's encoders: the same
  // kernels, heads of 64 (vision_testz --compare measures it against today's forms on a card with XMX)
  bool kind_xmx() const override { return true; }
  bool loaded_ = false;
  float mean_[3] = {0.5f, 0.5f, 0.5f}, std_[3] = {0.5f, 0.5f, 0.5f};
  FW patch_w_, mm1_, mm2_;
  cl_mem pre_w_ = nullptr, pre_b_ = nullptr, zero_ = nullptr;
  std::vector<float> pos_table_, cls_;
  int cap_ = 0;  // rows the buffers hold
  cl_mem bin_ = nullptr, badd_ = nullptr, bpos_ = nullptr;

  // the biases, the rotary positions (first half of a head the column, second half the row), f16, q scaled
  void heads(const Layer& l, int Mp, int N) override {
    cl_kernel k = kern("vit_qkv_rope", "-DQD=" + std::to_string(kHead));
    int nh = n_head, mp = Mp;
    const float log2_base = (float)std::log2(10000.0);
    set_args(k, 0, h_, l.qkv_b, bpos_, nh, log2_base, mp, q_, k_, v_);
    size_t g[2] = {(size_t)n_embd / 2, (size_t)N};
    e_.run("vit_qkv_rope", k, 2, g, nullptr);
  }
  // the position table at patch (x, y) of px x py, bilinear with half-pixel centres
  void position(int x, int px, int y, int py, float* o) const {
    auto axis = [&](int i, int n, int& a, int& b) {
      const float p = (i + 0.5f) * side / n - 0.5f, fl = std::floor(p);
      a = std::clamp((int)fl, 0, side - 1), b = std::clamp((int)fl + 1, 0, side - 1);
      return p - fl;
    };
    int x0, x1, y0, y1;
    const float fx = axis(x, px, x0, x1), fy = axis(y, py, y0, y1);
    const float* t = pos_table_.data();
    const size_t E = n_embd;
    const float *a = t + (y0 * side + x0) * E, *b = t + (y0 * side + x1) * E;
    const float *c = t + (y1 * side + x0) * E, *d = t + (y1 * side + x1) * E;
    for (size_t i = 0; i < E; ++i)
      o[i] = (1 - fy) * ((1 - fx) * a[i] + fx * b[i]) + fy * ((1 - fx) * c[i] + fx * d[i]);
  }
  void drop_load() override {
    drop_layers();
    drop({&patch_w_, &mm1_, &mm2_}, {&pre_w_, &pre_b_, &zero_});
  }
  void load() {
    if (loaded_) return;
    patch_w_ = f16("v.patch_embd.weight");
    if (patch_w_.N != n_embd || patch_w_.K != 3 * patch * patch)
      throw std::runtime_error("mmproj: unexpected Inkling 2 patch embedding shape");
    pos_table_ = host("v.position_embd.weight");
    cls_ = host("v.class_embd");
    const std::vector<float> cp = host("v.class_position_embd.weight");
    if ((int)cls_.size() != n_embd || cp.size() != cls_.size())
      throw std::runtime_error("mmproj: unexpected Inkling 2 class token shape");
    for (int i = 0; i < n_embd; ++i) cls_[i] += cp[i];
    pre_w_ = f32("v.pre_ln.weight");
    pre_b_ = f32("v.pre_ln.bias");
    for (int il = 0; il < n_layer; ++il) load_layer("v", il);
    mm1_ = f16("mm.1.weight");
    mm2_ = f16("mm.2.weight");
    if (mm1_.K != kMerge * kMerge * n_embd || mm2_.K != mm1_.N || mm1_.N % 16)
      throw std::runtime_error("mmproj: unexpected Inkling 2 projector shapes");
    zero_ = f32(std::vector<float>(mm1_.N, 0.0f));  // (the projector has no biases)
    loaded_ = true;
  }
  // buffers for Mp rows (grown as needed: the smaller set released first)
  void reserve(int Mp) {
    if (Mp <= cap_) return;
    const size_t E = n_embd, F = std::max<size_t>({3 * E, (size_t)n_ff, (size_t)mm1_.N}), K0 = 3 * patch * patch;
    cap_ = 0;  // (none held until all are made: a smaller picture after a failed one took freed buffers)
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
