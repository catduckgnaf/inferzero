// NemoChonk's image encoder (mmproj projector type pixtral, Mistral's) on the GPU: a ViT over 14x14 patches with
// 2-D rotary positions, RMS norms, gated SiLU FFNs and no biases, every patch seeing every other, then an RMS norm,
// each 2x2 group of patches through one matrix and two more into the language model's space: one token per 28x28
// pixels. The layers are the shared ones (zero/encoder.h, Desc::gated).
//
// The rows run by 2x2 group, each group's four side by side, the merger's input with no gather (its columns put in
// that order at load, Encoder::merger). After every row of tokens but the last comes [IMG_BREAK], whose embedding the
// mmproj holds: a picture is gw x gh + gh - 1 rows of the model.
// The picture: its longer side at most 1,540 pixels (the mmproj's), then stretched to whole groups with OpenCV's
// bicubic, which does not round to bytes. At most max_tokens tokens, the breaks not counted.
// The products in f16; ARC_VIT_Q2=1: on the engine's int8 GEMM in two passes, as Muse Glimmer's.
// Matches llama.cpp tools/mtmd (models/pixtral.cpp, mtmd_image_preprocessor_longest_edge). The f32 reference:
// tools/pixtral_vit_ref.cpp.
#pragma once
#include "encoder.h"
#include "../src/image.h"
#include <chrono>
#include <cmath>
#include <string>
#include <vector>

class VisionPixtral : public ImageGridEncoder {
 public:
  static constexpr int kMerge = 2;
  int patch = 14, longest = 1540;

  VisionPixtral(const std::string& path, Engine& eng)
      : ImageGridEncoder(path, eng, {"the vision encoder (NemoChonk)", "vit_gemm", "vit_attn", "vit_ln",
                                     "vit_bias_act", "vit_add", 1, false, true, true}) {
    if (!usable(f_)) throw std::runtime_error("mmproj: this Pixtral vision projector's shape is not supported");
    n_embd = (int)f_.get_int("clip.vision.embedding_length", 0);
    n_ff = (int)f_.get_int("clip.vision.feed_forward_length", 0);
    n_layer = (int)f_.get_int("clip.vision.block_count", 0);
    n_head = (int)f_.get_int("clip.vision.attention.head_count", 0);
    patch = (int)f_.get_int("clip.vision.patch_size", 0);
    longest = (int)f_.get_int("clip.vision.preproc_image_size", 0);
    eps = (float)f_.get_float("clip.vision.attention.layer_norm_epsilon", 1e-5);
    n_out = (int)f_.get("mm.2.weight").dims.back();
    for (int c = 0; c < 3; ++c) {
      const auto *m = f_.get_floats("clip.vision.image_mean"), *s = f_.get_floats("clip.vision.image_std");
      if (m && c < (int)m->size()) mean_[c] = (float)(*m)[c];
      if (s && c < (int)s->size()) std_[c] = (float)(*s)[c];
    }
  }

  // the projector's type: under clip.vision, or (unsloth's NemoChonk files) under clip
  static std::string projector(const GgufFile& g) {
    return g.get_str("clip.vision.projector_type", g.get_str("clip.projector_type", ""));
  }
  // whether this mmproj is a Pixtral projector that these kernels run: NemoChonk's, with the merger, the break's
  // embedding and OpenCV's resize (the older Pixtral files resize another way)
  static bool usable(const GgufFile& g) {
    if (projector(g) != "pixtral") return false;
    const int64_t e = g.get_int("clip.vision.embedding_length", 0);
    const int64_t h = g.get_int("clip.vision.attention.head_count", 0);
    const int64_t p = g.get_int("clip.vision.patch_size", 0), f = g.get_int("clip.vision.feed_forward_length", 0);
    if (!(e > 0 && h > 0 && e % h == 0 && (e / h) % 8 == 0 && e % 16 == 0 && f > 0 && f % 16 == 0 && p > 0 &&
          g.get_int("clip.vision.spatial_merge_size", 1) == kMerge &&
          g.get_int("clip.vision.preproc_image_size", 0) >= p * kMerge &&
          g.get_str("clip.vision.image_resize_algo", "") == "bicubic_opencv"))
      return false;
    for (const char* n : {"v.patch_embd.weight", "v.pre_ln.weight", "mm.input_norm.weight", "mm.patch_merger.weight",
                          "mm.1.weight", "mm.2.weight", "v.token_embd.img_break"})
      if (!g.find(n)) return false;
    return g.get("mm.1.weight").dims.back() % 16 == 0 && g.get("mm.2.weight").dims.back() % 16 == 0;
  }

  // GPU memory the encoder takes for pictures of up to max_tokens: the weights as int8() uploads them by default
  // (Q8_0 blocks and the two passes' activations for 4,096-row chunks), the buffers of reserve()
  static size_t gpu_bytes(const GgufFile& g, int max_tokens) {
    const size_t E = g.get_int("clip.vision.embedding_length", 0), F = g.get_int("clip.vision.feed_forward_length", 0);
    const size_t K = std::max(4 * E, F), act = (size_t)4096 * ((K + 255) / 256 * 256) * 5 / 2;
    return weight_bytes(g) - enc_q8_saved(g, {"v.blk.", "mm."}) + act +
           ((size_t)max_tokens * kMerge * kMerge + 127) / 128 * 128 * row_bytes(g);
  }
  // (the break's embedding stays on the host)
  static size_t weight_bytes(const GgufFile& g) {
    return enc_weight_bytes(g, {"v.", "mm."}, {"v.token_embd.img_break"});
  }
  // (the buffers of reserve() for one patch row)
  static size_t row_bytes(const GgufFile& g) {
    const size_t E = g.get_int("clip.vision.embedding_length", 0), F = g.get_int("clip.vision.feed_forward_length", 0);
    const size_t P = g.get_int("clip.vision.patch_size", 0), mm1 = g.get("mm.1.weight").dims.back();
    const size_t out = g.get("mm.2.weight").dims.back(), K0 = (3 * P * P + 15) / 16 * 16;
    return K0 * 4 + 8 + 2 * E * 4 + std::max({3 * E, 2 * F, out}) * 4 + F * 4 + std::max(E, mm1) * 4 + 3 * E * 2;
  }

  // the size a picture is drawn at and its tokens' grid, as llama.cpp (mtmd_image_preprocessor_longest_edge): the
  // longer side brought down to `longest`, both sides up to whole groups; past max_tokens (or under min_tokens) the
  // area scaled, the ratio kept. The rows: a break between the rows of tokens
  int plan(int w, int h, int& W, int& H, int& gw, int& gh) const {
    const int unit = patch * kMerge;
    const double r = (double)std::max(w, h) / longest;
    if (r > 1.0) w = std::max(1, (int)std::nearbyint(w / r)), h = std::max(1, (int)std::nearbyint(h / r));
    const double cells = (double)w * h / ((double)unit * unit);
    gw = (w + unit - 1) / unit, gh = (h + unit - 1) / unit;
    const int cap = std::max(1, max_tokens);
    if ((int64_t)gw * gh > cap) {
      const double b = std::sqrt(cells / cap);
      gw = std::max(1, (int)std::floor(w / b / unit)), gh = std::max(1, (int)std::floor(h / b / unit));
    } else if (min_tokens > 0 && (int64_t)gw * gh < min_tokens) {
      const double b = std::sqrt(min_tokens / cells);
      gw = std::max(1, (int)std::ceil(w * b / unit)), gh = std::max(1, (int)std::ceil(h * b / unit));
    }
    if ((int64_t)gw * gh > cap) (gw > gh ? gw : gh) = std::max(1, cap / std::min(gw, gh));  // (a strip one group wide)
    W = gw * unit, H = gh * unit;
    return gw * gh + gh - 1;
  }
  int plan(int w, int h, int& W, int& H) const override {
    int gw, gh;
    return plan(w, h, W, H, gw, gh);
  }

  // Image -> n_tok x n_out embeddings (row-major): the tokens row by row over a gw x gh grid, a break after each row
  // but the last
  std::vector<float> encode(const ImageRGB& im, int& n_tok, int& gw, int& gh) override {
    int W, H;
    n_tok = plan(im.w, im.h, W, H, gw, gh);
    const int cells = gw * gh, px = gw * kMerge, N = cells * kMerge * kMerge, E = n_embd, K0 = k0();
    const int Mp = (N + 127) / 128 * 128;
    e_.encoder_room(bytes_to_add(Mp), "image", !loaded_);
    const zrt::OomThrows oom;  // (no GPU memory: this request's error)
    load_whole([&] { load(); });
    const std::vector<float> r = img::resize_bicubic_opencv(im, W, H);
    reserve(Mp);
    // row m: patch m % 4 of group m / 4; its values as (channel, row, column), its position as (row, column)
    std::vector<float> P((size_t)Mp * K0, 0.0f);
    std::vector<int> pos((size_t)Mp * 2, 0);
#pragma omp parallel for
    for (int m = 0; m < N; ++m) {
      const int g = m / (kMerge * kMerge), d = m % (kMerge * kMerge);
      const int y = g / gw * kMerge + d / kMerge, x = g % gw * kMerge + d % kMerge;
      float* a = &P[(size_t)m * K0];
      for (int c = 0; c < 3; ++c)
        for (int ky = 0; ky < patch; ++ky)
          for (int kx = 0; kx < patch; ++kx) {
            const float v = r[((size_t)(y * patch + ky) * px * patch + x * patch + kx) * 3 + c];
            a[(c * patch + ky) * patch + kx] = (v / 255.0f - mean_[c]) / std_[c];
          }
      pos[2 * m] = y;
      pos[2 * m + 1] = x;
    }
    const auto t0 = std::chrono::steady_clock::now();
    auto& q = e_.cl_.queue;
    CL_CHECK(clEnqueueWriteBuffer(q, bin_, CL_FALSE, 0, P.size() * 4, P.data(), 0, nullptr, nullptr));
    CL_CHECK(clEnqueueWriteBuffer(q, bpos_, CL_FALSE, 0, pos.size() * 4, pos.data(), 0, nullptr, nullptr));
    gemm(bin_, K0, patch_w_, o_, E, 0, false, Mp, N);
    rms(o_, pre_w_, -FLT_MAX, FLT_MAX, x_, N);
    run_layers(Mp, N, {{0, N}}, 4);
    rms(x_, post_w_, -FLT_MAX, FLT_MAX, hn_, N);
    // each group's 4 rows side by side are one token's input
    const int Mq = (cells + 15) / 16 * 16;
    gemm(hn_, kMerge * kMerge * E, merge_, h_, merge_.N, 0, false, Mq, cells);
    gemm(h_, merge_.N, mm1_, o_, mm1_.N, 0, false, Mq, cells);
    bias_act(o_, mm1_.N, zero_, d_.act, cells);
    gemm(o_, mm1_.N, mm2_, h_, n_out, 0, false, Mq, cells);
    std::vector<float> g((size_t)cells * n_out);
    CL_CHECK(clEnqueueReadBuffer(q, h_, CL_TRUE, 0, g.size() * 4, g.data(), 0, nullptr, nullptr));
    encode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    e_.collect_profile();
    std::vector<float> out;
    out.reserve((size_t)n_tok * n_out);
    for (int y = 0; y < gh; ++y) {
      if (y) out.insert(out.end(), break_.begin(), break_.end());
      out.insert(out.end(), g.begin() + (size_t)y * gw * n_out, g.begin() + (size_t)(y + 1) * gw * n_out);
    }
    return out;
  }

 private:
  // the GPU kind's defaults for the XMX forms, on 16-lane cards only: the B-series since 2026-12-26 (a Pro B60, a
  // 924 x 924 picture, two-pass mode: 4,622 -> 821 ms with both, catduckgnaf, #283). On 8 lanes (the A770, the 140T)
  // the switches ask for them until they are timed there. The products are f16, but with
  // ARC_VIT_Q2=1 (int8() below) int8, on XMX through the shared GEMM layer
  bool kind_xmx() const override { return e_.f16x_lanes() == 16; }
  bool loaded_ = false;
  float mean_[3] = {0.5f, 0.5f, 0.5f}, std_[3] = {0.5f, 0.5f, 0.5f};
  FW patch_w_, merge_, mm1_, mm2_;
  cl_mem pre_w_ = nullptr, post_w_ = nullptr, zero_ = nullptr;
  std::vector<float> break_;
  int cap_ = 0;  // rows the buffers hold
  // a patch row's values, 3 x patch x patch padded to a multiple of 16 (the f16 GEMM's K; 14 x 14 patches: 588 -> 592)
  int k0() const { return (3 * patch * patch + 15) / 16 * 16; }
  cl_mem bin_ = nullptr, bpos_ = nullptr;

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
  // (as Muse Glimmer's, zero/vision_glimmer.h: half the memory of f16. Opt-in: the answers checked on cards read f16
  //  rows, and the int8 ones' KL against the f32 reference is still to be measured on this model)
  bool int8() const {
    if (e_.q2mm_) return false;
    static const bool on = getenv("ARC_VIT_Q2") && atoi(getenv("ARC_VIT_Q2")) != 0;
    return on;
  }
  // the rotary positions: the first half of a head the row, the second the column, their frequencies taken in turn
  // (-DROPE_TURNS), f16, q scaled
  void heads(const Layer&, int Mp, int N) override {
    cl_kernel k = kern("vit_qkv_rope", "-DROPE_TURNS -DQD=" + std::to_string(n_embd / n_head));
    int nh = n_head, mp = Mp;
    const float log2_base = (float)std::log2(f_.get_float("clip.rope.freq_base", 10000.0));
    set_args(k, 0, h_, zero_, bpos_, nh, log2_base, mp, q_, k_, v_);
    size_t g[2] = {(size_t)n_embd / 2, (size_t)N};
    e_.run("vit_qkv_rope", k, 2, g, nullptr);
  }
  void drop_load() override {
    drop_layers();
    drop({&patch_w_, &merge_, &mm1_, &mm2_}, {&pre_w_, &post_w_, &zero_});
  }
  void load() {
    if (loaded_) return;
    i8_ = int8();
    {
      const std::vector<float> w = host("v.patch_embd.weight");
      const int K = 3 * patch * patch, Kp = k0();
      if (w.size() != (size_t)n_embd * K)
        throw std::runtime_error("mmproj: the Pixtral patch embedding is not " + std::to_string(n_embd) + " x 3x" +
                                 std::to_string(patch) + "x" + std::to_string(patch));
      std::vector<float> p((size_t)n_embd * Kp, 0.0f);
      for (int n = 0; n < n_embd; ++n) std::copy_n(&w[(size_t)n * K], K, &p[(size_t)n * Kp]);
      patch_w_ = f16(p, n_embd, Kp, i8_);
    }
    pre_w_ = f32("v.pre_ln.weight");
    for (int il = 0; il < n_layer; ++il) load_layer_gated("v", il);
    post_w_ = f32("mm.input_norm.weight");
    merge_ = merger("mm.patch_merger.weight", kMerge * kMerge);
    mm1_ = f16("mm.1.weight");
    mm2_ = f16("mm.2.weight");
    break_ = host("v.token_embd.img_break");
    if (merge_.N != n_embd || mm1_.K != merge_.N || mm2_.K != mm1_.N || mm2_.N != n_out || (int)break_.size() != n_out)
      throw std::runtime_error("mmproj: unexpected Pixtral projector shapes");
    zero_ = f32(std::vector<float>(std::max(3 * n_embd, mm1_.N), 0.0f));  // (no biases in this encoder)
    if (i8_) int8_buffers();
    loaded_ = true;
  }
  // buffers for Mp rows (grown as needed: the smaller set released first)
  void reserve(int Mp) {
    if (Mp <= cap_) return;
    const size_t E = n_embd, F = n_ff, K0 = k0();
    cap_ = 0;  // (none held until all are made)
    for (cl_mem* m : {&bin_, &bpos_, &x_, &hn_, &h_, &g_, &o_, &q_, &k_, &v_}) e_.free_buf(*m);
    bin_ = e_.buf((size_t)Mp * K0 * 4);
    bpos_ = e_.buf((size_t)Mp * 8);
    x_ = e_.buf((size_t)Mp * E * 4);
    hn_ = e_.buf((size_t)Mp * E * 4);
    h_ = e_.buf((size_t)Mp * std::max({3 * E, 2 * F, (size_t)n_out}) * 4);
    g_ = e_.buf((size_t)Mp * F * 4);
    o_ = e_.buf((size_t)Mp * std::max(E, (size_t)mm1_.N) * 4);
    q_ = e_.buf((size_t)Mp * E * 2 + 64);  // (+64: the attention kernels read a block past the last row)
    k_ = e_.buf((size_t)Mp * E * 2 + 64);
    v_ = e_.buf((size_t)Mp * E * 2 + 64);
    cap_ = Mp;
  }
};
