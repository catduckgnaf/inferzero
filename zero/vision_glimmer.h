// Muse Glimmer's image encoder (mmproj projector type muse-glimmer-1.5) on the GPU: a 50-layer ViT over 14x14 patches
// (the two temporal patch kernels summed, as for a still), a learned 32x32 position table resized bilinearly
// (half-pixel centres), 2-D rotary positions in heads of 96, windowed attention (32x32 patches) in three layers of four
// and every patch in the fourth and the last, a LayerNorm, then each 2x2 group of patches through three matrices into
// the language model's space: one token per 28x28 pixels. The layers are the shared ones (zero/encoder.h).
//
// The rows run in window order, and in a window by 2x2 group: each window is one span of the attention, and each
// group's four rows lie side by side, the projector's input with no gather (mm.0's columns put in that order at load:
// the file has a value's four patches side by side). The tokens come back in raster order of the groups.
// The picture is stretched to whole groups (llama.cpp: transformers' aspect-ratio-preserving size, Lanczos), at most
// max_tokens. The products on the engine's int8 GEMM in two passes (int8() says why, ARC_VIT_Q2=0: f16). The
// language model RMS-norms these rows as it does token rows (Engine::embd_norm_row).
// Matches llama.cpp tools/mtmd (models/muse-glimmer.cpp, mtmd-subcontext.cpp's inputs). The f32 reference:
// tools/glimmer_vit_ref.cpp.
#pragma once
#include "encoder.h"
#include "../src/image.h"
#include <chrono>
#include <cmath>
#include <string>
#include <vector>

class VisionGlimmer : public ImageGridEncoder {
 public:
  static constexpr int kMerge = 2, kSparse = 4;  // (2x2 groups; windows in 3 layers of 4)
  int patch = 14, side = 0, hd_ = 96;

  VisionGlimmer(const std::string& path, Engine& eng)
      : ImageGridEncoder(path, eng, {"the vision encoder (Muse Glimmer)", "vit_gemm", "vit_attn", "vit_ln",
                                     "vit_bias_act", "vit_add", 2, false, true}) {
    if (!usable(f_)) throw std::runtime_error("mmproj: this Muse Glimmer vision projector's shape is not supported");
    max_tokens = 1024;  // (llama.cpp's default for this projector; the server's --image-max overrides it)
    n_embd = (int)f_.get_int("clip.vision.embedding_length", 0);
    n_ff = (int)f_.get_int("clip.vision.feed_forward_length", 0);
    n_layer = (int)f_.get_int("clip.vision.block_count", 0);
    n_head = (int)f_.get_int("clip.vision.attention.head_count", 0);
    patch = (int)f_.get_int("clip.vision.patch_size", 0);
    eps = (float)f_.get_float("clip.vision.attention.layer_norm_epsilon", 1e-5);
    hd_ = n_embd / n_head;
    const GgufTensor& pe = f_.get("v.position_embd.weight");
    side = pe.dims.size() < 2 ? 0 : (int)std::lround(std::sqrt((double)pe.dims[1]));
    if (side < 2 || side % kMerge || (int)pe.dims[0] != n_embd || (int64_t)side * side != (int64_t)pe.dims[1])
      throw std::runtime_error("mmproj: the Muse Glimmer position table is not a square of " + std::to_string(n_embd) +
                               "-wide rows");
    n_out = (int)f_.get("mm.2.weight").dims.back();
    if (n_out % 16)
      throw std::runtime_error("mmproj: unexpected Muse Glimmer projector width " + std::to_string(n_out));
    for (int c = 0; c < 3; ++c) {
      const auto *m = f_.get_floats("clip.vision.image_mean"), *s = f_.get_floats("clip.vision.image_std");
      if (m && c < (int)m->size()) mean_[c] = (float)(*m)[c];
      if (s && c < (int)s->size()) std_[c] = (float)(*s)[c];
    }
  }

  // whether this mmproj is a Muse Glimmer projector that these kernels run (heads of an even quarter, the products'
  // sizes multiples of 16, three projector matrices)
  static bool usable(const GgufFile& g) {
    const std::string pt = g.get_str("clip.vision.projector_type");
    if (pt != "muse-glimmer-1.5" && pt != "muse-glimmer") return false;
    const int64_t e = g.get_int("clip.vision.embedding_length", 0);
    const int64_t h = g.get_int("clip.vision.attention.head_count", 0);
    const int64_t p = g.get_int("clip.vision.patch_size", 0), f = g.get_int("clip.vision.feed_forward_length", 0);
    return e > 0 && h > 0 && e % h == 0 && (e / h) % 4 == 0 && e % 16 == 0 && f > 0 && f % 16 == 0 && p > 0 &&
           g.get_int("clip.vision.spatial_merge_size", 2) == kMerge && g.find("v.patch_embd.weight.1") &&
           g.find("mm.0.weight") && g.find("mm.1.weight") && g.find("mm.2.weight") && g.find("v.post_ln.weight");
  }

  // GPU memory the encoder takes for pictures of up to max_tokens: the weights as int8() uploads them by default
  // (Q8_0 blocks and the two passes' activations for 4,096-row chunks), the buffers of reserve()
  static size_t gpu_bytes(const GgufFile& g, int max_tokens) {
    const size_t E = g.get_int("clip.vision.embedding_length", 0), F = g.get_int("clip.vision.feed_forward_length", 0);
    const size_t K = std::max(4 * E, F), act = (size_t)4096 * ((K + 255) / 256 * 256) * 5 / 2;
    return weight_bytes(g) - enc_q8_saved(g, {"v.blk.", "mm."}) + act +
           ((size_t)max_tokens * kMerge * kMerge + 127) / 128 * 128 * row_bytes(g);
  }
  // (the patch kernel's two temporal halves are summed into one; the position table stays on the host)
  static size_t weight_bytes(const GgufFile& g) {
    return enc_weight_bytes(g, {"v.", "mm."}, {"v.patch_embd.weight.1", "v.position_embd.weight"});
  }
  // (the buffers of reserve() for one patch row)
  static size_t row_bytes(const GgufFile& g) {
    const size_t E = g.get_int("clip.vision.embedding_length", 0), F = g.get_int("clip.vision.feed_forward_length", 0);
    const size_t P = g.get_int("clip.vision.patch_size", 0), mm0 = g.get("mm.0.weight").dims.back();
    const size_t out = g.get("mm.2.weight").dims.back(), K0 = (3 * P * P + 15) / 16 * 16;
    return K0 * 4 + E * 4 + 8 + 2 * E * 4 + std::max({3 * E, F, mm0}) * 4 + std::max(E, out) * 4 + 3 * E * 2;
  }

  // the size a picture is drawn at and its tokens' grid: transformers' get_aspect_ratio_preserving_size, as llama.cpp
  // (mtmd-image.cpp muse_glimmer_grid_size): the cells of 28 pixels kept within max_tokens, the side lengths rounded
  // down or up to whichever pair keeps the aspect ratio best (on a tie the more tokens)
  int plan(int w, int h, int& W, int& H, int& gw, int& gh) const {
    const int unit = patch * kMerge, cap = std::max(1, max_tokens);
    double nph = (double)h / unit, npw = (double)w / unit;
    const double ratio = nph > 0.0 ? npw / nph : 1.0;
    if (nph * npw > (double)cap) {
      nph = std::sqrt((double)cap / ratio);
      npw = nph * ratio;
    }
    const int hs[2] = {(int)std::floor(nph), (int)std::ceil(nph)}, ws[2] = {(int)std::floor(npw), (int)std::ceil(npw)};
    const double ar = (double)h / (double)w;
    int bh = -1, bw = -1;
    double bd = 0.0;
    for (int a = 0; a < 2; ++a)
      for (int b = 0; b < 2; ++b) {
        const int ph = hs[a], pw = ws[b];
        if (ph < 1 || pw < 1 || ph * pw > cap) continue;
        const double d = std::fabs((double)ph / pw - ar);
        if (bh < 0 || d < bd || (d == bd && ph * pw > bh * bw)) bh = ph, bw = pw, bd = d;
      }
    if (bh < 0) bh = std::max(1, (int)std::lround(nph)), bw = std::max(1, (int)std::lround(npw));
    gw = bw, gh = bh, W = bw * unit, H = bh * unit;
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
    const int px = gw * kMerge, py = gh * kMerge, N = px * py, E = n_embd, K0 = k0();
    const int Mp = (N + 127) / 128 * 128;
    e_.encoder_room(bytes_to_add(Mp), "image", !loaded_);
    const zrt::OomThrows oom;  // (no GPU memory: this request's error; it ended the server before 2026-12-24)
    load_whole([&] { load(); });
    const ImageRGB r = W == im.w && H == im.h ? im : img::resize_lanczos(im, W, H);
    reserve(Mp);
    // the rows' order: windows of side x side patches from the top left, in each its 2x2 groups row by row, in each
    // group its patches row by row. ord[m] the patch (raster index) at row m, tok[g] the token of the g-th group
    std::vector<int> ord;
    std::vector<int> tok;
    std::vector<Span> wins;
    ord.reserve(N);
    tok.reserve(n_tok);
    for (int wy = 0; wy < py; wy += side)
      for (int wx = 0; wx < px; wx += side) {
        const int m0 = (int)ord.size();
        for (int y = wy; y < std::min(py, wy + side); y += kMerge)
          for (int x = wx; x < std::min(px, wx + side); x += kMerge) {
            tok.push_back(y / kMerge * gw + x / kMerge);
            for (int d = 0; d < kMerge * kMerge; ++d) ord.push_back((y + d / kMerge) * px + x + d % kMerge);
          }
        wins.push_back({m0, (int)ord.size() - m0});
      }
    const std::vector<Span> all = {{0, N}};
    // patches as (channel, row, column), each row's position (the table at the axes llama.cpp's graph swaps: npy
    // columns, npx rows, read in raster order) and its rotary column and row, counted from 1
    std::vector<float> P((size_t)Mp * K0, 0.0f), A((size_t)N * E);
    std::vector<int> pos((size_t)Mp * 2, 0);
#pragma omp parallel for
    for (int m = 0; m < N; ++m) {
      const int t = ord[m], y = t / px, x = t % px;
      float* a = &P[(size_t)m * K0];
      for (int c = 0; c < 3; ++c)
        for (int ky = 0; ky < patch; ++ky)
          for (int kx = 0; kx < patch; ++kx) {
            const float v = (float)r.px[((size_t)(y * patch + ky) * W + x * patch + kx) * 3 + c];
            a[(c * patch + ky) * patch + kx] = (v / 255.0f - mean_[c]) / std_[c];
          }
      position(t % py, py, t / py, px, &A[(size_t)m * E]);
      pos[2 * m] = x + 1;
      pos[2 * m + 1] = y + 1;
    }
    const auto t0 = std::chrono::steady_clock::now();
    auto& q = e_.cl_.queue;
    CL_CHECK(clEnqueueWriteBuffer(q, bin_, CL_FALSE, 0, P.size() * 4, P.data(), 0, nullptr, nullptr));
    CL_CHECK(clEnqueueWriteBuffer(q, badd_, CL_FALSE, 0, A.size() * 4, A.data(), 0, nullptr, nullptr));
    CL_CHECK(clEnqueueWriteBuffer(q, bpos_, CL_FALSE, 0, pos.size() * 4, pos.data(), 0, nullptr, nullptr));
    gemm(bin_, K0, patch_w_, o_, E, 0, false, Mp, N);
    add(o_, E, badd_, true, N);
    ln(o_, pre_w_, pre_b_, N, x_);
    run_layers_by(
        Mp, N,
        [&](int il) -> const std::vector<Span>& {
          return il == n_layer - 1 || (il + 1) % kSparse == 0 ? all : wins;
        },
        4);
    ln(x_, post_w_, post_b_, N, hn_);
    // each group's 4 rows side by side are one token's input
    const int Mq = (n_tok + 15) / 16 * 16, n4 = kMerge * kMerge;
    gemm(hn_, n4 * E, mm0_, h_, mm0_.N, 0, false, Mq, n_tok);
    bias_act(h_, mm0_.N, zero_, d_.act, n_tok);
    gemm(h_, mm0_.N, mm1_, o_, mm1_.N, 0, false, Mq, n_tok);
    bias_act(o_, mm1_.N, zero_, d_.act, n_tok);
    gemm(o_, mm1_.N, mm2_, h_, n_out, 0, false, Mq, n_tok);
    std::vector<float> g((size_t)n_tok * n_out);
    CL_CHECK(clEnqueueReadBuffer(q, h_, CL_TRUE, 0, g.size() * 4, g.data(), 0, nullptr, nullptr));
    encode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    e_.collect_profile();
    std::vector<float> out(g.size());
    for (int i = 0; i < n_tok; ++i)
      std::copy_n(&g[(size_t)i * n_out], n_out, &out[(size_t)tok[i] * n_out]);
    return out;
  }

 private:
  // (the XMX forms are not compared with this encoder yet: heads of 96 have no vit_attn_x form)
  bool kind_xmx() const override { return false; }
  bool loaded_ = false;
  float mean_[3] = {0.5f, 0.5f, 0.5f}, std_[3] = {0.5f, 0.5f, 0.5f};
  FW patch_w_, mm0_, mm1_, mm2_;
  cl_mem pre_w_ = nullptr, pre_b_ = nullptr, post_w_ = nullptr, post_b_ = nullptr, zero_ = nullptr;
  std::vector<float> pos_table_;
  int cap_ = 0;  // rows the buffers hold
  // a patch row's values, 3 x patch x patch padded to a multiple of 16 (the f16 GEMM's K; 14 x 14 patches: 588 -> 592)
  int k0() const { return (3 * patch * patch + 15) / 16 * 16; }
  cl_mem bin_ = nullptr, badd_ = nullptr, bpos_ = nullptr;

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
  // the matrices as Qwen's dense models run theirs: the mmproj's Q8_0 rows on the engine's int8 GEMM in two passes,
  // half the memory of f16 (~2.1 against ~3.8 GiB). ARC_VIT_Q2=0: f16 (f32 activations and sums), closer to the f32
  // reference token by token but no better in the answers (2026-12-20, a 1,200 x 900 page of small text at 1,064
  // tokens, 200 answer tokens against the reference's rows: KL mean 0.0028 int8 / 0.0015 f16, the same top token
  // 99.5 % both; the server's answers word for word the same). Not where the engine runs two int8 passes of its own
  // (zero/vision_qwen3vl.h's load says why)
  bool int8() const {
    if (e_.q2mm_) return false;
    static const bool on = !getenv("ARC_VIT_Q2") || atoi(getenv("ARC_VIT_Q2")) != 0;
    return on;
  }
  // the biases, the rotary positions (first half of a head the column, second half the row), f16, q scaled
  void heads(const Layer& l, int Mp, int N) override {
    cl_kernel k = kern("vit_qkv_rope", "-DQD=" + std::to_string(hd_));
    int nh = n_head, mp = Mp;
    const float log2_base = (float)std::log2(10000.0);
    set_args(k, 0, h_, l.qkv_b, bpos_, nh, log2_base, mp, q_, k_, v_);
    size_t g[2] = {(size_t)n_embd / 2, (size_t)N};
    e_.run("vit_qkv_rope", k, 2, g, nullptr);
  }
  // the position table at (x of nx columns, y of ny rows), bilinear with half-pixel centres (ggml_interpolate)
  void position(int x, int nx, int y, int ny, float* o) const {
    auto axis = [&](int i, int n, int& a, int& b) {
      const float p = (i + 0.5f) * side / n - 0.5f, fl = std::floor(p);
      a = std::clamp((int)fl, 0, side - 1), b = std::clamp((int)fl + 1, 0, side - 1);
      return p - fl;
    };
    int x0, x1, y0, y1;
    const float fx = axis(x, nx, x0, x1), fy = axis(y, ny, y0, y1);
    const float* t = pos_table_.data();
    const size_t E = n_embd;
    const float *a = t + (y0 * side + x0) * E, *b = t + (y0 * side + x1) * E;
    const float *c = t + (y1 * side + x0) * E, *d = t + (y1 * side + x1) * E;
    for (size_t i = 0; i < E; ++i)
      o[i] = (1 - fy) * ((1 - fx) * a[i] + fx * b[i]) + fy * ((1 - fx) * c[i] + fx * d[i]);
  }
  void drop_load() override {
    drop_layers();
    drop({&patch_w_, &mm0_, &mm1_, &mm2_}, {&pre_w_, &pre_b_, &post_w_, &post_b_, &zero_});
  }
  void load() {
    if (loaded_) return;
    i8_ = int8();
    {  // the two temporal patch kernels see the same frame: their sum is the 2-D patch embedding
      std::vector<float> w = host("v.patch_embd.weight"), w1 = host("v.patch_embd.weight.1");
      if (w.size() != (size_t)n_embd * 3 * patch * patch || w1.size() != w.size())
        throw std::runtime_error("mmproj: the Muse Glimmer patch embedding is not " + std::to_string(n_embd) + " x 3x" +
                                 std::to_string(patch) + "x" + std::to_string(patch));
      const int K = 3 * patch * patch, Kp = k0();
      std::vector<float> p((size_t)n_embd * Kp, 0.0f);
      for (int n = 0; n < n_embd; ++n)
        for (int k = 0; k < K; ++k) p[(size_t)n * Kp + k] = w[(size_t)n * K + k] + w1[(size_t)n * K + k];
      patch_w_ = f16(p, n_embd, Kp, i8_);
    }
    pos_table_ = host("v.position_embd.weight");
    pre_w_ = f32("v.pre_ln.weight");
    pre_b_ = f32("v.pre_ln.bias");
    for (int il = 0; il < n_layer; ++il) load_layer("v", il);
    post_w_ = f32("v.post_ln.weight");
    post_b_ = f32("v.post_ln.bias");
    {  // mm.0's input: value c of patch s at c * 4 + s in the file, at s * E + c in the rows
      const GgufTensor& t = f_.get("mm.0.weight");
      const int N = (int)t.dims.back(), K = (int)(t.nelements() / N), n4 = kMerge * kMerge;
      if (K != n4 * n_embd) throw std::runtime_error("mmproj: unexpected Muse Glimmer mm.0 shape");
      const std::vector<float> v = host("mm.0.weight");
      std::vector<float> w(v.size());
      for (int n = 0; n < N; ++n)
        for (int s = 0; s < n4; ++s)
          for (int c = 0; c < n_embd; ++c) w[(size_t)n * K + s * n_embd + c] = v[(size_t)n * K + c * n4 + s];
      mm0_ = f16(w, N, K, i8_ && int8_takes("mm.0.weight"));
    }
    mm1_ = f16("mm.1.weight");
    mm2_ = f16("mm.2.weight");
    if (mm0_.N % 16 || mm1_.K != mm0_.N || mm1_.N % 16 || mm2_.K != mm1_.N || mm2_.N != n_out)
      throw std::runtime_error("mmproj: unexpected Muse Glimmer projector shapes");
    zero_ = f32(std::vector<float>(std::max(mm0_.N, mm1_.N), 0.0f));  // (the projector has no biases)
    if (i8_) int8_buffers();
    loaded_ = true;
  }
  // buffers for Mp rows (grown as needed: the smaller set released first)
  void reserve(int Mp) {
    if (Mp <= cap_) return;
    const size_t E = n_embd, F = std::max<size_t>({3 * E, (size_t)n_ff, (size_t)mm0_.N, (size_t)n_out}),
                 K0 = k0();
    cap_ = 0;  // (none held until all are made: a smaller picture or clip after a failed one took freed buffers)
    for (cl_mem* m : {&bin_, &badd_, &bpos_, &x_, &hn_, &h_, &o_, &q_, &k_, &v_}) e_.free_buf(*m);
    bin_ = e_.buf((size_t)Mp * K0 * 4);
    badd_ = e_.buf((size_t)Mp * E * 4);
    bpos_ = e_.buf((size_t)Mp * 8);
    x_ = e_.buf((size_t)Mp * E * 4);
    hn_ = e_.buf((size_t)Mp * E * 4);
    h_ = e_.buf((size_t)Mp * F * 4);
    o_ = e_.buf((size_t)Mp * std::max<size_t>({E, (size_t)n_out, (size_t)mm1_.N}) * 4);
    q_ = e_.buf((size_t)Mp * E * 2 + 64);  // (+64: the attention kernels read a block past the last row)
    k_ = e_.buf((size_t)Mp * E * 2 + 64);
    v_ = e_.buf((size_t)Mp * E * 2 + 64);
    cap_ = Mp;
  }
};
