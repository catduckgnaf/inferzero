// inferzero: the Gemma 4 vision encoder (once a copy of the OpenCL engine's src/vision_gemma4v.h, removed 2026-10-20), built on zero/engine.h (Level Zero).
// Gemma 4 vision encoder of the small models (mmproj projector type gemma4v: E2B / E4B) on the GPU.
// A ViT over 16x16 patches (no patch bias; pixels mapped to [-1, 1]), learned position embeddings looked up per
// column and row, 16 layers with RMS "sandwich" norms, per-head q / k RMS norms (v normed without weight), 2-D
// rotary positions (NEOX halves: columns, rows; theta 100), unscaled attention and a GELU-tanh gated FFN; every
// matrix product clamps its input and output to ranges stored in the mmproj ("clippable linears"). Then 3x3 average
// pooling (one token per 48x48 pixels) times sqrt(width), an RMS norm and the projection into the language model.
// Matches llama.cpp tools/mtmd (models/gemma4v.cpp, bicubic dyn-size preprocessing) except the FFN activation:
// Google's config says gelu_pytorch_tanh, which this follows (llama.cpp falls back to gelu_quick for these files).
//
// As VisionQwen3VL: f16 weights, f32 activations and accumulation (zero/kernels/ops.cl vit_gemm_f16), f32 attention
// (vit_attn_rows); the CPU only decodes, resizes and lays out the image. Weights are uploaded on the first image.
#pragma once
#include "encoder.h"
#include "../src/image.h"
#include "../src/vision_gemma4.h"
#include <chrono>
#include <cfloat>
#include <cmath>
#include <string>
#include <vector>

class VisionGemma4V : public GemmaImageEncoder, public Encoder {
 public:
  int patch = 16, pool = 3, pos_size = 0;
  double encode_ms = 0;  // last image, GPU part

  VisionGemma4V(const std::string& path, Engine& eng)
      : Encoder(path, eng, {"the vision encoder (Gemma 4)", "vit_gemm", "vit_attn", "g4v_norm", "vit_bias_act",
                            "vit_add", 1, true}) {
    if (f_.get_str("clip.vision.projector_type") != "gemma4v")
      throw std::runtime_error("mmproj: not a Gemma 4 vision projector (gemma4v)");
    n_embd = (int)f_.get_int("clip.vision.embedding_length", 0);
    n_ff = (int)f_.get_int("clip.vision.feed_forward_length", 0);
    n_layer = (int)f_.get_int("clip.vision.block_count", 0);
    n_head = (int)f_.get_int("clip.vision.attention.head_count", 12);
    patch = (int)f_.get_int("clip.vision.patch_size", 16);
    pool = (int)f_.get_int("clip.vision.projector.scale_factor", 3);
    n_out = (int)f_.get_int("clip.vision.projection_dim", 0);
    eps = (float)f_.get_float("clip.vision.attention.layer_norm_epsilon", 1e-6);
    if (const auto* m = f_.get_floats("clip.vision.image_mean"))
      for (int c = 0; c < 3 && c < (int)m->size(); ++c) mean_[c] = (float)(*m)[c];
    if (const auto* s = f_.get_floats("clip.vision.image_std"))
      for (int c = 0; c < 3 && c < (int)s->size(); ++c) std_[c] = (float)(*s)[c];
    hd_ = n_head > 0 && n_embd % n_head == 0 ? n_embd / n_head : 0;
    if (n_embd % 16 || n_ff % 16 || n_out % 16 || !head_ok(hd_) || 3 * patch * patch % 16)
      throw std::runtime_error("mmproj: this Gemma 4 vision shape is not supported on the GPU (embedding " +
                               std::to_string(n_embd) + ", heads " + std::to_string(n_head) + ")");
    {  // (the shapes the encoder indexes by n_embd: a position table not [2][pos][E], or a patch weight not E wide,
       //  read or wrote past their rows, audit 2026-11-18)
      const GgufTensor& pe = f_.get("v.position_embd.weight");
      const GgufTensor& pw = f_.get("v.patch_embd.weight");
      if (pe.dims.size() < 3 || (int)pe.dims[0] != n_embd || pe.dims[1] < 1 || pe.dims[2] < 2 || pw.dims.size() < 4 ||
          (int)pw.dims[3] != n_embd || pw.dims[0] * pw.dims[1] * pw.dims[2] != (decltype(pw.dims[0]))3 * patch * patch)
        throw std::runtime_error("mmproj: unexpected Gemma 4 vision position / patch tensor shapes");
    }
    pos_size = (int)f_.get("v.position_embd.weight").dims[1];
    // Google's default budget is 280 tokens, 1120 the most it was trained with; small text needs the full 1120
    min_tokens = 1120;
    max_tokens = 1120;
  }

  int out_dim() const override { return n_out; }
  // head sizes the kernels take: 64 (E2B / E4B), 72 (26B-A4B: g4v_qkv_hd, vit_attn_rows -DHD=72)
  static bool head_ok(int hd) { return hd == 64 || hd == 72; }

  // GPU memory the encoder takes for images of up to max_tokens (weights + the buffers of reserve()).
  static size_t gpu_bytes(const GgufFile& g, int max_tokens) {
    const size_t E = g.get_int("clip.vision.embedding_length", 0);
    const size_t pool = g.get_int("clip.vision.projector.scale_factor", 3);
    // (a shape the encoder refuses: nothing to keep free)
    const int64_t nh = g.get_int("clip.vision.attention.head_count", 12);
    if (nh <= 0 || E % nh || !head_ok((int)(E / nh))) return 0;
    return weight_bytes(g) + ((size_t)max_tokens * pool * pool + 127) / 128 * 128 * row_bytes(g);
  }
  static size_t weight_bytes(const GgufFile& g) {
    return enc_weight_bytes(g, {"v.", "mm.input"}, {"v.position_embd.weight"});
  }
  // (the buffers of reserve() for one patch row)
  static size_t row_bytes(const GgufFile& g) {
    const size_t E = g.get_int("clip.vision.embedding_length", 0), F = g.get_int("clip.vision.feed_forward_length", 0);
    const size_t P = g.get_int("clip.vision.patch_size", 16), out = g.get_int("clip.vision.projection_dim", 0);
    const size_t K0 = 3 * P * P;
    return K0 * 4 + E * 4 + 8 + E * 4 + E * 4 + std::max(3 * E, 2 * F) * 4 + F * 4 + E * 4 +
           std::max(E, out) * 4 + 3 * E * 2;
  }

  // Tokens an image of this size becomes, and the resized size (multiples of 48 pixels).
  int plan(int w, int h, int& W, int& H) const override {
    const int unit = patch * pool;
    const int64_t px = (int64_t)unit * unit;
    img::fit_size(w, h, unit, (int64_t)min_tokens * px, (int64_t)max_tokens * px, W, H);
    if ((int64_t)W * H > (int64_t)max_tokens * px) {  // (scaling up rounds up: round down again)
      const int W0 = W, H0 = H;
      img::fit_size(W0, H0, unit, 0, (int64_t)max_tokens * px, W, H);
    }
    return (W / unit) * (H / unit);
  }

  std::vector<float> encode(const ImageRGB& im, int& n_tok) override {
    int W, H;
    n_tok = plan(im.w, im.h, W, H);
    e_.encoder_room(bytes_to_add((W / patch * (H / patch) + 127) / 128 * 128), "image", !loaded_);
    const zrt::OomThrows oom;  // (no GPU memory: this request's error; it ended the server before 2026-12-24)
    load_whole([&] { load(); });
    const ImageRGB r = img::resize_bicubic(im, W, H);
    const int px = W / patch, py = H / patch, N = px * py, E = n_embd, K0 = 3 * patch * patch;
    if (px > pos_size || py > pos_size) throw std::runtime_error("image too large for the position table");
    const int Mp = (N + 127) / 128 * 128;
    reserve(Mp, n_tok);
    // patches row-major as (channel, row, column) pixels in [-1, 1]; per patch the column and row embeddings
    std::vector<float> P((size_t)Mp * K0, 0.0f), A((size_t)N * E);
    std::vector<int> pos((size_t)Mp * 2, 0);
#pragma omp parallel for
    for (int p = 0; p < N; ++p) {
      const int y = p / px, x = p % px;
      float* a = &P[(size_t)p * K0];
      for (int c = 0; c < 3; ++c)
        for (int ky = 0; ky < patch; ++ky)
          for (int kx = 0; kx < patch; ++kx)
            a[(c * patch + ky) * patch + kx] =
                2.0f * ((r.px[((size_t)(y * patch + ky) * W + x * patch + kx) * 3 + c] / 255.0f - mean_[c]) / std_[c]) - 1.0f;
      const float* tx = &pos_table_[(size_t)x * E];
      const float* ty = &pos_table_[((size_t)pos_size + y) * E];
      float* o = &A[(size_t)p * E];
      for (int i = 0; i < E; ++i) o[i] = tx[i] + ty[i];
      pos[2 * p] = x;
      pos[2 * p + 1] = y;
    }
    const auto t0 = std::chrono::steady_clock::now();
    auto& q = e_.cl_.queue;
    CL_CHECK(clEnqueueWriteBuffer(q, bin_, CL_FALSE, 0, P.size() * 4, P.data(), 0, nullptr, nullptr));
    CL_CHECK(clEnqueueWriteBuffer(q, badd_, CL_FALSE, 0, A.size() * 4, A.data(), 0, nullptr, nullptr));
    CL_CHECK(clEnqueueWriteBuffer(q, bpos_, CL_FALSE, 0, pos.size() * 4, pos.data(), 0, nullptr, nullptr));

    gemm(bin_, K0, patch_w_, x_, E, 0, false, Mp, N);
    add(x_, E, badd_, true, N);
    // (heads of 72 dims, the 26B: the softmax over 8 keys a step, a 1,064-token image 4.48 -> 3.81 s (2: 4.63,
    //  12: 3.90, 16: 3.90); not bit-identical to 4 keys, the model's KL against an exact encoder unchanged, see QUEUE
    //  21.7. E2B / E4B keep 4: no faster with 8, 1.79 s either way)
    run_layers(Mp, N, {{0, N}}, hd_ == 72 ? 8 : 4);
    // 3x3 average pooling times sqrt(E), RMS norm, projection
    const int Mq = (n_tok + 127) / 128 * 128;
    {
      cl_kernel k = kern("g4v_pool", "");
      int e = E, p = px, K = pool;
      float sc = std::sqrt((float)E);
      set_args(k, 0, x_, e, p, K, sc, t_);
      size_t g[2] = {(size_t)E, (size_t)n_tok};
      e_.run("g4v_pool", k, 2, g, nullptr);
    }
    if (std_bias_) {  // (26B-A4B: (pooled - std_bias) * std_scale, as llama.cpp gemma4v)
      cl_kernel k = kern("g4v_std", "");
      int e = E;
      set_args(k, 0, t_, e, std_bias_, std_scale_);
      size_t g[2] = {(size_t)E, (size_t)n_tok};
      e_.run("g4v_pool", k, 2, g, nullptr);
    }
    rms(t_, ones_, -FLT_MAX, FLT_MAX, hn_, n_tok);
    gemm(hn_, E, proj_, o_, n_out, 0, false, Mq, n_tok);
    std::vector<float> out((size_t)n_tok * n_out);
    CL_CHECK(clEnqueueReadBuffer(q, o_, CL_TRUE, 0, out.size() * 4, out.data(), 0, nullptr, nullptr));
    encode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    e_.collect_profile();
    return out;
  }

 private:
  float mean_[3] = {0.0f, 0.0f, 0.0f}, std_[3] = {1.0f, 1.0f, 1.0f};
  // (the engine on two int8 passes (Gemma 4 26B / 12B): the matrix products on its int8 GEMM, Q8_0 weights from the
  //  file's values and the activations on two passes; the model's KL against an exact encoder (tools/gemma4v_ref
  //  REF_VW=q8 REF_VA=2, vision_testz ARC_VIS_LM, shapes.png) 0.0015 against 0.0008 for f16 weights and f32 products,
  //  32 / 32 tokens the same; on one pass 0.0118. E4B (one pass) keeps the f32 products. ARC_VIT_F32=1: f32 always)
  bool loaded_ = false;
  int hd_ = 64;
  cl_mem std_bias_ = nullptr, std_scale_ = nullptr;
  FW patch_w_, proj_;
  std::vector<float> pos_table_;
  int cap_ = 0, cap_tok_ = 0;
  cl_mem bin_ = nullptr, badd_ = nullptr, bpos_ = nullptr, ones_ = nullptr;

  // q / k / v clamped, the heads' norms, the rotary positions of the column and the row, f16 (the attention unscaled)
  void heads(const Layer& l, int Mp, int N) override {
    cl_kernel k = hd_ == 64 ? kern("g4v_qkv") : kern("g4v_qkv_hd", "-DG4V_HD=" + std::to_string(hd_));
    int nh = n_head, mp = Mp;
    float ep = eps, lb = (float)std::log2(100.0);
    const F8 cl = {{l.q.out_lo, l.q.out_hi, l.k.out_lo, l.k.out_hi, l.v.out_lo, l.v.out_hi, 0.0f, 0.0f}};
    set_args(k, 0, h_, nh, l.qn, l.kn, bpos_, ep, cl, lb, mp, q_, k_, v_);
    size_t g[2] = {(size_t)n_head * 16, (size_t)N}, lw[2] = {16, 1};
    e_.run("g4v_qkv", k, 2, g, lw);
  }
  // what encode() still has to put on the GPU for Mp patch rows
  size_t bytes_to_add(int Mp) const {
    const int have = std::max(cap_, cap_tok_);
    size_t b = Mp > have ? (size_t)(Mp - have) * row_bytes(f_) : 0;
    if (!loaded_) b += weight_bytes(f_) - (int8() ? enc_q8_saved(f_, {"v.blk.", "mm."}) : 0);
    return b;
  }
  bool int8() const { return e_.q2mm_ && !(getenv("ARC_VIT_F32") && atoi(getenv("ARC_VIT_F32")) != 0); }
  void drop_load() override {
    drop_layers();
    drop({&patch_w_, &proj_}, {&ones_, &std_bias_, &std_scale_});
  }
  void load() {
    if (loaded_) return;
    i8_ = int8();
    {  // conv weight [E][3][16][16] = rows of (channel, row, column)
      const GgufTensor& t = f_.get("v.patch_embd.weight");
      patch_w_ = f16(host("v.patch_embd.weight"), (int)t.dims[3], 3 * patch * patch, i8_);
    }
    pos_table_ = host("v.position_embd.weight");
    for (int il = 0; il < n_layer; ++il) load_layer_clamped("v", il);
    {
      const std::vector<float> one(n_embd, 1.0f);  // (the weightless RMS norm before the projection)
      ones_ = e_.buf(one.size() * 4, one.data());
    }
    if (f_.find("v.std_bias") && f_.find("v.std_scale")) {
      std_bias_ = f32("v.std_bias");
      std_scale_ = f32("v.std_scale");
    }
    proj_ = f16("mm.input_projection.weight");
    if (proj_.K != n_embd || proj_.N != n_out) throw std::runtime_error("mmproj: unexpected Gemma 4 vision projection");
    if (i8_) e_.ensure_stage();  // (MoE models decode Q8_0 rows just in time: staging for these sizes)
    loaded_ = true;
  }
  // buffers for Mp patch rows and n_tok output tokens (grown as needed: the smaller set released first)
  void reserve(int Mp, int n_tok) {
    const int Mq = (n_tok + 127) / 128 * 128;
    if (Mp <= cap_ && Mq <= cap_tok_) return;
    const size_t E = n_embd, F = n_ff, K0 = 3 * patch * patch, R = std::max({Mp, Mq, cap_, cap_tok_});
    const int cap = std::max(cap_, Mp), cap_tok = std::max(cap_tok_, Mq);
    cap_ = cap_tok_ = 0;  // (none held until all are made: a smaller picture after a failed one took freed buffers)
    for (cl_mem* m : {&bin_, &badd_, &bpos_, &x_, &hn_, &h_, &g_, &t_, &o_, &q_, &k_, &v_}) e_.free_buf(*m);
    bin_ = e_.buf(R * K0 * 4);
    badd_ = e_.buf(R * E * 4);
    bpos_ = e_.buf(R * 8);
    x_ = e_.buf(R * E * 4);
    hn_ = e_.buf(R * E * 4);
    h_ = e_.buf(R * std::max<size_t>(3 * E, 2 * F) * 4);
    g_ = e_.buf(R * F * 4);
    t_ = e_.buf(R * E * 4);
    o_ = e_.buf(R * std::max<size_t>(E, n_out) * 4);
    q_ = e_.buf(R * E * 2 + 64);  // (+64: the 16-lane vit_attn_rows reads a block past the last row, head 72)
    k_ = e_.buf(R * E * 2 + 64);
    v_ = e_.buf(R * E * 2 + 64);
    cap_ = cap;
    cap_tok_ = cap_tok;
  }
};
