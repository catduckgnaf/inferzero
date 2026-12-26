// Whisper on an Arc GPU: src/whisper.h's Backend on an Engine without a language model (zero/engine.h Bare). Its
// matrices are the shared layer's Q8_0 weights (make_weight) and its products linear() (zero/gemm/layer.h: the prompt
// tile, on XMX where the GPU has it, and the GEMVs of 1-8 rows), the activations int8 with a scale per 32 values; the
// encoder's attention is the image encoders' (zero/gemm/strategies/vit_attn.h). What is Whisper's own, its
// convolutions, embeddings, decoder attention and keys / values, is zero/kernels/whisper.cl.
// The decoder runs every token through the same products with the rows padded to 16 (its weights are read once per
// pass: beams and samples share it). docs/whisper-native.md.
#pragma once
#include "../src/load_progress.h"
#include "../src/quants.h"
#include "../src/whisper.h"
#include "engine.h"
#include "npu/whisper_npu.h"
#include <chrono>

class WhisperEngine : public whisper::Backend {
 public:
  // npu: the encoder on the NPU (zero/npu/whisper_npu.h), the decoder here
  WhisperEngine(const whisper::Model& m, const std::string& kernel_dir = "zero/kernels", int max_seq = 5, bool npu = false)
      : e_(options(kernel_dir, npu), {"whisper", activations(m), q2_env() < 1 << 30}), m_(m), hp_(m.hp),
        max_seq_(std::max(1, max_seq)) {
    init(m, npu);
  }

 private:
  static constexpr int kConv1K = 512;  // (conv1's rows, 3 x the mel bins, padded to whole superblocks)
  Engine e_;
  static EngineOptions options(const std::string& kernel_dir, bool npu) {
    // (the NPU's driver is a second Level Zero driver: Level Zero initialized for every type before the GPU runtime,
    //  which asks for GPUs only)
    if (npu && ze_load()) zeInit(0);
    EngineOptions o;
    o.kernel_dir = kernel_dir;
    o.side = true;
    return o;
  }
  static int pad16(int n) { return (n + 15) / 16 * 16; }
  // the most values a product reads: 3,008 rows of conv1, 1,504 of conv2 (3 D) and of the FFN's second matrix (F)
  static size_t activations(const whisper::Model& m) {
    const size_t D = m.hp.d, F = m.file->get("encoder/layer_0/ffn/linear_0/weight").shape[0];
    const size_t A = pad16(m.hp.n_audio_ctx), T = pad16(whisper::kWindowFrames);
    return std::max({T * kConv1K, A * 3 * D, A * F, T * D});
  }
  // ARC_WH_Q2=n: the encoder's layers from n on run their products in two int8 passes (the value, then its rounding
  // residual): the last layers carry rows with very large activations that one pass rounds too coarsely
  static int q2_env() { return getenv("ARC_WH_Q2") ? atoi(getenv("ARC_WH_Q2")) : 1 << 30; }

  void init(const whisper::Model& m, bool npu) {
    const auto t0 = std::chrono::steady_clock::now();
    e_.profile = getenv("ARC_PROF") && atoi(getenv("ARC_PROF")) != 0;
    const int D = hp_.d, A = hp_.n_audio_ctx;
    Ap_ = (A + 15) / 16 * 16;
    T1p_ = (whisper::kWindowFrames + 15) / 16 * 16;
    Vp_ = (hp_.n_vocab + 15) / 16 * 16;
    const int F = m.file->get("encoder/layer_0/ffn/linear_0/weight").shape[0];
    F_ = F;
    // weights: Q8_0 GEMM form; biases f16 (the encoder's only when it runs here)
    const double nl = (npu ? 0 : hp_.enc_layers) + hp_.dec_layers;  // (the scripts' progress bar: layers loaded)
    const char* what = "loading Whisper";
    loadp::step(what, 0, nl);
    if (!npu) {
    conv1_ = weight_conv("encoder/conv1/weight", kConv1K);
    conv1_b_ = half_buf("encoder/conv1/bias");
    conv2_ = weight_conv("encoder/conv2/weight", 3 * D);
    conv2_b_ = half_buf("encoder/conv2/bias");
    enc_pos_ = half_buf("encoder/position_encodings/encodings");
    for (int l = 0; l < hp_.enc_layers; ++l) {
      const std::string p = "encoder/layer_" + std::to_string(l) + "/";
      EncL L;
      L.ln1g = half_buf(p + "self_attention/layer_norm/gamma");
      L.ln1b = half_buf(p + "self_attention/layer_norm/beta");
      L.qkv = weight(p + "self_attention/linear_0/weight");
      L.qkv_b = half_buf(p + "self_attention/linear_0/bias");
      L.out = weight(p + "self_attention/linear_1/weight");
      L.out_b = half_buf(p + "self_attention/linear_1/bias");
      L.ln2g = half_buf(p + "ffn/layer_norm/gamma");
      L.ln2b = half_buf(p + "ffn/layer_norm/beta");
      L.fc1 = weight(p + "ffn/linear_0/weight");
      L.fc1_b = half_buf(p + "ffn/linear_0/bias");
      L.fc2 = weight(p + "ffn/linear_1/weight");
      L.fc2_b = half_buf(p + "ffn/linear_1/bias");
      enc_.push_back(L);
      loadp::step(what, l + 1, nl);
    }
    enc_lng_ = half_buf("encoder/layer_norm/gamma");
    enc_lnb_ = half_buf("encoder/layer_norm/beta");
    }
    for (int l = 0; l < hp_.dec_layers; ++l) {
      const std::string p = "decoder/layer_" + std::to_string(l) + "/";
      DecL L;
      L.ln1g = half_buf(p + "self_attention/layer_norm/gamma");
      L.ln1b = half_buf(p + "self_attention/layer_norm/beta");
      L.qkv = weight(p + "self_attention/linear_0/weight", 0, true);
      L.qkv_b = half_buf(p + "self_attention/linear_0/bias");
      L.out = weight(p + "self_attention/linear_1/weight", 0, true);
      L.out_b = half_buf(p + "self_attention/linear_1/bias");
      L.ln2g = half_buf(p + "attention/layer_norm/gamma");
      L.ln2b = half_buf(p + "attention/layer_norm/beta");
      L.cq = weight(p + "attention/linear_0/weight", 0, true);
      L.cq_b = half_buf(p + "attention/linear_0/bias");
      L.ckv = weight(p + "attention/linear_1/weight");
      L.ckv_b = half_buf(p + "attention/linear_1/bias");
      L.cout = weight(p + "attention/linear_2/weight", 0, true);
      L.cout_b = half_buf(p + "attention/linear_2/bias");
      L.ln3g = half_buf(p + "ffn/layer_norm/gamma");
      L.ln3b = half_buf(p + "ffn/layer_norm/beta");
      L.fc1 = weight(p + "ffn/linear_0/weight", 0, true);
      L.fc1_b = half_buf(p + "ffn/linear_0/bias");
      L.fc2 = weight(p + "ffn/linear_1/weight", 0, true);
      L.fc2_b = half_buf(p + "ffn/linear_1/bias");
      L.ck16 = buf((size_t)hp_.n_head * Ap_ * 64 * 2 + 64);  // (the window's keys / values, f16, head-major)
      L.cv16 = buf((size_t)hp_.n_head * Ap_ * 64 * 2 + 64);
      L.ck16b = buf((size_t)hp_.n_head * Ap_ * 64 * 2 + 64);
      L.cv16b = buf((size_t)hp_.n_head * Ap_ * 64 * 2 + 64);
      dec_.push_back(L);
      loadp::step(what, (npu ? 0 : hp_.enc_layers) + l + 1, nl);
    }
    // (one f32 buffer for every layer's cross keys / values before wh_ckv_pack makes them f16: it was one per layer,
    //  0.46 GiB for large-v3's 32; the layers are packed one after the other on the in-order queue)
    ckv_buf_ = buf((size_t)Ap_ * 2 * D * 4);
    dec_lng_ = half_buf("decoder/layer_norm/gamma");
    dec_lnb_ = half_buf("decoder/layer_norm/beta");
    emb_ = half_buf("decoder/embeddings/weight");
    dec_pos_ = half_buf("decoder/position_encodings/encodings");
    head_ = weight("decoder/embeddings/weight", Vp_, true);  // (tied: the output head, rows padded to a multiple of 16)
    mel_ = buf((size_t)hp_.n_mels * whisper::kWindowFrames * 4);
    col_ = buf(std::max((size_t)T1p_ * kConv1K, (size_t)Ap_ * 3 * D) * 4);
    h1_ = buf((size_t)T1p_ * D * 4);
    x_ = buf((size_t)Ap_ * D * 4);
    hn_ = buf((size_t)Ap_ * D * 4);
    qkv_ = buf((size_t)Ap_ * 3 * D * 4);
    att_ = buf((size_t)Ap_ * D * 4);
    y_ = buf((size_t)Ap_ * D * 4);
    ff_ = buf((size_t)Ap_ * F * 4);
    q16_ = buf((size_t)hp_.n_head * Ap_ * 64 * 2 + 4096);
    k16_ = buf((size_t)hp_.n_head * Ap_ * 64 * 2 + 4096);
    v16_ = buf((size_t)hp_.n_head * Ap_ * 64 * 2 + 4096);
    // the decoder: a KV cache per sequence, row inputs, logits
    if (hp_.n_text_ctx < 1 || hp_.n_text_ctx > 448)  // (wh_self_attn's scores: __local float sc[448])
      throw std::runtime_error("whisper: more than 448 text positions is not supported");
    kc_ = buf((size_t)max_seq_ * hp_.dec_layers * hp_.n_text_ctx * D * 4);
    vc_ = buf((size_t)max_seq_ * hp_.dec_layers * hp_.n_text_ctx * D * 4);
    const int maxR = (hp_.n_text_ctx + 15) / 16 * 16;
    rtok_ = buf((size_t)maxR * 4);
    rseq_ = buf((size_t)maxR * 4);
    rpos_ = buf((size_t)maxR * 4);
    logits_ = buf((size_t)maxR * Vp_ * 4);
    {  // the split cross-attention's partial results (whisper.cl wh_cross_part)
      const size_t parts = (size_t)hp_.n_head * ((A + 191) / 192) * maxR;
      pm_ = buf(parts * 4);
      pl_ = buf(parts * 4);
      po_ = buf(parts * 64 * 4);
    }
    hmap_ = buf((size_t)hp_.n_head * 4);
    no_save_ = buf((size_t)hp_.n_head * 4);
    {
      std::vector<int> none(hp_.n_head, -1);
      clEnqueueWriteBuffer(cl_.queue, no_save_, CL_TRUE, 0, none.size() * 4, none.data(), 0, nullptr, nullptr);
    }
    lens_.assign(max_seq_, 0);
    if (npu) {
      npu_ = std::make_unique<WhisperNpuEncoder>(m);
      h16_ = buf((size_t)A * D * 2 + 64);
    }
    load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  }

 public:
  double load_ms = 0, npu_ms = 0;  // (npu_ms: the NPU encoder's time)
  const size_t& gpu_bytes = e_.gpu_bytes;
  const WhisperNpuEncoder* npu() const { return npu_.get(); }
  const std::map<std::string, double>& prof_ms = e_.prof_ms;  // (ARC_PROF=1: GPU time per kernel name)
  const std::map<std::string, int>& prof_n = e_.prof_n;       // (... and launches)

  // ---------------------------------------------------------------- Backend
  void encode(const float* mel) override { encode_frames(mel, whisper::kWindowFrames, false, false); }
  // a part of the window for its language (its first `frames` frames, silence after them), into the second keys /
  // values, which the decoder reads until part_done() (the window's stay). short_context: the encoder on the first
  // 10 s of the window only (the part + 0.5 s when longer), ~1/4 of the work; the NPU's graphs have the whole
  // window's shape. Returns whether the context was the whole window
  bool encode_part(const float* mel, int frames, bool short_context) override {
    return encode_frames(mel, frames, true, short_context);
  }
  void part_done() override { part_ = false; }

  bool encode_frames(const float* mel, int frames, bool part, bool short_context) {
    const int D = hp_.d, C = hp_.n_mels, W = whisper::kWindowFrames;
    // (the part alone, without the silence after it, came out English for most Indonesian utterances; with 10 s of
    //  context, a few low-confidence ones; whisper.h checks those on the whole window)
    const int A = short_context && !npu_ ? std::clamp(std::max((frames + 1) / 2 + 25, 500), 16, hp_.n_audio_ctx)
                                         : hp_.n_audio_ctx;
    const int Ap = (A + 15) / 16 * 16, T = std::min(W, 2 * A), Tp = (T + 15) / 16 * 16;
    part_ = part;
    part_a_ = A;
    if (npu_) {  // the encoder on the NPU; its output here for the cross-attention keys / values
      const auto t0 = std::chrono::steady_clock::now();
      const uint16_t* h = npu_->encode(mel);
      npu_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      CL_CHECK(clEnqueueWriteBuffer(cl_.queue, h16_, CL_FALSE, 0, (size_t)A * D * 2, h, 0, nullptr, nullptr));
      cl_kernel k = wk("wh_h2f");
      int d = D, a = A;
      set_args(k, 0, h16_, d, a, hn_);
      size_t g[2] = {(size_t)D, (size_t)Ap_};
      run("h2f", k, 2, g, nullptr);
      cross_kv(A, Ap_, part);
      return true;
    }
    if (T == W) {
      CL_CHECK(clEnqueueWriteBuffer(cl_.queue, mel_, CL_FALSE, 0, (size_t)C * T * 4, mel, 0, nullptr, nullptr));
    } else {  // (the part's frames, rows of T)
      std::vector<float> m((size_t)C * T);
      for (int c = 0; c < C; ++c) memcpy(&m[(size_t)c * T], mel + (size_t)c * W, (size_t)T * 4);
      CL_CHECK(clEnqueueWriteBuffer(cl_.queue, mel_, CL_TRUE, 0, m.size() * 4, m.data(), 0, nullptr, nullptr));
    }
    {  // conv1 + GELU
      cl_kernel k = wk("wh_im2col1");
      int c = C, t = T, kp = kConv1K;
      set_args(k, 0, mel_, c, t, kp, col_);
      size_t g[2] = {(size_t)kConv1K, (size_t)Tp};
      run("im2col1", k, 2, g, nullptr);
      quant(col_, kConv1K, Tp, T);
      gemm(conv1_, Tp, h1_, D);
      bias_gelu(h1_, D, conv1_b_, Tp, nullptr);
    }
    {  // conv2 + GELU + positions
      cl_kernel k = wk("wh_im2col2");
      int t = T, d = D, a = A;
      set_args(k, 0, h1_, t, d, a, col_);
      size_t g[2] = {(size_t)3 * D, (size_t)Ap};
      run("im2col2", k, 2, g, nullptr);
      quant(col_, 3 * D, Ap, A);
      gemm(conv2_, Ap, x_, D);
      bias_gelu(x_, D, conv2_b_, A, enc_pos_);
    }
    // (checks: WH_DUMP_DIR=<folder> writes the residual stream after each layer, L<n>.bin, L-1: after the convolutions)
    auto dump = [&](int at) {
      const char* dir = getenv("WH_DUMP_DIR");
      if (!dir) return;
      std::vector<float> o((size_t)A * D);
      CL_CHECK(clEnqueueReadBuffer(cl_.queue, x_, CL_TRUE, 0, o.size() * 4, o.data(), 0, nullptr, nullptr));
      std::ofstream(std::string(dir) + "/L" + std::to_string(at) + ".bin", std::ios::binary).write((const char*)o.data(), o.size() * 4);
    };
    dump(-1);
    int li = 0;
    cl_mem pend = nullptr;  // (fc2's bias: its residual is added by the next layer's first LayerNorm)
    for (const EncL& L : enc_) {
      two_ = li >= q2_from_;
      ln_quant(x_, pend ? y_ : nullptr, pend, D, A, L.ln1g, L.ln1b, Ap);
      pend = nullptr;
      gemm(L.qkv, Ap, qkv_, 3 * D);
      {
        cl_kernel k = wk("wh_qkv_split");
        int d = D, mp = Ap;
        set_args(k, 0, qkv_, L.qkv_b, d, mp, q16_, k16_, v16_);
        size_t g[2] = {(size_t)D, (size_t)Ap};
        run("qkv_split", k, 2, g, nullptr);
      }
      {
        gemm::VitAttnIn a;
        a.q = q16_, a.k = k16_, a.v = v16_, a.out = att_;
        a.n = A, a.Mp = Ap, a.nh = hp_.n_head, a.hd = 64, a.kind_xmx = true;
        e_.vit_attention("enc_attn", a);
      }
      quant(att_, D, Ap, A);
      gemm(L.out, Ap, y_, D);
      ln_quant(x_, y_, L.out_b, D, A, L.ln2g, L.ln2b, Ap);
      gemm(L.fc1, Ap, ff_, F_);
      gelu_quant(ff_, F_, L.fc1_b, Ap, A);
      gemm(L.fc2, Ap, y_, D);
      pend = L.fc2_b;
      if (getenv("WH_DUMP_DIR")) {  // (the dump is of the layer's whole output)
        bias_res(x_, y_, D, pend, A);
        pend = nullptr;
      }
      dump(++li);
    }
    if (pend) bias_res(x_, y_, D, pend, A);
    two_ = q2_from_ <= hp_.enc_layers;  // (the cross-attention keys / values from the last layer's output too)
    layernorm(x_, D, A, enc_lng_, enc_lnb_, hn_, Ap);
    cross_kv(A, Ap, part);
    return A == hp_.n_audio_ctx;
  }
  // the decoder layers' cross-attention keys / values of this window (or part: the second ones), from the encoder
  // output in hn_ (A positions, Ap rows); packed with the window's row stride either way
  void cross_kv(int A, int Ap, bool part) {
    const int D = hp_.d;
    quant(hn_, D, Ap, A);
    for (DecL& L : dec_) {
      gemm(L.ckv, Ap, ckv_buf_, 2 * D);
      cl_kernel k = wk("wh_ckv_pack");
      int d = D, ap = Ap_;
      set_args(k, 0, ckv_buf_, L.ckv_b, d, ap, part ? L.ck16b : L.ck16, part ? L.cv16b : L.cv16);
      size_t g[2] = {(size_t)D, (size_t)A};
      run("ckv_pack", k, 2, g, nullptr);
    }
    two_ = false;
    collect();
  }
  // the encoder output (after the final LayerNorm) of the last window, [n_audio_ctx][d] f32 (checks)
  std::vector<float> encoder_output() {
    std::vector<float> o((size_t)hp_.n_audio_ctx * hp_.d);
    clEnqueueReadBuffer(cl_.queue, hn_, CL_TRUE, 0, o.size() * 4, o.data(), 0, nullptr, nullptr);
    return o;
  }

  void reset(int n) override {
    if (n > max_seq_) throw std::runtime_error("whisper: more decoder sequences than the engine holds");
    n_seq_ = n;
    std::fill(lens_.begin(), lens_.end(), 0);
  }
  void copy(int dst, int src) override {
    if (dst == src) return;
    cl_kernel k = wk("wh_kv_copy");
    int d = dst, s = src, L = hp_.dec_layers, ctx = hp_.n_text_ctx, len = lens_[src], D = hp_.d;
    set_args(k, 0, d, s, L, ctx, len, D, kc_, vc_);
    size_t g[2] = {(size_t)D, (size_t)ctx * L};
    run("kv_copy", k, 2, g, nullptr);
    lens_[dst] = lens_[src];
  }
  void append(int s, const int* tok, int n, int rows, float* logits) override {
    std::vector<int> seq(n, s), pos(n);
    for (int i = 0; i < n; ++i) pos[i] = lens_[s] + i;
    forward(tok, seq.data(), pos.data(), n, rows, logits, nullptr, nullptr);
    lens_[s] += n;
  }
  void append_batch(const int* seqs, const int* tok, int k, float* logits, int n_vocab) override {
    (void)n_vocab;
    std::vector<int> pos(k);
    for (int i = 0; i < k; ++i) pos[i] = lens_[seqs[i]];
    forward(tok, seqs, pos.data(), k, k, logits, nullptr, nullptr);
    for (int i = 0; i < k; ++i) ++lens_[seqs[i]];
  }
  void cross_attention(const int* tok, int n, const std::vector<std::pair<int, int>>& heads, std::vector<float>& scores,
                       std::vector<float>& p) override {
    reset(1);
    std::vector<float> lg((size_t)n * hp_.n_vocab);
    std::vector<int> seq(n, 0), pos(n);
    for (int i = 0; i < n; ++i) pos[i] = i;
    forward(tok, seq.data(), pos.data(), n, n, lg.data(), &heads, &scores);
    lens_[0] = n;
    p.assign(n > 0 ? n - 1 : 0, 0.0f);
#pragma omp parallel  // (the rows are independent: each the same arithmetic on its own thread)
    {
      std::vector<float> lp;
#pragma omp for schedule(static)
      for (int i = 0; i < n - 1; ++i) {
        whisper::log_softmax(&lg[(size_t)i * hp_.n_vocab], hp_.n_vocab, lp);
        p[i] = std::exp(lp[tok[i + 1]]);
      }
    }
  }

 private:
  struct EncL {
    cl_mem ln1g, ln1b, qkv_b, out_b, ln2g, ln2b, fc1_b, fc2_b;
    GpuWeight qkv, out, fc1, fc2;
  };
  struct DecL {
    cl_mem ln1g, ln1b, qkv_b, out_b, ln2g, ln2b, cq_b, ckv_b, cout_b, ln3g, ln3b, fc1_b, fc2_b, ck16, cv16;
    cl_mem ck16b, cv16b;  // (encode_part's keys / values: the window's stay)
    GpuWeight qkv, out, cq, ckv, cout, fc1, fc2;
  };
  const whisper::Model& m_;
  whisper::Hparams hp_;
  int max_seq_, n_seq_ = 1, Ap_ = 0, T1p_ = 0, Vp_ = 0, F_ = 0;
  bool part_ = false;  // (the decoder on encode_part's output, of part_a_ positions)
  int part_a_ = 0;
  cl_mem ckv_buf_ = nullptr;  // (cross_kv: a layer's keys / values in f32, before they are packed)
  std::vector<EncL> enc_;
  std::vector<DecL> dec_;
  GpuWeight conv1_, conv2_, head_;
  cl_mem conv1_b_, conv2_b_, enc_pos_, enc_lng_, enc_lnb_, dec_lng_, dec_lnb_, emb_, dec_pos_;
  std::unique_ptr<WhisperNpuEncoder> npu_;
  cl_mem h16_ = nullptr;
  bool two_ = false;
  const int q2_from_ = q2_env();
  cl_mem mel_, col_, h1_, x_, hn_, qkv_, att_, y_, ff_, q16_, k16_, v16_;
  cl_mem kc_, vc_, rtok_, rseq_, rpos_, logits_, hmap_, no_save_, pm_, pl_, po_;
  cl_mem save_ = nullptr;
  size_t save_bytes_ = 0;
  std::vector<int> lens_;

  ClRt& cl_ = e_.cl_;
  cl_mem buf(size_t bytes, const void* host = nullptr) { return e_.buf(bytes, host); }
  cl_mem half_buf(const std::string& name) {
    const whisper::Ct2Var& v = m_.file->get(name);
    if (v.dtype != 4) throw std::runtime_error("whisper: " + name + " is not f16");
    // (64 bytes of slack after the data, zeros, not the file's next bytes: the last variable's copy read past the
    //  file's mapping when it ended within 64 bytes of a page, audit 2026-11-18)
    std::vector<uint8_t> h((size_t)v.bytes + 64, 0);
    memcpy(h.data(), v.data, v.bytes);
    return buf(h.size(), h.data());
  }
  // an f16 matrix [N][K] as the Q8_0 GEMM form, rows padded to Np with zeros
  // (raw: its raw Q8_0 rows kept too, for the GEMVs of the decoder's passes of 1-8 rows; the encoder never runs them)
  GpuWeight weight(const std::string& name, int Np = 0, bool raw = false) {
    const whisper::Ct2Var& v = m_.file->get(name);
    const int N = v.shape[0], K = (int)(v.count() / N);
    return upload_q8(name, v, N, K, Np ? Np : N, K, [&](int n, int k) { return whisper::h2f(((const uint16_t*)v.data)[(size_t)n * K + k]); }, raw);
  }
  // a convolution weight [N][C][3] as [N][C * 3] (K padded to Kp)
  GpuWeight weight_conv(const std::string& name, int Kp) {
    const whisper::Ct2Var& v = m_.file->get(name);
    if (v.shape.size() != 3) throw std::runtime_error("whisper: " + name + " is not a [N][C][3] convolution");
    const int N = v.shape[0], K = v.shape[1] * v.shape[2];
    return upload_q8(name, v, N, K, N, Kp, [&](int n, int k) { return whisper::h2f(((const uint16_t*)v.data)[(size_t)n * K + k]); }, false);
  }
  template <typename F>
  GpuWeight upload_q8(const std::string& name, const whisper::Ct2Var& v, int N, int K, int Np, int Kp, F at, bool raw) {
    if (v.dtype != 4) throw std::runtime_error("whisper: " + name + " is not f16");
    // (K <= Kp, N <= Np: conv1's K padded to 512 wrote past the rows for a model of more than 170 mel bins, audit
    //  2026-11-18)
    if (Np % 16 || Kp % 256 || K > Kp || N > Np || K <= 0 || N <= 0)
      throw std::runtime_error("whisper: " + name + " does not fit the GEMM tiles");
    std::vector<float> f((size_t)Np * Kp, 0.0f);
#pragma omp parallel for
    for (int n = 0; n < N; ++n)
      for (int k = 0; k < K; ++k) f[(size_t)n * Kp + k] = at(n, k);
    const std::vector<uint8_t> q8 = quantize_rows_q8_0(f.data(), Np, Kp);
    GpuWeight w = e_.make_weight(GGML_Q8_0, q8.data(), q8.size(), Np, Kp);
    if (!raw) e_.free_buf(w.raw);
    return w;
  }

  cl_kernel wk(const char* name, const std::string& defs = "") { return e_.kernel("wh", defs, name); }
  cl_kernel ok(const char* name) { return e_.kernel("ops", "", name); }
  void run(const char* name, cl_kernel k, int dims, const size_t* gws, const size_t* lws) {
    e_.run(name, k, dims, gws, lws);
  }
  void collect() { e_.collect_profile(); }

  // rows of src [Mp][K] f32 -> the engine's int8 activations (per-32 scales); rows >= valid as zeros
  // (ARC_WH_Q2: also the residual of the rounding, quantized the same way, for the second pass)
  void quant(cl_mem src, int K, int Mp, int valid) {
    cl_kernel k = ok("swiglu_quant");
    int KK = K, MM = Mp, TT = valid, a32 = 1, fused = 1, gelu = 0;
    set_args(k, 0, src, KK, MM, TT, e_.aq_, e_.asc_, e_.absum_, a32, fused, gelu);
    size_t g[2] = {256, (size_t)Mp}, l[2] = {256, 1};
    run("quant", k, 2, g, l);
  }
  // C[Mp][N] = act . W^T on the shared layer; rows: a decoder pass's (1-8 take the GEMVs on the raw rows, the weights
  // read once a pass), 0: the encoder's, all Mp of them
  bool path_said_ = false;  // (the encoder's product line written)
  void gemm(const GpuWeight& w, int Mp, cl_mem C, int ldc, int rows = 0) {
    if (!rows && !path_said_) {
      path_said_ = true;
      zlog::eprintf("inferzero: the speech encoder (Whisper): int8 GEMMs%s on %s\n", two_ ? ", two passes," : "",
                    e_.gemm_path_name(GGML_Q8_0));
    }
    e_.cur_T_ = rows ? rows : Mp;
    e_.q2_off_ = !two_;
    e_.linear(!rows ? "enc_gemm" : rows <= 8 ? "dec_gemv" : "dec_gemm", w, Mp, C, ldc, 0, 0, true);
  }
  void bias_gelu(cl_mem y, int N, cl_mem b, int M, cl_mem pos) {
    cl_kernel k = wk("wh_bias_gelu");
    int n = N, wp = pos ? 1 : 0;
    cl_mem p = pos ? pos : b;
    set_args(k, 0, y, n, b, p, wp);
    size_t g[2] = {(size_t)N, (size_t)M};
    run("bias_gelu", k, 2, g, nullptr);
  }
  void bias(cl_mem y, int N, cl_mem b, int M) {
    cl_kernel k = wk("wh_bias");
    int n = N;
    set_args(k, 0, y, n, b);
    size_t g[2] = {(size_t)N, (size_t)M};
    run("bias", k, 2, g, nullptr);
  }
  void bias_res(cl_mem x, cl_mem y, int N, cl_mem b, int M) {
    cl_kernel k = wk("wh_bias_res");
    int n = N;
    set_args(k, 0, x, y, n, b);
    size_t g[2] = {(size_t)N, (size_t)M};
    run("bias_res", k, 2, g, nullptr);
  }
  // the LayerNorm of x's rows quantized for the next GEMM in one launch; with y: x += y + rb first (the residual of
  // the projection before it). Rows >= valid as zeros (ops.cl wh_ln_quant)
  void ln_quant(cl_mem x, cl_mem y, cl_mem rb, int D, int valid, cl_mem g, cl_mem b, int Mp) {
    cl_kernel k = ok("wh_ln_quant");
    int wr = y ? 1 : 0, d = D, MM = Mp, mv = valid, a32 = 1;
    cl_mem yy = y ? y : x, bb = rb ? rb : g;
    set_args(k, 0, x, yy, bb, wr, d, MM, mv, g, b, e_.aq_, e_.asc_, e_.absum_, a32);
    size_t gw[2] = {256, (size_t)Mp}, lw[2] = {256, 1};
    run("ln_quant", k, 2, gw, lw);
  }
  // gelu(ff + b) of the FFN's rows quantized for fc2 (ops.cl wh_gelu_quant)
  void gelu_quant(cl_mem ff, int F, cl_mem b, int Mp, int valid) {
    cl_kernel k = ok("wh_gelu_quant");
    int f = F, MM = Mp, mv = valid, a32 = 1;
    set_args(k, 0, ff, f, b, MM, mv, e_.aq_, e_.asc_, e_.absum_, a32);
    size_t gw[2] = {256, (size_t)Mp}, lw[2] = {256, 1};
    run("gelu_quant", k, 2, gw, lw);
  }
  void layernorm(cl_mem x, int D, int valid, cl_mem g, cl_mem b, cl_mem out, int Mp) {
    cl_kernel k = wk("wh_layernorm");
    int d = D, mv = valid;
    set_args(k, 0, x, d, mv, g, b, out);
    size_t gw[2] = {256, (size_t)Mp}, lw[2] = {256, 1};
    run("layernorm", k, 2, gw, lw);
  }

  // n decoder rows (token tok[r] of sequence seq[r] at position pos[r]); logits of the last `rows` rows to the host;
  // heads: also the alignment heads' cross-attention scores of every row into scores [heads][n][A]
  void forward(const int* tok, const int* seq, const int* pos, int n, int rows, float* logits,
               const std::vector<std::pair<int, int>>* heads, std::vector<float>* scores) {
    const int D = hp_.d, L = hp_.dec_layers, ctx = hp_.n_text_ctx, F = F_, V = hp_.n_vocab;
    const int A = part_ ? part_a_ : hp_.n_audio_ctx;  // (the encoder positions the cross-attention reads)
    const int Mp = (n + 15) / 16 * 16;
    for (int i = 0; i < n; ++i) {
      if (pos[i] >= ctx) throw std::runtime_error("whisper: more than " + std::to_string(ctx) + " text positions");
      if (tok[i] < 0 || tok[i] >= V)  // (the embedding's rows: a token outside them reads past the GPU buffer)
        throw std::runtime_error("whisper: token " + std::to_string(tok[i]) + " outside the vocabulary");
    }
    if (heads)  // (map below has n_head entries)
      for (const auto& [hl, hh] : *heads)
        if (hl < 0 || hl >= L || hh < 0 || hh >= hp_.n_head) throw std::runtime_error("whisper: alignment head out of range");
    clEnqueueWriteBuffer(cl_.queue, rtok_, CL_FALSE, 0, (size_t)n * 4, tok, 0, nullptr, nullptr);
    clEnqueueWriteBuffer(cl_.queue, rseq_, CL_FALSE, 0, (size_t)n * 4, seq, 0, nullptr, nullptr);
    clEnqueueWriteBuffer(cl_.queue, rpos_, CL_FALSE, 0, (size_t)n * 4, pos, 0, nullptr, nullptr);
    if (heads) {
      const size_t need = heads->size() * (size_t)n * A * 4;
      if (need > save_bytes_) {
        if (save_) {
          clFinish(cl_.queue);
          e_.free_buf(save_);
        }
        save_ = buf(need);
        save_bytes_ = need;
      }
    }
    {
      cl_kernel k = wk("wh_embed");
      int nn = n, d = D;
      set_args(k, 0, rtok_, rpos_, nn, emb_, dec_pos_, d, x_);
      size_t g[2] = {(size_t)D, (size_t)Mp};
      run("embed", k, 2, g, nullptr);
    }
    cl_mem pend = nullptr;  // (fc2's bias: its residual is added by the next LayerNorm)
    for (int l = 0; l < L; ++l) {
      const DecL& W = dec_[l];
      ln_quant(x_, pend ? y_ : nullptr, pend, D, n, W.ln1g, W.ln1b, Mp);
      pend = nullptr;
      gemm(W.qkv, Mp, qkv_, 3 * D, n);
      {
        cl_kernel k = wk("wh_kv_store");
        int d = D, LL = L, c = ctx, ll = l;
        set_args(k, 0, qkv_, W.qkv_b, d, rseq_, rpos_, LL, c, ll, kc_, vc_);
        size_t g[2] = {(size_t)D, (size_t)n};
        run("kv_store", k, 2, g, nullptr);
      }
      {
        cl_kernel k = wk("wh_self_attn");
        int d = D, LL = L, c = ctx, ll = l;
        set_args(k, 0, qkv_, W.qkv_b, d, rseq_, rpos_, LL, c, ll, kc_, vc_, att_);
        size_t g[2] = {(size_t)64 * hp_.n_head, (size_t)n}, lw[2] = {64, 1};
        run("self_attn", k, 2, g, lw);
      }
      quant(att_, D, Mp, n);
      gemm(W.out, Mp, y_, D, n);
      ln_quant(x_, y_, W.out_b, D, n, W.ln2g, W.ln2b, Mp);
      gemm(W.cq, Mp, y_, D, n);
      bias(y_, D, W.cq_b, n);
      {
        cl_mem hm = no_save_;
        if (heads) {
          std::vector<int> map(hp_.n_head, -1);
          bool any = false;
          for (size_t i = 0; i < heads->size(); ++i)
            if ((*heads)[i].first == l) { map[(*heads)[i].second] = (int)i; any = true; }
          if (any) {
            clEnqueueWriteBuffer(cl_.queue, hmap_, CL_TRUE, 0, map.size() * 4, map.data(), 0, nullptr, nullptr);
            hm = hmap_;
          }
        }
        // (split over the positions: CP = 192 per work-group, then combined; whisper.cl wh_cross_part)
        // (RB: rows per work-group, as many as the pass has up to 5: one row's pass computes one row, a beam of 5
        //  reads the keys / values once instead of twice; more rows (word timestamps' pass) in groups of 5.
        //  ARC_WH_RB=n: up to n. 8 for the word timestamps' 100-row pass moved timestamps a little, and on the
        //  14-minute file that cascaded into windows starting elsewhere and 100 fewer words with beam 5: kept at 5)
        static const int rb_max = getenv("ARC_WH_RB") ? std::clamp(atoi(getenv("ARC_WH_RB")), 1, 8) : 5;
        const int S = (A + 191) / 192, rb = std::min(n, rb_max);
        cl_kernel k = wk("wh_cross_part", "-DRB=" + std::to_string(rb));
        int d = D, nn = n, a = A, ap = Ap_, s = S;
        cl_mem sv = save_ ? save_ : att_;
        set_args(k, 0, y_, d, nn, part_ ? W.ck16b : W.ck16, part_ ? W.cv16b : W.cv16, a, ap, s, pm_, pl_, po_, hm, sv);
        size_t g[3] = {(size_t)256 * hp_.n_head, (size_t)S, (size_t)(n + rb - 1) / rb}, lw[3] = {256, 1, 1};
        run("cross_attn", k, 3, g, lw);
        cl_kernel kc = wk("wh_cross_comb");
        set_args(kc, 0, d, nn, s, pm_, pl_, po_, att_);
        size_t g2[2] = {(size_t)64 * hp_.n_head, (size_t)n}, lw2[2] = {64, 1};
        run("cross_comb", kc, 2, g2, lw2);
      }
      quant(att_, D, Mp, n);
      gemm(W.cout, Mp, y_, D, n);
      ln_quant(x_, y_, W.cout_b, D, n, W.ln3g, W.ln3b, Mp);
      gemm(W.fc1, Mp, ff_, F, n);
      gelu_quant(ff_, F, W.fc1_b, Mp, n);
      gemm(W.fc2, Mp, y_, D, n);
      pend = W.fc2_b;
    }
    ln_quant(x_, y_, pend, D, n, dec_lng_, dec_lnb_, Mp);
    gemm(head_, Mp, logits_, Vp_, n);
    std::vector<float> all((size_t)rows * Vp_);
    clEnqueueReadBuffer(cl_.queue, logits_, CL_TRUE, (size_t)(n - rows) * Vp_ * 4, all.size() * 4, all.data(), 0, nullptr, nullptr);
    for (int r = 0; r < rows; ++r) memcpy(logits + (size_t)r * V, &all[(size_t)r * Vp_], (size_t)V * 4);
    if (heads && scores) {
      scores->resize(heads->size() * (size_t)n * A);
      clEnqueueReadBuffer(cl_.queue, save_, CL_TRUE, 0, scores->size() * 4, scores->data(), 0, nullptr, nullptr);
    }
    collect();
  }
};
