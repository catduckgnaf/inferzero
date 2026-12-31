// Part of the Engine class body (included from zero/engine.h): one token's MoE experts that are not in the GPU's
// expert cache, computed by the CPU (ARC_XCPU; on by default on discrete 16-lane cards, see xcpu_on).
//
// A miss otherwise copies the expert's record (Flash Next: ~2.3 MB) to the GPU and the layer waits for it: on a
// B60 in a PCIe 3.0 x8 slot ~0.36 ms a miss, 49 misses a token at 90 % hits, ~17 of 44 ms (expert cache size sweep,
// 2026-11-19). Here the routing read the split already does (engine_moe.h, ARC_XSPLIT) also brings the token's int8
// activations and the slots' weights; the cached experts and the shared expert are queued on the GPU, the CPU
// computes the others meanwhile (gate / up rows against the GPU's own int8 activations, SwiGLU, h quantized as
// moe_quant does, down rows), and their outputs (weighted as moe_down_q writes them) are copied into their slots of my_ ahead of
// moe_combine, in the immediate list's order: no host wait for them. The kernels are zero/cpu/cpu_experts.h's
// (ggml's AVX2 forms). Not bit-identical to the GPU's sums (other blocks, another order): KL-checked.
// The misses still enter the GPU's cache, copied in the background (xcache.h fill), for the next tokens.
// ARC_XCPU_THREADS=n: the CPU threads (default: the logical CPUs / 2, the physical cores of a 2-way SMT CPU).
// Two-pass mode (Flash Next's --precise; audit 2026-11-20 A2): the CPU runs both passes as the GPU's fused per-tile
// kernels do (-DQ2F): gate / up against the activations' int8 values and their rounding residual (aq_ + Q2_AQ, its
// scales at asc_ + Q2_SC), the two sums added; h quantized with its residual as moe_quant's -DQ2M; the down rows
// against both, swt * v + swt * v2. Before, the CPU's experts ran one pass in that mode.


struct XcpuLayer {
  const uint8_t* w[3] = {};  // gate, up, down: expert 0's first row in the GGUF's mapping (no gate: slot 0 unused)
  size_t rb[3] = {};         // bytes a row there
  size_t eb[3] = {};         // bytes an expert there
  cpux::Kern k[3], kg[3];    // the kernels for the GGUF's layout and for the expert file's (GPU raw form)
  size_t prb[3] = {}, poff[3] = {};  // the expert file's record: bytes a row, offset of each matrix
  bool ok = false;
  bool gguf = false;  // (the GGUF holds the experts' data; a package's experts are virtual, in the expert file only)
};
std::vector<XcpuLayer> xcpu_l_;
std::vector<int8_t> xcpu_aq_, xcpu_aq2_;  // (the activations; in two-pass mode their rounding residual)
std::vector<float> xcpu_asc_, xcpu_asc2_, xcpu_swt_, xcpu_as_, xcpu_as2_, xcpu_gu_, xcpu_h_, xcpu_hs_, xcpu_hs2_;
std::vector<int8_t> xcpu_hq_, xcpu_hq2_;
float* xcpu_y_ = nullptr;  // (host memory the GPU copies from: NU rows of exp_embd())
uint8_t* xcpu_in_ = nullptr;  // (host memory the inputs are copied into)
uint64_t xcpu_n_ = 0, xcpu_ram_ = 0;  // (experts computed; of them read from the RAM tier)
double xcpu_ms_ = 0, xcpu_rd_ms_ = 0, xcpu_fill_ms_ = 0;  // (compute + copies; the input reads; fills and commits)
uint64_t xcpu_tok_ = 1;           // (one-token steps counted, for the fills' fixed commit points: xcache.h fill_commit_at)
int xcpu_prev_il_ = 1 << 30;      // (the last MoE layer of the step)

// On by default on discrete Battlemage cards (16-lane, the B-series) since 2026-11-20 (the user): a Pro B60 on PCIe
// 3.0 x8, Flash Next IQ3_S, a ~4,200-token prompt then 256 tokens, 22.5 -> 26.3 tok/s (+17 %, three pairs; skipzx-lab,
// issue #57, a62be02). Off on Alchemist (an A770 on x16 measured 20.0 / 20.6 -> 18.9 / 20.1) and on iGPUs (they read
// RAM directly: no gain). ARC_XCPU=0 / 1 decides everywhere. (The default per engine: each GPU decides for its own;
// it is any discrete GPU without 8-lane sub-groups, so a Data Center GPU Max too. Kept once per engine: it was a
// driver call on every MoE layer of every token, self audit 2026-11-21.) Before 2026-11-21 results moved run to run
// with it on (which experts the CPU takes followed the fills' timing); since then the fills commit at fixed points and
// the RAM tier fills in order (zero/xcache.h fill_commit_at, ExpertStore::reserve): runs from the same cache state
// (the model's .lru file) match byte for byte.
// Since 2026-12-10 on by default for Flash Next only (hc, not the Qwen4 35B, which runs Flash Next's code): the only
// model it was measured faster on. Andr010's B580 (Linux, #123, Qwen4 GSQ IQ3_S, streamed experts): with it the GPU
// sat idle 8.86 ms a token in 36 "XCPU: tiles read" waits (ARC_LAUNCH_STATS), against 1.93 ms without; tg256 41.3 ->
// 56.9 tok/s off. Their B60 at ARC_XCACHE_GB=8: 44.45 -> 54.68 off. Other models (Qwen3.6 / Qwen4 35B-A3B,
// DeepSeek-V4.1 and Inkling do not take it): not measured faster, off; --opt xcpu / ARC_XCPU=1 turn it on
mutable int xcpu_def_ = -1;
bool xcpu_on() const {
  static const int e = getenv("ARC_XCPU") ? (atoi(getenv("ARC_XCPU")) != 0 ? 1 : 0) : -1;
  if (e >= 0) return e == 1;
  if (xcpu_def_ < 0) xcpu_def_ = !zrt::integrated() && !cl_.sg8 && hp.hc && !hp.qwen4 ? 1 : 0;
  return xcpu_def_ == 1;
}
// In two-pass mode (Flash Next's --precise) the CPU's experts run one pass by default since 2026-11-20 (the user's
// choice: 0.187 against 0.302 ms an expert; KL against f32 over 548 chat + 160 code positions 0.00126 / 0.00251 against
// two passes' 0.00076 / 0.00222, top token 700 against 702 of 708), while the GPU's experts and everything else keep
// both. ARC_XCPU_Q2=1: the CPU runs both passes too (A2's form, for exactness). (Run to run the one-pass KL moves with
// which experts the CPU takes, set by the background fills' timing: code 0.00168-0.00519 over 6 runs, chat
// 0.00084-0.00152 over 3, the top token >= 98.4 %; two passes 0.00222-0.00224)
// Qwen4's precise mode: both passes by default (2026-12-09, #146: its layers reached the CPU only with the K-quant
// kernels). The laptop, Qwen4 35B UD-IQ4_XS, a 22 % cache, every miss on the CPU (ARC_XCPU_GGUF), --kl-decode over 480
// positions: one pass KL 0.01099 / 0.01377 (prose / code), the top token 96.8 / 96.5 %, under the 98 % bar; two passes
// 0.00377 (prose), 99.1 %; the GPU's experts 0.00126 / 0.00124. ARC_XCPU_Q2=0 / 1 decides for every model.
// (read only in two-pass mode: both callers test q2f first, engine_moe.h, so fast mode's CPU experts run one pass
//  whatever this says)
bool xcpu_q2() const {
  static const int e = getenv("ARC_XCPU_Q2") ? (atoi(getenv("ARC_XCPU_Q2")) != 0 ? 1 : 0) : -1;
  return e >= 0 ? e == 1 : hp.qwen4 || !hp.expert_gate();  // (gate-less experts: one pass is not measured there)
}
static int xcpu_threads() {
  static const int t = getenv("ARC_XCPU_THREADS") ? std::max(1, atoi(getenv("ARC_XCPU_THREADS")))
                                                  : std::max(1, (int)std::thread::hardware_concurrency() / 2);
  return t;
}
// (type t's rows have a CPU kernel; a float expert's record is Q8_0, float_experts_q8)
uint32_t xcpu_rec_type(uint32_t t) const {
  return float_experts_q8() && ExpertStore::is_float_type(t) ? (uint32_t)GGML_Q8_0 : t;
}
bool xcpu_has(uint32_t t) const {
  const uint32_t r = xcpu_rec_type(t);
  return cpux::kern(r, false).dot && cpux::kern(r, true).dot;
}
// ...and is used: the types added 2026-12-25 only when asked for with ARC_XCPU=1, or on gate-less experts. A model
// whose CPU experts are on by default keeps them on the GPU, as before, until they are measured there
bool xcpu_kern(uint32_t t) const {
  const uint32_t r = xcpu_rec_type(t);
  const bool added = r == GGML_IQ1_S || r == GGML_IQ1_M || r == GGML_IQ2_XXS || r == GGML_IQ2_XS || r == GGML_Q4_0 ||
                     r == GGML_Q4_1 || r == GGML_Q8_1 || r == GGML_NVFP4;
  static const bool asked = getenv("ARC_XCPU") && atoi(getenv("ARC_XCPU")) != 0;
  return !(added && hp.expert_gate() && !asked) && xcpu_has(t);
}
// At load, where ARC_XCPU is on: the MoE layers whose expert types have no CPU kernel (cpux::kern), or one that is not
// used unasked, named once. Those layers keep every expert on the GPU, and before this nothing said so: a Q3_K_M /
// Q4_K_M MoE file got no CPU experts at all on the B-series, where the switch is on by default (#146, 2026-12-09)
void xcpu_report() {
  if (!xcpu_on() || !hp.moe_std || hp.inkling) return;
  const char* nm[3] = {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"};
  int moe = 0, off[2] = {0, 0};  // (no kernel; a kernel, not asked for)
  std::vector<uint32_t> miss[2];
  for (int il = 0; il < hp.n_layer; ++il) {
    const std::string p = "blk." + std::to_string(il) + ".";
    if (!f_.find(p + nm[1])) continue;
    ++moe;
    bool lack[2] = {false, false};
    for (int i = 0; i < 3; ++i) {
      const GgufTensor* t = f_.find(p + nm[i]);
      if (!t || xcpu_kern(t->type)) continue;
      const int k = xcpu_has(t->type);
      lack[k] = true;
      if (std::find(miss[k].begin(), miss[k].end(), t->type) == miss[k].end()) miss[k].push_back(t->type);
    }
    if (lack[0] || lack[1]) ++off[lack[0] ? 0 : 1];
  }
  auto names = [](const std::vector<uint32_t>& v) {
    std::string s;
    for (uint32_t t : v) s += (s.empty() ? "" : ", ") + std::string(ggml_type_name(t));
    return s;
  };
  if (off[0])
    LOG_INF("CPU experts (ARC_XCPU): off for %d of %d layers: no CPU kernel for %s (those layers' experts stay on the "
            "GPU)\n", off[0], moe, names(miss[0]).c_str());
  if (off[1])
    LOG_INF("CPU experts (ARC_XCPU): off for %d of %d layers: %s experts stay on the GPU unless ARC_XCPU=1 asks for "
            "the CPU\n", off[1], moe, names(miss[1]).c_str());
}
// ARC_XCPU_GGUF=1 (a test, 2026-12-09): a miss not in the RAM tier goes to the CPU too, read from the GGUF's own rows.
// An iGPU has no tier, so without it the CPU's experts never run there; with it the laptop checks them end to end
// (the KL of ARC_XCPU=1 against =0 through --kl-decode). Not for speed: the GGUF's pages are read from the SSD
bool xcpu_gguf_test(const Layer& L) const {
  static const bool on = getenv("ARC_XCPU_GGUF") && atoi(getenv("ARC_XCPU_GGUF")) != 0;
  return on && L.il >= 0 && L.il < (int)xcpu_l_.size() && xcpu_l_[L.il].ok && xcpu_l_[L.il].gguf;
}
// (this layer's experts all have CPU kernels, gate and up apart or no gate, a down width the activations' blocks
//  divide)
bool xcpu_layer_ok(const Layer& L) {
  // (DeepSeek-V4.1 since 2026-11-19: its MXFP4 / Q5_1 / Q8_0 experts and its SwiGLU clamp)
  // (Inkling 2: not yet; its situ and the gate-up scales are missing here, docs/inkling2.md)
  // (experts without a gate matrix, NemoChonk's and Nemotron-H's, since 2026-12-25: up, their squared ReLU, down)
  if (!xcpu_on() || !hp.moe_std || hp.inkling) return false;
  if (xcpu_l_.empty()) xcpu_l_.resize(hp.n_layer + 1);
  if (L.il < 0 || L.il >= (int)xcpu_l_.size()) return false;
  XcpuLayer& X = xcpu_l_[L.il];
  if (X.ok || X.w[0]) return X.ok;
  const std::string p = "blk." + std::to_string(L.il) + ".";
  const char* nm[3] = {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"};
  X.w[0] = (const uint8_t*)1;  // (looked at: not again)
  // (a package's GGUF has the experts as virtual tensors, no data: the CPU then reads only the RAM tier's records,
  //  which is all it computes anyway (engine_moe.h sends it a miss only when its record is there, and a published
  //  record stays). Before 2026-11-20 such layers were refused: ARC_XCPU did nothing on a packaged model)
  X.gguf = true;
  const int g0 = hp.expert_gate() ? 0 : 1;
  const uint64_t Ex = hp.exp_embd(), Fx = hp.n_ff_exp;
  const ExpertStore::LayerInfo& LI = xc_->st.layers[L.il];
  for (int i = g0; i < 3; ++i) {
    const GgufTensor* t = f_.find(p + nm[i]);
    if (!t || t->dims.size() != 3) return false;
    if (!t->data) X.gguf = false;
    // (ty: the record's type. Where the record differs from the GGUF's rows, a float type kept as Q8_0 or rows padded
    //  to whole superblocks, only the RAM tier's records are read)
    const uint32_t ty = xcpu_rec_type(t->type);
    if (ty != t->type) X.gguf = false;
    X.k[i] = cpux::kern(ty, false);
    X.kg[i] = cpux::kern(ty, true);
    const uint64_t K = t->dims[0], N = t->dims[1], NE = t->dims[2];
    if (!xcpu_kern(t->type) || K % X.k[i].blk || (int)NE != hp.n_expert) return false;
    // (the record's matrix: Nw rows of padded_k(K) values in superblocks of the GPU raw form, expert_store.h build)
    const uint64_t Kw = i < 2 ? Ex : Fx, Nw = i < 2 ? Fx : Ex;
    if (K != Kw || N != Nw) {  // (a model kept at a padded width: its records are whole rows of it)
      if (g0 == 0 || K > Kw || N > Nw || (i < 2 && (uint64_t)padded_k((int)K) != Kw)) return false;
      X.gguf = false;
    }
    if (LI.type[i] != ty || LI.part[i] != Nw * (padded_k((int)K) / 256) * X.kg[i].sb) return false;
    X.prb[i] = LI.part[i] / Nw;
    X.poff[i] = i == 0 ? 0 : X.poff[i - 1] + LI.part[i - 1];
    X.rb[i] = t->nbytes / (N * NE);
    X.eb[i] = X.rb[i] * N;
    X.w[i] = t->data;
  }
  X.ok = true;
  return true;
}
// The routing read of a layer the CPU may help: the tiles, the activations and the slots' weights in one wait (three
// small copies more into host memory than the split's read alone; two-pass mode (q2): two more, the residual's)
void xcpu_read_tiles(int Mp, std::vector<int>& tl, bool q2) {
  const zrt::WhyDefault why_("XCPU: tiles read");  // (ARC_LAUNCH_STATS: its waits and cuts by cause)
  const auto t0 = std::chrono::steady_clock::now();
  const int E = hp.exp_embd(), NB = E / 32, NU = hp.n_expert_used;
  const size_t nt = (tl.size() * 4 + 63) / 64 * 64, na = (size_t)(E + 63) / 64 * 64, ns = (size_t)NB * Mp * 4, nw = (size_t)NU * 4;
  const size_t nw64 = (nw + 63) / 64 * 64, ns64 = (ns + 63) / 64 * 64, o2 = nt + na + ns64 + nw64;  // (the residual's)
  // (room for the residual's copies always: the size is fixed at the first allocation)
  if (!xcpu_in_) {  // (freed with the engine's host memory, host_ptrs_)
    xcpu_in_ = (uint8_t*)zrt::host_alloc(o2 + na + ns);
    host_ptrs_.push_back(xcpu_in_);
  }
  ZE_CHECK(zeCommandListAppendMemoryCopy(zrt::imm(), xcpu_in_, mtiles_->ptr, tl.size() * 4, nullptr, 0, nullptr));
  ZE_CHECK(zeCommandListAppendMemoryCopy(zrt::imm(), xcpu_in_ + nt, aq_->ptr, E, nullptr, 0, nullptr));
  ZE_CHECK(zeCommandListAppendMemoryCopy(zrt::imm(), xcpu_in_ + nt + na, asc_->ptr, ns, nullptr, 0, nullptr));
  ZE_CHECK(zeCommandListAppendMemoryCopy(zrt::imm(), xcpu_in_ + nt + na + ns64, swt_->ptr, nw, nullptr, 0, nullptr));
  if (q2) {
    ZE_CHECK(zeCommandListAppendMemoryCopy(zrt::imm(), xcpu_in_ + o2, (uint8_t*)aq_->ptr + q2_aq_, E, nullptr, 0, nullptr));
    ZE_CHECK(zeCommandListAppendMemoryCopy(zrt::imm(), xcpu_in_ + o2 + na, (uint8_t*)asc_->ptr + q2_sc_, ns, nullptr, 0,
                                           nullptr));
  }
  zrt::sync();
  memcpy(tl.data(), xcpu_in_, tl.size() * 4);
  xcpu_aq_.assign((const int8_t*)(xcpu_in_ + nt), (const int8_t*)(xcpu_in_ + nt) + E);
  xcpu_asc_.assign((const float*)(xcpu_in_ + nt + na), (const float*)(xcpu_in_ + nt + na + ns));
  xcpu_swt_.assign((const float*)(xcpu_in_ + nt + na + ns64), (const float*)(xcpu_in_ + nt + na + ns64 + nw));
  if (q2) {
    xcpu_aq2_.assign((const int8_t*)(xcpu_in_ + o2), (const int8_t*)(xcpu_in_ + o2) + E);
    xcpu_asc2_.assign((const float*)(xcpu_in_ + o2 + na), (const float*)(xcpu_in_ + o2 + na + ns));
  }
  xcpu_rd_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}
// The misses (expert, slot) of layer L: computed, their weighted outputs copied into my_'s slot rows (queued, in
// order before moe_combine). xcpu_read_tiles read this layer's inputs. Each expert's rows from its record in the RAM tier
// (pinned, the expert file's layout) when it is there, else from the GGUF's mapping (whose pages may still have to be
// read). One parallel region: gate / up rows, then SwiGLU and the down input's quantization per miss, then down rows.
void xcpu_run(const Layer& L, const std::vector<std::pair<int, int>>& miss, int Mp, bool q2) {
  const zrt::WhyDefault why_("XCPU: misses on the CPU");  // (ARC_LAUNCH_STATS: its waits and cuts by cause)
  const auto t0 = std::chrono::steady_clock::now();
  const XcpuLayer& X = xcpu_l_[L.il];
  const int E = hp.exp_embd(), F = hp.n_ff_exp, Fp = padded_k(F), NB = E / 32, NM = (int)miss.size();
  const int g0 = hp.expert_gate() ? 0 : 1, FG = (2 - g0) * F;  // (rows ahead of the activation: gate and up, or up)
  struct Src { const uint8_t* w[3]; size_t rb[3]; const cpux::Kern* k[3]; int kd; };  // (kd: the down rows' width)
  std::vector<Src> src(NM);
  for (int m = 0; m < NM; ++m) {
    const int e = miss[m].first;
    Src& S = src[m];
    if (const uint8_t* rec = (const uint8_t*)xc_->st.ram_src(L.il, e)) {
      for (int i = g0; i < 3; ++i) S.w[i] = rec + X.poff[i], S.rb[i] = X.prb[i], S.k[i] = &X.kg[i];
      // (a per-32 / per-64 type's padded down rows read to F only: the blocks past it are zero; superblock types: all)
      S.kd = X.kg[2].blk < 256 ? F : Fp;
      ++xcpu_ram_;
    } else {
      // (ARC_XCPU_GGUF's test misses; otherwise cannot happen: a miss comes here only with its record in the tier, and its record stays there for the layer:
      //  with ARC_XTIER_COMP=0 records never leave; with the complement (the default), they leave only when the cache takes the expert or
      //  tier_evict takes the record, which leaves the layer ensure() serves alone, xcache.h)
      if (!X.gguf)
        throw std::runtime_error("ARC_XCPU: layer " + std::to_string(L.il) + " expert " + std::to_string(e) +
                                 " is in neither the RAM tier nor the GGUF");
      for (int i = g0; i < 3; ++i) S.w[i] = X.w[i] + (size_t)e * X.eb[i], S.rb[i] = X.rb[i], S.k[i] = &X.k[i];
      S.kd = F;
    }
  }
  // the activations as the GPU's experts read them: aq_'s int8 and asc_'s scale per 32 values (column 0 of Mp)
  xcpu_as_.resize(NB);
  for (int b = 0; b < NB; ++b) xcpu_as_[b] = xcpu_asc_[(size_t)b * Mp];
  if (q2) {
    xcpu_as2_.resize(NB);
    for (int b = 0; b < NB; ++b) xcpu_as2_[b] = xcpu_asc2_[(size_t)b * Mp];
  }
  // (h quantized as moe_quant does, at Fp values, zero past F: the GGUF's rows read the first F, the record's all Fp)
  xcpu_gu_.resize((size_t)NM * FG);
  xcpu_h_.assign((size_t)NM * Fp, 0.0f);
  xcpu_hq_.resize((size_t)NM * Fp);
  xcpu_hs_.resize((size_t)NM * Fp / 32);
  if (q2) {
    xcpu_hq2_.resize((size_t)NM * Fp);
    xcpu_hs2_.resize((size_t)NM * Fp / 32);
  }
  if (!xcpu_y_) {
    xcpu_y_ = (float*)zrt::host_alloc((size_t)hp.n_expert_used * E * 4);
    host_ptrs_.push_back(xcpu_y_);
  }
  const int8_t* xq = xcpu_aq_.data();
  const float L_clamp = hp.ds41 ? ds_.clamp : 0.0f;  // (DeepSeek-V4.1's SwiGLU clamp, ds_swi_defs; 0: none)
  const float* xs = xcpu_as_.data();
  const int8_t* xq2 = q2 ? xcpu_aq2_.data() : nullptr;
  const float* xs2 = q2 ? xcpu_as2_.data() : nullptr;
#pragma omp parallel num_threads(xcpu_threads())
  {
#pragma omp for schedule(static)
    for (int r = 0; r < NM * FG; ++r) {  // gate and up rows of every miss
      const int m = r / FG, j = r % FG, g = j < F ? g0 : 1;
      const Src& S = src[m];
      const uint8_t* w = S.w[g] + (size_t)(j % F) * S.rb[g];
      // (two passes: the value's sum, then the residual's added, as moe_gateup_q -DQ2F)
      xcpu_gu_[r] = q2 ? S.k[g]->dot(E, w, xq, xs) + S.k[g]->dot(E, w, xq2, xs2) : S.k[g]->dot(E, w, xq, xs);
    }
#pragma omp for schedule(static)
    for (int m = 0; m < NM; ++m) {
      const float* gu = &xcpu_gu_[(size_t)m * FG];
      float* h = &xcpu_h_[(size_t)m * Fp];
      if (g0) {  // (no gate: the up rows' squared ReLU, as moe_quant's MOE_ACT)
        for (int j = 0; j < F; ++j) h[j] = cpux::relu2(gu[j], hp.relu2_plain);
      } else if (L_clamp > 0.0f) {
        // (DeepSeek-V4.1: the gate clamped from above, the up both ways, as moe_gateup_q's SWI_CLAMP)
        for (int j = 0; j < F; ++j) {
          const float gc = std::min(gu[j], L_clamp), uc = std::clamp(gu[F + j], -L_clamp, L_clamp);
          h[j] = gc / (1.0f + std::exp(-gc)) * uc;
        }
      } else {
        for (int j = 0; j < F; ++j) h[j] = gu[j] / (1.0f + std::exp(-gu[j])) * gu[F + j];
      }
      if (q2)
        cpux::quant_act32_q2(h, xcpu_hq_.data() + (size_t)m * Fp, xcpu_hs_.data() + (size_t)m * Fp / 32,
                             xcpu_hq2_.data() + (size_t)m * Fp, xcpu_hs2_.data() + (size_t)m * Fp / 32, Fp);
      else
        cpux::quant_act32(h, xcpu_hq_.data() + (size_t)m * Fp, xcpu_hs_.data() + (size_t)m * Fp / 32, Fp);
    }
#pragma omp for schedule(static)
    for (int r = 0; r < NM * E; ++r) {  // down rows, weighted by the slot's routing weight (as moe_down_q writes y)
      const int m = r / E, n = r % E, slot = miss[m].second;
      const Src& S = src[m];
      const uint8_t* w = S.w[2] + (size_t)n * S.rb[2];
      const float v = S.k[2]->dot(S.kd, w, xcpu_hq_.data() + (size_t)m * Fp, xcpu_hs_.data() + (size_t)m * Fp / 32);
      if (q2) {  // (as moe_down_q -DQ2F: swt * v + swt * v2)
        const float v2 = S.k[2]->dot(S.kd, w, xcpu_hq2_.data() + (size_t)m * Fp, xcpu_hs2_.data() + (size_t)m * Fp / 32);
        xcpu_y_[(size_t)slot * E + n] = xcpu_swt_[slot] * v + xcpu_swt_[slot] * v2;
      } else {
        xcpu_y_[(size_t)slot * E + n] = xcpu_swt_[slot] * v;
      }
    }
  }
  // (ARC_XCPU_KCOPY=1, opt-in until a B60 / B70 hashes it equal to =0 (the Researcher, 2026-12-03): each slot row by
  //  a copy kernel reading xcpu_y_ where it is, not an appended copy: no cut of the immediate list, the same words;
  //  design-step-waits.md step 1. Off: the appended copies as before)
  static const bool kcopy = getenv("ARC_XCPU_KCOPY") && atoi(getenv("ARC_XCPU_KCOPY")) != 0;
  for (const auto& [e, slot] : miss) {
    if (kcopy)
      copy_from_host_k(xcpu_y_ + (size_t)slot * E, my_, (size_t)slot * E * 4, (size_t)E * 4);
    else
      ZE_CHECK(zeCommandListAppendMemoryCopy(zrt::imm(), my_->ptr + (size_t)slot * E * 4, xcpu_y_ + (size_t)slot * E,
                                             (size_t)E * 4, nullptr, 0, nullptr));
  }
  xcpu_n_ += NM;
  xcpu_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}
