// Questions about a long prompt or a picture on a card with XMX, answered in a few minutes without a model (QUEUE:
// Qwen4's prompt on one B70, the encoders on XMX). Synthetic data; every form is checked before it is timed.
//   gdn   the DeltaNet of a prompt chunk: gdn_recur (the engine's) against zero/kernels/gdn_ahead.cl, whose small
//         products are made ahead in launches of their own. Both against the rule in double on the CPU
//   moe   a layer's experts on XMX: gemm.cl's tile (the engine's) against the same tile with fewer reads and
//         multiplies around its DPAS and against work-group tiles sharing their operands, over the slot counts of a
//         Qwen4 prompt chunk; with each form's share of the peak (8-lane XMX too: the DP4a tile, gemm_x8's, A8)
//   ink   Inkling 2's experts in each weight form they take, with 128 and 256 registers, and what the up pass's
//         activation (situ) costs, as it is and with native_exp
//   attn  the fast mode's sparse attention (QSA): attn_q8 (the engine's) against its XMX sums and against attn_fx with
//         the mask (zero/kernels/attn_fxq.cl), on masks shaped like the model's
//   iattn Inkling 2's prompt attention: ink_attn_pt (the engine's) against flash attention on f16 DPAS (8 lanes too)
//         (zero/kernels/ink_attn_x.cl), its keys and values by 2D reads, packed, or always in L1 (a ceiling)
//   vit   the image encoders' product and attention: the engine's kernels against the XMX ones (zero/kernels/vit_x.cl)
//         with plain and packed operands. This part runs on 8-lane XMX too (Alchemist, the Arc 140T), and so do moe
//         and the DP4a forms of ink
//   hc    a token's HC mixers (Qwen4 / Flash Next), one token and a verification pass's 2-8 rows, in the engine's
//         forms against an empty launch, a plain read and the forms without their dots (bench/pp_kit_hc.h). Any GPU,
//         no XMX needed; not in all
//   slab  a prompt's expert products: decode_w8 alone, the engine's expert tile alone, both, and the tile that decodes
//         its own weights (bench/pp_kit_slab.h): the decode's share, the most a read-once form saves. Qwen4's expert
//         shapes and a dense 5,120 x 25,600 matrix at 16 rows. Any GPU (its engine's tile form); not in all
//   narrow the expert tile with 4- and 2-bit weights in the DPAS's own order, and with one scale a column and a token
//         (bench/pp_kit_narrow.h), against the engine's on the same values. 16-lane XMX; not in all
// usage: pp_kit [gdn|moe|ink|iattn|attn|vit|all]   pp_kit hc [--rows 1,2,4,8]   pp_kit slab
//   from the repository's (or the package's) root: it reads zero/kernels and bench
// env: PK_T (tokens of the DeltaNet's chunk, 8192), PK_ITERS (timed passes, 12), PK_EMU=1 (no XMX: DPAS emulated, the
//      check alone means anything), PK_SG16=1 (the kernels of a GPU without 8-lane sub-groups),
//      PK_SG8=1 (with PK_EMU: vit, ink, iattn and moe as on 8-lane XMX), PK_PEAK=TOPS (moe's peak, measured)
#include "../src/clrt.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <random>

static int env(const char* k, int def) { return getenv(k) ? atoi(getenv(k)) : def; }
static const char* kBase = "-cl-std=CL3.0 -cl-mad-enable -cl-intel-256-GRF-per-thread";

// the engine's option for ops.cl on a GPU without 8-lane sub-groups (the B-series, Xe3), whose compiler refuses the
// 8-lane kernels: every program that holds an ops part needs it, whichever kernel is taken. From the sizes the GPU
// reports; PK_SG16=1 sets it anywhere (tests)
static std::string sg_defs(ClRt& cl) {
  size_t sizes[8] = {}, got = 0;
  clGetDeviceInfo(cl.device, CL_DEVICE_SUB_GROUP_SIZES_INTEL, sizeof(sizes), sizes, &got);
  size_t* end = sizes + got / sizeof(size_t);
  return std::find(sizes, end, (size_t)8) != end && !getenv("PK_SG16") ? "" : " -DNO_SG8";
}

static double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

struct Launch { const char* name; cl_kernel k; int dims; size_t g[2], l[2]; };
static cl_event enqueue(ClRt& cl, const Launch& x) {
  cl_event e = nullptr;
  CL_CHECK(clEnqueueNDRangeKernel(cl.queue, x.k, (cl_uint)x.dims, nullptr, x.g, x.l, 0, nullptr, &e));
  return e;
}

// ---- the DeltaNet

struct Gdn {
  int nk = 16, nv = 32, T = 0, C = 0;  // (Qwen4 35B-A3B's heads)
  std::vector<float> x, ab, dtb, ssa, s0;
  Gdn(int nk_, int nv_, int T_) : nk(nk_), nv(nv_), T(T_), C((2 * nk_ + nv_) * 128) {
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    x.resize((size_t)T * C);
    ab.resize((size_t)T * 2 * nv);
    dtb.resize(nv);
    ssa.resize(nv);
    s0.resize((size_t)nv * 128 * 128);
    for (int t = 0; t < T; ++t) {
      float* r = &x[(size_t)t * C];
      for (int c = 0; c < C; ++c) r[c] = nd(rng);
      for (int hd = 0; hd < 2 * nk; ++hd) {  // (rows of length 1, q's also / sqrt(128), as gdn_conv leaves them)
        double ss = 0;
        for (int i = 0; i < 128; ++i) ss += (double)r[hd * 128 + i] * r[hd * 128 + i];
        const float sc = (float)((hd < nk ? 1.0 / std::sqrt(128.0) : 1.0) / std::sqrt(ss));
        for (int i = 0; i < 128; ++i) r[hd * 128 + i] *= sc;
      }
    }
    for (auto& v : ab) v = nd(rng) * 2.0f;
    for (auto& v : dtb) v = nd(rng);
    for (auto& v : ssa) v = -std::exp(nd(rng) - 2.0f);
    for (auto& v : s0) v = nd(rng) * 0.1f;
  }
  // the rule token by token in double
  void reference(std::vector<double>& o, std::vector<double>& s) const {
    s.assign(s0.begin(), s0.end());
    o.assign((size_t)T * nv * 128, 0.0);
#pragma omp parallel for
    for (int h = 0; h < nv; ++h)
      for (int t = 0; t < T; ++t) {
        const float* r = &x[(size_t)t * C];
        const float *q = r + (h % nk) * 128, *k = r + (nk + h % nk) * 128, *v = r + (2 * nk + h) * 128;
        const double a = (double)ab[(size_t)t * 2 * nv + h] + dtb[h];
        const double dec = std::exp(std::log1p(std::exp(a)) * ssa[h]);
        const double beta = 1.0 / (1.0 + std::exp(-(double)ab[(size_t)t * 2 * nv + nv + h]));
        for (int j = 0; j < 128; ++j) {
          double* sr = &s[((size_t)h * 128 + j) * 128];
          double sk = 0, sq = 0;
          for (int i = 0; i < 128; ++i) sk += (sr[i] *= dec) * k[i];
          const double d = beta * (v[j] - sk);
          for (int i = 0; i < 128; ++i) sq += (sr[i] += d * k[i]) * q[i];
          o[((size_t)t * nv + h) * 128 + j] = sq;
        }
      }
  }
};

// the largest difference over the reference's root mean square
static double rel_err(const std::vector<float>& a, const std::vector<double>& ref) {
  double e = 0, ss = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    if (!std::isfinite(a[i])) return INFINITY;
    e = std::max(e, std::fabs(a[i] - ref[i]));
    ss += ref[i] * ref[i];
  }
  return e / std::sqrt(ss / (double)a.size());
}

static bool gdn_part(ClRt& cl, bool emu) {
  const std::string defs = std::string(kBase) + " -DFUSE_GATES";
  const std::string src = read_file("zero/kernels/gemm/tile.h.cl") + read_file("zero/kernels/gdn_ahead.cl");
  cl_program pn = cl.build(src, std::string(kBase) + (emu ? " -DGDN_XMX_EMU" : ""));
  cl_kernel kkq = cl.kernel(pn, "gdn_kq"), kabt = cl.kernel(pn, "gdn_abt"), kst = cl.kernel(pn, "gdn_state");
  // (gdn_recur at the lanes the engine gives it: 8 where the GPU has them, else 16)
  cl_program p0 = cl.build(read_file("zero/kernels/ops.cl"), defs + sg_defs(cl));
  cl_kernel k0 = cl.kernel(p0, "gdn_recur");
  printf("\n== DeltaNet: spill bytes: gdn_recur %zu, gdn_kq %zu, gdn_abt %zu, gdn_state %zu\n",
         cl.spill_bytes(k0), cl.spill_bytes(kkq), cl.spill_bytes(kabt), cl.spill_bytes(kst));

  bool ok = true;
  auto go = [&](const Gdn& d, int seg, int iters, bool check) {
    cl_mem bx = cl.buffer(CL_MEM_READ_ONLY, d.x.size() * 4, d.x.data());
    cl_mem bab = cl.buffer(CL_MEM_READ_ONLY, d.ab.size() * 4, d.ab.data());
    cl_mem bdt = cl.buffer(CL_MEM_READ_ONLY, d.dtb.size() * 4, d.dtb.data());
    cl_mem bsa = cl.buffer(CL_MEM_READ_ONLY, d.ssa.size() * 4, d.ssa.data());
    cl_mem bS = cl.buffer(CL_MEM_READ_WRITE, d.s0.size() * 4, d.s0.data());
    const size_t on = (size_t)d.T * d.nv * 128;
    cl_mem bo = cl.buffer(CL_MEM_READ_WRITE, on * 4);
    const int nbm = (std::min(seg, d.T) + 31) / 32;
    const size_t kqb = (size_t)d.nk * nbm * 12288 * 4, abb = (size_t)d.nv * nbm * 2176 * 4;
    cl_mem bkq = cl.buffer(CL_MEM_READ_WRITE, kqb), babt = cl.buffer(CL_MEM_READ_WRITE, abb);
    std::vector<double> ro, rs;
    if (check) d.reference(ro, rs);
    auto best = [](const std::vector<double>& v) { return *std::min_element(v.begin(), v.end()); };
    for (int form = 0; form < 2; ++form) {
      std::vector<double> tot, part[3];
      for (int it = 0; it <= iters; ++it) {
        if (check)
          CL_CHECK(clEnqueueWriteBuffer(cl.queue, bS, CL_TRUE, 0, d.s0.size() * 4, d.s0.data(), 0, nullptr, nullptr));
        std::vector<cl_event> ev;
        if (form == 0) {
          set_args(k0, 0, bx, d.C, bab, d.nk, d.nv, bS, d.T, bo, bS, bdt, bsa);
          ev.push_back(enqueue(cl, {"gdn_recur", k0, 1, {(size_t)d.nv * 128, 0}, {64, 0}}));
        } else {
          for (int c0 = 0; c0 < d.T; c0 += seg) {
            const int t = std::min(seg, d.T - c0), nb = (t + 31) / 32;
            set_args(kkq, 0, bx, d.C, d.nk, c0, t, nb, bkq);
            set_args(kabt, 0, bx, d.C, d.nk, d.nv, c0, t, nb, bkq, bab, bdt, bsa, babt);
            set_args(kst, 0, bx, d.C, d.nk, d.nv, c0, t, nb, bkq, babt, bS, bo);
            ev.push_back(enqueue(cl, {"gdn_kq", kkq, 1, {(size_t)d.nk * nb * 16, 0}, {16, 0}}));
            ev.push_back(enqueue(cl, {"gdn_abt", kabt, 1, {(size_t)d.nv * nb * 16, 0}, {16, 0}}));
            ev.push_back(enqueue(cl, {"gdn_state", kst, 1, {(size_t)d.nv * 256, 0}, {256, 0}}));
          }
        }
        CL_CHECK(clFinish(cl.queue));
        double p[3] = {0, 0, 0};
        for (size_t i = 0; i < ev.size(); ++i) {
          p[i % 3] += ClRt::event_ms(ev[i]);
          clReleaseEvent(ev[i]);
        }
        if (it)
          for (int i = 0; i < 3; ++i) part[i].push_back(p[i]);
        if (it) tot.push_back(p[0] + p[1] + p[2]);
      }
      if (check) {
        std::vector<float> o(on), s(d.s0.size());
        CL_CHECK(clEnqueueReadBuffer(cl.queue, bo, CL_TRUE, 0, on * 4, o.data(), 0, nullptr, nullptr));
        CL_CHECK(clEnqueueReadBuffer(cl.queue, bS, CL_TRUE, 0, s.size() * 4, s.data(), 0, nullptr, nullptr));
        const double eo = rel_err(o, ro), es = rel_err(s, rs);
        const bool fine = eo < 1e-3 && es < 1e-3;
        ok = ok && fine;
        printf("check, %d tokens in pieces of %d, %-9s: outputs %.1e, state %.1e of their size from the "
               "exact rule  %s\n",
               d.T, form ? seg : d.T, form ? "new" : "gdn_recur",
               eo, es, fine ? "ok" : "WRONG");
      } else if (form == 0) {
        printf("gdn_recur                     %8.2f ms  (best %.2f)\n", median(tot), best(tot));
      } else {
        printf("%-12s pieces of %-5d %9.2f ms  (best %.2f): kq %.2f + abt %.2f + state %.2f; "
               "%.0f MiB of buffers\n",
               "new", seg, median(tot), best(tot), median(part[0]), median(part[1]),
               median(part[2]), (double)(kqb + abb) / 1048576.0);
      }
    }
    for (cl_mem m : {bx, bab, bdt, bsa, bS, bo, bkq, babt}) clReleaseMemObject(m);
  };
  const Gdn small(2, 4, 333);
  go(small, 333, 0, true);
  go(small, 128, 0, true);
  if (!ok) {
    printf("the new form's results are wrong here: not timed. Please report this\n");
    return false;
  }
  const Gdn d(16, 32, env("PK_T", 8192));
  printf("one layer, %d tokens, %d / %d heads (Qwen4 35B-A3B), GPU time, median of %d:\n", d.T, d.nk, d.nv,
         env("PK_ITERS", 12));
  for (int seg : {8192, 2048, 1024, 8192}) go(d, seg, env("PK_ITERS", 12), false);
  return true;
}

#include "pp_kit_moe.h"
#include "pp_kit_ink.h"
#include "pp_kit_iattn.h"
#include "pp_kit_attn.h"
#include "pp_kit_vit.h"
#include "pp_kit_hc.h"
#include "pp_kit_slab.h"
#include "pp_kit_narrow.h"

int main(int argc, char** argv) {
  const std::string what = argc > 1 ? argv[1] : "all";
  if (what != "gdn" && what != "moe" && what != "ink" && what != "iattn" && what != "attn" && what != "vit" &&
      what != "all" && what != "hc" && what != "slab" && what != "narrow") {
    printf("usage: pp_kit [gdn|moe|ink|iattn|attn|vit|all], pp_kit hc [--rows 1,2,4,8], pp_kit slab, pp_kit narrow\n"
           "It takes the first Intel GPU; ZE_AFFINITY_MASK=N takes another (a number with no GPU ends in a crash of "
           "the driver)\n");
    return 2;
  }
  ClRt cl;
  if (!cl.init()) return 1;
  printf("pp_kit: %s\n", cl.device_id.c_str());
  if (what == "hc") {  // (the mixers: every GPU, XMX or not)
    std::vector<int> rows = {1, 2, 4, 8};
    for (int i = 2; i + 1 < argc; ++i)
      if (std::string(argv[i]) == "--rows") {
        rows.clear();
        std::stringstream ss(argv[i + 1]);
        for (std::string t; std::getline(ss, t, ',');) rows.push_back(atoi(t.c_str()));
      }
    const bool ok = hc_part(cl, rows);
    printf("\npp_kit: %s\n", ok ? "done, every check ok" : "done, SOMETHING FAILED, see above");
    return ok ? 0 : 1;
  }
  if (what == "slab") {  // (the experts' decoding against their products: every GPU, XMX or not)
    const bool ok = slab_part(cl, env("PK_EMU", 0) != 0);
    printf("\npp_kit: %s\n", ok ? "done, every check ok" : "done, SOMETHING FAILED, see above");
    return ok ? 0 : 1;
  }
  char ext[16384] = {};
  clGetDeviceInfo(cl.device, CL_DEVICE_EXTENSIONS, sizeof(ext) - 1, ext, nullptr);
  size_t sizes[8] = {}, got = 0;
  clGetDeviceInfo(cl.device, CL_DEVICE_SUB_GROUP_SIZES_INTEL, sizeof(sizes), sizes, &got);
  size_t least = 64;
  for (size_t i = 0; i < got / sizeof(size_t); ++i) least = std::min(least, sizes[i]);
  // (DPAS at 16 lanes: the B-series and Xe3. Where 8-lane sub-groups exist, it takes those: other kernels)
  const bool xmx = strstr(ext, "cl_intel_subgroup_matrix_multiply_accumulate"), xmx16 = xmx && least >= 16;
  const bool emu = env("PK_EMU", 0) != 0;
  const bool sg8_part = what == "vit" || what == "ink" || what == "iattn" || what == "moe" || what == "all";
  if (!xmx16 && !emu && (!xmx || !sg8_part)) {
    printf("this GPU has no %sXMX: nothing to measure here (PK_EMU=1: the checks alone)\n", xmx ? "16-lane " : "");
    return 0;
  }
  if (what == "narrow") {
    if (!xmx16) { printf("narrow: needs 16-lane XMX\n"); return 0; }
    const bool ok = narrow_part(cl);
    printf("\npp_kit: %s\n", ok ? "done, every check ok" : "done, SOMETHING FAILED, see above");
    return ok ? 0 : 1;
  }
  if (emu) printf("DPAS emulated (PK_EMU=1): the checks count, the times don't\n");
  bool ok = true;
  const bool all = what == "all" && (xmx16 || emu);
  if (what == "gdn" || all) ok = gdn_part(cl, emu) && ok;
  if (what == "moe" || what == "all") ok = moe_part(cl, emu, emu ? env("PK_SG8", 0) != 0 : !xmx16) && ok;
  if (what == "ink" || what == "all") ok = ink_part(cl, emu, emu ? env("PK_SG8", 0) != 0 : !xmx16) && ok;
  if (what == "iattn" || what == "all") ok = iattn_part(cl, emu, emu ? env("PK_SG8", 0) != 0 : !xmx16) && ok;
  if (what == "attn" || all) ok = attn_part(cl, emu) && ok;
  if (what == "vit" || what == "all") ok = vit_part(cl, emu, emu ? env("PK_SG8", 0) != 0 : !xmx16) && ok;
  printf("\npp_kit: %s\n", ok ? "done, every check ok" : "done, SOMETHING FAILED, see above");
  return ok ? 0 : 1;
}
