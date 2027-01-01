// A part of class Engine (zero/engine.h), included inside the class body: the W8 prompt tile on 8-lane XMX in wide
// tiles (zero/kernels/gemm_w8x.cl, 2026-12-25), the TileParams form 2: which engines use it, its shape for a product,
// its kernel, and its check and timing at start.
//
// Why: a prompt product without H8 (Nanbeige's precise mode, ARC_140T=0 or resident weights) needs the weights'
// scales, and its only 8-lane XMX kernel was gemm_x8, 1.7x slower than DP4a on an A770, so those products ran
// on DP4a. gemm_w8x is the same product with ~5x fewer instructions and ~8x fewer loads a DPAS (ocloc 26.40,
// dg2-g10).
//
// ARC_GEMM_W8X: unset, on Alchemist and the Arc 140T / 130T for Nanbeige's products off H8 (the other models as
// before until a card measures it), where it equals DP4a bit for bit, seen at start; a discrete card also times it
// there, each weight layout apart, and takes it where it beats DP4a by 3 % on a model-sized product (the 140T / 130T
// by architecture, without the timing); 0 off; 1 every model on any 8-lane GPU with DPAS, without the timing; 16 the
// same with 16 tokens x 32 columns a sub-group, not 32 x 16 (for an A B on a card). Whatever the switch, a layout
// that differs from DP4a stays on DP4a. With ARC_XMX_TRY=2 / 3 and ARC_GEMM_W8X=1 the DPAS is emulated, right / wrong
// (tests on a GPU without it).
uint32_t w8x_ok_ = 0;  // (a bit for each layout and activation form that passed: w8x_bit)

static int w8x_env() {
  static const int v = getenv("ARC_GEMM_W8X") ? atoi(getenv("ARC_GEMM_W8X")) : -1;
  return v;
}
static int w8x_try() {  // (ARC_XMX_TRY=2 / 3: the DPAS emulated)
  static const int v = getenv("ARC_XMX_TRY") ? atoi(getenv("ARC_XMX_TRY")) : 0;
  return v == 2 || v == 3 ? v : 0;
}
bool w8x_wanted() const {
  if (!cl_.sg8 || w8x_env() == 0) return false;
  if (w8x_env() > 0) return cl_.xmx || w8x_try() != 0;
  return cl_.xmx && hp.arch == "nanbeige" && (!h8_ || h8_parts() != gemm::H8Parts::All);
}
static uint32_t w8x_bit(int qtype, bool act32) {
  const int q = qtype == (int)GGML_Q8_0 ? 4 : qtype >= 100 && qtype <= 103 ? qtype - 100 : -1;
  return q < 0 ? 0u : 1u << (2 * q + (act32 ? 1 : 0));
}
// A chunk's product on the wide tile: its shape into t, or false (the DP4a tile then). 32 tokens x 16 columns a
// sub-group, or 16 x 16 for a chunk that is no multiple of 32 (ARC_GEMM_W8X=16: 16 x 32 where the columns allow it);
// two column sub-groups side by side in a work-group, which share the token rows (the split DPAS)
bool w8x_shape(int qtype, bool act32, int N, int K, int Mp, gemm::TileParams& t) const {
  if (!(w8x_ok_ & w8x_bit(qtype, act32)) || Mp % 16 || N % 32 || K % 256) return false;
  const bool wide_n = w8x_env() == 16 && N % 64 == 0;
  t.form = 2, t.cg = wide_n ? 2 : 1, t.tm = !wide_n && Mp % 32 == 0 ? 32 : 16;
  return true;
}
// (256 registers whatever the kind's entry says: both sums of the tile fill 128)
cl_kernel w8x_kernel(int qtype, bool act32, int tm, int nc) {
  const std::string d = " -DQTYPE=" + std::to_string(qtype) + (act32 ? " -DACT32" : "") + " -DW8X_TM=" +
                        std::to_string(tm) + " -DW8X_NC=" + std::to_string(nc) + " -DW8X_WGX=2 -DW8X_DPASW" +
                        (w8x_try() ? " -DTILE_EMU" : "") + (w8x_try() == 3 ? " -DDBG_NOBCAST" : "");
  return kernel("w8x", std::string(kGrf256) + d, "gemm_w8x");
}

// The prompt products' layouts this model's weights take (make_weight's rule; float weights are stored as Q8_0)
std::vector<int> w8x_layouts() const {
  std::vector<int> v;
  for (const GgufTensor& t : f_.tensors) {
    if (t.dims.size() < 2 || t.dims[1] <= 1) continue;
    const int q = is_w8_type(t.type) ? w8_gemm_qtype(t.type) : (int)GGML_Q8_0;
    if (w8x_bit(q, false) && std::find(v.begin(), v.end(), q) == v.end()) v.push_back(q);
  }
  return v;
}
// Layout q on random values against the DP4a tile, bit for bit: both tiles (64 and 48 tokens), stored, in two pieces of
// K that add, and with the fused SwiGLU; activations with a scale every 256 values or every 32
bool w8x_same(int q, bool act32) {
  const int N = 128, K = 1024, nsb = K / 256;
  uint32_t seed = 4321u + (uint32_t)q;
  auto rnd = [&]() { return seed = seed * 1664525u + 1013904223u; };
  auto fill = [&](size_t n, float lo, float span) {
    std::vector<float> f(n);
    for (auto& x : f) x = lo + (float)((rnd() >> 8) % 10000) * (span / 10000.0f);
    return f;
  };
  const int M = 64;
  std::vector<uint32_t> wq((size_t)N * nsb * 64), aq((size_t)M * K / 4);
  for (auto& x : wq) x = rnd() ^ (rnd() >> 16);
  for (auto& x : aq) x = rnd() ^ (rnd() >> 16);
  // (floats, as xmx_check's: every byte of them serves as a small scale or min where a layout reads one)
  const std::vector<float> wh = fill((size_t)N * nsb * 10, 0.001f, 0.01f), as = fill((size_t)M * K / 32, 0.01f, 0.01f),
                           c0 = fill((size_t)M * N, -2.0f, 4.0f);
  std::vector<int16_t> ab((size_t)M * K / 16);
  for (auto& x : ab) x = (int16_t)((int)((rnd() >> 8) % 4065) - 2032);
  cl_mem b[6] = {buf(wq.size() * 4, wq.data()), buf(wh.size() * 4, wh.data()), buf(aq.size() * 4, aq.data()),
                 buf(as.size() * 4, as.data()), buf(ab.size() * 2, ab.data()), buf(c0.size() * 4)};
  struct Free {
    Engine* e;
    cl_mem* m;
    ~Free() { for (int i = 0; i < 6; ++i) e->free_buf(m[i]); }
  } free_all{this, b};
  for (int Mp : {64, 48})
    for (int form = 0; form < 3; ++form) {  // (stored, two pieces, SwiGLU)
      std::vector<float> out[2];
      for (int x = 0; x < 2; ++x) {
        gemm::TileParams t;
        t.wgy = Mp == 48 ? 1 : 2, t.rgroup = 2;
        if (x && !w8x_shape(q, act32, N, K, Mp, t)) return false;
        const gemm::TileLaunch L = tile_launch(q, act32, t, Mp, N, x ? -1 : 0);
        CL_CHECK(clEnqueueWriteBuffer(cl_.queue, b[5], CL_TRUE, 0, c0.size() * 4, c0.data(), 0, nullptr, nullptr));
        for (int sp = 0; sp < (form == 1 ? 2 : 1); ++sp) {
          const int s0 = sp * nsb / 2, s1 = form == 1 ? (sp + 1) * nsb / 2 : nsb;
          set_args(L.k, 0, b[0], b[1], b[2], b[3], b[4], b[5], Mp, N, K, N, 0, form == 2 ? 2 : sp, t.rgroup, s0, s1);
          run("w8x_check", L.k, 2, L.gws, L.lws);
        }
        out[x].resize((size_t)Mp * N);
        CL_CHECK(clEnqueueReadBuffer(cl_.queue, b[5], CL_TRUE, 0, out[x].size() * 4, out[x].data(), 0, nullptr,
                                     nullptr));
      }
      bool sane = false;  // (values that are numbers, and not C as it was)
      for (size_t i = 0; i < out[0].size(); ++i) {
        if (!std::isfinite(out[0][i])) return false;
        sane = sane || out[0][i] != c0[i];
      }
      if (!sane || memcmp(out[0].data(), out[1].data(), out[0].size() * 4)) return false;
    }
  return true;
}
// (once per kind of GPU and set of layouts in a process, as the other start checks. A form that does not build, differs
//  or runs out of memory is left out: the products stay on DP4a, the load goes on)
void w8x_init() {
  w8x_ok_ = 0;
  if (!w8x_wanted()) return;
  const std::vector<int> layouts = w8x_layouts();
  std::string key = cl_.device_id + (ffn_gelu_fused() ? "|gelu" : "");  // (the fused form checked with that build)
  for (int q : layouts) key += "|" + std::to_string(q);
  static std::mutex mu;
  static std::map<std::string, uint32_t> known;
  std::lock_guard<std::mutex> g(mu);
  auto it = known.find(key);
  if (it != known.end()) {
    w8x_ok_ = it->second;
    return;
  }
  zrt::LaunchReal real_;  // (run for real under runz --spill-dry: zero/clrt.h)
  struct Soft { bool& f; bool was; ~Soft() { f = was; } } soft{cl_.soft_fail, cl_.soft_fail};
  cl_.soft_fail = true;
  uint32_t ok = 0;
  std::string bad;
  for (int q : layouts)
    for (bool act32 : {false, true}) {
      const uint32_t bit = w8x_bit(q, act32);
      std::string why = "differs from DP4a";
      try {
        w8x_ok_ = bit;  // (w8x_shape answers for this one alone while it is checked)
        if (w8x_same(q, act32)) {
          ok |= bit;
          continue;
        }
      } catch (const zrt::GpuWaitError&) {
        w8x_ok_ = 0;
        throw;  // (a GPU that hangs: not a verdict on the tile)
      } catch (const std::exception& e) {
        why = e.what();
      }
      bad += " " + std::to_string(q) + (act32 ? "/act32" : "") + " (" + why + ")";
    }
  if (!bad.empty())
    LOG_WRN("inferzero: the wide 8-lane XMX prompt tile (ARC_GEMM_W8X):%s: DP4a for these (please report)\n",
            bad.c_str());
  w8x_ok_ = ok;
  if (ok && w8x_env() < 0 && !zrt::integrated())
    for (int q : layouts) {  // (each layout by its own timing: 102 / 103 spill, 100 / 101 / 8 do not)
      const uint32_t bits = w8x_bit(q, false) | w8x_bit(q, true);
      if ((ok & bits) && !w8x_faster(q, ok)) ok &= ~bits;
    }
  if (ok)
    LOG_INF("inferzero: the prompt GEMMs without H8 on 8-lane XMX in wide tiles (gemm_w8x; the same results as DP4a "
            "bit for bit; ARC_GEMM_W8X=0: off)\n");
  known[key] = w8x_ok_ = ok;
}
// (a model-sized product of layout q, stored, as the plan launches it: the wide tile against what runs without it; with
//  the activation form that passed w8x_same)
bool w8x_faster(int q, uint32_t ok) {
  try {
    const bool act32 = !(ok & w8x_bit(q, false));
    GpuWeight w;
    w.gemm_qtype = q, w.N = kSpeedN, w.K = kSpeedK;
    gemm::TileParams t[2];
    gemm::TileLaunch L[2];
    for (int x = 0; x < 2; ++x) {
      w8x_ok_ = x ? ok : 0;
      plan_tile(w, kSpeedM, 0, act32, t[x]);
      L[x] = tile_launch(q, act32, t[x], kSpeedM, w.N, -1);
    }
    const std::string what = "gemm_w8x, layout " + std::to_string(q);
    return t[1].form == 2 && gemm_speed_check(what.c_str(), L, t[1].rgroup);
  } catch (const zrt::GpuWaitError&) {
    throw;
  } catch (const std::exception& e) {
    LOG_WRN("inferzero: the wide 8-lane XMX prompt tile could not be timed (%s): DP4a\n", e.what());
  }
  return false;
}
