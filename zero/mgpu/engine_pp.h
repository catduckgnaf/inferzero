// One model over several GPUs by layers (--split layer; QUEUE "a layer split beside the tensor split", L1 + L2;
// docs/tiered-placement.md P2). Each GPU is a stage: an Engine over a range of the layers (EngineOptions pp_begin /
// pp_end), with those layers' weights, KV caches and DeltaNet states only; the first stage embeds, the last has the
// norm, the head and the MTP block. A token's rows go through the stages in turn: stage r's rows are copied to stage
// r + 1 (through host memory: the first form, L2's GPU-to-GPU copies later). The stages run the same kernels on the
// same rows in the same order as one GPU does, so the logits are the same bit for bit (ARC_TP_SIM=1: every stage on GPU
// 0, the check).
// Where the stages are: the last one (the head, the logits) on GPU 0, the others on GPUs 1, 2, ... in layer order, so
// the server, which drives one Engine on its threads' default device (GPU 0), drives the last stage (serve()); its
// calls run on the earlier stages first through the mirror (zero/mgpu/tp_mirror.h, pp_mirror_start / finish below).
// --tensor-split a,b,...: GPU g's share of the layers (GPU 0's is the last layers').
// What it is for: a model that a card cannot hold alone without paging, cards of different kinds, and links too slow
// for the tensor split's sums per layer. What it is not: faster for one request than one card that holds the model,
// since a token visits every stage in turn (the tensor split is the fast form on well-linked matching cards).
// MTP drafting (#161): the MTP block sits on pp_last() (GPU 0), which drafts alone; verify() and verify_done()
// mirror across every stage so each stage rolls back its own recurrent / QSA / PLE state. Not yet (QUEUE): saved
// prompts and sessions in the server, the prompts pipelined over the stages (L3), two requests in flight (L4).
// Inkling 2 (2026-12-18): a token visits its loop core's layers (6-17 of Inkling 2 Mini) three times, so its visits
// run in segments, each on the GPU that holds its layers (sched_): a stage may run several segments of one call, and
// between two segments goes the state the next visits read (Engine::ink_pp_width a token). Cuts at the core's ends
// (6 / 18) keep one hand-off a cut; the automatic shares move a cut inside the core to the nearer end, and a cut left
// inside it (given shares, or 4 GPUs) says the hand-offs it costs.
#pragma once
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

class PpEngine {
 public:
  // the GPU of stage r of n: the last stage on GPU 0, the others on 1, 2, ...
  static int gpu_of(int r, int n) { return (r + 1) % n; }
  // auto VRAM shares (in GiB) per GPU via Level Zero Sysman (zesMemoryGetState, cross-process free VRAM) when
  // --tensor-split is omitted and GPUs are opened (not ARC_TP_SIM); returns empty (equal shares fallback) where
  // Sysman is unavailable on any GPU
  static std::vector<double> auto_shares(int n) {
    if (sim() || (int)zrt::devs.size() < n) return {};
    std::vector<double> s(n, 1.0);
    for (int g = 0; g < n; ++g) {
      uint64_t free_b = 0, total_b = 0;
      if (!ze_sysman_mem(zrt::devs[g]->dev, free_b, total_b)) return {};
      s[g] = std::max(0.1, (double)free_b / 1073741824.0);
    }
    return s;
  }
  // pure layer-cut helper over NL layers and n stages; shares by GPU (empty: equal)
  static std::vector<int> cut_layers(int NL, int n, const std::vector<double>& shares) {
    if (n < 2 || n > 64) throw std::runtime_error("--split layer: 2 to 64 GPUs");
    if (NL < n) throw std::runtime_error("--split layer: " + std::to_string(NL) + " layers for " + std::to_string(n) + " GPUs");
    std::vector<double> s = shares;
    if (s.empty()) s.assign(n, 1.0);
    double sum = 0;
    for (double x : s) sum += std::max(0.0, x);
    // (a typo is said, not quietly made equal shares; no share > 0: no cut. The two said apart: 3 shares for 2 GPUs
    //  read "at least one above 0", MaineTim, issue #44)
    if ((int)s.size() != n)
      throw std::runtime_error("--tensor-split: " + std::to_string(s.size()) + " shares for " + std::to_string(n) +
                               " GPUs: give one a GPU");
    if (!(sum > 0)) throw std::runtime_error("--tensor-split: at least one share above 0");
    std::vector<int> c(n + 1, 0);
    double acc = 0;
    for (int r = 0; r < n; ++r) {  // (each stage at least one layer)
      acc += std::max(0.0, s[gpu_of(r, n)]);
      c[r + 1] = r + 1 == n ? NL : std::clamp((int)(NL * acc / sum + 0.5), c[r] + 1, NL - (n - 1 - r));
    }
    return c;
  }
  // a model's loop core: the layers [start, end) a token visits `passes` times (Inkling 2's inkling2_loop); none:
  // start = end
  struct Loop {
    int start = 0, end = 0, passes = 1;
  };
  static Loop loop_of(GgufFile& g) {
    const std::string a = g.get_str("general.architecture");
    Loop l;
    if (a != "inkling2_loop") return l;
    l.start = (int)g.get_int(a + ".loop.start", 0), l.end = (int)g.get_int(a + ".loop.end", 0);
    l.passes = (int)g.get_int(a + ".loop.count", 1);
    if (l.start >= l.end || l.passes < 2) l = Loop{};
    return l;
  }
  // a cut inside the loop core moved to its nearer end (the later one on a tie: the last stage, GPU 0, keeps the
  // fewer layers beside the head) where that leaves each stage a layer; pure, as cut_layers
  static void cut_at_core_ends(std::vector<int>& c, const Loop& l) {
    for (size_t i = 1; i + 1 < c.size(); ++i) {
      if (c[i] <= l.start || c[i] >= l.end) continue;
      const bool later = l.end - c[i] <= c[i] - l.start;
      for (int x : {later ? l.end : l.start, later ? l.start : l.end})
        if (x > c[i - 1] && x < c[i + 1]) {
          c[i] = x;
          break;
        }
    }
  }
  // the layers' cut over n stages: stage r has the layers [cut[r], cut[r + 1]); shares by GPU (empty: auto VRAM
  // shares); core_ends: a loop core's cuts moved to its ends (the automatic shares: no shares given)
  static std::vector<int> cut(const std::string& path, int n, const std::vector<double>& shares, bool core_ends) {
    if (n < 2 || n > 64) throw std::runtime_error("--split layer: 2 to 64 GPUs");
    int NL = 0;
    Loop l;
    {
      GgufFile g(path);
      const std::string a = g.get_str("general.architecture");
      NL = (int)g.get_int(a + ".block_count", 0) - (int)g.get_int(a + ".nextn_predict_layers", 0);  // (not the MTP layer)
      if (a == "nanbeige") NL *= std::max(1, (int)g.get_int(a + ".num_loops", 1));  // (Hparams::loop_layers)
      l = loop_of(g);
    }
    std::vector<int> c = cut_layers(NL, n, shares.empty() ? auto_shares(n) : shares);
    if (core_ends && l.start < l.end) cut_at_core_ends(c, l);
    return c;
  }
  static std::vector<int> cut(const std::string& path, int n, const std::vector<double>& shares) {
    return cut(path, n, shares, shares.empty());
  }
  // the same for a load's options (after expert_split): automatic shares count what a GPU holds beside its layers
  static std::vector<int> cut(const std::string& path, int n, const std::vector<double>& shares, const EngineOptions& o) {
    return cut(path, n, shares.empty() ? auto_shares(n, o) : shares, shares.empty());
  }
  // a call's visits on one stage: the segment [lo, hi) of the token's visits (hi INT_MAX: to the end); every model
  // but Inkling 2: one a stage, all of its layers
  struct Seg {
    int r = 0, lo = 0, hi = INT_MAX;
    bool first = true, final = true;  // (the stage's first / last segment of a call)
  };
  // the segments of a call in order, the cut c over the layers and the loop core l
  static std::vector<Seg> schedule(const std::vector<int>& c, const Loop& l) {
    const int S = (int)c.size() - 1;
    std::vector<Seg> v;
    if (l.start >= l.end) {
      for (int r = 0; r < S; ++r) v.push_back({r, 0, INT_MAX, true, true});
      return v;
    }
    const std::vector<int> order = Engine::ink_visits(c.back(), l.start, l.end, l.passes);
    auto owner = [&](int il) {
      int r = 0;
      while (r + 1 < S && il >= c[r + 1]) ++r;
      return r;
    };
    for (int u = 0; u < (int)order.size(); ++u) {
      const int r = owner(order[u]);
      if (v.empty() || v.back().r != r) {
        if (!v.empty()) v.back().hi = u;
        v.push_back({r, u, INT_MAX, true, true});
      }
    }
    for (size_t k = 0; k < v.size(); ++k)
      for (size_t j = 0; j < v.size(); ++j)
        if (v[j].r == v[k].r) {
          if (j < k) v[k].first = false;
          if (j > k) v[k].final = false;
        }
    return v;
  }
  // a stage's options: its layers, the MTP block only on the last, the NPU off (its table is by the global layer
  // number, sized by layers_: a stage not from layer 0 would read past it)
  static EngineOptions stage_options(const EngineOptions& o, const std::vector<int>& c, int r, bool mtp_on = true) {
    EngineOptions so = o;
    so.pp_begin = c[r];
    so.pp_end = c[r + 1];
    so.pp_size = (int)c.size() - 1;
    // (every stage keeps so.mtp when mtp_on: its recurrent layers and non-PLE QSA stages hold verification rollback
    //  state for rejected drafts. The MTP block, external head and reduced draft head load on pp_last() only)
    so.mtp = o.mtp && mtp_on;
    if (r + 1 < so.pp_size) {
      so.mtp_block = false;
      so.mtp_model.clear();
      so.mtp_vocab = 0;
    }
    // (DFlash2, 2026-12-21: every stage keeps so.dflash; the drafter on the last stage, the earlier ones capture their
    //  target layers' features and pass them on, Engine::dfl_hand_out)
    so.npu = 0;
    // (the image encoder and speech to text run on GPU 0, the last stage's: --ctx auto's probes count them there only)
    if (r + 2 < (int)c.size()) so.stream_reserve = 0;
    // (ARC_EXPERT_SPLIT=1: o.xs_stage says the model's experts go into slices, expert_split() below)
    if (o.xs_stage) Engine::ExpertSplit::stage_options(so, xs_plan(o), r, so.pp_size);
    return so;
  }
  // ARC_EXPERT_SPLIT=1 (zero/mgpu/engine_lend_experts.h): whether this model's routed experts go into slices on the n
  // GPUs, decided from the file's header before any stage is planned or loaded, and kept in the options for
  // stage_options: the load, the server's --ctx auto and its plans call this first. say: the one line when not
  static void expert_split(const std::string& path, EngineOptions& o, int n, bool say = false) {
    o.xs_stage = false;
    if (!Engine::ExpertSplit::on()) return;
    Engine::ExpertSplit::Plan p;
    std::vector<double> mem;  // (by stage: its GPU's memory, where the GPUs are open)
    for (int r = 0; r < n && !zrt::plan_as.on && gpu_of(r, n) < (int)zrt::devs.size(); ++r)
      mem.push_back((double)zrt::devs[gpu_of(r, n)]->global_mem);
    if (sim()) p.why = "ARC_TP_SIM=1: one GPU";
    else p = Engine::ExpertSplit::plan(path, n, mem);
    if (p.on && !zrt::plan_as.on) {
      std::vector<zrt::Dev*> ds;
      for (int g = 0; g < n && g < (int)zrt::devs.size(); ++g) ds.push_back(zrt::devs[g]);
      if (const char* w = Engine::ExpertSplit::devs_why(ds)) p = Engine::ExpertSplit::Plan(), p.why = w;
    }
    Engine::ExpertSplit::probe(path, o, p);
    if (!p.on && say) zlog::eprintf("inferzero: ARC_EXPERT_SPLIT=1 left out: %s\n", p.why.c_str());
    o.xs_stage = p.on;
    o.xs_plan = std::make_shared<Engine::ExpertSplit::Plan>(std::move(p));
  }
  static const Engine::ExpertSplit::Plan& xs_plan(const EngineOptions& o) {
    return *std::static_pointer_cast<Engine::ExpertSplit::Plan>(o.xs_plan);
  }
  // the auto VRAM shares of a load with ARC_EXPERT_SPLIT=1: each GPU's free memory less its slices and worker, and
  // on GPU 0 less the encoders' reserve. Every card holds a part of every expert beside its stage, so the layers go
  // by the room that is left: by the whole free memory the largest card got the most layers and no context. Without
  // the split: auto_shares(n), unchanged
  static std::vector<double> auto_shares(int n, const EngineOptions& o) {
    std::vector<double> s = auto_shares(n);
    if (s.empty() || !o.xs_stage || !o.xs_plan) return s;
    const Engine::ExpertSplit::Plan& p = xs_plan(o);
    if ((int)p.reserve.size() != n) return s;
    for (int r = 0; r < n; ++r) {
      const double took = (double)p.reserve[r] + (r + 1 == n ? (double)o.stream_reserve : 0.0);
      double& x = s[gpu_of(r, n)];
      x = std::max(0.1, x - took / 1073741824.0);
    }
    return s;
  }
  static bool sim() { return getenv("ARC_TP_SIM") && atoi(getenv("ARC_TP_SIM")) != 0; }
  // (ARC_PP_XRAM=1, issue #219 Part A, read once: every stage's GPU a context of its own, so Windows counts the RAM
  //  its experts pin once, not once a GPU of the one shared context; opt-in, off by default)
  static bool xram_iso_on() {
    static const bool on = getenv("ARC_PP_XRAM") && atoi(getenv("ARC_PP_XRAM")) != 0;
    return on;
  }
  // the GPUs opened (the runtime started first): before stage engines or their memory probes
  static void open(int n) {
    ClRt rt;
    if (!rt.init()) throw std::runtime_error("cannot start Level Zero");
    std::string err;
    if (ClRt::open_devices(n, sim(), err, true) != n) throw std::runtime_error("--gpus " + std::to_string(n) + ": " + err);
    if (!sim() && !zrt::integrated() && xram_iso_on()) ClRt::isolate_devices(n);
  }

  // the RAM tier's budget of all the stages together, and the most one stage takes of it (0: no cap); the load's, and
  // the plan's of a layer split (tools/server_plan.h)
  struct RamBudget {
    uint64_t total = 0, stage_cap = 0;
  };
  static RamBudget ram_budget(int n, const EngineOptions& o, const std::vector<double>& host_gb, bool iso) {
    RamBudget r;
    const double GiB = 1073741824.0;
    const uint64_t keep = 16ull << 30, avail = plat::ram_available_gpu();
    const uint64_t avail_half = avail > keep ? (avail - keep) / 2 : 0;
    // (Windows: what it lets the GPUs map of RAM (the non-local budget), measured once here for all the stages,
    //  not by each against the whole: together they could pass it; the audit of 2026-11-23. And divided by the
    //  GPUs, since 2026-11-26: the stages' engines pin their tiers in the one context of the driver, which every
    //  GPU counts against the budget in full, as a tensor split's shards do (manoreken2's PR #100: the failures at
    //  205.45 GiB mapped against an ~818 GiB budget over 4 GPUs, engine_stream.h). In return no fixed 128 / 32 GiB
    //  caps there: zero/xram_plan.h room, budget / n less what is in use and a margin of max(8 GiB, 5 %). Linux, no
    //  budget known: the caps below, 32 GiB a stage and 128 in all, until a Linux run measures the limit)
    uint64_t nb = 0, nu = 0;
    if (iso) {
      // (#219 Part A: the stages' engines pin host memory in their GPU's own context, so Windows counts it once
      //  against that GPU's non-local budget, not once a GPU of the shared context: the smallest budget a card
      //  has, with the sum of what every GPU maps against it (video_budget_nonlocal_sum), is the whole tier
      //  budget, no / n. Beside it the physical ceiling: the free RAM less 512 MiB a GPU of staging and the
      //  stages' host weights (extra_keep; the checkpoints stay open_experts' ckpt_cap, once, not here). Linux, no
      //  budget known: the old caps, 32 GiB a stage and 128 in all)
      uint64_t extra_keep = (uint64_t)n * (512ull << 20);  // (every GPU's staging and its pinned buffers)
      for (int k = 0; k < n; ++k) {
        const double hg = (k < (int)host_gb.size() && host_gb[k] >= 0) ? host_gb[k] : o.host_weights_gb;
        if (hg > 0) extra_keep += (uint64_t)(hg * GiB);  // (this stage's weights in host memory)
      }
      const uint64_t avail_cap = xram::avail_tier_cap(avail, extra_keep);
      if (zrt::video_budget_nonlocal_sum(nb, nu) && nb > 0) {
        const uint64_t room = xram::room(nb, nu, (uint64_t)n * (512ull << 20), 1, false).total;
        r.total = std::min(avail_cap, room);
        r.stage_cap = 0;
      } else {
        r.total = std::min<uint64_t>(avail_cap, 128ull << 30);
        r.stage_cap = 32ull << 30;
      }
    } else if (zrt::video_budget(nb, nu, true) && nb > 0) {
      const uint64_t room = xram::room(nb, nu, 0, n, true).total;
      r.total = std::min(avail_half, room);
      r.stage_cap = 0;
    } else {
      r.total = std::min<uint64_t>(avail_half, 128ull << 30);
      r.stage_cap = 32ull << 30;
    }
    return r;
  }

  // host_gb: stage r's weights in host memory (EngineOptions::host_weights_gb; the server's --ctx auto probes; empty or
  // < 0: the options')
  PpEngine(const std::string& path, EngineOptions o, int n, const std::vector<double>& shares = {},
           const std::vector<double>& host_gb = {}) {
    n_ = n;
    open(n);
    expert_split(path, o, n, !o.dry);
    const std::vector<double> auto_s = shares.empty() && !sim() ? auto_shares(n, o) : std::vector<double>{};
    const bool is_auto = !auto_s.empty();
    const std::vector<int> c = cut(path, n, is_auto ? auto_s : shares, shares.empty());
    zlog::eprintf("inferzero: %d GPUs by layers%s:", n, sim() ? " (ARC_TP_SIM: all on GPU 0)" : "");
    for (int r = 0; r < n; ++r) zlog::eprintf(" GPU %d layers %d-%d", gpu_of(r, n), c[r], c[r + 1] - 1);
    if (is_auto) {
      zlog::eprintf(o.xs_stage ? " (auto VRAM beside the expert slices" : " (auto VRAM");
      for (int g = 0; g < n; ++g) zlog::eprintf("%s%.1f", g ? "/" : " ", auto_s[g]);
      zlog::eprintf(" GiB)");
    }
    zlog::eprintf("\n");
    {
      GgufFile g(path);
      const Loop l = loop_of(g);
      sched_ = schedule(c, l);
      if ((int)sched_.size() > n)
        zlog::eprintf("inferzero: a cut inside the loop core (layers %d-%d, visited %d times a token) passes the "
                      "stream between GPUs %d times a token instead of %d; cuts at layers %d / %d (3 GPUs) avoid "
                      "that\n", l.start, l.end - 1, l.passes, (int)sched_.size() - 1, n - 1, l.start, l.end);
    }
    zrt::Dev* const saved = zrt::cur;
    struct Back { zrt::Dev* s; ~Back() { zrt::cur = s; } } back{saved};
    // (a MoE model's RAM tier, one budget for all the stages, measured once before any of them pins memory: the free
    //  RAM beyond 16 GiB halved, as a tensor split's, offered by each stage's share of the layers, and a stage that
    //  keeps less than its offer (its experts fit its card's cache) leaves the unused part for the stages after it
    //  (#219). Each stage took the one-GPU rule before, the free RAM less 16 GiB, and the stages are built one after
    //  another, so the first could pin nearly all of it (QUEUE row: a layer split's memory plan, B.2). ARC_XRAM_GB or
    //  --expert-ram still give each stage that much; a dense model has no tier)
    std::vector<double> ram_gb(n, -1.0);
    const bool auto_xram = o.expert_ram_gb < 0 && !getenv("ARC_XRAM_GB") && !zrt::integrated();
    // (#219 Part A: open() above gave every GPU a context of its own when ARC_PP_XRAM=1 asked for it; a GPU it could
    //  not (no zeContextCreateEx in the loader, a GPU of another driver, anything already made on one) keeps the
    //  shared context, said here, and the tier the / N rule below)
    bool use_xram_iso = !sim() && !zrt::integrated() && xram_iso_on();
    if (use_xram_iso)
      for (int r = 0; r < n; ++r)
        if (!zrt::devs[gpu_of(r, n)]->zctx_iso) use_xram_iso = false;
    if (xram_iso_on() && !use_xram_iso) {
      zlog::eprintf("inferzero: ARC_PP_XRAM=1 ignored: %s\n",
                    sim() ? "ARC_TP_SIM=1" : zrt::integrated() ? "integrated GPU" : "cannot isolate 1-GPU contexts");
    } else if (use_xram_iso) {
      zlog::eprintf("inferzero: ARC_PP_XRAM=1: isolated 1-GPU contexts%s\n",
                    auto_xram ? "" : " (using --expert-ram-gb / ARC_XRAM_GB)");
    }
    uint64_t xram_total_b = 0, xram_rem_b = 0, xram_stage_cap = 0;
    if (auto_xram) {
      const double GiB = 1073741824.0;
      const RamBudget rb = ram_budget(n, o, host_gb, use_xram_iso);
      xram_total_b = rb.total, xram_stage_cap = rb.stage_cap;
      xram_rem_b = xram_total_b;
      // (the dry probes take these shares of the whole budget: the load below hands each stage what is still free)
      const int nl = std::max(1, c[n] - c[0]);
      for (int r = 0; r < n; ++r)
        ram_gb[r] = (double)xram::pp_stage_offer(xram_total_b, c[r + 1] - c[r], nl, xram_stage_cap) / GiB;
    }
    // (each stage's fit, said before any of them loads: a dry probe per stage on its own GPU, with the exact plan the
    //  load gives it (its host weights, the RAM tier), so a GPU that cannot hold its layers is refused here with ways
    //  out, not paged into a TDR at the first prompt (issue #163). With --mtp, probe with MTP first: if MTP or its
    //  per-stage rollback state pushes a GPU over its share while plain fits, warn and fall back to plain decoding)
    const double GiB = 1073741824.0;
    auto make_probe_opts = [&](int r, bool mtp_on) {
      EngineOptions dp = stage_options(o, c, r, mtp_on);
      if (r < (int)host_gb.size() && host_gb[r] >= 0 && dp.host_weights_gb < 0) dp.host_weights_gb = host_gb[r];
      if (ram_gb[r] >= 0) dp.expert_ram_gb = ram_gb[r], dp.expert_ram_auto = true;
      dp.dry = true;
      return dp;
    };
    auto stage_fits = [&](const Engine& probe) {
      if (!sim()) return probe.fits_share();
      const double slack = probe.host_weight_bytes() > 0 ? 0.0 : (double)Engine::driver_slack();
      return (double)probe.gpu_bytes <= (double)probe.device_mem() / n - slack;
    };
    auto throw_unfit = [&](int r, const Engine& probe) {
      const int fit = probe.max_fitting_ctx();
      std::string host;
      if (probe.host_weight_bytes() > 0)
        host = " plus " + std::to_string(probe.host_weight_bytes() >> 20) + " MiB of weights in host memory";
      char b[512];
      snprintf(b, sizeof b, "does not fit on GPU %d (stage %d, layers %d-%d): %.2f GiB for a context of %d%s, "
                            "over the %.2f GiB share less %.1f for the driver; %s--tensor-split moves the cut, "
                            "or fewer GPUs (--gpus 1)",
               gpu_of(r, n), r, c[r], c[r + 1] - 1, probe.gpu_bytes / GiB, probe.ctx, host.c_str(),
               probe.device_mem() / GiB, Engine::driver_slack() / GiB,
               (fit > 0 ? "--ctx " + std::to_string(fit) + " fits; " : "no context fits; ").c_str());
      throw std::runtime_error(b);
    };
    bool mtp_want = o.mtp;
    bool mtp_probed = false;
    if (!o.dry && o.mtp) {
      struct ProbeInfo {
        bool fits = true, placed = false;
        size_t gpu = 0, rb = 0, mem = 0;
        double mtp = 0, kv = 0, slack = 0;
      };
      std::vector<ProbeInfo> info(n);
      int fail_r = -1;
      for (int r = 0; r < n; ++r) {
        zrt::cur = zrt::devs[gpu_of(r, n)];
        Engine probe(path, make_probe_opts(r, true));
        ProbeInfo& pi = info[r];
        pi.fits = stage_fits(probe);
        pi.placed = probe.mtp_placed();
        pi.gpu = probe.gpu_bytes;
        pi.rb = probe.mtp_rollback_bytes();
        pi.mem = probe.device_mem();
        pi.slack = probe.host_weight_bytes() > 0 ? 0 : Engine::driver_slack();
        pi.mtp = probe.mem_parts(probe.ctx).mtp;
        pi.kv = (double)probe.mtp_kv_bytes(probe.ctx);
        if (!pi.fits && fail_r < 0) fail_r = r;
      }
      if (!info.back().placed) {
        mtp_want = false;
        if (!o.copy_draft)
          LOG_WRN("--mtp with --gpus %d --split layer: no MTP block found (or not supported for this model): "
                  "plain decoding\n", n);
      } else if (fail_r >= 0) {
        zrt::cur = zrt::devs[gpu_of(fail_r, n)];
        Engine plain(path, make_probe_opts(fail_r, false));
        if (!sim() && !stage_fits(plain) && (is_auto || plain.max_fitting_ctx() == 0)) {
          throw_unfit(fail_r, plain);
        } else {
          const double lim = ((double)info[fail_r].mem / (sim() ? n : 1) - (double)info[fail_r].slack) / GiB;
          LOG_WRN("--mtp with --gpus %d --split layer: MTP does not fit on GPU %d (stage %d, layers %d-%d: %.2f GiB "
                  "with MTP vs %.2f GiB plain, limit %.2f GiB): MTP is off for this run\n",
                  n, gpu_of(fail_r, n), fail_r, c[fail_r], c[fail_r + 1] - 1, info[fail_r].gpu / GiB,
                  plain.gpu_bytes / GiB, lim);
          mtp_want = false;
        }
      } else {
        mtp_probed = true;
      }
      static const bool trace = getenv("ARC_MTP_TRACE") && atoi(getenv("ARC_MTP_TRACE")) != 0;
      if (trace) {
        for (int r = 0; r < n; ++r) {
          const ProbeInfo& pi = info[r];
          if (r + 1 < n) {
            zlog::eprintf("MTP_PLACEMENT stage=%d gpu=%d bytes=0 rollback=%zu fit=%d "
                          "(not loaded here: the MTP layer is on GPU 0)\n",
                          r, gpu_of(r, n), pi.rb, pi.fits ? 1 : 0);
          } else {
            const double mtp_blk = std::max(0.0, pi.mtp - (double)pi.rb);
            const double mtp_b = pi.mtp + pi.kv;
            const double base = (double)pi.gpu - mtp_b;
            const double left = std::max(0.0, (double)pi.mem / (sim() ? n : 1) - (double)pi.slack - base);
            zlog::eprintf("MTP_PLACEMENT stage=%d gpu=0 bytes=%.0f (mtp=%.0f, kv=%.0f, rollback=%zu) left=%.0f "
                          "fit=%d\n",
                          r, mtp_b, mtp_blk, pi.kv, pi.rb, left, pi.fits ? 1 : 0);
          }
        }
      }
    }
    if (!o.dry && !sim() && !mtp_probed) {
      for (int r = 0; r < n; ++r) {
        zrt::cur = zrt::devs[gpu_of(r, n)];
        Engine probe(path, make_probe_opts(r, mtp_want));
        if (!probe.fits_share() && (is_auto || probe.max_fitting_ctx() == 0)) throw_unfit(r, probe);
      }
    }
    bool any_streamed = false;
    try {
      for (int r = 0; r < n; ++r) {
        zrt::cur = zrt::devs[gpu_of(r, n)];
        EngineOptions so = stage_options(o, c, r, mtp_want);
        if (r < (int)host_gb.size() && host_gb[r] >= 0 && so.host_weights_gb < 0) so.host_weights_gb = host_gb[r];
        if (auto_xram) {
          // (this stage's offer from the budget still free, not its share of the whole: a stage that kept less
          //  leaves the rest for the stages after it; 0: no tier)
          const uint64_t offer = xram::pp_stage_offer(xram_rem_b, c[r + 1] - c[r], c[n] - c[r], xram_stage_cap);
          so.expert_ram_gb = (double)offer / GiB;
          so.expert_ram_auto = true;
        } else if (ram_gb[r] >= 0) {
          so.expert_ram_gb = ram_gb[r], so.expert_ram_auto = true;  // (0: no tier; automatic, not hand-set)
        }
        stages_.push_back(std::make_unique<Engine>(path, so));
        if (auto_xram && stages_.back()->has_expert_stream()) {
          any_streamed = true;
          // (open_experts() reserves ckpt_cap() from the same automatic RAM budget, so keep it out of rem)
          const uint64_t used = stages_.back()->ram_tier_cap_bytes() + stages_.back()->ckpt_cap();
          xram_rem_b = xram::pp_stage_remaining(xram_rem_b, used);
        }
      }
    } catch (...) {
      // (a stage that failed to load: the ones built freed each on its own GPU, as ~PpEngine does, before Back puts
      //  GPU 0 back. Freed after it, through GPU 0's context, a GPU of another driver's memory; audit 2026-11-23 M6)
      for (int r = (int)stages_.size() - 1; r >= 0; --r) {
        zrt::cur = zrt::devs[gpu_of(r, n)];
        stages_[r].reset();
      }
      stages_.clear();
      throw;
    }
    if (auto_xram && any_streamed) {
      zlog::eprintf("inferzero: RAM tier by stage (%.1f GiB budget):", xram_total_b / GiB);
      for (int r = 0; r < n; ++r)
        zlog::eprintf("%s GPU %d (stage %d) %.1f GiB", r ? "," : "", gpu_of(r, n), r,
                      stages_[r]->ram_tier_cap_bytes() / GiB);
      zlog::eprintf("\n");
    }
    rows_.resize(sched_.size());
    bool linear = (int)sched_.size() == stages();
    for (int r = 0; linear && r < stages(); ++r) linear = sched_[r].r == r;
    bool chunk_ok = stages_[0]->max_chunk > 0;
    for (int r = 1; chunk_ok && r < stages(); ++r) chunk_ok = stages_[r]->max_chunk == stages_[0]->max_chunk;
    const char* stage_why = nullptr;
    int stage_why_r = -1;
    for (int r = 0; r < stages(); ++r) {
      pipe_jit_ = pipe_jit_ || pipe_dense_jit(*stages_[r]);
      if (const char* w = pipe_stage_why(*stages_[r])) {
        stage_why = w;
        stage_why_r = r;
        break;
      }
    }
    pipe_enabled_ = !o.dry && pp_pipe_on() && !sim() && stages() > 1 && linear && chunk_ok && !stage_why;
    if (pipe_enabled_) {
      std::string bad;
      try {
        pipe_cuts_.resize(stages() - 1);
        for (int r = 0; r + 1 < stages(); ++r) pipe_threads_.emplace_back([this, r] { pipe_worker(r); });
      } catch (const std::exception& ex_) {
        bad = ex_.what();
      } catch (...) {
        bad = "unknown error";
      }
      if (bad.empty()) {
        LOG_INF("inferzero: ARC_PP_PIPE=1: %d-GPU layer-split prompt chunk pipeline on\n", stages());
      } else {
        pipe_enabled_ = false;
        pipe_join();
        LOG_INF("inferzero: ARC_PP_PIPE=1 left out (worker thread failed: %s)\n", bad.c_str());
      }
    } else if (!o.dry && pp_pipe_on()) {
      if (!sim() && stages() > 1 && linear && chunk_ok && stage_why) {
        LOG_INF("inferzero: ARC_PP_PIPE=1 left out (stage %d / GPU %d: %s)\n", stage_why_r,
                gpu_of(stage_why_r, stages()), stage_why);
      } else {
        const char* why = sim()          ? "simulated GPUs"
                          : stages() < 2 ? "one stage"
                          : !linear      ? "non-linear schedule"
                                         : "chunk size mismatch";
        LOG_INF("inferzero: ARC_PP_PIPE=1 left out (%s)\n", why);
      }
    }
    if (!o.dry && !sim() && Engine::Lend::on()) {
      std::vector<Engine*> es;
      std::vector<int> gpu;
      for (int r = 0; r < stages(); ++r) es.push_back(stages_[r].get()), gpu.push_back(gpu_of(r, stages()));
      try {
        lend_ = std::make_unique<Engine::Lend>(es, gpu);
        for (Engine* e : es) e->lend_ = lend_.get();
      } catch (const std::exception& e) {
        zlog::eprintf("inferzero: ARC_HYBRID=1 left out: %s\n", e.what());
      }
    }
    if (!o.dry && o.xs_stage) {
      std::vector<Engine*> es;
      std::vector<zrt::Dev*> ds;
      for (int r = 0; r < stages(); ++r) es.push_back(stages_[r].get()), ds.push_back(zrt::devs[gpu_of(r, stages())]);
      try {
        xs_ = std::make_unique<Engine::ExpertSplit>(path, o, xs_plan(o), es, ds);
      } catch (const std::exception& e) {  // (the stages hold no experts of their own: no way on without it)
        pipe_join();
        free_stages();
        stages_.clear();
        throw std::runtime_error(std::string("ARC_EXPERT_SPLIT=1: ") + e.what());
      }
      for (int r = 0; r < stages(); ++r) es[r]->xs_ = xs_.get(), es[r]->xs_stage_ = r;
    }
    mtp_on_ = stages_.back()->mtp_placed();
    if (!o.dry && o.mtp) {
      zlog::eprintf("inferzero: MTP drafting on the split: %s\n",
                    mtp_on_ ? "on (the MTP layer is on GPU 0)" : "off (plain decoding)");
      if (mtp_on_) {
        zlog::eprintf("inferzero: MTP rollback state by stage:");
        for (int r = 0; r < n; ++r)
          zlog::eprintf("%s GPU %d (stage %d) %.1f MiB", r ? "," : "", gpu_of(r, n), r,
                        stages_[r]->mtp_rollback_bytes() / 1048576.0);
        zlog::eprintf("\n");
      }
    }
  }
  ~PpEngine() {  // (the workers joined before the stages are freed; each stage freed on its own GPU)
    pipe_join();
    if (xs_ && !xs_->join()) {  // (as below: a worker stuck in its GPU's driver)
      (void)xs_.release();
      (void)lend_.release();
      for (auto& s : stages_) (void)s.release();
      return;
    }
    for (auto& s : stages_)
      if (s) s->xs_ = nullptr;
    xs_.reset();
    free_stages();
  }
  // the dense products' helpers joined, then each stage freed on its own GPU
  void free_stages() {
    if (lend_ && !lend_->join()) {  // (a thread stuck in its GPU's driver still uses them)
      (void)lend_.release();
      for (auto& s : stages_) (void)s.release();
      return;
    }
    for (auto& s : stages_)
      if (s) s->lend_ = nullptr;
    lend_.reset();
    zrt::Dev* const saved = zrt::cur;
    for (int r = stages() - 1; r >= 0; --r) {
      zrt::cur = zrt::devs[gpu_of(r, stages())];
      stages_[r].reset();
    }
    zrt::cur = saved;
  }
  int stages() const { return (int)stages_.size(); }
  Engine& stage(int r) { return *stages_[r]; }
  Engine* xs_worker(int r) { return xs_ ? xs_->workers[r]->e.get() : nullptr; }  // (its GPU's, ARC_EXPERT_SPLIT)
  void xs_log(bool small = false) { if (xs_) small ? xs_->log_small() : xs_->log_times(); }
  Engine& last() { return *stages_.back(); }
  // ARC_PP_PIPE=1 (opt-in, bit for bit; 0 / unset: off): a prompt's chunks go through the stages at once, stage r on
  // chunk c + 1 while stage r + 1 runs chunk c
  static int pp_pipe_env() {
    static const char* s = getenv("ARC_PP_PIPE");
    if (!s || !*s) return -1;
    char* end = nullptr;
    const long v = strtol(s, &end, 10);
    if (end == s || *end || (v != 0 && v != 1)) {
      static std::atomic<bool> bad{false};
      if (!bad.exchange(true)) LOG_WRN("inferzero: ARC_PP_PIPE=%s not supported (0 or 1): off\n", s);
      return -1;
    }
    return (int)v;
  }
  static bool pp_pipe_on() { return pp_pipe_env() == 1; }
  static bool pp_pipe_fault_once(const char* mode) {
    static const char* s = getenv("ARC_PP_PIPE_FAULT_TEST");
    if (!s || std::strcmp(s, mode) != 0) return false;
    static std::atomic<bool> fired{false};
    return !fired.exchange(true);
  }
  static bool pipe_dense_jit(const Engine& e) { return !e.hp.moe && !e.stream_ && !e.w8_resident; }
  // Dense JIT with --chunk < 2048 hands off sub-segments of at least 2,048 tokens (ceil(2048 / mc) * mc) via
  // forward_layer_major so each matrix is decoded once per >= 2K tokens instead of every 512 / 1,024 (#319)
  static int pipe_sub_step(int mc) { return mc > 0 && mc < 2048 ? (2048 + mc - 1) / mc * mc : mc; }
  static const char* pipe_stage_why(const Engine& e) {
    if (e.dfl_) return "DFlash2 drafter";
    if (e.plan_on()) return "memory planner";
    if (e.kit_rec_) return "kit recording";
    if (e.by_segments(e.max_chunk + 1)) {
      if (pipe_dense_jit(e))
        return pipe_sub_step(e.max_chunk) <= e.prompt_seg_len() ? nullptr : "layer-major (segment < 2048)";
      if (e.hp.moe && e.stream_ && !e.hp.ds41) return nullptr;
      return "layer-major";
    }
    return nullptr;
  }
  // (asked live per prompt, as a cache can shrink mid-run; partial expert caches hand off lm_seg_ segments so no
  //  extra expert reads are added vs serial layer-major, #319)
  bool pipe_partial_cache() const {
    for (int r = 0; r < stages(); ++r) {
      const Engine& e = *stages_[r];
      if (e.hp.moe && e.stream_ && !e.all_experts_cached()) return true;
    }
    return false;
  }
  bool pipe_ok() const { return pipe_enabled_; }
  int pipe_step() const {
    const int mc = stages_[0]->max_chunk;
    if (pipe_partial_cache()) {
      int seg = 0;
      for (int r = 0; r < stages(); ++r) {
        const Engine& e = *stages_[r];
        if (e.by_segments(mc + 1)) seg = seg ? std::min(seg, e.prompt_seg_len()) : e.prompt_seg_len();
      }
      return seg > mc ? seg : mc;
    }
    return pipe_jit_ ? pipe_sub_step(mc) : mc;
  }
  int pipe_plan_step() const { return pipe_call_step_ = pipe_step(); }
  int pipe_active_step() const { return pipe_call_step_ > 0 ? pipe_call_step_ : pipe_step(); }
  void pipe_clear_step() const { pipe_call_step_ = 0; }
  // Dense JIT decodes every matrix per hand-off piece (~8-12 % of a 4K chunk on A770, #319): with only two pieces and
  // a short second one, the extra decode on the last stage has too little overlap to pay for itself, so stay serial
  // below 1.25 pieces (e.g. < 5,120 tokens at --chunk 4096; < 2,560 at --chunk 2048 / 1024 / 512)
  bool pipe_prompt_ok(int n) const {
    const int step = pipe_active_step();
    return pipe_jit_ ? n >= step + step / 4 : n > step;
  }
  // the tokens through every stage; the last stage's logits (as Engine::forward). runz's path; the server's goes
  // through the mirror (or forward_pipelined when ARC_PP_PIPE=1)
  const std::vector<float>& forward(const int* tokens, int n) {
    if (pipe_ok() && pipe_prompt_ok(n) && stages_.back()->pp_pipe_input_ok(tokens, n)) {
      if (const std::vector<float>* out = forward_pipelined(tokens, n, false)) return *out;
    }
    // (the last stage's mirror, when serve() gave it one: this loop runs every stage itself, so the last stage's
    //  call must not run the earlier ones a second time)
    PpEngine* const front = stages_.back()->pp_front_;
    stages_.back()->pp_front_ = nullptr;
    struct FrontBack { Engine& e; PpEngine* f; ~FrontBack() { e.pp_front_ = f; } } front_back{*stages_.back(), front};
    zrt::Dev* const saved = zrt::cur;
    struct Back { zrt::Dev* s; ~Back() { zrt::cur = s; } } back{saved};
    const int S = stages();
    // (a stage that throws, a context overflow or a GPU fault, leaves the earlier stages a call ahead: all of them
    //  are reset, so the next call does not mix positions)
    try {
      const int K = (int)sched_.size();
      for (int k = 0; k < K; ++k) {
        zrt::cur = zrt::devs[gpu_of(sched_[k].r, S)];
        Engine& e = seg_on(k);
        const std::vector<float>& l = e.forward(tokens, n);
        if (k + 1 == K) return l;
      }
    } catch (...) {
      try { reset(); } catch (const std::exception& ex_) { LOG_WRN("inferzero: resetting the layer split after a failed pass failed: %s\n", ex_.what()); } catch (...) { LOG_WRN("inferzero: resetting the layer split after a failed pass failed\n"); }
      throw;
    }
    static const std::vector<float> none;
    return none;
  }
  void reset() {
    // (as forward above: with the last stage driven through the mirror, this loop must not be mirrored a second time)
    PpEngine* const front = stages_.back()->pp_front_;
    stages_.back()->pp_front_ = nullptr;
    struct FrontBack { Engine& e; PpEngine* f; ~FrontBack() { e.pp_front_ = f; } } front_back{*stages_.back(), front};
    zrt::Dev* const saved = zrt::cur;
    for (int r = 0; r < stages(); ++r) {
      zrt::cur = zrt::devs[gpu_of(r, stages())];
      stages_[r]->reset();
    }
    zrt::cur = saved;
  }
  size_t gpu_bytes(int r) const { return stages_[r]->gpu_bytes; }
  // A stage whose GPU cannot hold its layers (Engine::fits_share, as one GPU's and a tensor split's shards are
  // checked): one line each, empty when every stage fits. Each stage on its own GPU: its device_mem is that GPU's
  // (under the auto VRAM shares its free VRAM, not the card's whole memory)
  std::vector<std::string> fit_warnings() {
    std::vector<std::string> out;
    struct Back {  // (device_mem reads the thread's GPU: restored even if a string throws)
      zrt::Dev* s;
      ~Back() { zrt::cur = s; }
    } back{zrt::cur};
    const double GiB = 1073741824.0;
    for (int r = 0; r < n_; ++r) {
      zrt::cur = zrt::devs[gpu_of(r, n_)];
      const Engine& e = *stages_[r];
      if (e.fits_share()) continue;
      const int fit = e.max_fitting_ctx();
      char b[512];
      snprintf(b, sizeof b, "does not fit on GPU %d (stage %d, layers %d-%d): %.2f GiB of its %.2f GiB share less "
                            "%.1f for the driver for a context of %d; expect paging there and far lower speeds (%s)",
               gpu_of(r, n_), r, e.pp_lo(), e.pp_hi() - 1, e.gpu_bytes / GiB, (double)e.device_mem() / GiB,
               Engine::driver_slack() / GiB, e.ctx,
               (fit > 0 ? "this GPU fits --ctx " + std::to_string(fit) : "no context fits this GPU").c_str());
      out.push_back(b);
    }
    return out;
  }
  // serverz --split layer: the last stage becomes the server's engine (on GPU 0), its state-changing calls run on
  // the earlier stages first (zero/mgpu/tp_mirror.h); call before the first request
  void serve() { stages_.back()->pp_front_ = this; }
  // a stage that failed after an earlier one had run the call: the stages are out of step until the model is
  // loaded again (/health says so, as a broken tensor split)
  bool broken() const { return broken_; }
  bool mtp_drafting() const { return mtp_on_; }

 private:
  friend void pp_mirror_start(Engine& last, const std::function<void(Engine&)>& f, bool rows);
  friend void pp_mirror_finish(Engine& last, bool threw);
  friend const std::vector<float>* pp_forward_served(Engine& last, const int* tokens, int n);
  // One prompt call's chunks. Each stage takes them in order at its own pace: chunk c when the stage before has written
  // its rows and one of the two buffers after it is free. A worker a stage; the last stage runs on the caller's thread
  struct PipeRun {
    const int* tokens = nullptr;
    int n = 0, step = 0, more = 0, nch = 0;
    std::vector<int> ckpt;  // (the positions whose checkpoints are taken, ascending)
  };
  struct PipeCut {  // (between stage r and r + 1: chunk c's rows in rows[c & 1])
    std::vector<float> rows[2];
    int filled = 0, freed = 0;  // (chunks written, chunks read)
  };
  // waits until stage r may run chunk c; false: it runs no more (all done, cancelled or a stage failed)
  bool pipe_claim(int r, int c) {
    std::unique_lock<std::mutex> lk(pipe_mu_);
    pipe_cv_.wait(lk, [&] {
      return pipe_failed_ || c >= pipe_limit_ ||
             ((r == 0 || pipe_cuts_[r - 1].filled > c) && (r + 1 == stages() || c < pipe_cuts_[r].freed + 2));
    });
    if (pipe_failed_ || c >= pipe_limit_) return false;
    if (r == 0) pipe_begun_ = c + 1;
    return true;
  }
  const std::vector<float>& pipe_chunk(int r, int c) {
    const PipeRun& p = pipe_run_;
    Engine& e = *stages_[r];
    const bool end = r + 1 == stages();
    if (r == 0 && c == 1 && pp_pipe_fault_once("0"))
      throw std::runtime_error("forced stage 0 fault (ARC_PP_PIPE_FAULT_TEST=0)");
    if (r > 0 && !end && c == 1 && pp_pipe_fault_once("mid"))
      throw std::runtime_error("forced middle stage fault (ARC_PP_PIPE_FAULT_TEST=mid)");
    if (end && c == 0 && pp_pipe_fault_once("1"))
      throw std::runtime_error("forced last stage fault (ARC_PP_PIPE_FAULT_TEST=1)");
    const int c0 = c * p.step, T = std::min(p.step, p.n - c0);
    e.pp_chunked_ = true;
    e.pp_no_head_ = end && c + 1 < p.nch;
    e.pp_in_ = r ? pipe_cuts_[r - 1].rows[c & 1].data() : nullptr;
    e.pp_out_ = end ? nullptr : &pipe_cuts_[r].rows[c & 1];
    e.prompt_more = (p.n - c0 - T) + p.more;
    if (T > e.max_chunk && !p.ckpt.empty()) {  // (interior checkpoints: CkptGather or chunk-loop ckpt_take_local)
      for (int cp : p.ckpt)
        if (cp > e.pos && cp < e.pos + T) e.ck_want_.push_back(cp);
    }
    const std::vector<float>& l = e.forward(p.tokens + c0, T);
    if (std::binary_search(p.ckpt.begin(), p.ckpt.end(), e.pos)) {
      if (end && pp_pipe_fault_once("ckpt")) throw std::bad_alloc();
      e.ckpt_take_local();
    }
    return l;
  }
  void pipe_ran(int r, int c) {
    {
      std::lock_guard<std::mutex> lk(pipe_mu_);
      if (r > 0) pipe_cuts_[r - 1].freed = c + 1;
      if (r + 1 < stages()) pipe_cuts_[r].filled = c + 1;
    }
    pipe_cv_.notify_all();
  }
  void pipe_worker(int r) {
    zrt::cur = zrt::devs[gpu_of(r, stages())];
    for (uint64_t seen = 0;;) {
      {
        std::unique_lock<std::mutex> lk(pipe_mu_);
        pipe_cv_.wait(lk, [&] { return pipe_stop_ || pipe_gen_ != seen; });
        if (pipe_stop_) return;
        seen = pipe_gen_;
      }
      std::exception_ptr err;
      try {
        for (int c = 0; pipe_claim(r, c); ++c) pipe_chunk(r, c), pipe_ran(r, c);
      } catch (...) {
        err = std::current_exception();
      }
      {
        std::lock_guard<std::mutex> lk(pipe_mu_);
        if (err) {
          pipe_failed_ = true;
          if (!pipe_err_) pipe_err_ = err, pipe_err_r_ = r;
        }
        --pipe_busy_;
      }
      pipe_cv_.notify_all();
    }
  }
  // every worker is through with the call (failed: they start no further chunk)
  void pipe_wait(bool failed) {
    std::unique_lock<std::mutex> lk(pipe_mu_);
    if (failed) pipe_failed_ = true, pipe_cv_.notify_all();
    pipe_cv_.wait(lk, [&] { return pipe_busy_ == 0; });
  }
  void pipe_join() {
    {
      std::lock_guard<std::mutex> lk(pipe_mu_);
      pipe_stop_ = true;
    }
    pipe_cv_.notify_all();
    for (std::thread& t : pipe_threads_) t.join();
    pipe_threads_.clear();
  }
  const std::vector<float>* forward_pipelined(const int* tokens, int n, bool served) {
    const int step_planned = std::exchange(pipe_call_step_, 0);
    if (served && broken_) throw std::runtime_error("a GPU's stage failed earlier: restart (or load the model again)");
    struct NoLend {  // (the stages all run: no GPU is free to help another)
      Engine::Lend* h;
      explicit NoLend(Engine::Lend* x) : h(x) { if (h) h->prompt = true; }
      ~NoLend() { if (h) h->prompt = false; }
    } no_lend(lend_.get());
    const int S = stages();
    Engine& last = *stages_.back();
    const int pos0 = last.pos;
    for (int r = 0; r < S; ++r) {
      if (stages_[r]->pos != pos0) throw std::runtime_error("layer-split stages out of step");
      if (stages_[r]->pos + n > stages_[r]->ctx) throw std::runtime_error("context overflow");
    }
    const int step = step_planned > 0 ? step_planned : pipe_step();
    size_t floats = 0;
    bool alloc_ok = true;
    try {
      if (pp_pipe_fault_once("oom")) throw std::bad_alloc();
      for (int r = 0; r + 1 < S; ++r) {
        const size_t cap = (size_t)step * stages_[r]->pp_w_out();
        floats += 2 * cap;
        for (std::vector<float>& b : pipe_cuts_[r].rows)
          if (b.capacity() < cap) b.reserve(cap);
      }
    } catch (const std::bad_alloc&) {
      alloc_ok = false;
    }
    if (!alloc_ok) {
      for (PipeCut& k : pipe_cuts_)
        for (std::vector<float>& b : k.rows) std::vector<float>().swap(b);
      LOG_WRN("inferzero: ARC_PP_PIPE=1: could not allocate the pipeline's buffers (%.1f MiB so far), running "
              "serially\n", (double)floats * sizeof(float) / 1048576.0);
      return nullptr;
    }
    PpEngine* const front = last.pp_front_;
    last.pp_front_ = nullptr;
    std::vector<std::function<bool()>> saved_cancel(S);
    for (int r = 0; r < S; ++r) saved_cancel[r] = std::move(stages_[r]->cancel), stages_[r]->cancel = nullptr;
    zrt::Dev* const saved = zrt::cur;
    struct Restore {
      PpEngine& p;
      PpEngine* front;
      std::vector<std::function<bool()>> cancels;
      zrt::Dev* dev;
      ~Restore() {
        for (int r = 0; r < p.stages(); ++r) {
          Engine& e = *p.stages_[r];
          e.pp_chunked_ = false;
          e.pp_no_head_ = false;
          e.ck_want_.clear();
          e.cancel = std::move(cancels[r]);
        }
        p.stages_.back()->pp_front_ = front;
        zrt::cur = dev;
      }
    } restore{*this, front, std::move(saved_cancel), saved};
    const int outer_more = std::exchange(last.prompt_more, 0);
    std::vector<int> ck_want = std::move(last.ck_want_);
    for (int r = 0; r < S; ++r) {
      Engine& e = *stages_[r];
      const Seg& g = sched_[r];
      e.ck_want_.clear();
      e.pp_seg_lo_ = g.lo, e.pp_seg_hi_ = g.hi, e.pp_seg_first_ = g.first, e.pp_seg_final_ = g.final;
      if (r == 0) e.pp_in_ = nullptr;
      if (r + 1 == S) e.pp_out_ = nullptr;
      e.rope_shift = last.rope_shift;
      e.profile = last.profile;
    }
    const int nch = (n + step - 1) / step;
    const auto fail_out = [&](bool ran) {
      if (!served) {
        try {
          reset();
        } catch (const std::exception& ex_) {
          LOG_WRN("inferzero: resetting the layer split after a failed pass failed: %s\n", ex_.what());
        } catch (...) {
          LOG_WRN("inferzero: resetting the layer split after a failed pass failed\n");
        }
      } else {
        bool out_of_step = ran;
        for (int r = 0; r < S; ++r) out_of_step = out_of_step || stages_[r]->pos != pos0;
        if (out_of_step) {
          broken_ = true;
          LOG_ERR("multi-GPU: pipelined prompt failed with stages out of step: restart the server\n");
        }
      }
    };
    {
      std::lock_guard<std::mutex> lk(pipe_mu_);
      pipe_run_ = {tokens, n, step, outer_more, nch, std::move(ck_want)};
      for (PipeCut& k : pipe_cuts_) k.filled = k.freed = 0;
      pipe_limit_ = nch, pipe_begun_ = 0, pipe_busy_ = S - 1;
      pipe_failed_ = false, pipe_err_ = nullptr, pipe_err_r_ = -1;
      ++pipe_gen_;
    }
    pipe_cv_.notify_all();
    zrt::cur = zrt::devs[gpu_of(S - 1, S)];
    const std::vector<float>* last_logits = nullptr;
    const auto& last_cancel = restore.cancels[S - 1];
    bool cancelled = false;
    try {
      for (int c = 0;; ++c) {
        // (a cancel: the chunks the first stage has begun go through every stage, so all stop at the same place)
        if (c > 0 && c < nch && !cancelled && last_cancel && last_cancel()) {
          std::lock_guard<std::mutex> lk(pipe_mu_);
          pipe_limit_ = std::min(pipe_limit_, pipe_begun_);
          cancelled = pipe_limit_ < nch;
        }
        if (cancelled) pipe_cv_.notify_all();
        if (!pipe_claim(S - 1, c)) break;
        last_logits = &pipe_chunk(S - 1, c);
        pipe_ran(S - 1, c);
        if (last.progress) last.progress(std::min(n, (c + 1) * step), n);
      }
    } catch (...) {
      pipe_wait(true);
      fail_out(true);
      throw;
    }
    pipe_wait(false);
    if (pipe_err_) {
      const std::exception_ptr err = std::exchange(pipe_err_, nullptr);
      fail_out(pipe_err_r_ > 0 || pipe_begun_ > 1);
      std::rethrow_exception(err);
    }
    if (cancelled) {
      for (int r = 0; r < S; ++r) stages_[r]->ckpt_drop_after_local(pos0);
      throw Engine::Cancelled();
    }
    return last_logits;
  }
  int n_ = 1;  // (the split's stage count as given: fit_warnings reads it)
  std::vector<std::unique_ptr<Engine>> stages_;
  std::vector<Seg> sched_;  // (a call's segments in order: one a stage, but Inkling 2's)
  std::vector<std::vector<float>> rows_;  // (segment k's output rows, segment k + 1's input)
  std::unique_ptr<Engine::Lend> lend_;  // (ARC_HYBRID=1, zero/mgpu/engine_lend.h)
  std::unique_ptr<Engine::ExpertSplit> xs_;  // (ARC_EXPERT_SPLIT=1, zero/mgpu/engine_lend_experts.h)
  std::vector<PipeCut> pipe_cuts_;  // (stages() - 1 of them; all below but the rows under pipe_mu_)
  std::vector<std::thread> pipe_threads_;
  std::mutex pipe_mu_;
  std::condition_variable pipe_cv_;
  PipeRun pipe_run_;  // (written while no worker runs)
  std::exception_ptr pipe_err_;
  int pipe_err_r_ = -1;
  uint64_t pipe_gen_ = 0;                            // (a new call)
  int pipe_limit_ = 0, pipe_begun_ = 0, pipe_busy_ = 0;  // (chunks to run, begun by stage 0; workers still in the call)
  bool pipe_failed_ = false, pipe_stop_ = false, pipe_enabled_ = false, pipe_jit_ = false;
  mutable int pipe_call_step_ = 0;  // (step fixed by pp_pipe_seg_for for the call about to run)
  // segment k's stage, its visits and rows set for the call
  Engine& seg_on(int k) {
    const Seg& g = sched_[k];
    Engine& e = *stages_[g.r];
    e.pp_seg_lo_ = g.lo, e.pp_seg_hi_ = g.hi, e.pp_seg_first_ = g.first, e.pp_seg_final_ = g.final;
    e.pp_in_ = k ? rows_[k - 1].data() : nullptr;
    e.pp_out_ = k + 1 < (int)sched_.size() ? &rows_[k] : nullptr;
    return e;
  }
  bool broken_ = false;
  bool mtp_on_ = false;
  std::function<bool()> cancel_saved_;  // (the last stage's cancel, off during a mirrored call)
};

// (one GPU's cache a call, so a step stays ~32 MiB on a split too; a GPU that has none of its own, or a split model
//  that broke, has nothing to fill)
inline bool Engine::tier_idle_step() {
  auto one = [](Engine& e) { return e.xc_ && e.xc_->tier_idle_step(); };
  if (tp_front_) {
    if (tp_front_->broken()) return false;
    for (int r = 0; r < tp_front_->gpus(); ++r)
      if (one(tp_front_->shard(r))) return true;
    return false;
  }
  if (pp_front_) {
    if (pp_front_->broken()) return false;
    for (int r = 0; r < pp_front_->stages(); ++r)
      if (one(pp_front_->stage(r))) return true;
    return false;
  }
  return one(*this);
}
inline size_t Engine::warm_reads(bool zeros, std::string& why) {
  size_t n = 0;
  auto one = [&](Engine& e) {
    std::string w;
    const size_t k = e.xc_ ? e.xc_->zero_failed_reads(zeros, w) : 0;
    if (k && !n) why = w;
    n += k;
  };
  if (tp_front_)
    for (int r = 0; r < tp_front_->gpus(); ++r) one(tp_front_->shard(r));
  else if (pp_front_)
    for (int r = 0; r < pp_front_->stages(); ++r) one(pp_front_->stage(r));
  else
    one(*this);
  return n;
}

// The mirror's layer-split half (TpMirror::start / finish, zero/mgpu/engine_tp.h): the call on stages 0 .. S-2 in
// turn on this thread, each on its GPU with the rows of the one before, then the last stage's own call reads the
// rows of the stage before it. A cancel stops between the server's calls only (a call is at most a chunk of the
// prompt): one stopped inside a call would leave the earlier stages ahead. A stage failing before any other ran the
// call leaves all in step (a context overflow, a bad slot: the first stage says it); after one did, the split is
// broken until it is loaded again.
// rows: a call that passes rows on (forward, forward_embd, verify, forward_batch), run by the schedule's segments
// (Inkling 2: a stage may run several); every other call once a stage
inline void pp_mirror_start(Engine& last, const std::function<void(Engine&)>& f, bool rows) {
  PpEngine& p = *last.pp_front_;
  if (p.broken_) throw std::runtime_error("a GPU's stage failed earlier: restart (or load the model again)");
  const int S = p.stages(), K = rows ? (int)p.sched_.size() : S;
  zrt::Dev* const saved = zrt::cur;
  struct Back { zrt::Dev* s; ~Back() { zrt::cur = s; } } back{saved};
  // (the last stage's cancel off first: it may run an earlier segment too, Inkling's cut inside the loop core)
  p.cancel_saved_ = std::move(last.cancel);
  last.cancel = nullptr;
  struct CancelBack {  // (back on a throw here; pp_mirror_finish puts it back otherwise)
    PpEngine& p;
    Engine& e;
    bool done = false;
    ~CancelBack() { if (!done) e.cancel = std::move(p.cancel_saved_), p.cancel_saved_ = nullptr; }
  } cancel_back{p, last};
  for (int k = 0; k + 1 < K; ++k) {
    const int r = rows ? p.sched_[k].r : k;
    zrt::cur = zrt::devs[PpEngine::gpu_of(r, S)];
    Engine& s = rows ? p.seg_on(k) : *p.stages_[r];
    s.rope_shift = last.rope_shift;  // (the fields the server sets on its engine before a call)
    s.prompt_more = last.prompt_more;
    s.dfl_later = last.dfl_later;
    s.profile = last.profile;
    s.cancel = nullptr;
    if (rows) s.dfl_hand_in();  // (DFlash2: the accumulator's rows of the stage before)
    try {
      f(s);
    } catch (const std::exception& e) {
      if (k > 0) {  // (a segment before ran the call)
        p.broken_ = true;
        zlog::eprintf("multi-GPU: GPU %d (layers from %d): %s\n", PpEngine::gpu_of(r, S), s.opt.pp_begin, e.what());
      }
      throw;
    } catch (...) {
      if (k > 0) p.broken_ = true;
      throw;
    }
    if (rows) s.dfl_hand_out(*p.stages_[p.sched_[k + 1].r]);  // (on this stage's GPU, still current)
  }
  if (rows) {
    Engine& e = p.seg_on(K - 1);
    zrt::cur = zrt::devs[PpEngine::gpu_of(p.sched_[K - 1].r, S)];
    e.dfl_hand_in();
  }  // (the last segment: the last stage's, its rows from the one before)
  cancel_back.done = true;
}
inline bool Engine::ckpt_everywhere(int i) const {
  if (i < 0 || i >= (int)ckpts_.size()) return false;
  const auto same = [&](const Engine& e) { return i < (int)e.ckpts_.size() && e.ckpts_[i].pos == ckpts_[i].pos; };
  bool ok = true;
  if (tp_front_)
    for (int r = 1; r < tp_front_->gpus(); ++r) ok = ok && same(tp_front_->shard(r));
  if (pp_front_)
    for (int r = 0; r < pp_front_->stages(); ++r) ok = ok && same(pp_front_->stage(r));
  if (!ok) LOG_WRN("prompt checkpoint at token %d: not on every GPU, not used\n", ckpts_[i].pos);
  return ok;
}
inline void pp_mirror_finish(Engine& last, bool threw) {
  PpEngine& p = *last.pp_front_;
  last.cancel = std::move(p.cancel_saved_);
  p.cancel_saved_ = nullptr;
  if (threw) {
    p.broken_ = true;  // (the earlier stages ran the whole call)
    zlog::eprintf("multi-GPU: the last stage (GPU 0) failed after the others ran the call: restart the server\n");
  }
}
inline bool pp_pipe_wanted(const Engine& last, const int* tokens, int n) {
  if (!last.pp_front_) return false;
  const bool ok = last.pp_front_->pipe_ok() && last.pp_front_->pipe_prompt_ok(n) &&
                  last.pp_pipe_input_ok(tokens, n);
  if (!ok) last.pp_front_->pipe_clear_step();
  return ok;
}
inline const std::vector<float>* pp_forward_served(Engine& last, const int* tokens, int n) {
  return last.pp_front_->forward_pipelined(tokens, n, true);
}
inline size_t pp_pipe_seg_for(const Engine& last) {
  if (!last.pp_front_ || !last.pp_front_->pipe_ok()) return 0;
  const size_t step = (size_t)std::max(1, last.pp_front_->pipe_plan_step());
  // (several slots: a request that arrives waits for the call's end; partial expert cache uses large segments, so
  //  two pieces keep overlap without multi-minute waits, #319)
  // (ARC_PP_PIPE_SEG=n: calls of n pieces, 8 unset, where every expert is cached; more keep the GPUs busier between
  //  two calls, and a request that arrives meanwhile waits longer)
  static const int seg = getenv("ARC_PP_PIPE_SEG") ? std::clamp(atoi(getenv("ARC_PP_PIPE_SEG")), 2, 64) : 8;
  if (last.opt.slots > 1) return (size_t)(last.pp_front_->pipe_partial_cache() ? 2 : seg) * step;
  return std::max<size_t>(4 * step, ((size_t)std::max(0, last.ctx) + step - 1) / step * step);
}
