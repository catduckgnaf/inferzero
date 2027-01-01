// serverz --plan-for: what the automatic setup would load on GPUs of other memory sizes (docs/plan-for.md). For
// each size, the server's own load as far as its plan: --ctx auto's choice (the same split, drafter, chunk and encoder
// rules as a start with --ctx auto), then one more dry load with the options chosen, whose expert cache is planned too
// (Engine::plan_expert_cache: the load's own steps on a cache that is only planned). Nothing is allocated on the GPU,
// launched or built: the GPU's kind and memory and the RAM are the planned ones (zrt::PlanAs, the device's global_mem,
// plat::ram_planned), read where the engine reads its own. A Windows build plans Windows, a Linux build Linux.
// Included after server_load.h (load_model calls plan::report for a ServeOpts with plan_only).
#pragma once
#include "../zero/xtrace_replay.h"

namespace plan {

// the GPU kinds a plan can take (--kind): a PCI device ID of each, integrated or not, 8-lane sub-groups, XMX, 2D block
// loads (as ClRt::init reads them from the driver), and a name for the lines
struct Kind {
  const char* key;
  uint32_t id;
  bool integrated, sg8, xmx, block2d;
  const char* name;
};
static const Kind kKinds[] = {
    {"b70", 0xE223, false, false, true, true, "Arc Pro B70"},
    {"b60", 0xE211, false, false, true, true, "Arc Pro B60"},
    {"b580", 0xE20B, false, false, true, true, "Arc B580"},
    {"a770", 0x56A0, false, true, true, false, "Arc A770"},
    {"140t", 0x7D51, true, true, true, false, "Arc 140T (Arrow Lake H)"},
    {"140v", 0x64A0, true, false, true, true, "Arc 140V (Lunar Lake)"},
    {"b390", 0xB080, true, false, true, true, "Arc B390 (Panther Lake)"},
    {"xe-lpg", 0x7D55, true, true, false, false, "Arc (Meteor Lake, Xe-LPG)"},
};

// the options of a plan (serverz's command line: --plan-for, --kind, --ram, --plan-ram, --trace)
struct Opts {
  std::vector<double> sizes;  // (GiB: a discrete card's memory; an iGPU's: the system RAM)
  std::string kind, trace;
  double ram_gb = 0;  // (a discrete card's system RAM; 0: this machine's)
  double map_gb = 0;  // (--plan-ram: the RAM Windows lets the cards map, GiB; 0: half the planned RAM)
  bool ctx_given = false;  // (--ctx N given: that context planned, not --ctx auto)
  // --plan-gpus "0;1;1,0:layer": the choices, each its cards by number (--list-gpus), the main one first, a split over
  // two or more by tensors, or by layers with ":layer"; --gpu-list FILE: the cards from a saved --list-gpus --json;
  // --plan-whole: the cards' whole memory, not what is free of it now (a start that replaces the running server)
  std::string choices, list;
  bool whole = false;
};

// one choice's line for the launchers' list
struct Line {
  bool whole = false;  // (against the cards' whole memory, not what is free now)
  const char* where = "no";  // (gpu: all on the GPU; ram, ssd: a part there; no: it does not run, reason)
  uint64_t ram = 0;          // (bytes of the model outside the GPUs' memory, for ram)
  int ctx = 0, chunk = 0;
  std::vector<uint64_t> cards;  // (what the start takes of each card's memory, GPU 0 first; --plan-gpus)
  std::string reason;
};

// "8,12,16" -> GiB
static std::vector<double> parse_sizes(const std::string& v) {
  std::vector<double> out;
  size_t a = 0;
  while (a <= v.size()) {
    const size_t b = std::min(v.find(',', a), v.size());
    const std::string t = v.substr(a, b - a);
    char* end = nullptr;
    const double g = strtod(t.c_str(), &end);
    if (t.empty() || !end || *end || !(g >= 1 && g <= 4096))
      throw std::runtime_error("--plan-for: expected sizes in GiB from 1 to 4096, e.g. 8,12,16,24 (got \"" + v + "\")");
    out.push_back(g);
    a = b + 1;
  }
  return out;
}

// the trace's replay through one size's pools (zero/xtrace_replay.h, as bench/xtrace_sim): the engine's LRU in each
// pool, its RAM tier beside it (the complement with eviction and the prompt's scan rule, the defaults, or the old tier)
// (draft: the planned run drafts with the MTP head, the cache's last layer; without it the head's calls in a trace
//  recorded with drafting are left out, as the run would not make them)
static void replay(const std::string& path, const Engine::PlanReport& R, bool draft) {
  static xtrace::Hdr th;
  static std::vector<xtrace::Call> calls;
  static std::string read_path;
  if (read_path != path) {
    th = {}, calls.clear();
    if (!xtrace::read_trace(path.c_str(), th, calls)) {
      printf("  trace: %s cannot be read as an expert trace (ARC_XTRACE)\n", path.c_str());
      return;
    }
    read_path = path;
  }
  if (th.NL != (int)R.lrec.size() || th.NE != R.nloc || th.pool_of.size() != R.pools.pool_of.size()) {
    printf("  trace: recorded on another model (%d layers x %d experts, this one %zu x %d)\n", th.NL, th.NE,
           R.lrec.size(), R.nloc);
    return;
  }
  xtrace::Hdr h;
  h.NL = th.NL, h.NE = th.NE, h.pool_of = R.pools.pool_of;
  // (the cache at the trace's start: its recorded keys put in this plan's pools as the load restores a saved state,
  //  XCache::warm_keys, whatever pools the trace's run had)
  std::vector<std::vector<int>> want;
  for (const xtrace::Pool& q : th.pools) want.push_back(q.keys);
  for (size_t p = 0; p < R.pools.n.size(); ++p)
    h.pools.push_back(
        {R.pools.n[p], XCache::warm_keys(p, R.pools.n[p], want, R.pools.pool_of, th.NL, th.NE, 0, th.NE)});
  xtrace::Tier t;
  int64_t moe_layers = 0;
  for (uint64_t r : R.lrec) moe_layers += r ? 1 : 0;
  const double mean_rec = moe_layers && R.nloc ? (double)R.all / ((double)moe_layers * R.nloc) : 0;
  t.cap = R.ram_tier && mean_rec > 0 ? (size_t)((double)R.ram_tier / mean_rec) : 0;
  t.comp = R.complement, t.evict = R.complement, t.scan = R.complement && R.tier_scan;
  t.late = &xtrace::g_late;
  xtrace::g_tier = &t;
  const xtrace::Make make = [&](int n, const std::vector<int>& keys) -> xtrace::Policy* {
    return t.cap ? (xtrace::Policy*)new xtrace::LruT(n, keys, &t) : (xtrace::Policy*)new xtrace::Lru(n, keys);
  };
  std::vector<xtrace::Call> run_calls;
  int64_t left_out = 0;
  for (const xtrace::Call& c : calls) {
    if (!c.run_start && (!R.lrec[c.l] || (c.l == th.NL - 1 && !draft))) {
      ++left_out;
      continue;
    }
    run_calls.push_back(c);
  }
  int64_t gen_miss = 0, prompt_read = 0;
  xtrace::run(h, run_calls, make, nullptr, gen_miss, prompt_read);
  xtrace::g_tier = nullptr;
  int64_t gen_keys = 0, tokens = 0;
  int first = -1;
  for (const xtrace::Call& c : run_calls) {
    if (c.run_start || c.prompt) continue;
    gen_keys += (int64_t)c.ids.size();
    if (first < 0) first = c.l;
    tokens += c.l == first;
  }
  if (!tokens) {
    printf("  trace: no generated tokens in it\n");
    return;
  }
  const int64_t gen_ssd = t.cap ? t.ssd - t.ssd_prompt : gen_miss, gen_ram = gen_miss - gen_ssd;
  const int64_t prompt_ssd = t.cap ? t.ssd_prompt : prompt_read;
  printf("  trace (%lld tokens generated): %.1f %% of the experts from the GPU's cache; a token reads %.2f from RAM, "
         "%.2f from the SSD; the prompt %lld from the SSD\n",
         (long long)tokens, gen_keys ? 100.0 * (gen_keys - gen_miss) / gen_keys : 100.0, (double)gen_ram / tokens,
         (double)gen_ssd / tokens, (long long)prompt_ssd);
  if (left_out)
    printf("  trace: %lld calls of layers this run does not run left out (the MTP head without drafting)\n",
           (long long)left_out);
}

// one size's report, from the options load_model chose (eo, after --ctx auto): one more dry load with the plan on
static void report(const std::string& model, const EngineOptions& eo, const ServeOpts& so) {
  const double G = 1073741824.0;
  EngineOptions pe = eo;
  pe.dry = true, pe.plan = true;
  if (so.gpus > 1) pe.tp_size = so.gpus, pe.tp_rank = 0;  // (a tensor split: GPU 0's shard, as --ctx auto's probe)
  Engine p(model, pe);
  const Engine::PlanReport& R = p.plan_;
  const bool mtp_head = pe.mtp && pe.mtp_block && pe.dflash.empty();
  // (the shared attention's rings, Muse Glimmer: a sliding layer's rows, its window and a chunk)
  const std::string rings = p.att_rings() ? " (rings of " + std::to_string(p.att_ring_rows()) + " rows)" : "";
  printf("  context %d tokens%s, prompt chunks of %d tokens%s, drafting %s%s\n", p.ctx,
         so.ctx_auto ? " (--ctx auto)" : "", p.max_chunk, rings.c_str(),
         !pe.mtp ? "off" : mtp_head ? "with the MTP head" : "with DFlash",
         so.gpus > 1 ? ", GPU 0's share of a tensor split" : "");
  // (the GPU's memory as the load counts it: before the cache (the dry load's own estimate of the cache is not counted
  //  in R.before), the cache, and what the cache's size keeps beside it: expert_cache_want)
  const uint64_t kv = p.ctx_bytes(p.ctx), before = R.experts ? R.before : p.gpu_bytes;
  const uint64_t snaps = (uint64_t)p.snapshot_bytes() * (uint64_t)std::max(eo.slots, 1);
  const uint64_t stage = R.experts && zrt::plan_as.integrated ? R.stage : 0;
  const uint64_t host_side = R.experts ? (uint64_t)(0.1 * G) : 0;
  const uint64_t all = before + (R.experts ? R.cache : 0) + snaps + stage + host_side + eo.stream_reserve +
                       (uint64_t)Engine::driver_slack();
  char ex[96] = "";
  if (R.experts)
    snprintf(ex, sizeof ex, ", the experts' cache %.2f%s", (R.cache + stage) / G, stage ? " (staging in it)" : "");
  printf("  GPU memory %.2f of %.2f GiB: the model and its buffers %.2f, the context's cache %.2f%s, snapshots %.2f, "
         "the encoders' reserve %.2f, the driver %.2f GiB\n",
         all / G, p.device_mem() / G, (before - std::min(before, (uint64_t)kv)) / G, kv / G, ex, snaps / G,
         eo.stream_reserve / G, Engine::driver_slack() / G);
  if (all > p.device_mem())  // (as the load's own memory line would show it, "left" below 0)
    printf("  warning: %.2f GiB over the GPU's memory\n", (all - p.device_mem()) / G);
  // (the one choice a launcher makes from the GPU's memory: scripts/best-setups.tsv's notfit-nomtp, the Windows
  //  launcher's drafting off where --list-models' plan keeps weights in host memory; Linux's leaves the row out)
  if (p.host_weight_bytes() > 0)
    printf("  weights kept in RAM: %.2f GiB (read by the GPU from there); the Windows launcher turns drafting off here "
           "(scripts/best-setups.tsv, notfit-nomtp)\n",
           p.host_weight_bytes() / G);
  if (!R.experts) return;
  printf("  expert cache %.2f GiB: %.0f %% of %.2f GiB of experts, %d slots", R.cache / G,
         R.all ? 100.0 * R.cache / R.all : 100.0, R.all / G, R.pools.slots);
  for (size_t q = 0; q < R.pools.n.size(); ++q)
    printf("%s %.2f MB x %d (%d layers, %.0f a layer)", q ? ";" : ":", R.pools.rec[q] / 1e6, R.pools.n[q],
           R.pools.layers[q], R.pools.layers[q] ? (double)R.pools.n[q] / R.pools.layers[q] : 0.0);
  printf("\n");
  int empty = 0;  // (a MoE layer whose pool has fewer slots than one token's experts need: never, the floor)
  for (size_t q = 0; q < R.pools.n.size(); ++q) empty += R.pools.layers[q] > 0 && R.pools.n[q] < R.nloc ? 1 : 0;
  if (empty) printf("  warning: %d pool(s) with fewer slots than one layer's experts\n", empty);
  printf("  RAM tier %.2f GiB%s%s; staging %.0f MiB %s\n", R.ram_tier / G,
         !R.ram_tier ? "" : R.complement ? " (the experts the GPU's cache does not hold)" : " (the experts read first)",
         R.ram_note.c_str(), R.stage / 1048576.0, zrt::plan_as.integrated ? "(the GPU's memory is the RAM)" : "in RAM");
  if (!so.plan_trace.empty()) {
    if (so.gpus > 1) printf("  trace: not replayed for a split model (each GPU caches its own experts)\n");
    else replay(so.plan_trace, R, pe.mtp && pe.mtp_block);
  }
}

// the chosen options' plan as a Line: one dry load for one card or a tensor split's GPU 0, one for each stage of a
// layer split
static void measure(const std::string& model, const EngineOptions& eo, const ServeOpts& so,
                    const std::vector<double>& stage_host_gb) {
  const double G = 1073741824.0;
  Line& l = *line;
  uint64_t experts = 0, held = 0, cached = 0, host = 0;
  l.cards.assign(std::max(1, so.gpus), 0);
  // (gpu: whose stage; -1: every card alike. Returns the RAM it keeps: its tier and the prompt checkpoints')
  auto add = [&](const EngineOptions& o, int copies, int gpu) -> uint64_t {
    EngineOptions pe = o;
    pe.dry = true, pe.plan = true;
    if (copies > 1) pe.tp_size = copies, pe.tp_rank = 0;
    Engine p(model, pe);
    const Engine::PlanReport& R = p.plan_;
    l.ctx = l.ctx ? std::min(l.ctx, p.ctx) : p.ctx;
    l.chunk = l.chunk ? std::min(l.chunk, p.max_chunk) : p.max_chunk;
    host += (uint64_t)p.host_weight_bytes() * copies;
    const uint64_t cache = R.experts ? std::min<uint64_t>(R.cache, R.all) : 0;
    if (R.experts) {
      experts += R.all * copies, cached += cache * copies;
      held += std::min<uint64_t>(cache + R.ram_tier, R.all) * copies;
    }
    for (int i = 0; i < (int)l.cards.size(); ++i)
      if (gpu < 0 || gpu == i) l.cards[i] = R.experts ? R.before + cache : p.gpu_bytes;
    // (as report counts it; a context given by hand, or a split's floor of 4,096, can be past the memory)
    const double all = (double)(R.experts ? R.before + cache : p.gpu_bytes) +
                       (double)p.snapshot_bytes() * std::max(eo.slots, 1) + (double)pe.stream_reserve +
                       (double)Engine::driver_slack();
    if (all > 1.02 * (double)p.device_mem() && l.reason.empty()) {
      char b[96];
      snprintf(b, sizeof b, "%.1f GB more than %s has%s", (all - (double)p.device_mem()) / G,
               so.gpus > 1 ? "a card" : "the card", l.whole ? "" : " free");
      l.reason = b;
    }
    return R.experts ? R.ram_tier + p.ckpt_reserve() : 0;
  };
  if (so.gpus > 1 && so.split_layer) {
    EngineOptions xo = eo;
    PpEngine::expert_split(model, xo, so.gpus);  // (ARC_EXPERT_SPLIT=1: as the load decides it)
    const std::vector<int> c = PpEngine::cut(model, so.gpus, so.shares, xo);
    // (one RAM budget for all the stages, offered by their layers, as PpEngine's load does)
    const bool auto_ram = eo.expert_ram_gb < 0 && !getenv("ARC_XRAM_GB");
    const PpEngine::RamBudget rb = PpEngine::ram_budget(so.gpus, eo, stage_host_gb, false);
    uint64_t rem = rb.total;
    for (int r = 0; r < so.gpus; ++r) {
      zrt::plan_card(PpEngine::gpu_of(r, so.gpus));
      EngineOptions o = PpEngine::stage_options(xo, c, r);
      if (r + 1 < so.gpus) o.stream_reserve = 0;  // (the encoders are on the last stage, GPU 0)
      if (r < (int)stage_host_gb.size() && stage_host_gb[r] >= 0) o.host_weights_gb = stage_host_gb[r];
      if (auto_ram && !zrt::integrated()) {
        o.expert_ram_gb = xram::pp_stage_offer(rem, c[r + 1] - c[r], c[so.gpus] - c[r], rb.stage_cap) / G;
        o.expert_ram_auto = true;
      }
      rem = xram::pp_stage_remaining(rem, add(o, 1, PpEngine::gpu_of(r, so.gpus)));
    }
    zrt::plan_card(0);
  } else {
    add(eo, std::max(1, so.gpus), -1);
  }
  if (!l.reason.empty()) return;
  l.ram = host + (experts - cached);
  l.where = held < experts - experts / 200 ? "ssd" : l.ram > (experts + (1ull << 30)) / 100 ? "ram" : "gpu";
}

// a card of --list-gpus as the plan's GPU: its sub-groups and extensions by the ranges of its device ID
static zrt::PlanAs as_card(const gpulist::Gpu& g, bool whole, uint64_t map) {
  const uint32_t id = g.id;
  const char* key = (id >= 0x5690 && id <= 0x56FF) || (id >= 0x4F80 && id <= 0x4F8F) ? "a770"
                    : id >= 0xE200 && id <= 0xE2FF                                   ? "b580"
                    : id == 0x7D51 || id == 0x7DD1                                   ? "140t"
                    : id >= 0x6400 && id <= 0x64FF                                   ? "140v"
                    : id >= 0xB080 && id <= 0xB0BF                                   ? "b390"
                                                                                     : "xe-lpg";
  zrt::PlanAs a;
  for (const Kind& k : kKinds)
    if (!strcmp(k.key, key)) a.sg8 = k.sg8, a.xmx = k.xmx, a.block2d = k.block2d;
  a.on = true, a.pci_id = id, a.integrated = g.integrated, a.name = g.name;
  a.mem = whole || !g.free || g.integrated ? g.total : g.free;
  a.map = g.integrated ? 0 : map;
  return a;
}

// --plan-gpus: a JSON object, a choice's text -> its line. Always ends with the lines it has and code 0
static int run_gpus(const std::string& model, const std::string& alias, ServeOpts so, const Opts& o) {
  if (model.empty() || model == "none") throw std::runtime_error("--plan-gpus: a model is needed, -m FILE");
  if (!o.ctx_given) so.ctx_auto = true;
  so.plan_only = true;
  const gpulist::List list = o.list.empty() ? gpulist::read() : gpulist::from_file(o.list);
  if (list.gpus.empty()) throw std::runtime_error("--plan-gpus: " + list.error);
  ClRt rt;
  if (!rt.init(false)) throw std::runtime_error("--plan-gpus: no GPU runtime");
  const uint64_t real_mem = zrt::D().global_mem, ram = plat::ram_total();
  const uint64_t calm = ram - std::min<uint64_t>(4ull << 30, ram / 4);
  // (read before the plan's RAM is set: from then on ram_available() gives the plan's)
  const uint64_t avail = o.whole ? calm : std::min(calm, plat::ram_available());
  plat::ram_planned().total = ram, plat::ram_planned().avail = avail;
  // (whole: the cards' whole memory and a calm machine's RAM, not what is free now)
  auto plan_one = [&](const std::string& text, bool whole) {
    Line l;
    line = &l, l.whole = whole;
    plat::ram_planned().avail = whole ? calm : avail;
    try {
      const size_t colon = text.find(':');
      ServeOpts s = so;
      s.split_layer = colon != std::string::npos && text.substr(colon + 1) == "layer";
      std::vector<const gpulist::Gpu*> cards;
      std::stringstream cs(text.substr(0, colon));
      for (std::string n; std::getline(cs, n, ',');) {
        const gpulist::Gpu* found = nullptr;
        for (const gpulist::Gpu& g : list.gpus)
          if (std::to_string(g.number) == n) found = &g;
        if (!found) throw std::runtime_error("no GPU " + n + " here");
        cards.push_back(found);
      }
      if (cards.empty()) throw std::runtime_error("no GPU named");
      s.gpus = (int)cards.size();
      if (s.gpus == 1) s.split_layer = false;
      for (const gpulist::Gpu* g : cards)  // (ClRt::open_devices: its shards share GPU 0's driver and die)
        if (!s.split_layer && (g->driver != cards[0]->driver || !gemm::same_tp_die(g->id, cards[0]->id)))
          throw std::runtime_error("a tensor split needs cards with the same chip");
      zrt::plan_cards.clear();
      bool measured = true;  // (every card's free memory from Sysman: what PpEngine::auto_shares cuts the layers by)
      for (const gpulist::Gpu* g : cards) {
        zrt::plan_cards.push_back(as_card(*g, whole, o.map_gb > 0 ? (uint64_t)(o.map_gb * 1073741824.0) : ram / 2));
        measured = measured && g->sysman;
      }
      if (s.split_layer && s.shares.empty() && measured)
        for (const zrt::PlanAs& a : zrt::plan_cards) s.shares.push_back(std::max(0.1, a.mem / 1073741824.0));
      // (a tensor split gives every card the same share: planned as the card with the least memory)
      if (s.gpus > 1 && !s.split_layer)
        for (const zrt::PlanAs& a : zrt::plan_cards)
          if (a.mem < zrt::plan_cards[0].mem) zrt::plan_cards[0].mem = a.mem;
      zrt::plan_card(0);
      load_model(model, alias, s);
    } catch (const std::exception& e) {
      std::string w = e.what();
      if (w.rfind("--split layer: ", 0) == 0) w.erase(0, 15);  // (said of the option: the list has no option names)
      l.reason = w.substr(0, w.find(':'));
    }
    line = nullptr;
    return l;
  };
  Json out = Json::object();
  std::stringstream ss(o.choices);
  for (std::string text; std::getline(ss, text, ';');) {
    if (text.empty()) continue;
    Line l = plan_one(text, o.whole);
    // ("no" for the memory in use now only: a start can work once the other program lets go of it; else the reason
    //  that stays, against the card's whole memory)
    bool busy = false;
    if (!o.whole && !strcmp(l.where, "no")) {
      const Line w = plan_one(text, true);
      busy = strcmp(w.where, "no") != 0;
      if (!busy) l = w;
    }
    Json j = Json::object();
    j.set("where", std::string(l.where));
    j.set("ram_bytes", (double)l.ram);
    j.set("ctx", l.ctx);
    j.set("chunk", l.chunk);
    if (!l.reason.empty()) j.set("reason", l.reason);
    if (busy) j.set("busy", true);
    Json held = Json::array();
    for (const uint64_t b : l.cards) held.push((double)b);
    j.set("cards", held);
    out.set(text, j);
  }
  zrt::plan_as = zrt::PlanAs{};
  zrt::plan_cards.clear();
  zrt::D().global_mem = real_mem;
  plat::ram_planned() = plat::RamPlan{};
  printf("%s\n", out.dump().c_str());
  return 0;
}

// --plan-for: every size of the list, each a plan of its own; 0 when every size was planned (refusals included)
static int run(const std::string& model, const std::string& alias, ServeOpts so, const Opts& o) {
  if (model.empty() || model == "none") throw std::runtime_error("--plan-for: a model is needed, -m FILE");
  if (so.gpus > 1 && so.split_layer)
    throw std::runtime_error("--plan-for: --split layer is not planned (its stages open every GPU); the tensor split "
                             "(--gpus N) is");
  if (!o.ctx_given) so.ctx_auto = true;
  so.plan_only = true;
  // (this machine's GPU, opened as the server opens it: the dry loads need its runtime; its kind is the default)
  ClRt rt;
  if (!rt.init(false)) throw std::runtime_error("--plan-for: no GPU runtime (the plan still runs on a GPU's driver)");
  const double G = 1073741824.0;
  const uint64_t real_mem = zrt::D().global_mem, real_ram = plat::ram_total();
  Kind k{"this", zrt::pci_device_id(), zrt::integrated(), rt.sg8, rt.xmx, rt.block2d, "this GPU"};
  if (!o.kind.empty()) {
    bool found = false;
    std::string keys;
    for (const Kind& c : kKinds) {
      keys += std::string(keys.empty() ? "" : ", ") + c.key;
      if (o.kind == c.key) k = c, found = true;
    }
    if (!found) throw std::runtime_error("--kind: one of " + keys + " (got " + o.kind + ")");
  }
  if (k.integrated && o.ram_gb > 0)
    throw std::runtime_error("--ram: an integrated GPU's sizes are the RAM already (--plan-for 16,32,...)");
  if (k.integrated && o.map_gb > 0)
    throw std::runtime_error("--plan-ram: for a discrete card (an iGPU's memory is local)");
  // (an iGPU: the memory its driver gives is a share of the RAM: this machine's share where it is an iGPU, else the
  //  laptop's 125H on Windows, 20.4 of 31.6 GiB)
  const double igpu_ratio = zrt::integrated() && real_ram ? (double)real_mem / (double)real_ram : 0.646;
#ifdef _WIN32
  const char* os = "Windows";
#else
  const char* os = "Linux";
#endif
  for (double gb : o.sizes) {
    const uint64_t ram = k.integrated ? (uint64_t)(gb * G) : o.ram_gb > 0 ? (uint64_t)(o.ram_gb * G) : real_ram;
    const uint64_t mem = k.integrated ? (uint64_t)(gb * G * igpu_ratio) : (uint64_t)(gb * G);
    // (the RAM free at load: the total less 4 GiB for the system and other programs, or a quarter of a smaller RAM)
    const uint64_t avail = ram - std::min<uint64_t>(4ull << 30, ram / 4);
    printf("planned as %s 0x%04X, %g GiB%s, RAM %.2f GiB (%s): a plan only, nothing loaded\n", k.name, k.id, gb,
           k.integrated ? " of RAM (the iGPU's memory)" : "", ram / G, os);
    if (k.integrated)
      printf("  the iGPU's memory from its driver taken as %.2f GiB (%.0f %% of the RAM)\n", mem / G, igpu_ratio * 100);
    // (the RAM a card may map, Windows' non-local budget: the MoE experts' RAM tier and the pinned staging count
    //  against it. Read from this machine's adapters before 2026-12-20, so a B60 split planned on the laptop got
    //  0.0 GiB and no RAM tier. Planned: the given size, else half the RAM, as Windows' "shared GPU memory" usually
    //  is (one measured machine had more: 818 of 1,024 GiB, #100); Linux has no such budget)
    const uint64_t map = k.integrated ? 0 : o.map_gb > 0 ? (uint64_t)(o.map_gb * G) : ram / 2;
#ifdef _WIN32
    if (map)
      printf("  RAM the GPUs may map: %.2f GiB (%s; Task Manager's \"Shared GPU memory\" is yours)\n", map / G,
             o.map_gb > 0 ? "--plan-ram" : "half the RAM, Windows' usual share; --plan-ram N for another");
#endif
    zrt::plan_as.map = map;
    zrt::plan_as.on = true, zrt::plan_as.pci_id = k.id, zrt::plan_as.integrated = k.integrated;
    zrt::plan_as.sg8 = k.sg8, zrt::plan_as.xmx = k.xmx, zrt::plan_as.block2d = k.block2d;
    zrt::plan_as.mem = mem, zrt::plan_as.name = k.name;
    zrt::D().global_mem = mem;
    plat::ram_planned().total = ram, plat::ram_planned().avail = avail;
    try {
      load_model(model, alias, so);
    } catch (const std::exception& e) {
      printf("  refused: %s\n", e.what());
    }
    fflush(stdout);
  }
  zrt::plan_as = zrt::PlanAs{};
  zrt::D().global_mem = real_mem;
  plat::ram_planned() = plat::RamPlan{};
  return 0;
}

}  // namespace plan
