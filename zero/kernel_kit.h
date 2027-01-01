// A part of class Engine (zero/engine.h), included inside the class body: runz --kernel-kit. One prompt chunk and one
// generated token of the real model on real text, with each kernel's forms timed alone at its real launch:
// - at the first launch of each kind (a kernel build, its grid and its group), before the engine's own launch, the
//   buffers the launch may write (from its binary's notes, zrt::kit_mem; every buffer argument for a build without
//   them) are copied aside; then the engine's build runs kKitReps times, each from that copy, and so does each other
//   form of the kernel this GPU kind builds (kit_forms); each form's output is compared with the default's, bit for
//   bit; at the end the copy is put back, and the engine's launch goes on as if nothing had run;
// - each kind's launches are counted over the pass; its time a pass is its count x its median time a launch;
// - consecutive launches where the second takes a buffer the first wrote are counted as fold candidates.
// Forms are only those the code builds on this kind (the other register file where the kind has two; the switches in
// kit_forms with the engine's own rules); the attention kernels are timed as they are, without other forms, until
// their adapters exist (an 8-lane attention form hung an A770: it is never tried here). A replay that does not finish
// within the GPU wait limit (ARC_GPU_WAIT_S) ends the kit with a line naming the form.
// Off unless runz --kernel-kit sets zrt::kit before the load: then run() makes one test a launch.
 public:
  struct KitMeta { std::string which, defs, name; };     // (Engine::kernel's arguments: a form built again from them)
  std::unordered_map<cl_kernel, KitMeta> kit_meta_;
  struct KitForm {
    std::string label;
    double ms = -1;    // (median a launch; -1: not run, the note says why)
    int bits = -1;     // (1 the same bits as the default, 0 it differs, -1 not compared)
    double diff = 0;   // (its largest difference, the words read as f32, where both are numbers)
    double frac = 0;   // (the share of the 32-bit words that differ)
    std::string note;
  };
  struct KitRow {
    std::string name, label;
    int count = 0;
    double ms = -1;  // (the default build's median a launch)
    bool repeatable = true;
    std::vector<KitForm> forms;
    std::string note;
    std::string wrote;  // (the buffers copied, put back before every run and compared: their count and sizes)
  };
  bool kit_rec_ = false;
  std::string kit_what_;
  std::vector<KitRow> kit_rows_;
  std::unordered_map<std::string, int> kit_idx_;
  int kit_prev_ = -1;                      // (the last launch's row, and the buffers it may write)
  std::vector<uintptr_t> kit_prev_w_;
  struct KitPair { int count = 0; double bytes = 0; };
  std::map<std::pair<int, int>, KitPair> kit_pairs_;
  std::unordered_map<std::string, cl_kernel> kit_built_;  // (the kit's own builds, never the engine's kernels)
  static constexpr int kKitReps = 5;
  static constexpr size_t kKitMaxBuf = (size_t)512 << 20;  // (a written buffer larger than this: not replayed)

  void kit_begin(const std::string& what) {
    clFinish(cl_.queue);
    kit_what_ = what;
    kit_rows_.clear(), kit_idx_.clear(), kit_pairs_.clear();
    kit_prev_ = -1, kit_prev_w_.clear();
    kit_rec_ = true;
  }

  // a kernel build as Engine::kernel makes it, in the kit's own cache: the engine's kernels keep their own arguments
  // f's kernel (an Engine::kernel call, directly or through gemm_kernel) built in the kit's cache; null if it fails
  template <class F> cl_kernel kit_own(F f) {
    struct Swap {
      decltype(kcache_)& a; decltype(kcache_)& b;
      ~Swap() { std::swap(a, b); }
    } sw{kcache_, kit_cache_};
    std::swap(kcache_, kit_cache_);
    struct Soft { bool& f; bool was; ~Soft() { f = was; } } soft{cl_.soft_fail, cl_.soft_fail};
    cl_.soft_fail = true;
    try {
      return f();
    } catch (const std::exception&) {
      return nullptr;
    }
  }
  cl_kernel kit_build(const KitMeta& m, const std::string& defs) {
    const std::string key = m.which + defs + "|" + m.name;
    if (auto it = kit_built_.find(key); it != kit_built_.end()) return it->second;
    return kit_built_[key] = kit_own([&] { return kernel(m.which, defs, m.name.c_str()); });
  }
  // forms with a grid of their own, from the route that launches: its builds and grids (mm_tile sets kit_more_ before
  // its run(), kit_launch takes it)
  struct KitAlt { std::string label; cl_kernel k; size_t gws[3], lws[3]; std::string skip; };  // (skip: why not run)
  std::function<std::vector<KitAlt>()> kit_more_;
  // a prompt chunk's W8 GEMM (mm_tile): DP4a at 16 / 32 tokens a sub-group and 1 / 2 column groups, and the 8-lane XMX
  // kernel (gemm_x8) the same where XMX passed its check and the layout is a W8 one (gemm_kernel's rule); each at the
  // kind's register file. The grid as mm_tile makes it: N x (Mp / tm / wgy) by wgy, groups of 16 cg by wgy
  std::vector<KitAlt> kit_tile_forms(int qt, bool act32, int Mp, int N, int wgy) {
    std::vector<KitAlt> v;
    // (only the forms the kernel's own rule allows, as mm_tile's plan does: whole tm x wgy tiles of tokens, and N / 16
    //  column groups a multiple of cg (gemm.cl: "N/16 must be a multiple of CG"). Until 2026-12-20 cg 2 was offered for
    //  every product: an odd count of column groups (N 272, 17) put the last work-groups past M, reading and writing
    //  outside the activations and C; a page fault and a hang on discrete cards (#123), silent on iGPUs)
    const auto add = [&](const std::string& label, int xmx, int cg, int tm) {
      if (Mp % (tm * wgy)) return;
      if (N % 16 || (N / 16) % cg) {  // (said in its row, so a missing form is not a mystery)
        v.push_back({label, nullptr, {}, {}, "skipped, N/16 = " + std::to_string(N / 16) + " is not a multiple of " +
                                                 std::to_string(cg)});
        return;
      }
      cl_kernel k = kit_own([&] { return gemm_kernel(qt, act32, xmx, cg, tm, -1); });
      if (!k) return;
      v.push_back({label, k, {(size_t)N * (Mp / tm / wgy), (size_t)wgy, 1}, {16 * (size_t)cg, (size_t)wgy, 1}});
    };
    for (int tm : {16, 32})
      for (int cg : {1, 2}) {
        add("DP4a tm " + std::to_string(tm) + " cg " + std::to_string(cg), 0, cg, tm);
        if (cl_.sg8 && xmx_ && qt >= 100) add("XMX8 tm " + std::to_string(tm) + " cg " + std::to_string(cg), 1, cg, tm);
        // (the wide 8-lane tile, cg column groups a sub-group, two of those a work-group: gemm/strategies/w8_wide.h)
        if (!cl_.sg8 || !cl_.xmx || !w8x_bit(qt, act32) || tm * cg > 32) continue;
        if (Mp % (tm * wgy) || (N / 16) % (2 * cg)) continue;
        gemm::TileParams t;
        t.form = 2, t.tm = tm, t.cg = cg, t.wgy = wgy;
        gemm::TileLaunch L;
        L.k = kit_own([&] { return (L = tile_launch(qt, act32, t, Mp, N)).k; });
        if (L.k)
          v.push_back({"W8X tm " + std::to_string(tm) + " cg " + std::to_string(cg), L.k, {L.gws[0], L.gws[1], 1},
                       {L.lws[0], L.lws[1], 1}});
      }
    return v;
  }
  decltype(kcache_) kit_cache_;

  // the forms tried beside the engine's own: (label, build options). Each keeps the kernel's arguments and grid, and
  // is one the code builds on this GPU kind
  std::vector<std::pair<std::string, std::string>> kit_forms(const KitMeta& m) const {
    std::vector<std::pair<std::string, std::string>> f;
    const auto has = [&](const char* d) { return m.defs.find(d) != std::string::npos; };
    const auto flip = [&](const std::string& d) {  // (a -D option put in or taken out)
      std::string s = m.defs;
      const size_t at = s.find(" " + d);
      if (at != std::string::npos) s.erase(at, d.size() + 1);
      else s += " " + d;
      return s;
    };
    const int g = zrt::grf_of(m.defs), o = g == 256 ? 128 : 256;
    if (o == 128 || !zrt::grf_xe_lp()) f.push_back({"grf " + std::to_string(o), zrt::grf_set(m.defs, o)});
    // (the split DPAS in the 8-lane expert tiles, bit for bit, discrete 8-lane cards: moe_dpasw_on's rule)
    if (m.name == "gemm_x8" && has("-DMOE_TILES") && cl_.sg8 && cl_.xmx && !zrt::integrated())
      f.push_back({has(" -DX8_DPASW") ? "no X8_DPASW" : "X8_DPASW", flip("-DX8_DPASW")});
    // (the 16-lane expert tile's next activations read ahead, on its form a (TILE_RD64) only: moe_gemm_kernel's rule)
    if (m.name == "gemm" && has("-DMOE_TILES") && has("-DXMX") && has("-DTILE_RD64") && !cl_.sg8)
      f.push_back({has(" -DTILE_AHEAD") ? "no TILE_AHEAD" : "TILE_AHEAD", flip("-DTILE_AHEAD")});
    return f;
  }

  // a kind's label: its kernel and the options that tell its builds apart
  static std::string kit_label(const std::string& name, const std::string& defs) {
    std::string s = name;
    std::stringstream ss(defs);
    std::string t;
    int n = 0;
    while (ss >> t && n < 6)
      if (t.rfind("-D", 0) == 0 && t != "-DNO_SG8") s += " " + t.substr(2), ++n;
    return s;
  }

  // the buffers a launch may write: its binary's notes, or every buffer argument
  std::vector<uintptr_t> kit_written(cl_kernel k) const {
    std::vector<uintptr_t> w;
    for (size_t i = 0; i < k->kit_args.size() && i < 64; ++i) {
      const ZKernel::KitArg& a = k->kit_args[i];
      if (a.local || a.sz != sizeof(void*)) continue;
      if (k->dep.global && !((k->dep.written >> i) & 1)) continue;
      uintptr_t p;
      memcpy(&p, a.v.data(), sizeof p);
      size_t off;
      if (p && zrt::kit_mem(p, &off) && std::find(w.begin(), w.end(), p) == w.end()) w.push_back(p);
    }
    return w;
  }

  // one launch of the engine's (run() calls it before its own enqueue)
  void kit_launch(const char* name, cl_kernel k, int dims, const size_t* gws, const size_t* lws) {
    const auto more = std::move(kit_more_);
    kit_more_ = nullptr;
    char key[256];
    snprintf(key, sizeof key, "%s|%p|%zu,%zu,%zu|%zu,%zu,%zu", name, (void*)k, gws[0], dims > 1 ? gws[1] : 1,
             dims > 2 ? gws[2] : 1, lws ? lws[0] : 0, lws && dims > 1 ? lws[1] : 0, lws && dims > 2 ? lws[2] : 0);
    const auto [it, fresh] = kit_idx_.try_emplace(key, (int)kit_rows_.size());
    if (fresh) {
      const auto m = kit_meta_.find(k);
      kit_rows_.push_back({name, kit_label(name, m != kit_meta_.end() ? m->second.defs : std::string())});
    }
    const int r = it->second;
    ++kit_rows_[r].count;
    const std::vector<uintptr_t> w = kit_written(k);
    if (kit_prev_ >= 0) {  // (the second of two launches takes a buffer the first wrote: a fold candidate)
      double bytes = 0;
      for (const ZKernel::KitArg& a : k->kit_args) {
        if (a.local || a.sz != sizeof(void*)) continue;
        uintptr_t p;
        memcpy(&p, a.v.data(), sizeof p);
        if (std::find(kit_prev_w_.begin(), kit_prev_w_.end(), p) == kit_prev_w_.end()) continue;
        size_t off;
        if (ZMem* mm = zrt::kit_mem(p, &off)) bytes += (double)(mm->size - off);
      }
      if (bytes > 0) {
        KitPair& kp = kit_pairs_[{kit_prev_, r}];
        ++kp.count, kp.bytes += bytes;
      }
    }
    kit_prev_ = r, kit_prev_w_ = w;
    if (fresh) kit_replay(kit_rows_[r], k, dims, gws, lws, w, more);
  }

  // a launch's forms, each from the same input (the written buffers put back before every run)
  void kit_replay(KitRow& row, cl_kernel k, int dims, const size_t* gws, const size_t* lws,
                  const std::vector<uintptr_t>& w, const std::function<std::vector<KitAlt>()>& more) {
    clFinish(cl_.queue);
    struct Snap { ZMem* m; size_t off, n; cl_mem copy; };
    std::vector<Snap> snaps;
    size_t total = 0;
    for (uintptr_t p : w) {
      size_t off = 0;
      ZMem* m = zrt::kit_mem(p, &off);
      const size_t n = m->size - off;
      total += n;
      if (n > kKitMaxBuf || total > 2 * kKitMaxBuf) {
        char b[128];
        snprintf(b, sizeof b, "writes %.0f MiB (over the kit's %zu MiB): not replayed", total / 1048576.0,
                 kKitMaxBuf >> 20);
        row.note = b;
        for (Snap& s : snaps) clReleaseMemObject(s.copy);
        return;
      }
      cl_int err = 0;
      cl_mem c = clCreateBuffer(cl_.ctx, CL_MEM_READ_WRITE, n, nullptr, &err);
      if (!c || err) {
        row.note = "no memory for its copy: not replayed";
        for (Snap& s : snaps) clReleaseMemObject(s.copy);
        return;
      }
      CL_CHECK(clEnqueueCopyBuffer(cl_.queue, m, c, off, 0, n, 0, nullptr, nullptr));
      snaps.push_back({m, off, n, c});
    }
    {
      char b[64];
      row.wrote = std::to_string(snaps.size()) + (snaps.size() == 1 ? " buffer" : " buffers");
      for (size_t i = 0; i < snaps.size() && i < 4; ++i) {
        snprintf(b, sizeof b, "%s%.2f MiB", i ? " + " : ": ", snaps[i].n / 1048576.0);
        row.wrote += b;
      }
      if (snaps.size() > 4) row.wrote += " + ...";
    }
    const auto restore = [&] {
      for (Snap& s : snaps) CL_CHECK(clEnqueueCopyBuffer(cl_.queue, s.copy, s.m, 0, s.off, s.n, 0, nullptr, nullptr));
    };
    const auto read_out = [&] {
      std::vector<std::vector<unsigned char>> o(snaps.size());
      for (size_t i = 0; i < snaps.size(); ++i) {
        o[i].resize(snaps[i].n);
        CL_CHECK(clEnqueueReadBuffer(cl_.queue, snaps[i].m, CL_TRUE, snaps[i].off, snaps[i].n, o[i].data(), 0, nullptr,
                                     nullptr));
      }
      return o;
    };
    // kKitReps runs of one build, each from the copy: its median ms (-1: refused); after the last, its output
    using Bufs = std::vector<std::vector<unsigned char>>;
    const auto time = [&](cl_kernel kk, const size_t* g, const size_t* l, const std::string& label, Bufs* out,
                          Bufs* first) {
      std::vector<double> ms;
      for (int i = 0; i < kKitReps; ++i) {
        restore();
        // (each form named before its first launch and flushed: a form that hangs the GPU is the last line printed)
        if (i == 0) {
          zlog::eprintf("kernel kit: %s, form \"%s\"\n", row.label.c_str(), label.c_str());
          fflush(stderr);
        }
        cl_event e = nullptr;
        if (clEnqueueNDRangeKernel(cl_.queue, kk, dims, nullptr, g, l, 0, nullptr, &e) != CL_SUCCESS) return -1.0;
        try {
          clFinish(cl_.queue);
        } catch (const std::exception& ex) {
          printf("kernel kit: %s, form \"%s\", did not finish within the GPU wait limit (%s): the kit stops here. "
                 "Please report this line; do not run it again\n", row.label.c_str(), label.c_str(), ex.what());
          fflush(stdout);
          throw;
        }
        ms.push_back(ClRt::event_ms(e));
        clReleaseEvent(e);
        if (i == 0 && first) *first = read_out();
      }
      if (out) *out = read_out();
      std::sort(ms.begin(), ms.end());
      return ms[ms.size() / 2];
    };
    std::vector<std::vector<unsigned char>> ref, ref1;
    row.ms = time(k, gws, lws, "default", &ref, &ref1);
    row.repeatable = ref == ref1;
    const auto m = kit_meta_.find(k);
    if (row.ms < 0) row.note = "the default build's launch was refused";
    else if (m == kit_meta_.end()) row.note = "no other forms (not built through Engine::kernel)";
    else if (row.name.find("attn") != std::string::npos) row.note = "no other forms yet (the attention's adapters)";
    else {
      std::vector<KitAlt> alts;
      for (const auto& [label, defs] : kit_forms(m->second))
        alts.push_back({label, kit_build(m->second, defs), {}, {}});
      if (more)
        for (KitAlt& a : more()) {  // (not the default's own build at the default's grid)
          const auto am = kit_meta_.find(a.k);
          const bool same = am != kit_meta_.end() && am->second.defs == m->second.defs && a.gws[0] == gws[0] &&
                            (!lws || a.lws[0] == lws[0]);
          if (!same) alts.push_back(a);
        }
      for (const KitAlt& a : alts) {
        const std::string& label = a.label;
        cl_kernel kk = a.k;
        const size_t* g = a.k && a.gws[0] ? a.gws : gws;
        const size_t* l = a.k && a.gws[0] ? a.lws : lws;
        KitForm f{label};
        if (!a.skip.empty()) f.note = a.skip;
        else if (!kk) f.note = "does not build";
        else if (!zrt::kit_set_args(kk, k->kit_args)) f.note = "arguments not kept";
        else {
          std::vector<std::vector<unsigned char>> o;
          f.ms = time(kk, g, l, label, &o, nullptr);
          if (f.ms < 0) f.note = "launch refused (its group size)";
          else if (row.repeatable) {
            f.bits = o == ref ? 1 : 0;
            if (!f.bits) {
              size_t words = 0, bad = 0;
              for (size_t b = 0; b < o.size(); ++b)
                for (size_t i = 0; i + 4 <= o[b].size(); i += 4) {
                  ++words;
                  float x, y;
                  memcpy(&x, &o[b][i], 4), memcpy(&y, &ref[b][i], 4);
                  if (memcmp(&x, &y, 4) == 0) continue;
                  ++bad;
                  if (std::isfinite(x) && std::isfinite(y)) f.diff = std::max(f.diff, (double)std::fabs(x - y));
                }
              f.frac = words ? (double)bad / words : 0;
            }
          }
        }
        row.forms.push_back(f);
      }
    }
    restore();
    clFinish(cl_.queue);
    for (Snap& s : snaps) clReleaseMemObject(s.copy);
  }

  // the pass's table: each kind of launch on a line, the forms beside its default, most time first; then the fold
  // candidates
  void kit_end() {
    clFinish(cl_.queue);
    kit_rec_ = false;
    double total = 0, best = 0;
    int launches = 0;
    std::vector<int> order;
    for (size_t i = 0; i < kit_rows_.size(); ++i) {
      const KitRow& r = kit_rows_[i];
      launches += r.count;
      if (r.ms < 0) continue;
      double b = r.ms;
      for (const KitForm& f : r.forms)
        if (f.bits == 1 && f.ms >= 0) b = std::min(b, f.ms);
      total += r.count * r.ms, best += r.count * b;
      order.push_back((int)i);
    }
    std::sort(order.begin(), order.end(),
              [&](int a, int b) {
                return kit_rows_[a].count * kit_rows_[a].ms > kit_rows_[b].count * kit_rows_[b].ms;
              });
    printf("\nkernel kit: %s: %d launches of %zu kinds; their replayed time %.3f ms a pass\n", kit_what_.c_str(),
           launches, kit_rows_.size(), total);
    printf("  (each kind: launches x its median of %d runs alone from the same input; each form beside it: its time, "
           "against the default, and its output: \"same bits\", or \"needs KL\" with its largest difference)\n",
           kKitReps);
    for (int i : order) {
      const KitRow& r = kit_rows_[i];
      const double t = r.count * r.ms;
      if (total > 0 && t < 0.002 * total && r.forms.empty()) continue;  // (under 0.2 % of the pass, no forms: left out)
      std::string line;
      char b[256];
      snprintf(b, sizeof b, "  %-52.52s %4d x %9.4f ms = %8.3f ms %5.1f%%", r.label.c_str(), r.count, r.ms, t,
               total > 0 ? 100 * t / total : 0.0);
      line = b;
      if (!r.repeatable) line += " | not the same bits twice (atomics or an order that varies): forms not compared";
      double fast = r.ms;
      for (const KitForm& f : r.forms)
        if (f.bits == 1 && f.ms >= 0) fast = std::min(fast, f.ms);
      for (const KitForm& f : r.forms) {
        if (f.ms < 0) {
          line += " | " + f.label + ": " + f.note;
          continue;
        }
        snprintf(b, sizeof b, " | %s %.4f ms %+.1f%% ", f.label.c_str(), f.ms, 100 * (f.ms / r.ms - 1));
        line += b;
        if (f.bits == 1) line += f.ms == fast && f.ms < r.ms ? "same bits, FASTEST" : "same bits";
        else if (f.bits == 0) {
          snprintf(b, sizeof b, "needs KL (%.2g%% of words differ, largest %.3g as f32)", 100 * f.frac, f.diff);
          line += b;
        } else
          line += "not compared";
      }
      if (!r.note.empty()) line += " | " + r.note;
      if (!r.wrote.empty()) line += " | compared " + r.wrote;
      printf("%s\n", line.c_str());
    }
    for (const KitRow& r : kit_rows_)
      if (r.ms < 0) printf("  %-52.52s %4d x  not timed: %s\n", r.label.c_str(), r.count, r.note.c_str());
    if (total > 0)
      printf("  total %.3f ms; with each kind's fastest same-bits form %.3f ms (%+.1f%%)\n", total, best,
             100 * (best / total - 1));
    // fold candidates: the pairs that pass the most bytes through memory, with the two kinds' time a pass
    std::vector<std::pair<std::pair<int, int>, KitPair>> pairs(kit_pairs_.begin(), kit_pairs_.end());
    std::sort(pairs.begin(), pairs.end(), [](const auto& a, const auto& b) { return a.second.bytes > b.second.bytes; });
    if (!pairs.empty())
      printf("  fold candidates (a launch that takes what the one before wrote): pair, times a pass, bytes passed a "
             "time, the two launches' time a pass\n");
    for (size_t i = 0; i < pairs.size() && i < 10; ++i) {
      const KitRow& a = kit_rows_[pairs[i].first.first];
      const KitRow& c = kit_rows_[pairs[i].first.second];
      const KitPair& p = pairs[i].second;
      const double ta = std::max(0.0, a.ms), tc = std::max(0.0, c.ms);
      printf("    %-30.30s -> %-30.30s %4d x %8.2f MiB  %8.3f ms\n", a.label.c_str(), c.label.c_str(), p.count,
             p.bytes / p.count / 1048576.0, p.count * (ta + tc));
    }
    fflush(stdout);
  }
