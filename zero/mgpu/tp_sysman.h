  static void log_sysman_vram_cap(const sysman_vram::PlanCap& c, uint64_t reported, bool split) {
    const double GiB = 1073741824.0;
    const char* pci = c.tight_pci.empty() ? "?" : c.tight_pci.c_str();
    if (!c.available) {
      zlog::eprintf("inferzero: GPU %d free VRAM query (Sysman) unavailable: %s plans use full reported memory\n",
                    c.failed_gpu, split ? "tensor-split memory" : "card memory");
    } else if (split) {
      const uint64_t effective = sysman_vram::effective_mem(reported, c);
      if (c.cap_bytes < reported) {
        zlog::eprintf("inferzero: tensor split free VRAM: GPU %d (%s) has least free, "
                      "%.2f GiB of %.2f GiB (Sysman); plans cap to %.2f GiB "
                      "(ARC_SYSMAN_VRAM=0: off)\n",
                      c.tight_gpu, pci, c.tight_free / GiB, c.tight_total / GiB, effective / GiB);
      }
      else
        zlog::eprintf("inferzero: tensor split free VRAM: GPU %d (%s) has least free, "
                      "%.2f GiB of %.2f GiB (Sysman): memory plans count %.2f GiB\n",
                      c.tight_gpu, pci, c.tight_free / GiB, c.tight_total / GiB, effective / GiB);
    } else if (c.cap_bytes < reported) {
      zlog::eprintf("inferzero: GPU 0 (%s) has %.2f GiB free of %.2f GiB VRAM (Sysman), "
                    "less than the card's %.2f GiB: memory plans count %.2f GiB "
                    "(ARC_SYSMAN_VRAM=0: the card's)\n",
                    pci, c.tight_free / GiB, c.tight_total / GiB, reported / GiB, c.cap_bytes / GiB);
    } else {
      zlog::eprintf("inferzero: GPU 0 (%s) has %.2f GiB free of %.2f GiB VRAM (Sysman): "
                    "memory plans count %.2f GiB\n",
                    pci, c.tight_free / GiB, c.tight_total / GiB, reported / GiB);
    }
  }
  // Each shard's VRAM ceiling. Cards of one size share the tightest one's, as before; cards of different sizes (a B60
  // among B50s, #200) each keep their own, or the 24 GB card would plan with a 16 GB card's memory
  static std::vector<uint64_t> snapshot_tp_sysman_caps(int n, bool log) {
    std::vector<uint64_t> caps((size_t)std::max(n, 1), UINT64_MAX);
#ifdef _WIN32
    (void)log;
#else
    if (zrt::integrated() || !sysman_vram::enabled() || n < 2 || (int)zrt::devs.size() < n || zrt::plan_as.on)
      return caps;  // (a plan: the planned cards' memory, zrt::PlanAs)
    std::vector<sysman_vram::Sample> xs((size_t)n);
    bool alike = true;
    for (int r = 0; r < n; ++r) {
      xs[(size_t)r].gpu = r;
      xs[(size_t)r].pci = zrt::devs[(size_t)r]->pci;
      xs[(size_t)r].self_bytes = zrt::devs[(size_t)r]->device_bytes.load();
      xs[(size_t)r].ok = ze_sysman_mem(zrt::devs[(size_t)r]->dev, xs[(size_t)r].free_bytes, xs[(size_t)r].total_bytes);
      alike = alike && zrt::devs[(size_t)r]->global_mem == zrt::devs[0]->global_mem;
    }
    static const double cap = getenv("ARC_GPU_MEM_GB") ? atof(getenv("ARC_GPU_MEM_GB")) : 0;
    auto reported = [&](int r) {
      const uint64_t v = zrt::devs[(size_t)r]->global_mem;
      return cap > 0 ? std::min<uint64_t>(v, (uint64_t)(cap * 1073741824.0)) : v;
    };
    if (alike) {
      const sysman_vram::PlanCap c = sysman_vram::pick(xs);
      if (log) log_sysman_vram_cap(c, reported(0), true);
      if (c.available) caps.assign((size_t)n, c.cap_bytes);
      return caps;
    }
    for (int r = 0; r < n; ++r) {
      const sysman_vram::PlanCap c = sysman_vram::pick({xs[(size_t)r]});
      if (c.available) caps[(size_t)r] = c.cap_bytes;
      if (log)
        zlog::eprintf("inferzero: tensor split over unlike cards: GPU %d (%s) plans with its own %.2f GiB\n", r,
                      zrt::devs[(size_t)r]->pci,
                      (double)std::min(caps[(size_t)r], reported(r)) / 1073741824.0);
    }
#endif
    return caps;
  }
