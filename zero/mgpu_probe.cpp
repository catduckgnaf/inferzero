// Multi-GPU probe: what moving data between GPUs costs on this machine, the numbers a multi-GPU inferzero
// depends on. Tensor parallel token generation syncs twice per layer (27B: ~128 small transfers per token), so the
// latency of a ~20 KB transfer decides whether splitting the weights over GPUs speeds generation up; prompt chunks
// move ~40 MB, where bandwidth counts. Measures, for every pair of GPUs: whether the driver allows peer access, and
// a 20 KB / 40 MB copy GPU A -> GPU B directly (peer) and through host memory, each on the compute queue and on a
// copy-engine queue where the GPU has one. With one GPU it runs GPU 0 to itself (a check of the tool, not of a link).
// Also host memory <-> each GPU one way (pinned / pageable, both queues) and every GPU at once: the link that MoE
// experts streamed from RAM come over. On Linux, GPUs of different drivers (one per GPU kind) through a dma-buf,
// both ways, and whether the kernel kept the buffer in VRAM (P2PDMA) or moved it to system memory (2026-12-23).
//   bin\mgpu_probe.exe            all GPUs (Linux: ./mgpu_probe, the same options; peer access may exist there)
//   bin\mgpu_probe.exe --reps 500 more repetitions for the latencies (default 200)
#include "ze_min.h"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <string>
#include <vector>
#ifndef _WIN32
#include <unistd.h>
#endif

typedef ze_result_t(__stdcall* PFN_canAccessPeer)(ze_device_handle_t, ze_device_handle_t, uint8_t*);
static PFN_canAccessPeer zeDeviceCanAccessPeer_ = nullptr;

struct Gpu {
  ze_device_handle_t dev = nullptr;
  ze_device_properties_t p{};
  uint64_t mem = 0;
  uint32_t compute_ord = 0, copy_ord = UINT32_MAX;
  ze_command_list_handle_t cl = nullptr, cl_copy = nullptr;
};

static double now_us() {
  return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

static ze_command_list_handle_t make_list(ze_context_handle_t ctx, ze_device_handle_t dev, uint32_t ordinal) {
  ze_command_queue_desc_t qd{ZE_STYPE_COMMAND_QUEUE_DESC, nullptr, ordinal, 0, 2 /* in order */, 2 /* async */, 0};
  ze_command_list_handle_t cl = nullptr;
  return zeCommandListCreateImmediate(ctx, dev, &qd, &cl) == 0 ? cl : nullptr;
}

// one copy on list `cl` and its completion seen by the host, timed; median of reps (after 10 warm-up copies)
static double copy_us(ze_command_list_handle_t cl, void* dst, const void* src, size_t bytes, int reps) {
  std::vector<double> t;
  for (int r = 0; r < reps + 10; ++r) {
    const double t0 = now_us();
    if (zeCommandListAppendMemoryCopy(cl, dst, src, bytes, nullptr, 0, nullptr) != 0) return -1;
    if (zeCommandListHostSynchronize(cl, UINT64_MAX) != 0) return -1;
    if (r >= 10) t.push_back(now_us() - t0);
  }
  return median(t);
}
// A -> host on A's list, then host -> B on B's list (the path without peer access)
static double via_host_us(ze_command_list_handle_t a, ze_command_list_handle_t b, void* dst, void* host,
                          const void* src, size_t bytes, int reps) {
  std::vector<double> t;
  for (int r = 0; r < reps + 10; ++r) {
    const double t0 = now_us();
    if (zeCommandListAppendMemoryCopy(a, host, src, bytes, nullptr, 0, nullptr) != 0) return -1;
    if (zeCommandListHostSynchronize(a, UINT64_MAX) != 0) return -1;
    if (zeCommandListAppendMemoryCopy(b, dst, host, bytes, nullptr, 0, nullptr) != 0) return -1;
    if (zeCommandListHostSynchronize(b, UINT64_MAX) != 0) return -1;
    if (r >= 10) t.push_back(now_us() - t0);
  }
  return median(t);
}

#ifndef _WIN32
// ---- GPUs of different Level Zero drivers (Linux has one per GPU kind: a B580, an A770 and an iGPU are three): no
// context holds two of them, so no peer access. What they can share is a dma-buf: GPU B's buffer exported as one and
// imported by A's driver, read and written by A's queue. The kernel then either maps B's VRAM for A (P2PDMA: what
// iommu=pt and a PCIe topology that allows it give) or moves the buffer to system memory and both read it there
// (bounced). Which one, the copy's speed alone cannot say; B's own read of its buffer after A's use can: VRAM speed
// stays, system memory falls to the link's. (ze_api.h's external memory structures: export desc 0x18, import fd
// 0x19, export fd 0x1a; ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF 2)
struct ze_ext_desc_t { ze_structure_type_t stype; const void* pNext; uint32_t flags; };
struct ze_ext_fd_t { ze_structure_type_t stype; const void* pNext; uint32_t flags; int fd; };
struct DrvGpu {
  Gpu g;
  ze_context_handle_t ctx = nullptr;
  int drv = 0;
  void *ex = nullptr, *loc = nullptr, *host = nullptr;  // (exported, plain, pinned host: 256 MiB each)
  int fd = -1;
};
static double gbs(size_t bytes, double us) { return us > 0 ? bytes / us / 1000 : -1; }
static void cross_drivers(const std::vector<std::vector<Gpu>>& by_drv, const std::vector<ze_driver_handle_t>& drvs) {
  std::vector<DrvGpu> all;
  for (size_t d = 0; d < by_drv.size(); ++d) {
    if (by_drv[d].empty()) continue;
    ze_context_desc_t cd{ZE_STYPE_CONTEXT_DESC, nullptr, 0};
    ze_context_handle_t ctx = nullptr;
    if (zeContextCreate(drvs[d], &cd, &ctx) != 0) continue;
    for (const Gpu& g0 : by_drv[d]) {
      DrvGpu x;
      x.g = g0, x.ctx = ctx, x.drv = (int)d;
      x.g.cl = make_list(ctx, x.g.dev, x.g.compute_ord);
      if (x.g.cl) all.push_back(x);
    }
  }
  int ndrv = 0;
  for (size_t i = 0; i < all.size(); ++i) ndrv = std::max(ndrv, all[i].drv + 1);
  if (all.size() < 2 || ndrv < 2) {
    printf("\nGPUs of different drivers: none here (every GPU is on one driver)\n");
    return;
  }
  const size_t n = (size_t)256 << 20;
  const int reps = 5;
  for (DrvGpu& x : all) {
    ze_ext_desc_t ed{0x18u, nullptr, 2u};
    ze_device_mem_alloc_desc_t dd{ZE_STYPE_DEVICE_MEM_ALLOC_DESC, &ed, 0, 0};
    ze_device_mem_alloc_desc_t pd{ZE_STYPE_DEVICE_MEM_ALLOC_DESC, nullptr, 0, 0};
    ze_host_mem_alloc_desc_t hd{ZE_STYPE_HOST_MEM_ALLOC_DESC, nullptr, 0};
    if (zeMemAllocDevice(x.ctx, &dd, n, 64, x.g.dev, &x.ex) != 0) x.ex = nullptr;
    if (zeMemAllocDevice(x.ctx, &pd, n, 64, x.g.dev, &x.loc) != 0) x.loc = nullptr;
    if (zeMemAllocHost(x.ctx, &hd, n, 64, &x.host) != 0) x.host = nullptr;
    if (x.ex) {
      const int zero = 0;
      zeCommandListAppendMemoryFill(x.g.cl, x.ex, &zero, 4, n, nullptr, 0, nullptr);
      zeCommandListHostSynchronize(x.g.cl, UINT64_MAX);
      ze_ext_fd_t ef{0x1au, nullptr, 2u, -1};
      ze_memory_allocation_properties_t mp{ZE_STYPE_MEMORY_ALLOCATION_PROPERTIES, &ef, 0, 0, 0};
      ze_device_handle_t owner = nullptr;
      if (zeMemGetAllocProperties && zeMemGetAllocProperties(x.ctx, x.ex, &mp, &owner) == 0) x.fd = ef.fd;
    }
  }
  printf("\nGPUs of different drivers, through a dma-buf (256 MiB; GB/s, median of %d). \"B's buffer after\": B's own\n"
         "read of the shared buffer once A used it, VRAM speed kept (P2PDMA: A read B's VRAM) or the link's (bounced:\n"
         "the kernel moved it to system memory). An iGPU's memory is system memory anyway.\n", reps);
  printf("%-4s %-34s %-34s %-6s %7s %7s %9s %10s  %s\n", "A<-B", "A", "B", "peer", "A reads", "A writes",
         "via host", "B before", "B's buffer after");
  for (size_t a = 0; a < all.size(); ++a)
    for (size_t b = 0; b < all.size(); ++b) {
      if (a == b || all[a].drv == all[b].drv) continue;
      DrvGpu &A = all[a], &B = all[b];
      uint8_t peer = 0;
      if (zeDeviceCanAccessPeer_) zeDeviceCanAccessPeer_(A.g.dev, B.g.dev, &peer);
      char pa[48];
      snprintf(pa, sizeof pa, "%zu<-%zu", a, b);
      if (B.fd < 0 || !A.loc || !B.loc || !A.host || !B.host) {
        printf("%-4s %-34.34s %-34.34s %-6s %s\n", pa, A.g.p.name, B.g.p.name, peer ? "yes" : "no",
               B.fd < 0 ? "B's buffer cannot be exported as a dma-buf" : "cannot allocate 256 MiB");
        continue;
      }
      const double before = copy_us(B.g.cl, B.loc, B.ex, n, reps);
      ze_ext_fd_t imp{0x19u, nullptr, 2u, dup(B.fd)};
      ze_device_mem_alloc_desc_t id{ZE_STYPE_DEVICE_MEM_ALLOC_DESC, &imp, 0, 0};
      void* in = nullptr;
      if (zeMemAllocDevice(A.ctx, &id, n, 64, A.g.dev, &in) != 0 || !in) {
        close(imp.fd);
        printf("%-4s %-34.34s %-34.34s %-6s A's driver refused the import\n", pa, A.g.p.name, B.g.p.name,
               peer ? "yes" : "no");
        continue;
      }
      close(imp.fd);  // (the import holds its own reference to the dma-buf: our copy of the descriptor goes)
      const double rd = copy_us(A.g.cl, A.loc, in, n, reps), wr = copy_us(A.g.cl, in, A.loc, n, reps);
      const double after = copy_us(B.g.cl, B.loc, B.ex, n, reps);
      zeMemFree(A.ctx, in);
      // (through host memory: B to its pinned buffer, then A from its own: two copies, the CPU's memcpy between the
      //  two contexts' buffers not counted)
      const double h1 = copy_us(B.g.cl, B.host, B.ex, n, reps), h2 = copy_us(A.g.cl, A.loc, A.host, n, reps);
      const double vh = h1 > 0 && h2 > 0 ? h1 + h2 : -1;
      const bool igpu = (B.g.p.flags & 1u) != 0;  // (ZE_DEVICE_PROPERTY_FLAG_INTEGRATED)
      const char* why = rd < 0 || wr < 0 ? "copy failed"
                        : igpu           ? "system memory (B is an iGPU)"
                        : after > 0 && before > 0 && after > 3 * before ? "bounced to system memory"
                                                                        : "P2PDMA (stayed in B's VRAM)";
      char c[4][16];
      const double v[4] = {gbs(n, rd), gbs(n, wr), gbs(n, vh), gbs(n, before)};
      for (int k = 0; k < 4; ++k)
        if (v[k] > 0) snprintf(c[k], 16, "%.1f", v[k]); else snprintf(c[k], 16, "-");
      printf("%-4s %-34.34s %-34.34s %-6s %7s %7s %9s %10s  %s (after: %.1f)\n", pa, A.g.p.name, B.g.p.name,
             peer ? "yes" : "no", c[0], c[1], c[2], c[3], why, gbs(n, after));
    }
  for (DrvGpu& x : all) {
    if (x.fd >= 0) close(x.fd);
    for (void* p : {x.ex, x.loc, x.host})
      if (p) zeMemFree(x.ctx, p);
  }
}
#endif

int main(int argc, char** argv) {
  int reps = 200;
  for (int i = 1; i < argc; ++i)
    if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) {
      printf("usage: mgpu_probe [--reps N]\n"
             "Measures what moving data between GPUs costs here: peer access for every pair of GPUs, 20 KB and 40 MB\n"
             "copies GPU to GPU (directly and through host memory, compute and copy-engine queues), host memory to and\n"
             "from each GPU, and every GPU at once. With one GPU: GPU 0 to itself (a check of the tool).\n"
             "  --reps N    repetitions for the latencies (default 200, at least 10)\n");
      return 0;
    }
  for (int i = 1; i < argc; ++i)
    if (!strcmp(argv[i], "--reps") && i + 1 < argc) reps = std::max(10, atoi(argv[++i]));
  if (!ze_load()) {
    zlog::eprintf("cannot load Level Zero (ze_loader.dll / libze_loader.so.1, part of the Intel graphics driver)\n");
    return 1;
  }
  void* zl = plat::dl_loaded("ze_loader.dll", "libze_loader.so.1");
  zeDeviceCanAccessPeer_ = zl ? (PFN_canAccessPeer)plat::dl_sym(zl, "zeDeviceCanAccessPeer") : nullptr;
  ZE_CHECK(zeInit(1));
  uint32_t nd = 0;
  ZE_CHECK(zeDriverGet(&nd, nullptr));
  std::vector<ze_driver_handle_t> drvs(nd);
  ZE_CHECK(zeDriverGet(&nd, drvs.data()));
  // the driver with the most GPUs (one context holds them all; Intel's GPUs share one driver)
  ze_driver_handle_t drv = nullptr;
  std::vector<Gpu> gpus;
  std::vector<std::vector<Gpu>> by_drv(drvs.size());  // (every driver's GPUs, for the dma-buf pairs)
  for (size_t di = 0; di < drvs.size(); ++di) {
    ze_driver_handle_t d = drvs[di];
    uint32_t n = 0;
    if (zeDeviceGet(d, &n, nullptr) != 0 || !n) continue;
    std::vector<ze_device_handle_t> devs(n);
    zeDeviceGet(d, &n, devs.data());
    std::vector<Gpu> here;
    for (ze_device_handle_t x : devs) {
      Gpu g;
      g.dev = x;
      g.p.stype = ZE_STYPE_DEVICE_PROPERTIES;
      if (zeDeviceGetProperties(x, &g.p) != 0 || g.p.type != 1) continue;  // (1: GPU)
      uint32_t nm = 1;
      ze_device_memory_properties_t mp{};
      mp.stype = ZE_STYPE_DEVICE_MEMORY_PROPERTIES;
      if (zeDeviceGetMemoryProperties(x, &nm, &mp) == 0) g.mem = mp.totalSize;
      uint32_t ng = 0;
      zeDeviceGetCommandQueueGroupProperties(x, &ng, nullptr);
      std::vector<ze_command_queue_group_properties_t> gp(ng);
      for (auto& q : gp) q.stype = ZE_STYPE_COMMAND_QUEUE_GROUP_PROPERTIES;
      zeDeviceGetCommandQueueGroupProperties(x, &ng, gp.data());
      for (uint32_t i = 0; i < ng; ++i) {
        if (gp[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE) { g.compute_ord = i; break; }
      }
      for (uint32_t i = 0; i < ng; ++i)
        if ((gp[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY) && !(gp[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE)) {
          g.copy_ord = i;
          break;
        }
      here.push_back(g);
    }
    by_drv[di] = here;
    if (here.size() > gpus.size()) { gpus = here; drv = d; }
  }
  if (gpus.empty()) { zlog::eprintf("no Level Zero GPU found\n"); return 1; }
  printf("GPUs: %zu\n", gpus.size());
  for (size_t i = 0; i < gpus.size(); ++i) {
    const Gpu& g = gpus[i];
    printf("  GPU %zu: %s (device 0x%04x), %.1f GiB, %u EUs, copy engine %s\n", i, g.p.name, g.p.deviceId,
           g.mem / 1073741824.0, g.p.numSlices * g.p.numSubslicesPerSlice * g.p.numEUsPerSubslice,
           g.copy_ord != UINT32_MAX ? "yes" : "no");
  }
  ze_context_desc_t cd{ZE_STYPE_CONTEXT_DESC, nullptr, 0};
  ze_context_handle_t ctx = nullptr;
  ZE_CHECK(zeContextCreate(drv, &cd, &ctx));
  for (Gpu& g : gpus) {
    g.cl = make_list(ctx, g.dev, g.compute_ord);
    if (g.copy_ord != UINT32_MAX) g.cl_copy = make_list(ctx, g.dev, g.copy_ord);
    if (!g.cl) { zlog::eprintf("cannot create a command list on %s\n", g.p.name); return 1; }
  }

  const size_t small = 20 * 1024, big = (size_t)40 << 20;  // a token's sync (5120 floats) / a prompt chunk's rows
  std::vector<void*> dbuf(gpus.size(), nullptr);
  for (size_t i = 0; i < gpus.size(); ++i) {
    ze_device_mem_alloc_desc_t dd{ZE_STYPE_DEVICE_MEM_ALLOC_DESC, nullptr, 0, 0};
    ZE_CHECK(zeMemAllocDevice(ctx, &dd, big * 2, 64, gpus[i].dev, &dbuf[i]));
    const int zero = 0;
    zeCommandListAppendMemoryFill(gpus[i].cl, dbuf[i], &zero, 4, big * 2, nullptr, 0, nullptr);
    zeCommandListHostSynchronize(gpus[i].cl, UINT64_MAX);
  }
  void* host = nullptr;
  ze_host_mem_alloc_desc_t hd{ZE_STYPE_HOST_MEM_ALLOC_DESC, nullptr, 0};
  ZE_CHECK(zeMemAllocHost(ctx, &hd, big, 64, &host));

  // baseline: a 4-byte copy and the host seeing it complete (the floor of every sync below)
  printf("\nGPU 0 4-byte copy + host wait: %.1f us (the floor of every sync)\n",
         copy_us(gpus[0].cl, (char*)dbuf[0] + big, dbuf[0], 4, reps));
  // within one GPU (memory to memory): the reference for the links below
  {
    const double s = copy_us(gpus[0].cl, (char*)dbuf[0] + big, dbuf[0], small, reps);
    const double b = copy_us(gpus[0].cl, (char*)dbuf[0] + big, dbuf[0], big, std::max(10, reps / 20));
    printf("GPU 0 -> GPU 0 memory: 20 KB %.1f us, 40 MB %.2f ms (%.1f GB/s)\n", s, b / 1000, big / b / 1000);
  }

  // ---- host memory <-> each GPU, one way: what streaming MoE experts from RAM can get (Flash Next's 52 GB of experts
  // on a 24 GB card come over this link). Pinned host memory (zeMemAllocHost, what the engine stages through) and
  // ordinary pageable memory (VirtualAlloc; mmap on Linux), the compute queue and the copy engine, 40 MB and 256 MB; then every GPU
  // at once, host -> GPU (the RAM's and the PCIe root's shared limit). Medians of 20 / 5 copies.
  {
    const size_t huge = (size_t)256 << 20;
    void* pin = nullptr;
    ze_host_mem_alloc_desc_t hd2{ZE_STYPE_HOST_MEM_ALLOC_DESC, nullptr, 0};
    if (zeMemAllocHost(ctx, &hd2, huge, 64, &pin) != 0) pin = nullptr;
    void* page = plat::page_alloc(huge);
    if (pin) memset(pin, 1, huge);
    if (page) memset(page, 1, huge);  // (touched: every page present before the copies)
    std::vector<void*> dh(gpus.size(), nullptr);
    for (size_t i = 0; i < gpus.size(); ++i) {
      ze_device_mem_alloc_desc_t dd{ZE_STYPE_DEVICE_MEM_ALLOC_DESC, nullptr, 0, 0};
      if (zeMemAllocDevice(ctx, &dd, huge, 64, gpus[i].dev, &dh[i]) != 0) dh[i] = nullptr;
    }
    printf("\nhost memory <-> GPU, one way (GB/s; the link: PCIe 4.0 x8 ~13, 5.0 x8 ~26, 5.0 x16 ~52 at best)\n");
    printf("%-4s %-13s %-9s %-14s %10s %10s\n", "GPU", "queue", "host mem", "direction", "40 MB", "256 MB");
    for (size_t i = 0; i < gpus.size(); ++i) {
      if (!dh[i]) { printf("%-4zu cannot allocate 256 MB\n", i); continue; }
      struct Q { const char* name; ze_command_list_handle_t cl; };
      std::vector<Q> qs = {{"compute", gpus[i].cl}};
      if (gpus[i].cl_copy) qs.push_back({"copy engine", gpus[i].cl_copy});
      struct H { const char* name; void* p; };
      std::vector<H> hs;
      if (pin) hs.push_back({"pinned", pin});
      if (page) hs.push_back({"pageable", page});
      for (const Q& q : qs)
        for (const H& h : hs)
          for (int dir = 0; dir < 2; ++dir) {
            void* dst = dir ? h.p : dh[i];
            const void* src = dir ? dh[i] : h.p;
            const double a = copy_us(q.cl, dst, src, big, 20), b = copy_us(q.cl, dst, src, huge, 5);
            char ca[16], cb[16];
            if (a > 0) snprintf(ca, sizeof ca, "%.1f", big / a / 1000); else snprintf(ca, sizeof ca, "failed");
            if (b > 0) snprintf(cb, sizeof cb, "%.1f", huge / b / 1000); else snprintf(cb, sizeof cb, "failed");
            printf("%-4zu %-13s %-9s %-14s %10s %10s\n", i, q.name, h.name, dir ? "GPU -> host" : "host -> GPU", ca, cb);
          }
    }
    // every GPU at once, pinned host -> GPU, each on its copy engine (else its compute queue)
    if (pin && gpus.size() > 1) {
      std::vector<double> t;
      for (int r = 0; r < 8; ++r) {
        const double t0 = now_us();
        bool ok = true;
        for (size_t i = 0; i < gpus.size(); ++i)
          if (dh[i]) ok &= zeCommandListAppendMemoryCopy(gpus[i].cl_copy ? gpus[i].cl_copy : gpus[i].cl, dh[i], pin, huge, nullptr, 0, nullptr) == 0;
        for (size_t i = 0; i < gpus.size(); ++i)
          if (dh[i]) ok &= zeCommandListHostSynchronize(gpus[i].cl_copy ? gpus[i].cl_copy : gpus[i].cl, UINT64_MAX) == 0;
        if (!ok) { t.clear(); break; }
        if (r >= 2) t.push_back(now_us() - t0);
      }
      size_t n = 0;
      for (void* p : dh) n += p ? 1 : 0;
      if (t.empty()) printf("all %zu GPUs at once, host -> GPU: failed\n", n);
      else printf("all %zu GPUs at once, host -> GPU, 256 MB each: %.1f GB/s in total\n", n, n * huge / median(t) / 1000);
    }
    for (void* p : dh) if (p) zeMemFree(ctx, p);
    if (pin) zeMemFree(ctx, pin);
    plat::page_free(page, huge);
  }

  const bool one = gpus.size() == 1;
  if (one) printf("\nOne GPU: the pair below is GPU 0 to itself (checks the tool, not a link between GPUs)\n");
  printf("\n%-8s %-6s %-22s %12s %12s %10s\n", "pair", "peer", "path", "20 KB (us)", "40 MB (ms)", "GB/s");
  double best_small = 1e30;
  for (size_t a = 0; a < gpus.size(); ++a)
    for (size_t b = 0; b < gpus.size(); ++b) {
      if (a == b && !one) continue;
      uint8_t peer = 0;
      if (zeDeviceCanAccessPeer_) zeDeviceCanAccessPeer_(gpus[a].dev, gpus[b].dev, &peer);
      char pair[48];  // (two size_t of up to 20 digits: never cut)
      snprintf(pair, sizeof(pair), "%zu -> %zu", a, b);
      void* src = dbuf[a];
      void* dst = (char*)dbuf[b] + big;
      struct Path { const char* name; ze_command_list_handle_t cl; };
      std::vector<Path> direct = {{"direct, compute queue", gpus[a].cl}};
      if (gpus[a].cl_copy) direct.push_back({"direct, copy engine", gpus[a].cl_copy});
      for (const Path& p : direct) {
        const double s = copy_us(p.cl, dst, src, small, reps);
        const double bb = copy_us(p.cl, dst, src, big, std::max(10, reps / 20));
        if (s < 0 || bb < 0) {
          printf("%-8s %-6s %-22s %12s %12s %10s\n", pair, peer ? "yes" : "no", p.name, "failed", "failed", "-");
          continue;
        }
        best_small = std::min(best_small, s);
        printf("%-8s %-6s %-22s %12.1f %12.2f %10.1f\n", pair, peer ? "yes" : "no", p.name, s, bb / 1000, big / bb / 1000);
      }
      std::vector<Path> hosted = {{"via host, compute", nullptr}};
      if (gpus[a].cl_copy && gpus[b].cl_copy) hosted.push_back({"via host, copy engine", nullptr});
      for (size_t k = 0; k < hosted.size(); ++k) {
        ze_command_list_handle_t la = k ? gpus[a].cl_copy : gpus[a].cl, lb = k ? gpus[b].cl_copy : gpus[b].cl;
        const double s = via_host_us(la, lb, dst, host, src, small, reps);
        const double bb = via_host_us(la, lb, dst, host, src, big, std::max(10, reps / 20));
        if (s < 0 || bb < 0) {
          printf("%-8s %-6s %-22s %12s %12s %10s\n", pair, peer ? "yes" : "no", hosted[k].name, "failed", "failed", "-");
          continue;
        }
        best_small = std::min(best_small, s);
        printf("%-8s %-6s %-22s %12.1f %12.2f %10.1f\n", pair, peer ? "yes" : "no", hosted[k].name, s, bb / 1000,
               big / bb / 1000);
      }
    }

  // what it means for a 27B (64 layers) split over the GPUs: two syncs per layer and token
  if (!one && best_small < 1e29) {
    const double per_tok_ms = 128 * best_small / 1000;
    printf("\n27B tensor parallel: ~128 syncs per token x %.1f us = %.1f ms per token added", best_small, per_tok_ms);
    printf(" (one B60 generates a token of the 27B IQ3_S in ~46 ms)\n");
  }
#ifndef _WIN32
  cross_drivers(by_drv, drvs);
#endif
  printf("\nPlease paste this whole output into the GitHub issue.\n");
  for (void* p : dbuf) zeMemFree(ctx, p);
  zeMemFree(ctx, host);
  return 0;
}
