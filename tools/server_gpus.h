// serverz --list-gpus [--json]: this computer's GPUs for the launchers' list (docs/launcher-design.md, "Choosing the
// GPUs from a list"). Properties only: no engine, no context, nothing allocated or launched, so it answers beside a
// running server and after a GPU hang too. It always ends with the list and code 0: without a GPU or a driver the list
// is empty and "error" says why; a driver that does not answer in 20 s is given up on.
// The numbers are ARC_GPU_ORDER's (-GpuOrder / --gpu-order), ClRt::numbered_gpus: the first GPU driver's own list, then
// the next driver's.
#pragma once
#include "../src/pcie_link.h"

namespace gpulist {

struct Gpu {
  int number = 0;
  int driver = 0;  // (a tensor split takes cards of one driver and one device ID)
  std::string name, pci;
  uint32_t id = 0;
  bool integrated = false;
  uint64_t total = 0, free = 0;  // (bytes; free 0: not known. An iGPU: the share of the RAM its driver gives)
  pcie::Link link;               // (Linux; all 0 where it cannot be read)
  bool sysman = false;           // (free is Sysman's, over every program)
  double h2d = 0, d2h = 0;       // (GB/s, as gpu_order.txt keeps them from an earlier start; 0: never timed)
};
struct List {
  std::vector<Gpu> gpus;
  int start = -1;  // (the number of the card a start with nothing chosen uses; -1: no GPU)
  bool order_set = false;  // (ARC_GPU_ORDER is set)
  std::string error;
};

// what is free of a GPU's memory now, other programs' use counted: Sysman, else Windows' own figure, else 0
static uint64_t free_memory(ze_device_handle_t d, Gpu& g) {
  if (g.integrated) return std::min<uint64_t>(g.total, plat::ram_available_gpu());
  uint64_t f = 0, t = 0;
  g.sysman = ze_sysman_mem(d, f, t);
  if (g.sysman) return std::min(f, g.total);
  std::string name;
  zrt::dev0.dev = d;  // (the budget is read for this thread's GPU; the runtime is not started here)
  const bool ok = zrt::video_budget_this(f, t, name);
  zrt::dev0.dev = nullptr;
  return ok && f > t ? std::min(f - t, g.total) : 0;
}

// the links an earlier start timed ("GPU 0 0000:04:00.0/e20b: host -> 14.1, -> host 14.3 GB/s; ...")
static void timed_links(const std::string& note, const std::vector<gpuorder::Gpu>& ids, std::vector<Gpu>& gpus) {
  for (size_t k = 0; k < ids.size() && k < gpus.size(); ++k) {
    const size_t at = note.find(ids[k].id + ": host -> ");
    if (at == std::string::npos) continue;
    double a = 0, b = 0;
    if (sscanf(note.c_str() + at + ids[k].id.size(), ": host -> %lf, -> host %lf", &a, &b) == 2)
      gpus[k].h2d = a, gpus[k].d2h = b;
  }
}

static List read() {
  List l;
  plat::set_env("ZES_ENABLE_SYSMAN", "1");  // (this process alone: the free memory, before zeInit)
  if (!ze_load()) {
    l.error = "no Level Zero runtime: install Intel's graphics driver";
    return l;
  }
  const auto all = zeInit(1) == ZE_RESULT_SUCCESS ? ClRt::numbered_gpus()
                                                  : std::vector<std::pair<ze_device_handle_t, ze_driver_handle_t>>{};
  std::vector<ze_device_handle_t> first;  // (the first driver's, whose alike cards are ordered by their links)
  int driver = -1;
  for (size_t i = 0; i < all.size(); ++i) {
    if (i == 0 || all[i].second != all[i - 1].second) ++driver;
    if (driver == 0) first.push_back(all[i].first);
    ze_device_properties_t p{};
    p.stype = ZE_STYPE_DEVICE_PROPERTIES;
    if (zeDeviceGetProperties(all[i].first, &p) != ZE_RESULT_SUCCESS || p.type != 1) continue;
    Gpu g;
    char a[24];
    ze_pci_address(all[i].first, a, sizeof a);
    g.number = (int)i, g.driver = driver;
    g.name = p.name, g.pci = a, g.id = p.deviceId, g.integrated = (p.flags & 1u) != 0;
    uint32_t nm = 1;
    ze_device_memory_properties_t mp{};
    mp.stype = ZE_STYPE_DEVICE_MEMORY_PROPERTIES;
    if (zeDeviceGetMemoryProperties(all[i].first, &nm, &mp) == ZE_RESULT_SUCCESS) g.total = mp.totalSize;
    g.free = free_memory(all[i].first, g);
#ifndef _WIN32
    if (!g.integrated && !g.pci.empty()) g.link = pcie::read(std::filesystem::path("/sys/bus/pci/devices") / g.pci);
#endif
    l.gpus.push_back(g);
  }
  if (!l.gpus.empty()) {
    // (as ClRt::ze_start picks GPU 0: ARC_GPU_ORDER's first, else alike cards' best link where an earlier start
    //  timed it, else the driver's first. Never timed here: that is GPU work)
    const std::vector<int>& set = ClRt::gpu_order();
    l.order_set = !set.empty();
    l.start = l.order_set && set[0] >= 0 && set[0] < (int)all.size() ? set[0] : 0;
    std::vector<gpuorder::Gpu> ids(first.size());
    std::string key, note;
    std::vector<int> o;
    if (first.size() > 1 && ClRt::alike_cards(all[0].second, first, ids, key) &&
        gpuorder::load(app_dir() / "gpu_order.txt", key, first.size(), o, &note)) {
      if (!l.order_set) l.start = o[0];
      timed_links(note, ids, l.gpus);
    }
  }
  if (l.gpus.empty()) l.error = "no Intel GPU found through its driver";
  return l;
}

// a saved --list-gpus --json as the list (tests: cards this computer does not have)
static List from_file(const std::string& path) {
  List l;
  std::ifstream f(path);
  std::stringstream ss;
  ss << f.rdbuf();
  try {
    const Json j = Json::parse(ss.str());
    for (const Json& x : j["gpus"].items()) {
      Gpu g;
      g.number = (int)x["number"].as_number(), g.driver = (int)x["driver"].as_number();
      g.name = x["name"].str(), g.pci = x["pci"].str();
      g.id = (uint32_t)strtoul(x["id"].str().c_str(), nullptr, 16);
      g.integrated = x["integrated"].as_bool();
      g.total = (uint64_t)x["total_bytes"].as_number(), g.free = (uint64_t)x["free_bytes"].as_number();
      l.gpus.push_back(g);
    }
  } catch (const std::exception& e) {
    l.error = path + ": " + e.what();
  }
  if (l.gpus.empty() && l.error.empty()) l.error = path + ": no GPUs in it";
  return l;
}

static void print(const List& l, bool json) {
  const double G = 1073741824.0;
  if (json) {
    Json out = Json::object(), a = Json::array();
    for (const Gpu& g : l.gpus) {
      Json j = Json::object();
      char id[16];
      snprintf(id, sizeof id, "0x%04x", g.id);
      j.set("number", g.number);
      j.set("driver", g.driver);
      j.set("name", g.name);
      j.set("pci", g.pci);
      j.set("id", std::string(id));
      j.set("integrated", g.integrated);
      j.set("total_bytes", (double)g.total);
      j.set("free_bytes", g.free ? Json((double)g.free) : Json());
      j.set("pcie_gen", g.link.gen);
      j.set("pcie_width", g.link.width);
      j.set("pcie_max_gen", g.link.max_gen);
      j.set("pcie_max_width", g.link.max_width);
      j.set("to_gpu_gbps", g.h2d);
      j.set("from_gpu_gbps", g.d2h);
      a.push(j);
    }
    out.set("gpus", a);
    out.set("start", l.start);
    out.set("order_set", l.order_set);
    if (!l.error.empty()) out.set("error", l.error);
    printf("%s\n", out.dump().c_str());
    return;
  }
  for (const Gpu& g : l.gpus) {
    printf("%2d  %s  %s  %.1f GiB", g.number, g.pci.c_str(), g.name.c_str(), g.total / G);
    if (g.free) printf(", %.1f free", g.free / G);
    if (g.integrated) printf(", built in");
    else if (g.link.gen) printf(", PCIe %d.0 x%d", g.link.gen, g.link.width);
    else if (g.h2d > 0) printf(", %.1f GB/s to it, %.1f back", g.h2d, g.d2h);
    printf("%s\n", g.number == l.start ? "  <- a start uses this one" : "");
  }
  if (!l.error.empty()) printf("%s\n", l.error.c_str());
}

#ifndef _WIN32
// (a driver that crashes while it starts, as compute-runtime 26 does with a ZE_AFFINITY_MASK naming no card: the list
//  is empty then, not a crash report. write() alone: nothing else is safe in a signal handler)
static bool crash_json = false;
static void on_crash(int) {
  const char* t = crash_json ? "{\"gpus\":[],\"start\":-1,\"order_set\":false,"
                               "\"error\":\"the graphics driver crashed\"}\n"
                             : "the graphics driver crashed\n";
  const ssize_t w = write(1, t, strlen(t));
  _exit(w < 0 ? 1 : 0);
}
#endif
static int run(bool json) {
#ifndef _WIN32
  crash_json = json;
  std::signal(SIGSEGV, on_crash);
  std::signal(SIGABRT, on_crash);
#endif
  static std::atomic<bool> done{false};
  std::thread([json] {
    for (int i = 0; i < 200 && !done.load(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(100));
    if (done.exchange(true)) return;
    List l;
    l.error = "the graphics driver did not answer in 20 seconds";
    print(l, json);
    fflush(stdout);
    _Exit(0);
  }).detach();
  const List l = read();
  if (done.exchange(true)) std::this_thread::sleep_for(std::chrono::seconds(5));  // (the watch printed: it ends us)
  print(l, json);
  fflush(stdout);
  _Exit(0);  // (no driver clean-up: a broken one could still hold the end)
}

}  // namespace gpulist
