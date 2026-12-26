// A part of the Engine class (included in its body, zero/engine.h): the kernels of a first start after an update,
// compiled ahead on several threads (polar4079, #123: a B580 on Windows took 290-300 s at the first start after every
// update, its programs compiled one after another, each when its first launch needed it).
// Which kernels a model needs is known only by running it: the engine picks each form by weight type, GPU kind, rows
// and switches, and a MoE model's passes read the routing. So every engine keeps a list of the ones it made, by model,
// options and GPU, in kernels\lists\ (beside the driver folders of the kernel cache: a driver update keeps it). A start
// whose kernel sources or driver differ from the list's compiles the listed kernels first, with today's sources, on
// several threads, into the kernel cache; the load and the warm-up then find them there. A kernel the update added is
// compiled at its first launch, as before, and so is every kernel of a model's very first start.
// A list is a hint: a row that no longer builds, or that nothing asks for any more, costs its compile time and nothing
// else. What runs is always what ClRt::build finds under the hash of the source and options it asked for.
// A start that ends in the middle of this (the compiler crashed the process on a row, as in #229, or the system stopped
// it for memory) must not end the same way every time: a marker beside the list is there while the threads run. A start
// that finds one compiles nothing ahead, only what it asks for, and writes the list anew from that (the row that broke
// it may be one nothing asks for any more); the marker goes with that list's writing.
// ARC_KERNEL_THREADS=n: the threads (1: nothing ahead).
struct AheadRow {
  std::string which, name, defs;  // (Engine::kernel's arguments)
  std::string raw;                // (the options its kernel ended with when another build took its place: a spill's)
  long day = 0;                   // (the last day it was made, since 1970)
};
std::map<std::string, AheadRow> ahead_;  // (by the row's text without its day)
std::string ahead_stamp_;                // (the sources' and the driver's hash)
bool ahead_on_ = false, ahead_dirty_ = false, ahead_warm_ = false;

static long ahead_today() {
  return (long)(std::chrono::duration_cast<std::chrono::hours>(std::chrono::system_clock::now().time_since_epoch())
                    .count() / 24);
}
static std::string ahead_text(const AheadRow& r) { return r.which + "\t" + r.name + "\t" + r.defs + "\t" + r.raw; }
static std::string ahead_hex(const std::string& s) {
  char hex[17];
  snprintf(hex, sizeof hex, "%016llx", (unsigned long long)ClRt::fnv1a(s));
  return hex;
}
std::filesystem::path ahead_path() const {
  const std::string gpu = cl_.device_id.substr(0, cl_.device_id.find('|'));  // (its name without the driver)
  const std::string key = hp.arch + "|" + f_.path + warm_key_extra() + "|" + std::to_string(opt.mtp) + "|" +
                          opt.dflash + "|" + opt.dspark + "|" + std::to_string(opt.fn_precise) + "|" +
                          std::to_string(opt.tp_rank) + "/" + std::to_string(opt.tp_size) + "|" +
                          std::to_string(opt.pp_begin) + "-" + std::to_string(opt.pp_end) + "|" + gpu;
  return cl_.cache_dir.parent_path() / "lists" / (ahead_hex(key) + ".txt");
}
std::filesystem::path ahead_marker() const {
  std::filesystem::path p = ahead_path();
  return p.replace_extension(".busy");
}
// every kernel file's bytes and the driver, hashed: another value is an update
std::string ahead_stamp() const {
  std::vector<std::filesystem::path> files;
  std::error_code ec;
  for (std::filesystem::recursive_directory_iterator it(opt.kernel_dir, ec), end; !ec && it != end; it.increment(ec))
    if (it->path().extension() == ".cl") files.push_back(it->path());
  std::sort(files.begin(), files.end());
  std::string all = cl_.device_id;
  for (const auto& p : files) {
    std::ifstream f(p, std::ios::binary);
    all.append(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
  }
  return ahead_hex(all);
}
static int ahead_threads() {
  if (const char* e = getenv("ARC_KERNEL_THREADS")) return std::clamp(atoi(e), 1, 64);
  return std::clamp(plat::physical_cores(), 1, 8);
}

// Before the first kernel (build_kernels, its sources read): the list read, and after an update its kernels compiled
void compile_ahead() {
  if (ahead_on_ || opt.dry || cl_.cache_dir.empty()) return;
  ahead_on_ = true;
  ahead_stamp_ = ahead_stamp();
  std::string stamp;
  {
    std::ifstream f(ahead_path(), std::ios::binary);
    std::string line;
    if (!f || !std::getline(f, stamp)) return;
    while (std::getline(f, line)) {
      std::vector<std::string> c(1);
      for (char ch : line)
        if (ch == '\t') c.emplace_back();
        else c.back() += ch;
      if (c.size() != 5) continue;  // (a damaged line)
      AheadRow r{c[1], c[2], c[3], c[4], atol(c[0].c_str())};
      ahead_.emplace(ahead_text(r), std::move(r));
    }
  }
  std::error_code ec0;
  const std::filesystem::path marker = ahead_marker();
  if (std::filesystem::exists(marker, ec0)) {
    LOG_WRN("inferzero: the last start ended while it compiled kernels ahead: this one compiles them one by one, as "
            "it needs them\n");
    ahead_.clear();
    return;
  }
  const int want = std::min(ahead_threads(), (int)ahead_.size());
  const bool emptied = !std::filesystem::exists(cl_.cache_dir, ec0) || std::filesystem::is_empty(cl_.cache_dir, ec0);
  if ((stamp == ahead_stamp_ && !emptied) || want < 2) return;
  // (one engine at a time: a split model's shards need the same kernels, the second finds the first one's in the cache)
  static std::mutex one;
  std::lock_guard<std::mutex> g(one);
  if (FILE* f = plat::fopen_path(marker, "wb")) fclose(f);
  std::vector<const AheadRow*> rows;
  for (const auto& kv : ahead_) rows.push_back(&kv.second);
  const auto t0 = std::chrono::steady_clock::now();
  std::mutex mu;  // (kernel_source reads files into members at their first use)
  std::set<std::string> taken;
  std::atomic<size_t> at{0}, done{0};
  std::atomic<int> made{0}, failed{0};
  zrt::Dev* const dev = &zrt::D();
  auto work = [&](int id) {
    zrt::cur = dev;  // (this engine's GPU, for the register file's rule)
    for (;;) {
      // (the compiler takes several hundred MB a thread: with little RAM left only the first one goes on, and each
      //  further one needs room for those before it, which may not have taken theirs yet)
      if (id > 0 && plat::ram_available() < (3ull << 30) + ((uint64_t)id << 29)) return;
      const size_t i = at++;
      if (i >= rows.size()) return;
      try {
        const AheadRow& r = *rows[i];
        std::string src, opts;
        std::filesystem::path path;
        bool have = true;
        {
          std::lock_guard<std::mutex> l(mu);
          src = kernel_source(r.which, r.defs, r.name.c_str(), opts);
          opts = r.raw.empty() ? ClRt::build_opts(opts, false) : r.raw;
          path = cl_.bin_path(src, opts);
          have = !taken.insert(path.string()).second;
        }
        std::error_code ec;
        if (!have && !std::filesystem::exists(path, ec)) {
          const ClRt::BuildBeat beat;
          cl_int err = 0;
          std::string log;
          const std::vector<uint8_t> bin = cl_.compile_native(src, opts, err, log);
          if (err == 0 && !bin.empty()) cl_.save_bin(path, bin), ++made;
          else ++failed;
        }
      } catch (const std::exception&) {  // (a kernel file or a block of one that is gone: a row of an older version)
        ++failed;
      }
      std::lock_guard<std::mutex> l(mu);
      if (made > 0) loadp::step("compiling kernels (first start after an update)", (double)++done, (double)rows.size());
      else ++done;
    }
  };
  std::vector<std::thread> th;
  try {
    for (int t = 1; t < want; ++t) th.emplace_back(work, t);
  } catch (const std::system_error&) {  // (no more threads: the ones there are)
  }
  work(0);
  for (auto& t : th) t.join();
  zrt::cur = dev;
  std::filesystem::remove(marker, ec0);
  if (made > 0)
    LOG_INF("inferzero: %d kernels compiled ahead on %d threads in %.1f s (first start after an update; "
            "ARC_KERNEL_THREADS)\n", made.load(), (int)th.size() + 1,
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  if (failed > 0)
    LOG_DBG("inferzero: %d listed kernels no longer build: compiled when needed, if at all\n", failed.load());
}

// Engine::kernel made one: into the list (its file written at the warm-up's end, then at each new one)
void ahead_note(const std::string& which, const std::string& defs, const char* name, const std::string& opts,
                const std::string& ended) {
  if (!ahead_on_) return;
  AheadRow r{which, name, defs, ended == ClRt::build_opts(opts, false) ? std::string() : ended, ahead_today()};
  const std::string text = ahead_text(r);
  if (std::count(text.begin(), text.end(), '\t') != 3 || text.find('\n') != std::string::npos) return;
  if (!r.raw.empty()) {  // (the build it replaced is compiled first: a row of its own)
    AheadRow own = r;
    own.raw.clear();
    ahead_[ahead_text(own)] = own;
  }
  const bool fresh = !ahead_.count(text);
  ahead_[text] = std::move(r);
  ahead_dirty_ = true;
  if (fresh && ahead_warm_) ahead_save();
}
void ahead_save() {
  if (!ahead_on_ || !ahead_dirty_) return;
  ahead_dirty_ = false;
  const std::filesystem::path path = ahead_path(), tmp = kcache_tmp(path);
  std::error_code ec;
  std::filesystem::create_directories(path.parent_path(), ec);
  bool ok = false;
  {
    std::ofstream o(tmp, std::ios::binary);
    o << ahead_stamp_ << "\n";
    const long old = ahead_today() - 60;  // (not made for 60 days: another version's)
    for (const auto& kv : ahead_)
      if (kv.second.day >= old) o << kv.second.day << "\t" << kv.first << "\n";
    o.close();
    ok = !o.fail();
  }
  if (ok) std::filesystem::rename(tmp, path, ec);
  if (!ok || ec) std::filesystem::remove(tmp, ec);
  else std::filesystem::remove(ahead_marker(), ec);  // (this start came through)
}
