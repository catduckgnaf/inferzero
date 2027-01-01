// inferzero driver: feeds token ids, prints top logits and a greedy continuation; or benchmarks prefill.
// usage (every option: runz --help):
//   runz model.gguf (PROMPT | --text-file F | --tokens 1,2,3 | --tokens-file ids.txt) [--n 16] [--prof] [--chunk N] [--ctx N]
//   runz model.gguf --bench-pp 2048 [--prof]
#include "../src/full_speed.h"
#include "../src/find_dir.h"  // (zero/kernels: the program's own folder first, as serverz does)
#include "engine.h"  // inferzero (Level Zero)
#include "mtp_generation.h"
#include "../src/tokenizer.h"
#include "../tools/sampler.h"  // (--sample-check: the server's sampler on compacted rows)
#include <cstdio>
#include <cwctype>
#include <fstream>
#include <map>
#include <sstream>
#ifdef _WIN32
#include <io.h>
#include <tlhelp32.h>
#else
#include <fcntl.h>
#endif

// A file runz writes (--dump-logits, --dump-ids, the KL references): opened, then closed with every write checked. A
// full disk ended runs with code 0 and an empty or cut file (2026-12-25), which a comparison then read as a result.
// Both throw, so main says it and ends with code 1.
static FILE* open_out(const std::string& path, const char* mode = "wb") {
  FILE* f = fopen(path.c_str(), mode);
  if (!f) throw std::runtime_error("cannot write " + path);
  return f;
}
static void close_out(FILE*& f, const std::string& path) {
  if (!f) return;
  const bool bad = ferror(f) != 0;
  const bool closed = fclose(f) == 0;  // (the last buffered bytes are written here)
  f = nullptr;
  if (bad || !closed) throw std::runtime_error("cannot write all of " + path + " (is the disk full?)");
}
// (closed without the check where another error is on its way)
struct OutGuard {
  FILE*& f;
  ~OutGuard() { if (f) fclose(f); }
};

static std::vector<int> parse_ids(const std::string& s) {
  std::vector<int> v;
  std::stringstream ss(s);
  std::string tok;
  while (std::getline(ss, tok, ',')) if (!tok.empty() && tok != "\r" && tok != "\n") v.push_back(std::stoi(tok));
  return v;
}

// --kl-ref's reference: either every position's log-probs over the vocabulary (f32, tools/ref_forward REF_ALL), or the
// compact form (2026-11-19, bench/prompts/refs): "IZKL", version 1, V, positions, K (uint32 each), then per position K
// token ids (int32), their log-probs (f32) and the log of the probability left to the other tokens (f32). The compact
// form is read into full rows with the tokens outside the top K at a sentinel (-1e37, which the KL loops skip as they
// skip a log-prob of -inf), and the rest's mass kept per row: kl_tail adds it as one bucket against the model's own
// probability outside those K tokens. The top token and the margins are exact; the KL is the full one's with the tail
// taken as one bucket (a lower bound: the tail's own spread is not seen; 2 % low at K = 512). ~1 MB a prompt instead of ~250 MB.
// Empty on a read error.
static std::vector<float> g_ref_tail;  // (the compact reference's log rest mass per position; empty for a full one)
static const float* g_ref_base = nullptr;
static size_t g_ref_v = 0;
static double kl_tail(const float* l, const float* rr) {
  if (g_ref_tail.empty() || !g_ref_base) return 0.0;
  const size_t r = (size_t)(rr - g_ref_base) / g_ref_v;
  if (r >= g_ref_tail.size() || !(g_ref_tail[r] > -1e30f)) return 0.0;
  double mx = l[0];
  for (size_t i = 1; i < g_ref_v; ++i) mx = std::max(mx, (double)l[i]);
  double z = 0, qtop = 0;
  for (size_t i = 0; i < g_ref_v; ++i) {
    const double e = std::exp((double)l[i] - mx);
    z += e;
    if (rr[i] > -1e36f) qtop += e;
  }
  const double pt = std::exp((double)g_ref_tail[r]), qt = std::max(1.0 - qtop / z, 1e-30);
  return pt * ((double)g_ref_tail[r] - std::log(qt));
}
static std::vector<float> read_kl_ref(const std::string& path, size_t V) {
  std::vector<float> ref;
  FILE* fi = fopen(path.c_str(), "rb");
  if (!fi) return ref;
  char magic[4] = {};
  uint32_t h[4] = {};
  if (fread(magic, 1, 4, fi) == 4 && memcmp(magic, "IZKL", 4) == 0) {
    if (fread(h, 4, 4, fi) != 4 || h[0] != 1 || h[1] != V || h[3] == 0 || h[3] >= V) { fclose(fi); return ref; }
    g_ref_tail.clear();
    const size_t npos = h[2], K = h[3];
    ref.resize(npos * V);
    std::vector<int32_t> ids(K);
    std::vector<float> lp(K);
    for (size_t r = 0; r < npos; ++r) {
      float tail = 0;
      if (fread(ids.data(), 4, K, fi) != K || fread(lp.data(), 4, K, fi) != K || fread(&tail, 4, 1, fi) != 1) {
        ref.clear();
        break;
      }
      float* row = ref.data() + r * V;
      std::fill(row, row + V, -1e37f);
      g_ref_tail.push_back(tail);
      for (size_t k = 0; k < K; ++k)
        if (ids[k] >= 0 && (size_t)ids[k] < V) row[ids[k]] = lp[k];
    }
    fclose(fi);
    if (ref.empty()) g_ref_tail.clear();
    g_ref_base = ref.data(), g_ref_v = V;  // (kl_tail's rows: the vector's buffer moves with it, not copied)
    return ref;
  }
  plat::fseek64(fi, 0, SEEK_END);  // (64-bit: references of more than 2 GB)
  ref.resize((size_t)plat::ftell64(fi) / 4);
  plat::fseek64(fi, 0, SEEK_SET);
  if (fread(ref.data(), 4, ref.size(), fi) != ref.size()) ref.clear();
  fclose(fi);
  return ref;
}
// (ARC_KL_FLIPS=1, --kl-ref: a position whose top token is not the reference's, with the reference's top two, their
//  margin in log-prob, and where our pick stands in the reference: a near-tie (margin ~0) or a real miss. 2026-11-19,
//  for Flash Next's same-top-token rule on discrete cards)
// (the same-top-token share without the reference's near-ties, the user's rule of 2026-11-24: a position whose
//  reference top two are within ARC_KL_TIE nats (default 0.08) is left out of the share; the KL counts every position.
//  kl_flip tallies it for every position, kl_ties() prints it and starts again)
struct KlTies { size_t n = 0, ok = 0; };
static KlTies g_kl_ties;
// (the decode path's second half apart, positions from g_kl_tail_from: a change that acts on the last keys only, as
//  ARC_KV_V4R_WIN's window, covers every key of the early positions; 2026-12-10)
static KlTies g_kl_tail;
static size_t g_kl_tail_from = (size_t)-1;
static double kl_tie_margin() {
  static const double m = getenv("ARC_KL_TIE") ? atof(getenv("ARC_KL_TIE")) : 0.08;
  return m;
}
static std::string kl_ties() {
  char b[160];
  snprintf(b, sizeof b, ", without near-ties (ref top-2 margin < %.2f): %zu / %zu (%.1f %%)", kl_tie_margin(), g_kl_ties.ok,
           g_kl_ties.n, g_kl_ties.n ? 100.0 * (double)g_kl_ties.ok / (double)g_kl_ties.n : 0.0);
  g_kl_ties = KlTies();
  return b;
}
static void kl_flip(size_t pos, const float* l, const float* rr, size_t V) {
  static const bool on = getenv("ARC_KL_FLIPS") && atoi(getenv("ARC_KL_FLIPS")) != 0;
  const size_t te = std::max_element(l, l + V) - l, t1 = std::max_element(rr, rr + V) - rr;
  size_t t2 = t1 == 0 ? 1 : 0;
  for (size_t i = 0; i < V; ++i)
    if (i != t1 && rr[i] > rr[t2]) t2 = i;
  if ((double)rr[t1] - rr[t2] >= kl_tie_margin()) {
    ++g_kl_ties.n;
    g_kl_ties.ok += te == t1 ? 1 : 0;
    if (pos >= g_kl_tail_from) {
      ++g_kl_tail.n;
      g_kl_tail.ok += te == t1 ? 1 : 0;
    }
  }
  if (!on || te == t1) return;
  printf("flip pos %zu: ref top %zu (p %.4f), 2nd %zu (p %.4f), margin %.4f | inferzero top %zu (ref p %.4f)\n", pos, t1,
         std::exp((double)rr[t1]), t2, std::exp((double)rr[t2]), (double)rr[t1] - rr[t2], te, std::exp((double)rr[te]));
}
// ARC_KL_SHOW=x: a position whose KL is above x, with the reference's top-2 margin in nats (path: which of a split
// run's two passes, "" where there is one)
static void kl_show(size_t pos, double kl, const float* rr, size_t V, const char* path) {
  static const char* const e = getenv("ARC_KL_SHOW");
  static const double x = e ? atof(e) : 0.0;
  if (!e || !(kl > x)) return;
  const size_t t1 = std::max_element(rr, rr + V) - rr;
  float s2 = -INFINITY;
  for (size_t i = 0; i < V; ++i)
    if (i != t1) s2 = std::max(s2, rr[i]);
  printf("%spos %zu KL %.3f, ref top-2 margin %.4f\n", path, pos, kl, (double)rr[t1] - s2);
}
static void top_k(const std::vector<float>& logits, int k, std::vector<std::pair<int, float>>& out) {
  std::vector<int> idx(logits.size());
  for (size_t i = 0; i < idx.size(); ++i) idx[i] = (int)i;
  std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) { return logits[a] > logits[b]; });
  float mx = logits[idx[0]];
  double z = 0;
  for (float l : logits) z += std::exp((double)l - mx);
  out.clear();
  for (int i = 0; i < k; ++i) out.push_back({idx[i], (float)(std::exp((double)logits[idx[i]] - mx) / z)});
}

// Other processes on the iGPU (serverz / another runz, llama.cpp) share its time and its memory, so speeds measured while one of
// them runs are not representative: a small model generated 8 tok/s with --mtp (23 alone) while a 27B server
// processed a prompt, and its load took 10-40 s instead of 2 s with an idle 27B server loaded.
static void warn_gpu_neighbours() {
#ifndef _WIN32
  // (Linux: the processes' names in /proc/<pid>/comm, "serverz", "runz", "llama-...")
  std::string found;
  std::error_code ec;
  const std::string me = std::to_string(plat::process_id());
  // (the error_code forms throughout: a process ending during the walk must not end runz with an exception)
  for (std::filesystem::directory_iterator it("/proc", ec), end; !ec && it != end; it.increment(ec)) {
    const std::filesystem::path& d = it->path();
    const std::string pid = d.filename().string();
    if (pid.empty() || pid.find_first_not_of("0123456789") != std::string::npos || pid == me) continue;
    std::ifstream f(d / "comm");
    std::string n;
    if (!std::getline(f, n)) continue;
    if (n == "serverz" || n == "runz" || n.rfind("llama-", 0) == 0) found += (found.empty() ? "" : ", ") + n + " (pid " + pid + ")";
  }
#else
  HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
  if (snap == INVALID_HANDLE_VALUE) return;
  PROCESSENTRY32W pe{};
  pe.dwSize = sizeof(pe);
  std::string found;
  for (BOOL ok = Process32FirstW(snap, &pe); ok; ok = Process32NextW(snap, &pe)) {
    if (pe.th32ProcessID == GetCurrentProcessId()) continue;
    std::string n;
    for (const wchar_t* c = pe.szExeFile; *c; ++c) n.push_back((char)towlower(*c));
    if (n == "serverz.exe" || n == "runz.exe" || n.rfind("llama-", 0) == 0)
      found += (found.empty() ? "" : ", ") + n + " (pid " + std::to_string(pe.th32ProcessID) + ")";
  }
  CloseHandle(snap);
#endif
  if (!found.empty()) {
    zlog::eprintf("note: other GPU processes are running: %s. They share the iGPU and its memory, so the speeds "
                    "measured now are not representative.\n", found.c_str());
    Engine::peaks_keep = false;  // (--prof's int8 peak probed now is used but not kept: audit 2026-11-30 #2)
  }
}

// the read bandwidth measured once per engine (Engine::read_gbs), 0 when it could not be measured. Per engine, not
// once per process: a split's stages and shards are other GPUs, each measured on its own (the caller sets zrt::cur to
// that engine's GPU; audit 2026-11-30 #1)
static double peak_gbs(Engine& eng) {
  static std::map<const Engine*, double> known;
  auto it = known.find(&eng);
  if (it != known.end()) return it->second;
  double peak = 0;
  const bool prof = eng.profile;
  eng.profile = false;  // (its own launches are no kernel of the model's: not in the profile)
  try { peak = eng.read_gbs(); } catch (const std::exception&) { peak = 0; }  // (no room left for its buffer)
  eng.profile = prof;
  return known[&eng] = peak;
}
// this engine's GPU's int8 peaks {DP4a, XMX} (Engine::int8_tops: measured once per device and driver and kept in the
// data folder), 0 where not measured
static std::pair<double, double> peak_tops(Engine& eng) {
  static std::map<const Engine*, std::pair<double, double>> known;
  auto it = known.find(&eng);
  if (it != known.end()) return it->second;
  std::pair<double, double> v{0, 0};
  const bool prof = eng.profile;
  eng.profile = false;  // (its own launches are no kernel of the model's)
  try { v = eng.int8_tops(); } catch (const std::exception&) { v = {0, 0}; }
  eng.profile = prof;
  return known[&eng] = v;
}
// this engine's GPU's f32 peak in TFLOPS (Engine::f32_tflops: measured once per device in a process), 0 where not
static double peak_f32(Engine& eng) {
  static std::map<const Engine*, double> known;
  auto it = known.find(&eng);
  if (it != known.end()) return it->second;
  double v = 0;
  const bool prof = eng.profile;
  eng.profile = false;  // (its own launches are no kernel of the model's)
  try { v = eng.f32_tflops(); } catch (const std::exception&) { v = 0; }
  eng.profile = prof;
  return known[&eng] = v;
}
// whether some kernel of the profile counted operations of a kind (no probe for a kind nothing counted)
static bool prof_any(const std::map<std::string, double>& m) {
  for (auto& [n, o] : m) if (o > 0) return true;
  return false;
}
static bool prof_has_ops(Engine& eng) { return prof_any(eng.prof_ops) || prof_any(eng.prof_ops_x) || prof_any(eng.prof_ops_h); }
// the profile header's " and their share of this GPU's measured int8 TOPS (D on DP4a[, X on XMX])[, f32 TFLOPS]", or
// nothing when no row has operations or the peaks were not measured
// (2026-12-08, docs/kernel-limits.md: f32 for the float kernels, f16 on XMX against half the XMX int8 peak)
static std::string tops_note(Engine& eng) {
  const bool i8 = prof_has_ops(eng), f = prof_any(eng.prof_ops_f);
  if (!i8 && !f) return "";
  const auto [dp4a, xmx] = i8 ? peak_tops(eng) : std::pair<double, double>{0, 0};
  const double f32 = f ? peak_f32(eng) : 0;
  if (dp4a <= 0 && f32 <= 0) return "";
  char s[320];  // (the fixed text is ~120 characters: 128 cut the XMX figure off, audit 2026-12-01)
  int k = snprintf(s, sizeof s, " (the products as launched, tokens padded to the tile) and their share of this GPU's measured peaks:");
  if (dp4a > 0) k += snprintf(s + k, sizeof s - k, " int8 %.1f TOPS on DP4a", dp4a);
  if (xmx > 0) k += snprintf(s + k, sizeof s - k, ", %.1f on XMX (f16 on XMX: half)", xmx);
  if (f32 > 0) snprintf(s + k, sizeof s - k, "%s f32 %.2f TFLOPS", dp4a > 0 ? "," : "", f32);
  return s;
}
// the profile header's read bandwidth: "measured N GB/s", or "read bandwidth (not measured)" when the probe could not run
static std::string gbs_note(Engine& eng) {
  const double p = peak_gbs(eng);
  if (p <= 0) return "read bandwidth (not measured)";
  char s[64];
  snprintf(s, sizeof s, "measured %.0f GB/s", p);
  return s;
}
// " (P % of this GPU's measured N GB/s)": the read bandwidth measured once on this machine (Engine::read_gbs)
static std::string peak_note(Engine& eng, double gbs) {
  const double peak = peak_gbs(eng);
  // (a pass that read its weights faster than the probe's figure: the probe timed something else, so no figure; #45, #80)
  if (peak <= 0 || gbs > peak * 1.1) return "";
  char s[96];
  snprintf(s, sizeof(s), " (%.0f %% of this GPU's measured %.0f GB/s)", gbs / peak * 100, peak);
  return s;
}

// --prof / --prof-gen's bytes per kernel (Engine::launch_bytes, logging only): "  B MB a call, G GB/s, P % of the
// measured peak[, T TOPS]". G is the bytes every call read and wrote at least once over its GPU time, so it is the least
// it moved (a GEMM's tiles re-read through the caches). Where only some of a kernel's launches know their bytes, the
// figure would mix them: "  (bytes for k of n launches)"; where none does, "  -"
static std::string prof_bw(Engine& e, const std::string& n, double ms) {
  const int nb = e.prof_nb.count(n) ? e.prof_nb[n] : 0, nn = e.prof_n[n];
  if (nb == 0) return "  -";
  if (nb != nn) return "  (bytes for " + std::to_string(nb) + " of " + std::to_string(nn) + " launches)";
  const double bytes = e.prof_bytes[n], od = e.prof_ops[n], ox = e.prof_ops_x[n], s = ms / 1000.0, peak = peak_gbs(e);
  const double of = e.prof_ops_f[n], oh = e.prof_ops_h[n];  // (float on the vector engines; f16 on XMX)
  char b[200];
  int k = snprintf(b, sizeof b, "  %8.3f MB a call  %7.1f GB/s", bytes / nb / 1e6, s > 0 ? bytes / s / 1e9 : 0.0);
  if (peak > 0 && s > 0) k += snprintf(b + k, sizeof b - k, "  %4.0f %%", bytes / s / 1e9 / peak * 100);
  if (od + ox + of + oh > 0 && s > 0) {
    // (the kinds: int8 on DP4a / XMX, f32 for float on the vector engines, f16 XMX)
    std::string kinds;
    for (const auto& [o, nm] : {std::pair<double, const char*>{od, "DP4a"}, {ox, "XMX"}, {of, "f32"}, {oh, "f16 XMX"}})
      if (o > 0) kinds += (kinds.empty() ? " " : "+") + std::string(nm);
    if (kinds == " DP4a") kinds.clear();  // (int8 on DP4a alone: as before)
    k += snprintf(b + k, sizeof b - k, "  %6.2f TOPS%s", (od + ox + of + oh) / s / 1e12, kinds.c_str());
    // (the share: the time the operations need at their engines' peaks over the time they took; launches on DP4a
    //  against its peak, on XMX against XMX's, so a kernel whose launches took either is measured right; float
    //  against the f32 peak, f16 on XMX against half of XMX's int8 peak)
    const auto [pd, px] = od + ox + oh > 0 ? peak_tops(e) : std::pair<double, double>{0, 0};
    const double pf = of > 0 ? peak_f32(e) : 0;
    if ((od == 0 || pd > 0) && (ox + oh == 0 || px > 0) && (of == 0 || pf > 0)) {
      const double need = (od > 0 ? od / (pd * 1e12) : 0.0) + (ox > 0 ? ox / (px * 1e12) : 0.0) +
                          (oh > 0 ? oh / (px / 2 * 1e12) : 0.0) + (of > 0 ? of / (pf * 1e12) : 0.0);
      snprintf(b + k, sizeof b - k, "  %4.0f %%", need / s * 100);
    }
  }
  return b;
}

// --prof / --prof-gen: the experts' launches by weight type and matrix (Engine::launch_tag), after the table. (A "|"
// after the name, so the scripts that read the table's rows skip these.)
static void print_expert_types(Engine& e) {
  if (e.prof_tags.empty()) return;
  if (e.prof_tile_exp)  // (decode + GEMM's routing: an expert's tiles of 16 slots)
    printf("  %-32s max %llu, mean %.1f over %llu experts in layers\n", "| tiles of 16 slots an expert",
           (unsigned long long)e.prof_tile_max, (double)e.prof_tile_sum / e.prof_tile_exp,
           (unsigned long long)e.prof_tile_exp);
  std::vector<std::pair<double, std::string>> rows;
  for (auto& [n, p] : e.prof_tags) rows.push_back({p.ms, n});
  std::sort(rows.rbegin(), rows.rend());
  printf("The experts by weight type and matrix:\n");
  for (auto& [ms, n] : rows) {
    const Engine::PartStat& p = e.prof_tags[n];
    printf("  %-32s %8.2f ms  (%d launches)", n.c_str(), ms, p.n);
    if (p.nb == p.n && ms > 0)
      printf("  %7.1f GB/s  %6.2f TOPS%s", p.bytes / ms / 1e6, e.prof_tag_ops[n] / ms / 1e9,
             e.prof_tag_x[n] ? " XMX" : "");
    printf("\n");
  }
}

// --prof-gen of a drafted generation: the same launches apart by the part of the step, after the table above, whose
// rows and names stay as they are. (A row here has a "|" after its name, so the scripts that read the first table skip
// it.)
static void print_draft_parts(Engine& e, int steps) {
  static const char* const nm[Engine::kProfParts] = {"plain", "drafting", "verification", "roll-back"};
  std::array<Engine::PartStat, Engine::kProfParts> sum{};
  std::vector<std::pair<double, std::string>> rows;
  for (const auto& [n, ps] : e.prof_parts) {
    double ms = 0;
    for (int i = 0; i < Engine::kProfParts; ++i) {
      ms += ps[i].ms;
      sum[i].ms += ps[i].ms, sum[i].bytes += ps[i].bytes, sum[i].n += ps[i].n, sum[i].nb += ps[i].nb;
    }
    rows.push_back({ms, n});
  }
  std::sort(rows.rbegin(), rows.rend());
  const auto cell = [&](const Engine::PartStat& p) {
    char b[96];
    if (!p.n) return std::string(" | ") + std::string(31, ' ') + "-";
    snprintf(b, sizeof b, " | %8.3f ms %6.1f x %9.3f MB%s", p.ms / steps, (double)p.n / steps, p.bytes / 1e6 / steps,
             p.nb == p.n ? " " : "*");
    return std::string(b);
  };
  printf("drafted steps, GPU time by part, per step (%d steps): ms, launches, bytes read + written "
         "(*: not all known)\n", steps);
  std::string h = "  part                ", t = "  all kernels         ";
  for (int i = 1; i < Engine::kProfParts; ++i) {
    char b[64];
    snprintf(b, sizeof b, " | %-32s", nm[i]);
    h += b, t += cell(sum[i]);
  }
  printf("%s\n%s\n", h.c_str(), t.c_str());
  for (const auto& [ms, n] : rows) {
    printf("  %-20s", n.c_str());
    for (int i = 1; i < Engine::kProfParts; ++i) printf("%s", cell(e.prof_parts[n][i]).c_str());
    printf("\n");
  }
}

// With ARC_GRF set (the register-file sweep, bench/gpu_sweep -Grf): each profile row's kernels by their build names,
// the names ARC_GRF's list takes ("grf-names <row>: <kernel> ..."; not a table row)
static void print_grf_names(Engine& e, const std::vector<std::pair<double, std::string>>& rows) {
  if (!getenv("ARC_GRF") || !*getenv("ARC_GRF")) return;
  for (auto& [ms, n] : rows) {
    std::string ks;
    for (const std::string& k : e.prof_kn[n]) ks += " " + k;
    printf("grf-names %s:%s\n", n.c_str(), ks.c_str());
  }
}
// ARC_LAUNCH_STATS: the generated tokens' host waits and the immediate list's cuts by cause, per token (zrt::Why,
// zero/clrt.h; docs/design-step-waits.md step 0). Segments per token: the cuts, each ending a run of kernels
// (ARC_LAUNCH_STATS=2: the longest chain of launches that wait for each other, src/dep_steps.h)
static void print_dep_steps(uint64_t before, double n) {
  if (zrt::dep_stats)
    printf("dependent steps: %.0f per token (the launches that read or write what an earlier one wrote, the longest "
           "chain)\n", (double)(zrt::dep_steps.count() - before) / n);
}
static void print_step_waits(const std::vector<zrt::WhySnap>& before, int n) {
  std::vector<zrt::WhySnap> d = zrt::why_snap();
  for (zrt::WhySnap& r : d)
    for (const zrt::WhySnap& b : before)
      if (b.name == r.name) r.waits -= b.waits, r.wait_ns -= b.wait_ns, r.cuts -= b.cuts;
  std::sort(d.begin(), d.end(), [](const zrt::WhySnap& a, const zrt::WhySnap& b) { return a.wait_ns > b.wait_ns; });
  uint64_t w = 0, ns = 0, c = 0;
  for (const zrt::WhySnap& r : d) w += r.waits, ns += r.wait_ns, c += r.cuts;
  printf("host waits per token: %.1f, %.3f ms (by cause: waits, ms per token, segments ended per token)\n", (double)w / n,
         ns / 1e6 / n);
  for (const zrt::WhySnap& r : d)
    if (r.waits || r.cuts)
      printf("  %-34s %7.2f  %8.3f ms  %7.2f\n", r.name.c_str(), (double)r.waits / n, r.wait_ns / 1e6 / n,
             (double)r.cuts / n);
  printf("segments per token: %.1f (a run of kernels between two cuts: a command that is not a kernel, or a host wait)\n",
         (double)c / n);
}
// (--prof / --prof-gen on a split model, 2026-11-23: the split paths took no profile flags, so they printed nothing
//  (MaineTim's B60 pair, #44; the dual A770, #45). One table per GPU (a layer split's stage, a tensor split's shard):
//  its kernels' GPU time in the last profiled prompt pass or over the profiled generation steps)
static void print_split_prof(Engine& e, const char* what, int r) {
  double total = 0;
  for (auto& [n, ms] : e.prof_ms) total += ms;
  std::vector<std::pair<double, std::string>> rows;
  for (auto& [n, ms] : e.prof_ms) rows.push_back({ms, n});
  std::sort(rows.rbegin(), rows.rend());
  printf("GPU time by kernel, %s %d: total %.1f ms\n", what, r, total);
  for (auto& [ms, n] : rows)
    printf("  %-20s %8.2f ms  %5.1f%%  (%d launches)%s\n", n.c_str(), ms, total > 0 ? 100 * ms / total : 0.0, e.prof_n[n],
           prof_bw(e, n, ms).c_str());
  print_grf_names(e, rows);
  e.prof_clear();
}
// `tp_weight_share` maps each block tensor's GGUF size to the exact per-rank shard. Whole tensors are counted for
// every GPU. A MoE model's routed experts count the GPU's expert range, all of it, not the experts a token selects.
static void print_tp_block_bytes(TpEngine& tp, int gpus) {
  Engine& e = tp.shard(0);
  struct Totals { std::vector<double> per_gpu, replicated; };
  std::map<std::string, Totals> totals;
  std::map<std::string, int> counts;
  for (int il = 0; il < e.hp.n_layer; ++il) {
    std::string kind = e.hp.ssm_nv > 0 && e.hp.recurrent(il) ? "recurrent" : "attention";
    if (il < (int)e.hp.qsa_ratio.size() && e.hp.qsa_ratio[il] > 0) kind = "QSA attention";
    if (e.hp.moe) kind = "MoE " + kind;
    ++counts[kind];
  }
  for (const GgufTensor& t : e.gguf().tensors) {
    if (t.name.rfind("blk.", 0) != 0) continue;
    const size_t dot = t.name.find('.', 4);
    if (dot == std::string::npos) continue;
    char* end = nullptr;
    const long il = strtol(t.name.c_str() + 4, &end, 10);
    if (end != t.name.c_str() + dot || il < 0 || il >= e.hp.n_layer) continue;
    std::string kind = e.hp.ssm_nv > 0 && e.hp.recurrent((int)il) ? "recurrent" : "attention";
    if (il < (long)e.hp.qsa_ratio.size() && e.hp.qsa_ratio[il] > 0) kind = "QSA attention";
    if (e.hp.moe) kind = "MoE " + kind;
    auto [it, inserted] = totals.try_emplace(kind);
    if (inserted) { it->second.per_gpu.resize(gpus); it->second.replicated.resize(gpus); }
    for (int r = 0; r < gpus; ++r) {
      const double share = tp.shard(r).tp_weight_share_for(t.name, r);
      it->second.per_gpu[r] += (double)t.nbytes * share;
      if (share >= 1.0 - 1e-12) it->second.replicated[r] += (double)t.nbytes;
    }
  }
  printf("Block weight bytes per token (static GGUF weights; MoE experts: each GPU's whole expert range, not the routed ones):\n");
  for (const auto& [kind, b] : totals) {
    printf("  %-20s %2d blocks: per GPU [", kind.c_str(), counts[kind]);
    for (int r = 0; r < gpus; ++r) printf("%s%d:%.3f", r ? ", " : "", r, b.per_gpu[r] / 1e6);
    printf("] MB; read whole on every GPU [");
    for (int r = 0; r < gpus; ++r) printf("%s%d:%.3f", r ? ", " : "", r, b.replicated[r] / 1e6);
    printf("] MB/token\n");
  }
}

// --bench-pp N's prompt: the text's first N tokens where one was given (cut to N when the options are read), else
// made-up ids, the same ones always. Those repeat a pattern that sends a MoE model's tokens to few of its experts, so
// its expert cache and tiles are measured on a text
static std::vector<int> bench_prompt(const std::vector<int>& toks, int n) {
  if (!toks.empty()) return toks;
  std::vector<int> ids(n);
  for (int i = 0; i < n; ++i) ids[i] = 1000 + (i * 7919) % 50000;
  return ids;
}
// (at the end of the pp and tg lines: the scripts read what comes before it)
static const char* bench_note(int bench_pp, const std::vector<int>& toks) {
  return bench_pp > 0 && !toks.empty() ? " (text)" : "";
}

// --gpus N --split layer: the model's layers over N GPUs (zero/mgpu/engine_pp.h): the prompt (or --bench-pp N), then
// greedy generation, as run_tp; --tensor-split a,b,...: each GPU's share of the layers. With --mtp, the last stage
// drafts with its MTP block, every stage verifies the drafts in one pass and rolls its own state back
static int run_pp(const std::string& model, const EngineOptions& eo, int gpus, const std::vector<double>& shares,
                  const std::vector<int>& toks, int n_gen, int bench_pp, const std::string& dump_logits, bool show,
                  bool prof = false, bool prof_gen = false, bool must_fit = false,
                  const std::string& kl_ref = "") {
  PpEngine pp(model, eo, gpus, shares);
  pp.serve();  // (el drives the split, as the server's engine: its calls run on the earlier stages first)
  Engine& el = pp.last();
  Vocab vocab(el.gguf());
  printf("loaded: %d GPUs by layers, %d layers, n_embd %d, vocab %d | GPU buffers", gpus, el.hp.n_layer, el.hp.n_embd,
         el.hp.n_vocab);
  for (int r = 0; r < gpus; ++r) printf(" %.2f", pp.gpu_bytes(r) / 1073741824.0);
  printf(" GiB | chunk %d | ctx %d\n", el.max_chunk, el.ctx);
  fflush(stdout);
  {  // (as one GPU's check: a line per stage that does not fit; --must-fit exits with code 6 then)
    const std::vector<std::string> fw = pp.fit_warnings();
    for (const std::string& w : fw) zlog::eprintf("inferzero: %s\n", w.c_str());
    if (must_fit && !fw.empty()) return 6;
  }
  auto ms_since = [](std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
  };
  const std::vector<int> prompt = bench_pp > 0 ? bench_prompt(toks, bench_pp) : toks;
  const bool made_up = bench_pp > 0 && toks.empty();
  if (prompt.empty()) { zlog::eprintf("no tokens\n"); return 1; }
  // (the drafting and verification kernels built once before any timed run, as the server's warm-up: the marker
  //  names the split (every stage's layers and GPU), so a one-GPU run's does not stand for it)
  if (el.has_mtp) {
    std::string split_key = "|pp" + std::to_string(pp.stages());
    for (int r = 0; r < pp.stages(); ++r)
      split_key += "|" + std::to_string(pp.stage(r).opt.pp_begin) + "-" + std::to_string(pp.stage(r).opt.pp_end) +
                   "@" + pp.stage(r).gpu_id();
    el.warm_up_once(prompt[0], false, split_key);
  }
  if (!kl_ref.empty()) {  // (--kl-ref on a layer split: every position's reference, the tokens fed one by one)
    const size_t V = (size_t)el.hp.n_vocab;
    const std::vector<float> ref = read_kl_ref(kl_ref, V);
    if (ref.empty()) { zlog::eprintf("cannot read %s\n", kl_ref.c_str()); return 1; }
    if (ref.size() != V * prompt.size()) { zlog::eprintf("reference must hold every position\n"); return 1; }
    const size_t half = prompt.size() / 2;
    double sum = 0, mxk = 0, sum_t = 0, mxk_t = 0;
    int agree = 0, agree_t = 0;
    g_kl_tail_from = half;
    g_kl_tail = KlTies();
    el.reset();
    for (size_t r = 0; r < prompt.size(); ++r) {
      const auto& l = el.forward(&prompt[r], 1);
      const double mx = *std::max_element(l.begin(), l.end());
      double z = 0;
      for (size_t i = 0; i < V; ++i) z += std::exp((double)l[i] - mx);
      const float* rr = ref.data() + r * V;
      double kl = 0;
      for (size_t i = 0; i < V; ++i)
        if (rr[i] > -1e30f) kl += std::exp((double)rr[i]) * (rr[i] - (l[i] - mx - std::log(z)));
      kl += kl_tail(l.data(), rr);  // (a compact reference's rest, read_kl_ref)
      sum += kl;
      kl_show(r, kl, rr, V, "decode path, ");
      mxk = std::max(mxk, kl);
      const bool same = (std::max_element(l.begin(), l.begin() + V) - l.begin()) == (std::max_element(rr, rr + V) - rr);
      agree += same;
      kl_flip(r, l.data(), rr, V);
      if (r >= half) sum_t += kl, mxk_t = std::max(mxk_t, kl), agree_t += same;
    }
    printf("KL decode path (ref || inferzero) = %.5f (mean over %zu positions, max %.5f), top-1 agreement %d/%zu%s\n",
           sum / prompt.size(), prompt.size(), mxk, agree, prompt.size(), kl_ties().c_str());
    if (prompt.size() > half)
      printf("KL decode tail, positions %zu-%zu = %.5f (max %.5f), top-1 agreement %d/%zu, without near-ties: %zu / %zu (%.1f %%)\n",
             half, prompt.size() - 1, sum_t / (double)(prompt.size() - half), mxk_t, agree_t, prompt.size() - half,
             g_kl_tail.ok, g_kl_tail.n, g_kl_tail.n ? 100.0 * (double)g_kl_tail.ok / (double)g_kl_tail.n : 0.0);
    g_kl_tail_from = (size_t)-1;
    return 0;
  }
  if (bench_pp > 0) el.forward(prompt.data(), std::min((int)prompt.size(), 64));  // warm-up (kernels, page-in)
  if (bench_pp > 0) {  // (the PLE table's warm-up done before timing: Engine::ple_warm_wait)
    double w = 0;
    for (int s = 0; s < pp.stages(); ++s) w += pp.stage(s).ple_warm_wait();
    if (w > 0) printf("(waited %.1f s for the PLE table's warm-up before timing)\n", w / 1e3);
  }
  const int runs = bench_pp > 0 ? 3 : 1;
  std::vector<float> lg;
  for (int r = 0; r < runs; ++r) {
    if (bench_pp > 0) el.reset();
    for (int s = 0; s < pp.stages(); ++s) pp.stage(s).profile = prof && !prof_gen && r == runs - 1;
    for (int s = 0; s < pp.stages(); ++s)
      if (Engine* w = pp.xs_worker(s)) w->profile = pp.stage(s).profile;
    const auto t0 = std::chrono::steady_clock::now();
    lg = el.forward(prompt.data(), (int)prompt.size());
    const double ms = ms_since(t0);
    printf("pp%zu run %d: %.1f ms  ->  %.1f tokens/s%s%s\n", prompt.size(), r, ms, prompt.size() / ms * 1000.0,
           bench_note(bench_pp, toks), prof && !prof_gen && r == runs - 1 ? " (profiled)" : "");
  }
  pp.xs_log();
  // (each stage's table on its own GPU: the bandwidth and int8 probes run there and are kept under its id, as the
  //  tensor split's shard_tables; audit 2026-11-30 #1)
  auto stage_tables = [&](const char* what, const char* note) {
    zrt::Dev* const saved = zrt::cur;
    for (int s = 0; s < pp.stages(); ++s) {
      zrt::cur = zrt::devs[PpEngine::gpu_of(s, pp.stages())];
      pp.stage(s).profile = false;
      if (note) printf("%s", note);
      print_split_prof(pp.stage(s), what, s);
      if (Engine* w = pp.xs_worker(s)) w->profile = false, print_split_prof(*w, "expert split, worker", s);
    }
    zrt::cur = saved;
  };
  if (prof && !prof_gen) stage_tables("prompt, stage", nullptr);
  for (int s = 0; s < pp.stages(); ++s)
    if (Engine* w = pp.xs_worker(s)) w->profile = prof_gen;
  for (int s = 0; s < pp.stages(); ++s) pp.stage(s).profile = prof_gen;  // (--prof-gen: the generation steps below)
  if (bench_pp <= 0) {
    std::vector<std::pair<int, float>> tk;
    top_k(lg, 10, tk);
    printf("top-10 next token:");
    for (auto& [id, p] : tk) printf(" %d(%.4f)", id, p);
    printf("\n");
  }
  FILE* dl = dump_logits.empty() ? nullptr : open_out(dump_logits);
  OutGuard close_dl{dl};
  if (dl) fwrite(lg.data(), sizeof(float), lg.size(), dl);
  int tok = (int)logit_scan::first_max(lg.data(), lg.size());
  if (made_up) tok = 1000;
  std::vector<int> gen;
  std::vector<double> step_ms;
  MtpRunStats mtp_stats;
  std::vector<uint64_t> ln0;  // (ARC_LAUNCH_STATS: each card's launches before the generated tokens)
  for (int r = 0; r < gpus; ++r) ln0.push_back(zrt::devs[r]->ln_n);
  const auto t1 = std::chrono::steady_clock::now();
  if (el.has_mtp && bench_pp <= 0) {
    // Speculative decoding over the stages: the last stage drafts alone, one pass of every stage verifies.
    std::vector<int> hist(prompt.begin(), prompt.end());
    bool alone = false;
    mtp_stats = run_mtp_generation(
        gen, tok, n_gen, vocab.eos, (size_t)el.hp.n_vocab, dl,
        [&](int token, const std::vector<int>& generated) {
          hist.resize(prompt.size());
          hist.insert(hist.end(), generated.begin(), generated.end() - 1);
          MtpPass pass;
          const auto c0 = std::chrono::steady_clock::now();
          el.first_gate = true;
          pass.drafts = el.mtp_draft(token, el.opt.mtp_drafts, &hist);
          pass.copied = el.last_draft_copy();
          const auto c1 = std::chrono::steady_clock::now();
          alone = pass.drafts.empty();  // (ARC_MTP_FIRST_P)
          const std::vector<float>& lv = alone ? el.forward(&token, 1) : el.verify(token, pass.drafts);
          const auto c2 = std::chrono::steady_clock::now();
          pass.draft_ms = std::chrono::duration<double, std::milli>(c1 - c0).count();
          pass.verify_ms = std::chrono::duration<double, std::milli>(c2 - c1).count();
          pass.logits = &lv;
          return pass;
        },
        [&](int accepted) { if (!alone) el.verify_done(accepted); });
  } else {
    for (int i = 0; i < n_gen; ++i) {
      gen.push_back(tok);
      if (bench_pp <= 0 && tok == vocab.eos) break;
      const auto ts = std::chrono::steady_clock::now();
      const auto& l2 = el.forward(&tok, 1);
      step_ms.push_back(ms_since(ts));
      if (dl) fwrite(l2.data(), sizeof(float), l2.size(), dl);
      tok = (int)logit_scan::first_max(l2.data(), l2.size());
    }
  }
  close_out(dl, dump_logits);
  const double gms = ms_since(t1);
  if (bench_pp <= 0) {
    printf("greedy:");
    for (int id : gen) printf(" %d", id);
    printf("\n");
    // (the one-GPU path's line, the same count: tests/gemm_golden.ps1 reads it for every path, 2026-11-28)
    printf("generation: %zu tokens in %.1f ms (%.2f t/s)\n", gen.size(), gms, gen.size() / gms * 1000.0);
  }
  if (mtp_stats.steps) {
    printf("MTP: %d drafts, %d accepted (%.1f %%), %.2f tokens per main-model pass (%d passes)\n", mtp_stats.drafted,
           mtp_stats.accepted, mtp_stats.drafted ? 100.0 * mtp_stats.accepted / mtp_stats.drafted : 0.0,
           (double)(mtp_stats.steps + mtp_stats.accepted) / mtp_stats.steps, mtp_stats.steps);
    if (mtp_stats.copy_steps)
      printf("copy drafting: %d of %d steps, %d drafts, %d accepted (%.1f %%)\n", mtp_stats.copy_steps,
             mtp_stats.steps, mtp_stats.copy_drafted, mtp_stats.copy_accepted,
             100.0 * mtp_stats.copy_accepted / std::max(mtp_stats.copy_drafted, 1));
    printf("MTP time: drafting %.1f ms, verification %.1f ms (%.1f ms a pass), verify_done %.1f ms\n",
           mtp_stats.draft_ms, mtp_stats.verify_ms, mtp_stats.verify_ms / mtp_stats.steps, mtp_stats.done_ms);
  }
  if (!step_ms.empty()) {
    std::vector<double> st = step_ms;
    std::sort(st.begin(), st.end());
    printf("tg%zu: %.1f ms  ->  %.2f tokens/s%s | steps min %.1f, median %.1f ms%s\n", step_ms.size(), gms,
           step_ms.size() / gms * 1000.0, bench_note(bench_pp, toks), st.front(), st[st.size() / 2],
           prof_gen ? " (profiled: slower)" : "");
    if (bench_pp > 0 && el.has_mtp)
      printf("(tg%zu is plain decoding even with --mtp: MTP's speed comes from a prompt, e.g. "
             "runz <model> \"<text>\" --gpus %d --split layer --n 256 --mtp)\n", step_ms.size(), gpus);
  }
  if (zrt::launch_stats && step_ms.size() > 0)  // (each card's launches a token, its sums included)
    for (int r = 0; r < gpus; ++r)
      zrt::print_launches("card-" + std::to_string(r), (double)(zrt::devs[r]->ln_n - ln0[r]) / step_ms.size(),
                          "a token, split by layers, " + std::to_string(gpus) + " cards");
  if (prof_gen) {
    const std::string over = mtp_stats.steps
                                 ? "(over " + std::to_string(mtp_stats.steps) + " MTP passes)\n"
                                 : "(over " + std::to_string(step_ms.size()) + " generation steps)\n";
    stage_tables("generation, stage", over.c_str());
  }
  if (show) printf("----- text -----\n%s\n----------------\n", vocab.decode(gen).c_str());
  return 0;
}

// --gpus N: the model split over N GPUs (zero/mgpu/engine_tp.h): the prompt (or --bench-pp N), then greedy generation
// --spill-scan's report (docs/spills.md), one GPU or a split model: every kernel form recorded, worst first, then the
// summary line and what the scan could not reach. bench/contrib_kit reads these lines: their form is the same for both
static void spill_report(double s, int max_chunk, int ctx, const std::vector<int>& Ts, bool dry, bool drafting,
                         bool batched, int depth, const std::vector<std::string>& not_reached) {
  std::vector<zrt::SpillScanRow> rows;
  {
    std::lock_guard<std::mutex> g(zrt::spill_scan_mu);
    rows = zrt::spill_scan_rows;
  }
  std::stable_sort(rows.begin(), rows.end(), [](const zrt::SpillScanRow& a, const zrt::SpillScanRow& b) {
    return a.spill != b.spill ? a.spill > b.spill : a.name < b.name;
  });
  int nspill = 0;
  // (a row a write: to a pipe or a file stdout goes in blocks that can end inside a row, and the kit reads stdout and
  //  stderr merged (gpu_guard, 2>&1), so a message between the two halves cut the row and lost its form)
  fflush(stdout);
  for (const zrt::SpillScanRow& r : rows) {
    nspill += r.spill > 0;
    printf("spill-scan: %s | spill %u | private %u | %s | %s\n", r.name.c_str(), r.spill, r.priv,
           r.phase ? "forward" : "load", r.opts.c_str());
    fflush(stdout);
  }
  printf("spill-scan: %zu kernel forms (chunk %d; passes of", rows.size(), max_chunk);
  for (int T : Ts)
    if (T <= max_chunk && T + 2 <= ctx) printf(" %d", T);
  printf(" rows%s%s%s%s, %.1f s): %d of them spill\n", dry ? ", not run (--spill-dry)" : "", drafting ? ", drafting" : "",
         batched ? ", 2 slots batched" : "", depth > 0 ? (", from position " + std::to_string(depth)).c_str() : "", s,
         nspill);
  for (const std::string& n : not_reached) printf("spill-scan: not reached: %s\n", n.c_str());
}

// --spill-scan on a tensor split (--gpus N): the one-GPU scan's passes through the TpEngine, so every shard builds the
// forms it takes (each shard's share of the rows, the kv-head split's attention) and the sums' kernels (tp.cl). The
// forms are recorded by name and build options, so the shards' identical ones are one row. Not here: --spill-dry (the
// sums run between the shards' kernels; a dry pass would read sums no kernel wrote). Drafting runs when GPU 0 placed
// the MTP layer (--mtp): one step through every shard, TpEngine::draft_step. #131 item 5
static int run_tp_spill_scan(const std::string& model, const EngineOptions& eo, int gpus, int spill_depth,
                             bool scan_slots, bool spill_dry, std::vector<std::string> not_reached) {
  TpEngine tp(model, eo, gpus);
  Engine& e0 = tp.shard(0);
  printf("loaded: %d GPUs, %d layers, n_embd %d, vocab %d | GPU buffers %.2f GiB per GPU | W8 %s | chunk %d | ctx %d | load %.0f ms (GPU 0)\n",
         gpus, e0.hp.n_layer, e0.hp.n_embd, tp.vocab(), e0.gpu_bytes / 1073741824.0,
         e0.w8_resident ? "resident" : "just-in-time", e0.max_chunk, e0.ctx, e0.load_ms);
  zrt::spill_scan_phase = 1;
  if (spill_dry) printf("spill-scan: passes run (--spill-dry: not on a split model, its sums run between the kernels)\n");
  const int vmax = std::min(e0.hp.n_vocab, 50000);
  auto ids = [&](int T) {
    std::vector<int> t(T);
    for (int i = 0; i < T; ++i) t[i] = 1000 % vmax + (i * 7919) % std::max(1, vmax - 1000 % vmax);
    return t;
  };
  std::vector<int> Ts = {1, 2, 4, 8, 9, 16, 512, e0.max_chunk};
  std::sort(Ts.begin(), Ts.end());
  Ts.erase(std::unique(Ts.begin(), Ts.end()), Ts.end());
  const auto t0 = std::chrono::steady_clock::now();
  int last = 0;
  for (int T : Ts) {
    if (T > e0.max_chunk || T + 2 > e0.ctx) {
      not_reached.push_back("a pass of " + std::to_string(T) + " rows (chunk " + std::to_string(e0.max_chunk) +
                            ", ctx " + std::to_string(e0.ctx) + ")");
      continue;
    }
    const std::vector<int> t = ids(T);
    tp.reset();
    tp.forward(t.data(), T);
    last = T;
  }
  const int tok = 1000 % vmax;
  if (last > 1) tp.forward(&tok, 1);  // (one token after the longest pass: generation's attention over that context)
  tp.reset();
  bool drafted = false;
  if (tp.mtp_drafting()) {  // (GPU 0 placed the MTP layer: one drafting step through every shard, then its verification pass)
    try {
      const int nd = tp.draft_step(tok, std::max(1, e0.opt.mtp_drafts));
      drafted = nd > 0;
      if (!drafted) not_reached.push_back("drafting (the step made no drafts)");
    } catch (const std::exception& e) {
      not_reached.push_back(std::string("drafting (") + e.what() + ")");
    }
    tp.reset();
  } else {
    not_reached.push_back(eo.mtp ? "drafting (MTP is off on this split: the MTP layer did not fit on GPU 0, or this model has no usable MTP block)"
                                 : "drafting (MTP is off on this split: run with --mtp)");
  }
  bool batched = false;
  if (scan_slots) try {  // (two slots in one batched pass: the server's batched forms)
    if (tp.batch_ok() && tp.slot_count() >= 2) {
      const std::vector<int> t = ids(16);
      for (int s = 0; s < 2; ++s) {
        tp.bind(s);
        tp.reset();
        tp.forward(t.data(), 16);
      }
      tp.forward_batch({0, 1}, {tok, tok});
      batched = true;
    } else {
      not_reached.push_back("batched slots (no batched pass for this model or these options)");
    }
    tp.bind(0);
  } catch (const std::exception& e) {
    not_reached.push_back(std::string("batched slots (") + e.what() + ")");
    tp.bind(0);
  }
  int depth = 0;
  if (spill_depth > 0 && spill_depth + e0.max_chunk + 2 <= e0.ctx) {
    try {  // (the chunk and a token from position spill_depth: every shard's caches zeroed first, so values are finite)
      const std::vector<int> t = ids(e0.max_chunk);
      tp.at_position(spill_depth);
      tp.forward(t.data(), e0.max_chunk);
      const std::vector<float>& lg = tp.forward(&tok, 1);
      size_t bad = 0;
      for (float v : lg) bad += !std::isfinite(v);
      if (bad) printf("spill-scan: depth pass: non-finite values (%zu of the last token's %zu logits)\n", bad, lg.size());
      depth = spill_depth;
    } catch (const std::exception& e) {
      not_reached.push_back("position " + std::to_string(spill_depth) + " (" + e.what() + ")");
    }
    tp.reset();
  } else if (spill_depth > 0) {
    not_reached.push_back("position " + std::to_string(spill_depth) + " (ctx " + std::to_string(e0.ctx) + ")");
  }
  const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  spill_report(s, e0.max_chunk, e0.ctx, Ts, false, drafted, batched, depth, not_reached);
  return 0;
}

// --slots-check: two conversations in two slots against each alone (a tensor split: shard 0 driven as the server's
// engine, its calls mirrored on every shard)
static int run_slots_check(Engine& eng, const std::vector<int>& toks, int n_gen) {
  // conversation A = the first half of the prompt, B = the second half; each prompt fed in two calls, then n_gen
  // greedy tokens one by one, then (when the engine drafts) n_gen more with drafts. Alone: one after the other in
  // slot 0; interleaved: A in slot 0, B in slot 1, every call alternating; batched (dense / MoE Qwen): the one-by-one
  // tokens of both slots in one pass (forward_batch), then the drafted ones alternating. The FNV hash of every
  // logits row read is compared.
  if (toks.size() < 8) { zlog::eprintf("--slots-check needs a prompt of at least 8 tokens\n"); return 1; }
  eng.add_slots(2);
  if (eng.slot_count() < 2) {  // (Inkling 2: one slot, as the server keeps it; engine_slots.h add_slots)
    printf("slots check: skipped, this model holds one conversation slot (the server's too)\n");
    return 0;
  }
  {  // (--ctx auto counts with slot_bytes(): it must not count less than a slot takes)
    const bool ok = eng.slot_real_bytes_ <= eng.slot_est_bytes_ + eng.slot_est_bytes_ / 100;
    printf("slot bytes: %zu real, %zu counted: %s\n", eng.slot_real_bytes_, eng.slot_est_bytes_, ok ? "OK" : "MISMATCH");
    if (!ok) return 1;
  }
  const int V = eng.hp.n_vocab, n_all = eng.has_mtp ? 2 * n_gen : n_gen;
  // (drafts per step: as many as two slots' rows fit one batched pass, in every run)
  const int nd = std::max(1, std::min(eng.opt.mtp_drafts, eng.batch_verify_rows() / 2 - 1));
  auto fnv = [](const float* p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    const uint8_t* b = (const uint8_t*)p;
    for (size_t i = 0; i < n * 4; ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
  };
  auto argmax = [&](const float* p) { return (int)(std::max_element(p, p + V) - p); };
  struct Conv {
    std::vector<int> P, out;
    std::vector<uint64_t> h;
    std::vector<float> lg;
    int stage = 0;
  };
  // one call of a conversation: prompt part 1, prompt part 2, a token, or a verification pass with drafts
  auto step = [&](Conv& c) {
    const int half = (int)c.P.size() / 2;
    if (c.stage == 0) {
      eng.reset();
      eng.reset_drafter_choice();
      c.lg = eng.forward(c.P.data(), half);
      c.h.push_back(fnv(c.lg.data(), V));
    } else if (c.stage == 1) {
      c.lg = eng.forward(c.P.data() + half, (int)c.P.size() - half);
      c.h.push_back(fnv(c.lg.data(), V));
    } else {
      const int t = argmax(c.lg.data());
      c.out.push_back(t);
      if ((int)c.out.size() > n_gen) {
        const std::vector<int> d = eng.mtp_draft(t, nd);
        const std::vector<float>& lv = eng.verify(t, d);
        size_t acc = 0;
        while (acc < d.size() && argmax(&lv[acc * V]) == d[acc]) ++acc;
        for (size_t k = 0; k <= acc; ++k) c.h.push_back(fnv(&lv[k * V], V));
        eng.verify_done((int)acc);
        c.out.insert(c.out.end(), d.begin(), d.begin() + acc);
        c.lg.assign(lv.begin() + acc * V, lv.begin() + (acc + 1) * V);
      } else {
        c.lg = eng.forward(&t, 1);
        c.h.push_back(fnv(c.lg.data(), V));
      }
    }
    ++c.stage;
  };
  auto done = [&](const Conv& c) { return c.stage >= 2 && (int)c.out.size() >= n_all; };
  const int mid = (int)toks.size() / 2;
  Conv a1, b1, a2, b2, a3, b3;
  a1.P = a2.P = a3.P = std::vector<int>(toks.begin(), toks.begin() + mid);
  b1.P = b2.P = b3.P = std::vector<int>(toks.begin() + mid, toks.end());
  for (Conv* c : {&a1, &b1})
    while (!done(*c)) step(*c);
  while (!done(a2) || !done(b2)) {
    if (!done(a2)) { eng.bind(0); step(a2); }
    if (!done(b2)) { eng.bind(1); step(b2); }
  }
  const bool batched = eng.batch_ok();
  // (two slots' tokens with a draft each: 4 rows, as the server asks; a model of 2 drafts with 2 slots has 3)
  const bool batched_verify = eng.batch_verify_ok() && eng.batch_verify_rows() >= 4;
  if (batched) {
    for (int k = 0; k < 2; ++k) {
      eng.bind(0); step(a3);
      eng.bind(1); step(b3);
    }
    while ((int)a3.out.size() < n_gen || (int)b3.out.size() < n_gen) {  // (both the same number of plain tokens)
      const int ta = argmax(a3.lg.data()), tb = argmax(b3.lg.data());
      const std::vector<float>& lv = eng.forward_batch({0, 1}, {ta, tb});
      for (int r = 0; r < 2; ++r) {
        Conv& c = r ? b3 : a3;
        c.out.push_back(r ? tb : ta);
        c.lg.assign(lv.begin() + (size_t)r * V, lv.begin() + (size_t)(r + 1) * V);
        c.h.push_back(fnv(c.lg.data(), V));
        ++c.stage;
      }
    }
    // then the drafted steps of both slots verified in one pass (verify_batch), each settled in its slot
    while (batched_verify && !done(a3) && !done(b3)) {
      std::vector<std::vector<int>> rows;
      for (int r = 0; r < 2; ++r) {
        Conv& c = r ? b3 : a3;
        const int t = argmax(c.lg.data());
        c.out.push_back(t);
        eng.bind(r);
        std::vector<int> row{t};
        for (int d : eng.mtp_draft(t, nd)) row.push_back(d);
        rows.push_back(row);
      }
      const std::vector<float> lv = eng.verify_batch({0, 1}, rows);
      size_t r0 = 0;
      for (int r = 0; r < 2; ++r) {
        Conv& c = r ? b3 : a3;
        const std::vector<int> d(rows[r].begin() + 1, rows[r].end());
        size_t acc = 0;
        while (acc < d.size() && argmax(&lv[(r0 + acc) * V]) == d[acc]) ++acc;
        for (size_t k = 0; k <= acc; ++k) c.h.push_back(fnv(&lv[(r0 + k) * V], V));
        eng.bind(r);
        eng.verify_done((int)acc);
        c.out.insert(c.out.end(), d.begin(), d.begin() + acc);
        c.lg.assign(lv.begin() + (r0 + acc) * V, lv.begin() + (r0 + acc + 1) * V);
        ++c.stage;
        r0 += rows[r].size();
      }
    }
    while (!done(a3) || !done(b3)) {
      if (!done(a3)) { eng.bind(0); step(a3); }
      if (!done(b3)) { eng.bind(1); step(b3); }
    }
  }
  eng.bind(0);
  bool ok = true;
  auto cmp = [&](const Conv* x, const Conv* y, const char* name) {
    size_t same = 0;
    while (same < x->h.size() && same < y->h.size() && x->h[same] == y->h[same]) ++same;
    const bool eq = same == x->h.size() && same == y->h.size() && x->out == y->out;
    ok = ok && eq;
    printf("%s: %zu prompt tokens, %zu generated, %zu logits rows: %s", name, x->P.size(), x->out.size(), x->h.size(),
           eq ? "bit-identical\n" : "DIFFERENT");
    if (!eq) printf(" (first difference at row %zu of %zu / %zu)\n", same, x->h.size(), y->h.size());
  };
  cmp(&a1, &a2, "conversation A interleaved");
  cmp(&b1, &b2, "conversation B interleaved");
  if (batched) {
    cmp(&a1, &a3, "conversation A batched");
    cmp(&b1, &b3, "conversation B batched");
    // misuse: refused before anything changes (and the slots work afterwards)
    auto refused = [&](const char* what, auto&& call) {
      bool threw = false;
      try { call(); } catch (const std::exception&) { threw = true; }
      ok = ok && threw;
      printf("refused %s: %s\n", what, threw ? "yes" : "NO");
    };
    const int t0 = argmax(a3.lg.data());
    refused("a slot out of range", [&] { eng.forward_batch({0, 2}, {t0, t0}); });
    refused("a negative slot", [&] { eng.forward_batch({-1, 0}, {t0, t0}); });
    refused("a slot twice", [&] { eng.forward_batch({0, 0}, {t0, t0}); });
    refused("bind out of range", [&] { eng.bind(2); });
    if (batched_verify) {  // a verification pass not settled: no batch over that slot until verify_done
      eng.bind(0);
      std::vector<int> row{t0};
      for (int d : eng.mtp_draft(t0, nd)) row.push_back(d);
      eng.bind(1);
      const int tb = argmax(b3.lg.data());
      std::vector<int> rowb{tb};
      for (int d : eng.mtp_draft(tb, nd)) rowb.push_back(d);
      eng.verify_batch({0, 1}, {row, rowb});
      refused("a batch over unsettled drafts", [&] { eng.forward_batch({0, 1}, {t0, tb}); });
      for (int r = 0; r < 2; ++r) {
        eng.bind(r);
        eng.verify_done(0);
      }
      bool works = true;
      try { eng.forward_batch({0, 1}, {t0, tb}); } catch (const std::exception&) { works = false; }
      ok = ok && works;
      printf("batch after the drafts were settled: %s\n", works ? "ok" : "FAILED");
    }
  }
  printf("slots check: %s\n", ok ? "passed" : "FAILED");
  return ok ? 0 : 2;
}

// --snap-test (DeepSeek-V4.1, or any model with snapshots): the prompt
// to an odd position a, a snapshot (the device one, then the host one), an even number of other tokens fed past it,
// at least a window's worth (they overwrite every window-ring slot, the pending compressor rows, the token history),
// the snapshot restored, then the prompt's next tokens: their logits against the same pieces fed after a fresh
// start, bit for bit
// split: a tensor split's shard 0 driven as the server's engine (TpEngine::serve), every call mirrored on the other
// shards, each keeping its own rings, snapshots and windows; no saved conversation there (serverz --gpus keeps none:
// save_state would hold shard 0's part only)
static int run_snap_test(Engine& eng, const std::vector<int>& toks, bool split) {
  // (the shared attention's rings, Muse Glimmer: enough other tokens to take every slot, so the snapshot's window is
  //  copied before they overwrite it and put back by position, engine_rings.h)
  const int n = (int)toks.size(), a = std::max(1, n / 3) | 1;
  const int mid = std::max({n / 3, eng.ds_window() + 2, eng.att_ring_rows() + 2}) / 2 * 2, tail = n - a - mid;
  const bool att = eng.att_rings();
  if (tail < 4) { zlog::eprintf("--snap-test: a prompt of at least %d tokens\n", a + mid + 4); return 1; }
  auto feed = [&](const int* t, int n) {
    std::vector<float> l;
    for (int p = 0; p < n;) {
      const int k = std::min(eng.max_chunk, n - p);
      l = eng.forward(t + p, k);
      p += k;
    }
    return l;
  };
  std::vector<int> other(toks.rbegin(), toks.rbegin() + mid);  // (other tokens: the prompt's end reversed)
  eng.reset();
  feed(toks.data(), a);
  const std::vector<float> want = feed(toks.data() + a, tail);
  bool all = true;
  // (with the shared attention's rings, Muse Glimmer: the host snapshot carries their window)
  for (int host = 0; host < 2; ++host) {
    eng.reset();
    feed(toks.data(), a);
    if (host) eng.snapshot_host(); else eng.snapshot(0);
    feed(other.data(), mid);
    const bool ok = (host ? eng.restore_host() : eng.restore(0)) && eng.pos == a;
    const std::vector<float> got = ok ? feed(toks.data() + a, tail) : std::vector<float>();
    const bool same = ok && got.size() == want.size() && memcmp(got.data(), want.data(), got.size() * 4) == 0;
    printf("%s snapshot at %d, %d other tokens, restore %s; the next %d tokens' logits %s\n", host ? "host" : "device",
           a, mid, ok ? "ok" : "FAILED", tail, same ? "bit-identical" : "DIFFER");
    all = all && same;
    if (host) eng.drop_host_snapshot(); else eng.drop_snapshot(0);
  }
  if (att) {  // (the shared attention's rings: a rewind within them, as the server reuses a prefix)
    eng.reset();
    feed(toks.data(), a);
    feed(other.data(), std::min(mid, 64));
    const bool ok = eng.rewind(a) && eng.pos == a;
    const std::vector<float> got = ok ? feed(toks.data() + a, tail) : std::vector<float>();
    const bool same = ok && got.size() == want.size() && memcmp(got.data(), want.data(), got.size() * 4) == 0;
    printf("rewind to %d after %d other tokens %s; the next %d tokens' logits %s\n", a, std::min(mid, 64),
           ok ? "ok" : "FAILED", tail, same ? "bit-identical" : "DIFFER");
    all = all && same;
    // (two snapshots, as the server's: the user turn's, then a later one; back to the later, then to the earlier)
    eng.reset();
    feed(toks.data(), a);
    eng.snapshot(2);
    feed(other.data(), mid);
    eng.snapshot(0);
    feed(other.data(), mid);
    const bool late = eng.restore(0) && eng.pos == a + mid, early = late && eng.restore(2) && eng.pos == a;
    const std::vector<float> g2 = early ? feed(toks.data() + a, tail) : std::vector<float>();
    const bool same2 = early && g2.size() == want.size() && memcmp(g2.data(), want.data(), g2.size() * 4) == 0;
    printf("two snapshots at %d and %d: back to the later %s, then to the earlier %s; the next %d tokens' logits %s\n",
           a, a + mid, late ? "ok" : "FAILED", early ? "ok" : "FAILED", tail, same2 ? "bit-identical" : "DIFFER");
    all = all && same2;
    eng.drop_snapshot(0);
    eng.drop_snapshot(2);
  }
  // Flash Next verification embeds directly: forward() after restore would hide stale host PLE IDs.
  // Fixed draft IDs keep this independent of the drafter's predictions; every vocabulary logit is compared.
  // Both snapshots: the device one (restore(slot)) had the same gap as the host one.
  if (eng.hp.ple_layer >= 0 && eng.has_mtp) {
    const std::vector<int> drafts{toks[a + 1]};
    eng.reset();
    feed(toks.data(), a);
    const std::vector<float> cold = eng.verify(toks[a], drafts);
    eng.verify_done(0);
    for (int host = 0; host < 2; ++host) {
      eng.reset();
      feed(toks.data(), a);
      if (host) eng.snapshot_host(); else eng.snapshot(0);
      feed(other.data(), mid);
      const bool ok = (host ? eng.restore_host() : eng.restore(0)) && eng.pos == a;
      const std::vector<float> back = ok ? eng.verify(toks[a], drafts) : std::vector<float>();
      const bool same = ok && back.size() == cold.size() && memcmp(back.data(), cold.data(), back.size() * 4) == 0;
      if (ok) eng.verify_done(0);
      if (host) eng.drop_host_snapshot(); else eng.drop_snapshot(0);
      printf("%s snapshot followed directly by verify: %s\n", host ? "host" : "device",
             same ? "bit-identical" : "DIFFER");
      all = all && same;
    }
  }
  // a saved conversation: the prompt to a and a snapshot there, saved to a file; the engine's caches then overwritten
  // by other tokens (reset() leaves the caches' contents), reset, the file loaded: the next tokens, then the loaded
  // snapshot restored after other tokens and the next tokens again. A file cut in half must be refused. (A
  // model whose state cannot be saved: skipped)
  if (split) {
    printf("saved conversation: not on a split (serverz --gpus keeps none), skipped\n");
    return all ? 0 : 1;
  }
  eng.reset();
  feed(toks.data(), a);
  eng.snapshot(0);
  if (att) eng.snapshot_host();  // (the shared attention's rings: the host snapshot carries their window, saved too)
  const std::string tmp = (std::filesystem::temp_directory_path() / "runz_snap_test.state").string();
  FILE* fo = fopen(tmp.c_str(), "wb");
  const bool saved = fo && eng.save_state(fo, a);
  if (fo) fclose(fo);
  if (!saved) {
    printf("saved conversation: not supported here, skipped\n");
    std::remove(tmp.c_str());
    return all ? 0 : 1;
  }
  std::vector<int> scramble(toks.rbegin(), toks.rbegin() + std::min(n, a + mid));
  eng.reset();
  feed(scramble.data(), (int)scramble.size());
  eng.reset();
  eng.drop_snapshot(0);
  bool cut_refused = false;
  {  // (the first half of the file: refused, the engine left at position 0)
    std::vector<char> all_bytes;
    if (FILE* fr = fopen(tmp.c_str(), "rb")) {
      char buf[65536];
      for (size_t k; (k = fread(buf, 1, sizeof buf, fr)) > 0;) all_bytes.insert(all_bytes.end(), buf, buf + k);
      fclose(fr);
    }
    const std::string half = tmp + ".half";
    if (FILE* fh = fopen(half.c_str(), "wb")) {
      fwrite(all_bytes.data(), 1, all_bytes.size() / 2, fh);
      fclose(fh);
    }
    FILE* fh = fopen(half.c_str(), "rb");
    cut_refused = fh && !eng.load_state(fh) && eng.pos == 0;
    if (fh) fclose(fh);
    std::remove(half.c_str());
  }
  FILE* fi = fopen(tmp.c_str(), "rb");
  const bool loaded = fi && eng.load_state(fi) && eng.pos == a;
  if (fi) fclose(fi);
  std::remove(tmp.c_str());
  const std::vector<float> g1 = loaded ? feed(toks.data() + a, tail) : std::vector<float>();
  bool ok2 = false;
  std::vector<float> g2;
  // (the shared attention's rings: a loaded device snapshot holds no copy of their window; the loaded
  //  host snapshot does)
  if (loaded) {
    feed(other.data(), mid);
    ok2 = (att ? eng.restore_host() : eng.restore(0)) && eng.pos == a;
    if (ok2) g2 = feed(toks.data() + a, tail);
  }
  auto eq = [&](const std::vector<float>& g) {
    return g.size() == want.size() && memcmp(g.data(), want.data(), g.size() * 4) == 0;
  };
  const bool s1 = loaded && eq(g1), s2 = ok2 && eq(g2);
  printf("saved conversation at %d: half the file %s; load %s; the next %d tokens %s; ", a,
         cut_refused ? "refused" : "ACCEPTED", loaded ? "ok" : "FAILED", tail, s1 ? "bit-identical" : "DIFFER");
  printf("its %s snapshot restored after %d other tokens %s, the next tokens %s\n", att ? "host" : "device", mid,
         ok2 ? "ok" : "FAILED", s2 ? "bit-identical" : "DIFFER");
  all = all && s1 && s2 && cut_refused;
  return all ? 0 : 1;
}

static int run_tp(const std::string& model, const EngineOptions& eo, int gpus, const std::vector<int>& toks, int n_gen,
                  int bench_pp, const std::string& dump_logits, bool show, const std::string& kl_ref, int bench_batch,
                  bool prof = false, bool prof_gen = false, bool must_fit = false) {
  TpEngine tp(model, eo, gpus);
  Engine& e0 = tp.shard(0);
  Vocab vocab(e0.gguf());
  printf("loaded: %d GPUs, %d layers, n_embd %d, vocab %d | GPU buffers %.2f GiB per GPU | W8 %s | chunk %d | ctx %d | load %.0f ms (GPU 0)\n",
         gpus, e0.hp.n_layer, e0.hp.n_embd, tp.vocab(), e0.gpu_bytes / 1073741824.0,
         e0.w8_resident ? "resident" : "just-in-time", e0.max_chunk, e0.ctx, e0.load_ms);
  if (e0.att_rings())  // (the shared attention's rings, Muse Glimmer: a sliding layer's rows, its window and a chunk)
    printf("rings: %d rows a sliding layer, each GPU (its window and a chunk of %d)\n", e0.att_ring_rows(),
           e0.max_chunk);
  print_tp_block_bytes(tp, gpus);
  fflush(stdout);
  {  // (as one GPU's check: a line per GPU that does not fit; --must-fit exits with code 6 then)
    const std::vector<std::string> fw = tp.fit_warnings();
    for (const std::string& w : fw) zlog::eprintf("inferzero: %s\n", w.c_str());
    if (must_fit && !fw.empty()) return 6;
  }
  auto ms_since = [](std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
  };
  auto syncs = [&] {  // (GPU 0's time in the shards' sums: its GPU's wait + the barrier)
    return std::make_pair(tp.comm().wait_ms[0], tp.comm().reduces[0]);
  };
  auto read_bytes = [&] {
    uint64_t b = 0;
    for (int r = 0; r < gpus; ++r) b += tp.shard(r).rd_bytes;
    return b;
  };
  const std::vector<int> prompt = bench_pp > 0 ? bench_prompt(toks, bench_pp) : toks;
  const bool made_up = bench_pp > 0 && toks.empty();
  if (prompt.empty()) { zlog::eprintf("no tokens\n"); return 1; }
  if (bench_batch > 1) {  // batched decoding over the split model's slots: bit-identical to each slot alone, then the speed
    const int NS = bench_batch, K = 8;
    if (!tp.batch_ok() || tp.slot_count() < NS) { zlog::eprintf("--bench-batch: no batched decoding for this model\n"); return 1; }
    if ((int)prompt.size() < NS + 8) { zlog::eprintf("--bench-batch %d: the prompt needs at least %d tokens\n", NS, NS + 8); return 1; }
    const size_t V = (size_t)tp.vocab();
    auto fnv = [&](const float* p) {
      uint64_t h = 1469598103934665603ull;
      const uint8_t* b = (const uint8_t*)p;
      for (size_t i = 0; i < V * 4; ++i) h = (h ^ b[i]) * 1099511628211ull;
      return h;
    };
    auto argmax = [&](const float* p) { return (int)(std::max_element(p, p + V) - p); };
    // slot s: the prompt less its last s tokens (each slot its own conversation)
    auto feed = [&](int s) -> const std::vector<float>& {
      tp.bind(s);
      tp.reset();
      for (int r = 0; r < gpus; ++r) tp.shard(r).reset_drafter_choice();
      return tp.forward(prompt.data(), (int)prompt.size() - s);
    };
    std::vector<std::vector<uint64_t>> alone(NS), batched(NS);
    // (with a drafter: a drafted step of each slot before the batched ones and one after, as on one GPU)
    using Drafted = std::pair<std::vector<int>, std::vector<uint64_t>>;  // the drafts, their verified rows
    std::vector<Drafted> before[2], after[2];
    auto draft_step = [&](int t, std::vector<Drafted>& to) {
      if (!tp.mtp_drafting()) return t;
      Drafted d;
      bool copied = false;
      const std::vector<float>& l = tp.draft_verify(t, e0.opt.mtp_drafts, nullptr, d.first, copied);
      const int nd = (int)d.first.size();
      for (int k = 0; k <= nd; ++k) d.second.push_back(fnv(&l[k * V]));
      int acc = 0;
      while (acc < nd && argmax(&l[acc * V]) == d.first[acc]) ++acc;
      t = argmax(&l[acc * V]);
      tp.verify_done_all(acc);
      to.push_back(d);
      return t;
    };
    std::vector<int> sl(NS), tk(NS);
    for (int s = 0; s < NS; ++s) {  // each slot alone, K greedy steps
      int t = draft_step(argmax(feed(s).data()), before[0]);
      for (int k = 0; k < K; ++k) {
        const std::vector<float>& l = tp.forward(&t, 1);
        alone[s].push_back(fnv(l.data()));
        t = argmax(l.data());
      }
      draft_step(t, after[0]);
    }
    for (int s = 0; s < NS; ++s) {
      sl[s] = s;
      tk[s] = draft_step(argmax(feed(s).data()), before[1]);
    }
    for (int k = 0; k < K; ++k) {  // the same K steps, every slot in one pass
      const std::vector<float>& l = tp.forward_batch(sl, tk);
      for (int s = 0; s < NS; ++s) {
        batched[s].push_back(fnv(&l[s * V]));
        tk[s] = argmax(&l[s * V]);
      }
    }
    bool same = alone == batched;
    printf("batched vs each slot alone, %d slots x %d steps: logits %s\n", NS, K, same ? "bit-identical" : "DIFFER");
    if (tp.mtp_drafting()) {
      for (int s = 0; s < NS; ++s) {
        tp.bind(s);
        draft_step(tk[s], after[1]);
      }
      const bool ok = before[0] == before[1] && after[0] == after[1];
      printf("drafted steps before and after them, %d slots: drafts %s, verified rows %s\n", NS,
             ok ? "the same" : "DIFFER", ok ? "bit-identical" : "DIFFER");
      same = same && ok;
    }
    const int reps = 16;
    for (int B = 1; B <= std::min(NS, tp.batch_rows()); ++B) {
      double best = 1e30, one = 1e30, wait = 0;
      std::vector<int> bs(sl.begin(), sl.begin() + B), bt(tk.begin(), tk.begin() + B);
      for (int round = 0; round < 3; ++round) {
        const auto [w0, n0] = syncs();
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; ++r) tp.forward_batch(bs, bt);
        const double ms = ms_since(t0) / reps;
        if (ms < best) { best = ms; wait = (syncs().first - w0) / reps; }
        t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; ++r) tp.forward(&bt[0], 1);
        one = std::min(one, ms_since(t0) / reps);
      }
      printf("B %d: %.1f ms per batched step (%.1f tok/s together, %.2f ms waiting for the sums) | one slot alone %.1f ms (%.1f tok/s): %.2fx\n",
             B, best, 1000.0 * B / best, wait, one, 1000.0 / one, one * B / best);
    }
    return same ? 0 : 1;
  }
  if (!kl_ref.empty()) {  // (--kl-ref with every position's reference log-probs: the prompt fed token by token, as --kl-decode)
    // (Inkling 2: the head's rows past the vocabulary are -inf logits; the reference holds the vocabulary only)
    const size_t V = e0.hp.inkling ? (size_t)e0.ink_vocab() : (size_t)tp.vocab();
    const std::vector<float> ref = read_kl_ref(kl_ref, V);
    if (ref.empty()) { zlog::eprintf("cannot read %s\n", kl_ref.c_str()); return 1; }
    if (ref.size() != V * prompt.size()) { zlog::eprintf("reference must hold every position\n"); return 1; }
    double sum = 0, mxk = 0;
    int agree = 0;
    // the prompt path first (a prompt of one chunk: every row's logits from the rows the pass left, keep_rows), then
    // the same tokens fed one by one
    if ((int)prompt.size() <= e0.max_chunk) {
      for (int r = 0; r < gpus; ++r) tp.shard(r).keep_rows = true;
      tp.forward(prompt.data(), (int)prompt.size());
      for (size_t r = 0; r < prompt.size(); ++r) {
        const auto& l = tp.logits_at((int)r);
        const double mx = *std::max_element(l.begin(), l.end());
        double z = 0;
        for (float v : l) z += std::exp((double)v - mx);
        const float* rr = ref.data() + r * V;
        double kl = 0;
        for (size_t i = 0; i < V; ++i)
          if (rr[i] > -1e30f) kl += std::exp((double)rr[i]) * (rr[i] - (l[i] - mx - std::log(z)));
        kl += kl_tail(l.data(), rr);  // (a compact reference's rest, read_kl_ref)
        sum += kl;
        kl_show(r, kl, rr, V, "prompt path, ");
        mxk = std::max(mxk, kl);
        agree += (std::max_element(l.begin(), l.end()) - l.begin()) == (std::max_element(rr, rr + V) - rr);
        kl_flip(r, l.data(), rr, V);
      }
      printf("KL prompt path (ref || inferzero) = %.5f (mean over %zu positions, max %.5f), top-1 agreement %d/%zu%s\n",
             sum / prompt.size(), prompt.size(), mxk, agree, prompt.size(), kl_ties().c_str());
      for (int r = 0; r < gpus; ++r) tp.shard(r).keep_rows = false;
      tp.reset();
      sum = mxk = 0;
      agree = 0;
    }
    const size_t half = prompt.size() / 2;
    double sum_t = 0, mxk_t = 0;
    int agree_t = 0;
    g_kl_tail_from = half;
    g_kl_tail = KlTies();
    for (size_t r = 0; r < prompt.size(); ++r) {
      const auto& l = tp.forward(&prompt[r], 1);
      const double mx = *std::max_element(l.begin(), l.end());
      double z = 0;
      for (float v : l) z += std::exp((double)v - mx);
      const float* rr = ref.data() + r * V;
      double kl = 0;
      for (size_t i = 0; i < V; ++i)
        if (rr[i] > -1e30f) kl += std::exp((double)rr[i]) * (rr[i] - (l[i] - mx - std::log(z)));
      kl += kl_tail(l.data(), rr);  // (a compact reference's rest, read_kl_ref)
      sum += kl;
      kl_show(r, kl, rr, V, "decode path, ");
      mxk = std::max(mxk, kl);
      const bool same = (std::max_element(l.begin(), l.end()) - l.begin()) == (std::max_element(rr, rr + V) - rr);
      agree += same;
      kl_flip(r, l.data(), rr, V);
      if (r >= half) {
        sum_t += kl;
        mxk_t = std::max(mxk_t, kl);
        agree_t += same;
      }
    }
    printf("KL decode path (ref || inferzero) = %.5f (mean over %zu positions, max %.5f), top-1 agreement %d/%zu%s\n",
           sum / prompt.size(), prompt.size(), mxk, agree, prompt.size(), kl_ties().c_str());
    if (prompt.size() > half)
      printf("KL decode tail, positions %zu-%zu = %.5f (max %.5f), top-1 agreement %d/%zu, without near-ties: %zu / %zu (%.1f %%)\n",
             half, prompt.size() - 1, sum_t / (double)(prompt.size() - half), mxk_t, agree_t, prompt.size() - half,
             g_kl_tail.ok, g_kl_tail.n, g_kl_tail.n ? 100.0 * (double)g_kl_tail.ok / (double)g_kl_tail.n : 0.0);
    g_kl_tail_from = (size_t)-1;
    return 0;
  }
  tp.forward(prompt.data(), std::min((int)prompt.size(), 64));  // warm-up (kernels, page-in)
  // (the one-token kernels too, untimed, as the one-GPU path's warm_up_once: the pass above builds only the prompt
  //  path, so each shard built its generation kernels on the first timed step: a 27B's first tg128 12.6 tok/s, the
  //  rerun 36.5; #131. Reset before it, as the one-GPU path (a short prompt's context has no room past it, #125);
  //  every prompt run below resets, so the logits are unchanged)
  if (n_gen > 0) {
    const int t = prompt[0];
    tp.reset();
    tp.forward(&t, 1);
  }
  if (bench_pp > 0) {  // (the PLE table's warm-up done before timing: Engine::ple_warm_wait; shard 0 warms the file)
    double w = 0;
    for (int r = 0; r < gpus; ++r) w += tp.shard(r).ple_warm_wait();
    if (w > 0) printf("(waited %.1f s for the PLE table's warm-up before timing)\n", w / 1e3);
  }
  const int runs = bench_pp > 0 ? 3 : 1;
  std::vector<float> lg;
  // (--prof / --prof-gen on the tensor split: each shard's events, collected on its own GPU)
  auto shard_prof = [&](bool on) { for (int r = 0; r < gpus; ++r) tp.shard(r).profile = on; };
  auto shard_tables = [&](const char* what) {
    zrt::Dev* const saved = zrt::cur;
    for (int r = 0; r < gpus; ++r) {
      zrt::cur = zrt::devs[r];
      tp.shard(r).collect_profile_pub();
      tp.shard(r).profile = false;
      print_split_prof(tp.shard(r), what, r);
    }
    zrt::cur = saved;
  };
  for (int r = 0; r < runs; ++r) {
    tp.reset();
    shard_prof(prof && !prof_gen && r == runs - 1);
    const auto [w0, n0] = syncs();
    const auto t0 = std::chrono::steady_clock::now();
    lg = tp.forward(prompt.data(), (int)prompt.size());
    const double ms = ms_since(t0);
    const auto [w1, n1] = syncs();
    printf("pp%zu run %d: %.1f ms  ->  %.1f tokens/s%s (sums: %lld, %.1f ms waiting)\n", prompt.size(), r, ms,
           prompt.size() / ms * 1000.0, bench_note(bench_pp, toks), (long long)(n1 - n0), w1 - w0);
  }
  if (prof && !prof_gen) shard_tables("prompt, GPU");
  shard_prof(prof_gen);  // (--prof-gen: the generation steps below)
  if (bench_pp <= 0) {
    std::vector<std::pair<int, float>> tk;
    top_k(lg, 10, tk);
    printf("top-10 next token:");
    for (auto& [id, p] : tk) printf(" %d(%.4f)", id, p);
    printf("\n");
  }
  FILE* dl = dump_logits.empty() ? nullptr : open_out(dump_logits);
  OutGuard close_dl{dl};
  if (dl) fwrite(lg.data(), sizeof(float), lg.size(), dl);
  int tok = (int)logit_scan::first_max(lg.data(), lg.size());
  if (made_up) tok = 1000;
  std::vector<int> gen;
  std::vector<double> step_ms;
  const uint64_t b0 = read_bytes();
  const auto [w0, n0] = syncs();
  std::vector<uint64_t> ln0;  // (ARC_LAUNCH_STATS: each card's launches before the generated tokens)
  for (int r = 0; r < gpus; ++r) ln0.push_back(zrt::devs[r]->ln_n);
  const auto t1 = std::chrono::steady_clock::now();
  if ((eo.mtp || !eo.dspark.empty()) && tp.mtp_drafting() && bench_pp <= 0) {  // (MTP, or Inkling 2's DSpark)
    // Speculative decoding with GPU 0's MTP block, verified by one pass of every shard.
    std::vector<int> hist(prompt.begin(), prompt.end());
    const int nd = std::max(1, tp.shard(0).opt.mtp_drafts);  // (--mtp-drafts, or the count GPU 0 chose for the model)
    const MtpRunStats stats = run_mtp_generation(
        gen, tok, n_gen, vocab.eos, (size_t)tp.vocab(), dl,
        [&](int token, const std::vector<int>& generated) {
          hist.resize(prompt.size());
          hist.insert(hist.end(), generated.begin(), generated.end() - 1);
          MtpPass pass;
          const auto start = std::chrono::steady_clock::now();
          const std::vector<float>& logits = tp.draft_verify(token, nd, &hist, pass.drafts, pass.copied);
          pass.draft_ms = ms_since(start);
          pass.logits = &logits;
          return pass;
        },
        [&](int accepted) { tp.verify_done_all(accepted); });
    if (stats.steps) printf("MTP: %d drafts, %d accepted (%.1f %%), %.2f tokens per main-model pass (%d passes)\n",
                            stats.drafted, stats.accepted, stats.drafted ? 100.0 * stats.accepted / stats.drafted : 0.0,
                            (double)(stats.steps + stats.accepted) / stats.steps, stats.steps);
    if (stats.steps) printf("MTP time: drafting and verification %.1f ms, verify_done %.1f ms\n",
                            stats.draft_ms + stats.verify_ms, stats.done_ms);
  } else
  for (int i = 0; i < n_gen; ++i) {
    gen.push_back(tok);
    if (bench_pp <= 0 && tok == vocab.eos) break;
    const auto ts = std::chrono::steady_clock::now();
    const auto& l2 = tp.forward(&tok, 1);
    step_ms.push_back(ms_since(ts));
    if (dl) fwrite(l2.data(), sizeof(float), l2.size(), dl);
    tok = (int)logit_scan::first_max(l2.data(), l2.size());
  }
  close_out(dl, dump_logits);
  const double gms = ms_since(t1);
  const auto [w1, n1] = syncs();
  if (bench_pp <= 0) {
    printf("greedy:");
    for (int id : gen) printf(" %d", id);
    printf("\n");
    // (the one-GPU path's line, the same count: tests/gemm_golden.ps1 reads it for every path, 2026-11-28)
    printf("generation: %zu tokens in %.1f ms (%.2f t/s)\n", gen.size(), gms, gen.size() / gms * 1000.0);
  }
  if (!step_ms.empty()) {
    std::vector<double> st = step_ms;
    std::sort(st.begin(), st.end());
    printf("tg%zu: %.1f ms  ->  %.2f tokens/s%s | steps min %.1f, median %.1f ms | sums per token %.0f, "
           "%.2f ms of each token waiting\n",
           step_ms.size(), gms, step_ms.size() / gms * 1000.0, bench_note(bench_pp, toks), st.front(),
           st[st.size() / 2],
           (double)(n1 - n0) / step_ms.size(), (w1 - w0) / step_ms.size());
    if (tp.comm().devsync) printf("(ARC_TP_DEVSYNC: the direct sums wait on the GPUs, not counted in that waiting time)\n");
    const double gb = (read_bytes() - b0) / 1e9;
    printf("weights read: %.0f MB per token over %d GPUs, %.1f GB/s together\n", gb * 1000 / step_ms.size(), gpus, gb / gms * 1000);
  }
  if (zrt::launch_stats && step_ms.size() > 0)  // (each card's launches a token, its sums included)
    for (int r = 0; r < gpus; ++r)
      zrt::print_launches("card-" + std::to_string(r), (double)(zrt::devs[r]->ln_n - ln0[r]) / step_ms.size(),
                          "a token, split by tensors, " + std::to_string(gpus) + " cards");
  if (prof_gen) {
    printf("(over %zu generation steps, profiled: slower)\n", step_ms.size());
    shard_tables("generation, GPU");
  }
  if (show) printf("----- text -----\n%s\n----------------\n", vocab.decode(gen).c_str());
  return 0;
}

static int run_main(int argc, char** argv);
int main(int argc, char** argv) {
#ifndef _WIN32
  stopsig::start();  // (before any thread: a stop while kernels compile ends it too)
#endif
  full_speed_process();
  // (a split model that gave up on a GPU: no destructors or exit handlers, which could wait on the threads it left
  //  running; code 5, gpufail's Other; engine_tp.h tp_gave_up_exit)
  auto leave = [](int code) {
    if (!tp_gave_up().load()) return code;
    fflush(stdout);
    fflush(stderr);
    _Exit(gpufail::Other);
  };
  try {
    const int code = leave(run_main(argc, argv));
    // (what was printed did not all arrive, a full disk under a redirected output: an error, not code 0. Without an
    //  output at all, a program without a console on Windows, there is nothing to miss)
#ifdef _WIN32
    const bool has_out = _fileno(stdout) >= 0;
#else
    const bool has_out = fcntl(fileno(stdout), F_GETFD) != -1;
#endif
    if (has_out && (fflush(stdout) != 0 || ferror(stdout)) && code == 0) {
      zlog::eprintf("error: the output could not all be written (is the disk full?)\n");
      return 1;
    }
    return code;
  } catch (const std::exception& e) {
    zlog::eprintf("error: %s\n", e.what());
    // (_Exit, as serverz: after a split model's GPU did not finish, a normal exit ran the Level Zero driver's own
    //  clean-up, which waited for that work for good and kept the GPU: a B580, 2026-12-25)
    fflush(stdout);
    fflush(stderr);
    const bool gpu = dynamic_cast<const zrt::GpuWaitError*>(&e) || tp_gave_up().load();
    _Exit(gpu ? (int)gpufail::Other : 1);
  }
}

static int run_main(int argc, char** argv) {
  if (argc >= 2 && std::string(argv[1]) == "--clear-hang") {  // (the failsafe's marker, src/gpu_fail.h; no GPU)
    if (gpufail::clear_marker()) printf("deleted the GPU hang marker\n");
    else printf("no GPU hang marker\n");
    return 0;
  }
  if (argc >= 2 && std::string(argv[1]) == "--host-usm-check") {  // (zrt::host_usm on this driver: no kernel runs)
    ClRt rt;
    if (!rt.init()) { zlog::eprintf("error: no GPU\n"); return 1; }
    const size_t n = 4096;
    void* h = zrt::host_alloc(n);
    std::vector<uint8_t> m(n);
    void* dv = nullptr;
    ze_device_mem_alloc_desc_t dd{ZE_STYPE_DEVICE_MEM_ALLOC_DESC, nullptr, 0, 0};
    const bool have_dev = zeMemAllocDevice(zrt::C(), &dd, n, 4096, zrt::D().dev, &dv) == ZE_RESULT_SUCCESS;
    struct Case { const char* what; bool got, want; };
    const Case cs[] = {
        {"host_alloc(4096), the whole of it", zrt::host_usm(h, n), true},
        {"host_alloc(4096), its last 1024 bytes", zrt::host_usm((uint8_t*)h + n - 1024, 1024), true},
        {"malloc'd memory (std::vector)", zrt::host_usm(m.data(), n), false},
        {"host_alloc(4096), 4100 bytes from its start", zrt::host_usm(h, n + 4), false},
        {"host_alloc(4096), 8 bytes from its last 4", zrt::host_usm((uint8_t*)h + n - 4, 8), false},
        {"device memory (zeMemAllocDevice)", have_dev && zrt::host_usm(dv, n), false},
    };
    int bad = 0;
    printf("host-usm-check: the loader's zeMemGetAllocProperties %s, zeMemGetAddressRange %s\n",
           zeMemGetAllocProperties ? "found" : "MISSING", zeMemGetAddressRange ? "found" : "MISSING");
    for (const Case& c : cs) {
      printf("  %-46s %-5s (want %s)%s\n", c.what, c.got ? "true" : "false", c.want ? "true" : "false",
             c.got == c.want ? "" : "  WRONG");
      bad += c.got != c.want;
    }
    if (!have_dev) printf("  (no device allocation made: its case is not a check)\n");
    if (dv) zrt::mem_free(zrt::C(), dv);
    zrt::mem_free(zrt::C(), h);
    printf("host-usm-check: %s\n", bad ? "FAILED" : "passed");
    return bad ? 1 : 0;
  }
  const bool help = argc >= 2 && (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h");
  if (argc < 2 || help) {
    fprintf(stderr,
            "usage: runz model.gguf PROMPT [options]  feeds a prompt, prints the top next tokens and a greedy continuation\n"
            "       runz model.gguf --bench-pp N [--n N] prompt processing of N tokens, then generation speed\n"
            "                             (with --text-file / --tokens-file: the text's first N tokens, not\n"
            "                             made-up ones, which use few of a MoE model's experts)\n"
            "                             (a MoE model that does not fit the GPU: the runs that measure or check read\n"
            "                             the saved list of cached experts, its .lru file, and never write it;\n"
            "                             a plain prompt, a chat and the server do)\n"
            "       runz --clear-hang     delete the GPU hang marker (after a GPU hang, GPU programs refuse to start until the\n"
            "                             computer restarts; docs/gpu-failsafe.md)\n"
            "       runz --host-usm-check  check that the driver tells host USM from other memory (ARC_XCPU_KCOPY's\n"
            "                             check: host_alloc true, malloc / device memory / a range past the end false)\n"
            "prompt:\n"
            "  --tokens 1,2,3        token ids               --tokens-file F   token ids from a file (comma separated)\n"
            "  --text-file F         text, tokenized with the model's vocabulary (special tokens such as <|im_start|> parsed)\n"
            "  --dump-ids F          write the prompt's token ids to F and exit\n"
            "  --must-fit            exit (code 6) when the model and the context exceed the GPU share (a warning without)\n"
            "generation:\n"
            "  --n N                 tokens to generate (default 16)     --show   print the generated text\n"
            "  --dump-logits F       write the prompt logits and every generation step's (f32) to F, to compare runs bitwise\n"
            "                        (plain decoding writes one row more, its last token's: a drafted run's rows are\n"
            "                        the plain run's first N, so compare those)\n"
            "  --snap-test           a snapshot (device, then host) restored after other tokens, the next tokens' logits\n"
            "                        against a fresh run, bit for bit (DeepSeek-V4.1's rings and pending rows; the\n"
            "                        shared attention's rings, Muse Glimmer: the window copied, put back; a rewind).\n"
            "                        With --gpus N (either split): on every GPU, as serverz --gpus drives them\n"
            "  --mtp                 speculative decoding (the model's MTP block)\n"
            "  --mtp-drafts N        drafts per step, 2..7 (default: 27B 7 on iGPUs, 4 on the A770 / B60 / B65 / B580, 3 on\n"
            "                        the B70; 35B-A3B 5; Qwen 4B and smaller, Qwen4, Flash Next 3; 9B 2; with\n"
            "                        --dflash 7)\n"
            "  --mtp-model F         the MTP head in a file of its own (Qwen3.8 Flash Next's\n"
            "                        mtp-*.gguf head; for a dense Qwen3.5 / 3.8 fine-tune without an MTP block, the\n"
            "                        base model's .gguf, whose block must match it; Qwen4: in place of the file's own\n"
            "                        block); default: an mtp-*.gguf next to the model\n"
            "  --dflash DIR|FILE     speculative decoding with a DFlash2 block drafter (Qwen3.8 27B, Qwen3.6 35B-A3B,\n"
            "                        Qwen4 35B-A3B, Flash Next: a folder; Muse Glimmer: its dflash-*.gguf;\n"
            "                        Spark-X2.6: its DSpark .gguf)\n"
            "  --dspark FILE         Inkling 2: drafting with its DSpark drafter (dspark-*.gguf; 3 drafts a step)\n"
            "  --draft auto|mtp|dflash  with --dflash: both drafters picked per step (auto), the MTP block only, or\n"
            "                        DFlash2 only (the MTP block is not loaded)\n"
            "  --mtp-min-p P         draft a second token only above this MTP probability (default 0.5,\n"
            "                        NemoChonk 0.9)\n"
            "  --copy-draft          where the last tokens appeared earlier in the context, draft what followed them\n"
            "                        there (copy drafting; the same output, verified as any drafts); with --mtp the MTP\n"
            "                        block drafts where nothing repeats\n"
            "engine:\n"
            "  --ctx N               context (default: what the prompt needs)     --chunk N   prompt tokens per step\n"
            "  --feed-step N         feed the prompt in calls of N tokens (tests resuming mid-prompt)\n"
            "  --first-layers N      a speed test, not a use: the model's first N layers alone, then its norm and\n"
            "                        head (a MoE model whose experts then all fit the GPU). The text means nothing.\n"
            "                        With --bench-pp the text goes on in place of the generated tokens\n"
            "  --budget GB           keep decoded weights resident when the model and them fit in GB. Default: as the\n"
            "                        server, resident when they fit the GPU with the context (system RAM on an iGPU: the\n"
            "                        start line says how much), else within 9 GB; Alchemist cards (A770, A750, A580)\n"
            "                        without --budget: decoded just in time, for the Arc 140T preset. Above it they are\n"
            "                        decoded just in time, and on discrete cards (and iGPUs with 16-lane XMX and a GPU\n"
            "                        share of 64 GiB or more) the layers loaded first keep a resident copy in the room the\n"
            "                        context leaves (ARC_W8_PARTIAL_GB=0: off, a number: that many GB; on other iGPUs only\n"
            "                        a number works). --budget 0: just in time\n"
            "  --gpus N              the model split over N GPUs (Qwen3.5 / 3.6 / 3.8, the 35B-A3B, Qwen4, Flash\n"
            "                        Next, DeepSeek-V4.1, Inkling 2, Muse Glimmer over 2): the prompt or --bench-pp,\n"
            "                        then greedy generation (ARC_TP_SIM=1: N shards on GPU 0, to test the split)\n"
            "  --split tensor|layer  with --gpus: tensor (the default) splits each layer's matrices over the GPUs, with\n"
            "                        sums every layer; layer gives each GPU whole layers, one hand-off a token\n"
            "                        (--mtp drafts on the last stage, all stages verify): no sums, so slow links\n"
            "                        cost little, but one request runs at about one card's speed. --tensor-split\n"
            "                        a,b,...: each GPU's share of the layers\n"
            "  --attn-f32           f32 attention (f16 K/V)      --act256    one activation scale per 256 values (not 32)\n"
            "  --mode fast|balanced|precise   speed against accuracy (Qwen4, Flash Next).\n"
            "                        fast: the fastest, less exact on code and tables.\n"
            "                        balanced: nearly as exact as precise, faster, with less memory; the default.\n"
            "                        precise: the closest to full precision. Nanbeige4.3: balanced or precise. Other\n"
            "                        models have one mode (ARC_FN_PRECISE=0, 2, 1)\n"
            "  --npu on|off|force    the NPU computes part of each prompt chunk next to the GPU (27B; force: any\n"
            "                        Qwen3.5 / 3.6 / 3.8 model; default off, or ARC_NPU)\n"
            "profiling:\n"
            "  --prof                time to first token and per-kernel profile of the prompt\n"
            "  --kernel-kit          each kernel's forms this GPU builds (register files, reads ahead, ...) timed\n"
            "                        alone at its real launch, one prompt chunk and one token, outputs compared bit\n"
            "                        for bit; with --text-file FILE (real text routes a MoE's experts as in use). One\n"
            "                        GPU; integrated GPUs only for now (ARC_KIT_DISCRETE=1: a discrete card too)\n"
            "  --driver-reserve-gb N GPU memory left to the driver, GiB (default 0.5; ARC_DRIVER_RESERVE_GB too)\n"
            "  --prof-gen            per-kernel profile of generation (ARC_PROF_LAYERS=8: per group of 8 layers); with\n"
            "                        --bench-pp: the tokens profiled, then again plain for tg and the GPU's idle per\n"
            "                        token (the plain pass N tokens deeper into the context: compare tg with tg); with\n"
            "                        --bench-batch: each kernel's GPU time of a step alone and batched\n"
            "accuracy:\n"
            "  --kl-ref F            KL of the next-token distributions against an f32 reference (tools\\ref_forward,\n"
            "                        its REF_COMPACT form too), with the position of the largest\n"
            "                        (--split layer: the tokens fed one by one, every position's reference)\n"
            "  --kl-decode           with --kl-ref: through the token-by-token generation path\n"
            "  (ARC_KL_FLIPS=1 with --kl-ref: each position whose top token is not the reference's, with the reference's\n"
            "   top two and their margin)\n"
            "  (the same-top-token share is also given without near-ties: positions whose reference top two are within\n"
            "   ARC_KL_TIE nats, default 0.08, left out of it; the KL counts every position)\n"
            "  --spill-scan          every kernel form the load and short passes (1, 2, 4, 8, 9, 16, 512 rows and the\n"
            "                        chunk, then a token; drafting with --mtp / --dflash / --dspark; 2 slots batched;\n"
            "                        the chunk and a token from --spill-depth N, default 20000, 0 none) create on this\n"
            "                        GPU, each with the driver's spill bytes and its build options, worst first, and\n"
            "                        what it could not reach; no text made, exit 0 (docs/spills.md). The memory plan\n"
            "                        leaves out the depth pass and the second slot where they do not fit (said);\n"
            "                        --spill-no-batch leaves the second slot out; --spill-dry: the passes' kernels made\n"
            "                        (their forms recorded) but not run, seconds instead of a minute on a big model;\n"
            "                        not with a MoE model, whose routing the host reads (said, the passes run).\n"
            "                        With --gpus N (the tensor split): every shard's forms and the sums' (tp.cl)\n"
            "  --ckpt-check         the prompt's checkpoints taken chunk by chunk and from inside its segments: equal\n"
            "                       byte for byte, and equal logits from each of them on\n"
            "  --slots-check        two conversations (the prompt's halves) alone, then held at once in slots 0 and 1\n"
            "                        with their steps interleaved and batched: every logit must be bit for bit the same\n"
            "  --sample-check       the logits compacted on the GPU (docs/design-step-waits.md step 5) against the full\n"
            "                        rows: the GPU's candidates equal the CPU's, and the server's sampler takes the same\n"
            "                        tokens from them over a grid of settings (with --mtp also the verify rows)\n"
            "  --bench-batch N       time of a batched decoding step over 1..N slots against one slot alone; with --gpus,\n"
            "                        first a check that the batched steps' logits equal each slot's alone, bit for bit\n"
            "  --perplexity F        perplexity of a text file (llama-perplexity method: second half of each chunk scored)\n"
            "  --ppl-ctx N           chunk length (default 512)   --ppl-chunks N   chunks to score (default all)\n"
            "  --ppl-dump F          write the chunks' token ids to F (for ref_forward)\n"
            "  --ppl-kl-save F       save each scored token's top-64 log-probs   --ppl-kl F   KL against such a file\n"
            "  --ppl-score-last N    score only the last N positions of each chunk   --ppl-score-step S  feed those S at a\n"
            "                        time (S <= 8: through the generation / verification kernels)\n"
            "PROMPT is text (special tokens such as <|im_start|> parsed); a long one: --text-file (Windows limits a\n"
            "command line to ~32K characters).\n"
            "environment (tests): ARC_NO_XMX=1 DP4a instead of XMX (Xe2 / Xe3), ARC_XMX_TRY=1 the XMX check on any GPU (=2 / =3: a\n"
            "  right / wrong DP4a variant in the XMX slot, the check must pass / fail),\n"
            "  ARC_NO_SG8=1 the 16-lane kernels, ARC_FN_Q2=1 Flash Next's dense\n"
            "  matmuls, and all of NemoChonk (with its K/V cache in f16), on two passes,\n"
            "  ARC_ZE_KPROPS=1 register spills per kernel (ARC_NO_KCACHE=1: build them again),\n"
            "  ARC_KLIST=1 each kernel's cache file and build options (for ocloc disasm),\n"
            "  ARC_VIT_Q2=0 / 1 the vision encoders' int8 matmuls off / on, A/B switches of the 2026-10-27 kernel\n"
            "  changes: ARC_MOE_TM_SMALL=0 (MoE tiles of 16 for 2-8 rows), ARC_MOE_GR_DN_S=1, ARC_RG_IMUL=1; of the stacked\n"
            "  float matrices (BF16 models, 2026-10-31): ARC_NO_QZ_FLT=1, ARC_NO_GU_FLT=1, ARC_NO_QKV_FLT=1, ARC_NO_QZAB16=1;\n"
            "  the discrete cards' defaults of 2026-11-15 to 17 turned off (iGPUs do not use them, but for the first):\n"
            "  ARC_ATTN_FX=0 prompt attention as flash attention on XMX (also on iGPUs with 16-lane XMX), ARC_GEMM_XW_WGX=1\n"
            "  the H8 GEMM's work-groups of 4 column sub-groups (2 / 8: that many), ARC_GEMM_XW_2D=0 its 2D block loads,\n"
            "  ARC_GEMV_DB=0 the GEMV's read-ahead (dense models), ARC_GEMV_WAVE=0 GEMV rows from the GPU's threads,\n"
            "  ARC_H8_GRF=256 / ARC_MOE_GRF=256 the H8 and MoE GEMM kernels' 256 registers (not 128), ARC_MOE_GEMM_PAD=0\n"
            "  padded experts' gate / up per tile (Flash Next), ARC_140T=0 the Alchemist cards' Arc 140T preset\n"
            "  ARC_GEMM_XW_GU=0 / 1: the FFN's gate and up GEMMs in one launch, the same results (on by default on discrete\n"
            "  cards with 16-lane XMX and on Alchemist (8 lanes, since 2026-11-23), opt-in on the 140V / B390 / 140T)\n"
            "  8-lane XMX: ARC_GEMM_XW_SHAPE=0 one tile for every prompt GEMM (default on Alchemist, one GPU: a tile per shape;\n"
            "  ARC_GEMM_XW_NC_E=2 turns it off),\n"
            "  ARC_GEMM_XW_DB=0 / 1 the 32-token tiles' reads one step ahead (default on Alchemist), the same results;\n"
            "                   =2 every tile, the next weights in place and the loop unrolled by 4 (opt-in)\n"
            "  ARC_GEMM_XW_BIG=0 / 1 the 32 x 32 tile through local memory where it fits (default on Alchemist),\n"
            "  ARC_GEMM_XW_EPI2=0 / 1 the epilogue a row at a time (default on Alchemist), ARC_GEMM_XW_SLM=1 / 2 / 8\n"
            "  local memory with that many token sub-groups (=1: 4) on every tile it fits; all the same results\n"
            "  ARC_GEMM_XW_WGL=0 / 1 the big tile's operands in its work-group order (default on Alchemist, the same results)\n"
            "  ARC_GEMM_XW_SLM_WG_GU=X,Y the gate / up GEMMs' big-tile sub-groups, the others ARC_GEMM_XW_SLM_WG's (Alchemist: 4,8)\n"
            "  ARC_GEMM_XW_BG=1 (with WGL) the big tile's B read from global memory, only A in local memory (opt-in, the same)\n"
            "  ARC_GEMM_XW_SPLIT=0 / 1 the big tile's stage barrier split in arrive and wait (default on Alchemist, with\n"
            "  ARC_GEMM_XW_SLM_WG 4,8 for every GEMM; =0: the barrier and the shapes of before; the same results)\n"
            "  ARC_H8_OUT=0 / 1 the DeltaNet / attention outputs rotated for H8 by the kernels that make them (default on\n"
            "  the GPUs with XMX, the same results)\n"
            "  MoE partly off the GPU: ARC_XCPU=0 / 1 the experts missing from the GPU cache computed by the CPU from the RAM\n"
            "  tier (KL-checked; on by default on discrete 16-lane cards: the B-series, a Data Center Max; off on Alchemist and\n"
            "  iGPUs; the same results run to run from the same cache state, its .lru file); in Flash Next's precise\n"
            "  mode one int8 pass on the CPU by default (faster), ARC_XCPU_Q2=1 both passes as on the GPU (exact)\n"
            "  ARC_XRAM_GB=N the RAM tier' size per GPU (0: none), ARC_XRAM_FILL=1 / 0 the expert cache's fill at start\n"
            "  into the RAM tier too or not (default: not, where the tier and the cache cannot hold every expert)\n");
    return help ? 0 : 1;
  }
  std::string model = argv[1], tokens_arg, kl_ref, ppl_file, ppl_dump, text_prompt, dump_ids;
  bool prompt_given = false;  // (a prompt option on the line, whatever its file held)
  std::string ppl_kl_save, ppl_kl;
  int ppl_ctx = 512, ppl_chunks = 0, ppl_score_last = 0, ppl_score_step = 0;
  int n_gen = 16, chunk = 0, ctx = 0, bench_pp = 0, feed_step = 0, gpus = 1;
  EngineOptions eo;
  bool prof = false, show = false, prof_gen = false, kl_decode = false, slots_check = false, must_fit = false;
  bool kernel_kit = false;  // (zero/kernel_kit.h)
  bool ckpt_check = false;
  bool sample_check = false;
  int prof_steps = 0;  // (the drafted steps --prof-gen's table covers, for print_draft_parts)
  int bench_batch = 0;
  std::string split_mode = "tensor";  // (--split tensor | layer: zero/mgpu/engine_tp.h or engine_pp.h)
  std::vector<double> split_shares;   // (--tensor-split a,b,...: each GPU's share of the layers with --split layer)
  bool snap_test = false;       // (--snap-test: a snapshot restored after other tokens, logits bitwise)
  bool spill_scan = false;      // (--spill-scan: every kernel form a load and short passes create, with its spill bytes)
  int spill_depth = 20000;      // (--spill-depth N: the scan's passes at position N too, the forms past 16K; 0: none)
  bool spill_batch = true;      // (--spill-no-batch: the scan without its second slot and batched pass)
  bool spill_dry = false;       // (--spill-dry: the passes' kernels made, not run; zrt::launch_dry)
  std::string dump_logits;  // every generation step's logits (f32), to compare two builds / settings bitwise
  for (int i = 2; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> const char* {  // (an option's value; missing at the end of the line: an error, not argv[argc])
      if (i + 1 >= argc) { zlog::eprintf("%s: missing value\n", a.c_str()); exit(1); }
      return argv[++i];
    };
    if (a == "--tokens" || a == "--tokens-file" || a == "--text-file") prompt_given = true;
    if (a == "--tokens") tokens_arg = next();
    else if (a == "--tokens-file") {
      std::ifstream f(next());
      std::stringstream ss;
      ss << f.rdbuf();
      tokens_arg = ss.str();
    }
    else if (a == "--text-file") {  // prompt text (special tokens parsed), tokenized with the model's vocabulary
      std::ifstream f(next(), std::ios::binary);
      std::stringstream ss;
      ss << f.rdbuf();
      text_prompt = ss.str();
    }
    else if (a == "--dump-ids") dump_ids = next();  // write the prompt's token ids (comma separated) and exit
    else if (a == "--must-fit") must_fit = true;  // exit (code 6) when the model and context exceed the GPU share
    else if (a == "--feed-step") feed_step = atoi(next());
    else if (a == "--first-layers") {
      eo.first_layers = eo.pp_end = atoi(next());
      if (eo.first_layers < 1) { zlog::eprintf("--first-layers: a number from 1\n"); return 1; }
    }
    else if (a == "--n") n_gen = atoi(next());
    else if (a == "--chunk") chunk = atoi(next());
    else if (a == "--ctx") ctx = atoi(next());
    else if (a == "--bench-pp") bench_pp = atoi(next());
    else if (a == "--prof") prof = true;
    else if (a == "--kernel-kit") kernel_kit = zrt::kit = true;  // (before the load: every kernel's arguments kept)
    else if (a == "--show") show = true;
    else if (a == "--dump-logits") dump_logits = next();
    else if (a == "--prof-gen") prof_gen = true;
    else if (a == "--driver-reserve-gb" && i + 1 < argc) plat::set_env("ARC_DRIVER_RESERVE_GB", argv[++i]);  // (Engine::driver_slack)
    else if (a == "--act256") eo.act32_all = false;
    else if (a == "--attn-f32") eo.attn_int8 = false;
    else if (a == "--mode") {
      const std::string v = next();
      const int m = Engine::mode_by_name(v);
      if (m < 0) throw std::runtime_error("--mode: expected fast, balanced or precise (got \"" + v + "\")");
      plat::set_env("ARC_FN_PRECISE", std::to_string(m).c_str());
    }
    else if (const char* m = Engine::old_mode_flag(a)) throw std::runtime_error(a + " is now " + m);
    else if (a == "--npu") {  // the NPU next to the GPU for prompt chunks (zero/npu): on, off, force
      const std::string v = next();
      eo.npu = v == "on" ? 1 : v == "off" ? 0 : v == "force" ? 2 : -2;
      if (eo.npu == -2) { zlog::eprintf("--npu: on, off or force\n"); return 1; }
    }
    else if (a == "--mtp") eo.mtp = true;
    else if (a == "--dflash") { eo.dflash = next(); eo.mtp = true; }  // DFlash2 drafter folder
    else if (a == "--dspark") eo.dspark = next();  // Inkling 2's DSpark drafter (dspark-*.gguf): greedy drafting
    else if (a == "--draft") {  // auto: DFlash2 and the MTP block, picked per step; mtp: the block only; dflash: DFlash2 only
      const std::string d = next();
      if (d == "mtp") eo.dflash.clear();
      else if (d == "dflash") eo.mtp_block = false;
      else if (d != "auto") { zlog::eprintf("--draft: auto, mtp or dflash\n"); return 1; }
    }
    else if (a == "--mtp-drafts") eo.mtp_drafts = atoi(next());
    else if (a == "--mtp-model") { eo.mtp_model = next(); eo.mtp = true; }  // (an MTP head / drafter file of its own)
    else if (a == "--mtp-min-p") eo.mtp_min_p = std::max(0.0f, (float)atof(next()));
    else if (a == "--copy-draft") eo.copy_draft = true;  // (R1: drafts copied from the context where it repeats)
    else if (a == "--kl-ref") kl_ref = next();
    else if (a == "--ckpt-check") ckpt_check = true;
    else if (a == "--slots-check") slots_check = true;
    else if (a == "--sample-check") sample_check = true;
    else if (a == "--bench-batch") bench_batch = atoi(next());
    else if (a == "--snap-test") snap_test = true;
    else if (a == "--spill-scan") spill_scan = true;
    else if (a == "--spill-depth") spill_depth = std::max(0, atoi(next()));
    else if (a == "--spill-no-batch") spill_batch = false;  // (the kit's retry after a scan that did not load)
    else if (a == "--spill-dry") spill_dry = true;
    else if (a == "--kl-decode") kl_decode = true;  // with --kl-ref of every position: feed the prompt token by token
    else if (a == "--perplexity") ppl_file = next();
    else if (a == "--ppl-dump") ppl_dump = next();
    else if (a == "--ppl-kl-save") ppl_kl_save = next();
    else if (a == "--ppl-score-last") ppl_score_last = atoi(next());
    else if (a == "--ppl-score-step") ppl_score_step = atoi(next());
    else if (a == "--ppl-kl") ppl_kl = next();
    else if (a == "--ppl-ctx") ppl_ctx = atoi(next());
    else if (a == "--ppl-chunks") ppl_chunks = atoi(next());
    else if (a == "--budget") eo.w8_budget_gb = atof(next()), eo.w8_budget_set = true;
    else if (a == "--gpus") gpus = std::max(1, atoi(next()));
    else if (a == "--split") {
      split_mode = next();
      if (split_mode != "tensor" && split_mode != "layer") { zlog::eprintf("--split: tensor or layer\n"); return 1; }
    } else if (a == "--tensor-split") {
      std::stringstream ss(next());
      std::string t;
      while (std::getline(ss, t, ',')) split_shares.push_back(atof(t.c_str()));
    }
    else if (!a.empty() && a[0] != '-' && text_prompt.empty()) text_prompt = a;  // PROMPT (special tokens parsed)
    else { zlog::eprintf("unknown option %s (--help: the options)\n", a.c_str()); return 1; }
  }
  // (a check that a mode would leave out is refused before anything loads: each of these ended with code 0 and nothing
  //  checked, 2026-12-24)
  {
    const bool layers = gpus > 1 && split_mode == "layer";
    if (eo.first_layers > 0 && (gpus > 1 || eo.mtp || eo.copy_draft)) {
      zlog::eprintf("--first-layers runs on one GPU, without a drafter\n");
      return 1;
    }
    if (gpus > 1) {
      const std::pair<bool, const char*> one[] = {
          {!ppl_file.empty(), "--perplexity"}, {ckpt_check, "--ckpt-check"}, {sample_check, "--sample-check"},
          {feed_step > 0, "--feed-step"},
          {layers && kl_decode, "--kl-decode"},
          {layers && bench_batch > 1, "--bench-batch"}};
      for (const auto& [on, name] : one)
        if (on) {
          zlog::eprintf("%s does not run on a model split %s\n", name, layers ? "by layers" : "over GPUs");
          return 1;
        }
    }
    if (!dump_logits.empty()) {
      // (a split model's --bench-pp and KL run write them; one GPU's do not)
      const std::pair<bool, const char*> silent[] = {
          {gpus == 1 && bench_pp > 0, "--bench-pp"}, {gpus == 1 && kl_decode, "--kl-decode"},
          {bench_batch > 1, "--bench-batch"}, {!ppl_file.empty(), "--perplexity"}, {ckpt_check, "--ckpt-check"},
          {sample_check, "--sample-check"}, {snap_test, "--snap-test"},
          {slots_check, "--slots-check"}};
      for (const auto& [on, name] : silent)
        if (on) {
          zlog::eprintf("--dump-logits: %s writes no logits; give the prompt alone (--text-file)\n", name);
          return 1;
        }
      // (an old file of that name is emptied first: a run that fails must not leave it to be compared)
      FILE* fo = fopen(dump_logits.c_str(), "wb");
      if (!fo) { zlog::eprintf("--dump-logits: cannot write %s\n", dump_logits.c_str()); return 1; }
      fclose(fo);
    }
    for (const std::string& f : {kl_ref, ppl_kl})
      if (!f.empty() && !std::ifstream(f, std::ios::binary)) {
        zlog::eprintf("cannot read the reference %s\n", f.c_str());
        return 1;
      }
  }
  std::vector<int> toks = parse_ids(tokens_arg);
  // (zero/kernels as serverz finds it (src/find_dir.h): the program's own folder first (bin/.., then bin), the current
  //  folder last. A runz started from another folder read zero/kernels of that folder, or found none; the drafting
  //  vocabulary (scripts/draft-vocab) is looked for from this folder too, zero/engine_drafters.h)
  {
    std::error_code cwd_ec;
    eo.kernel_dir = finddir::kernel_dir(eo.kernel_dir, finddir::exe_dir(), std::filesystem::current_path(cwd_ec));
  }
  ClRt::split_gpus() = gpus;  // (a split's GPUs ordered by their host links when the runtime starts, issue #113)
  // (a layer split without --tensor-split sizes its stages by the GPUs' free VRAM through Sysman: asked for here,
  //  before the runtime starts, and only there)
#ifdef _WIN32
  ClRt::use_sysman() = gpus > 1 && split_mode == "layer" && split_shares.empty() &&
                       !(getenv("ARC_TP_SIM") && atoi(getenv("ARC_TP_SIM")) != 0);
#else
  ClRt::use_sysman() = sysman_vram::enabled();
#endif
  // (a model that expects BOS gets it first, like llama.cpp's tokenizer: without it the KL against ref_forward
  //  measured an off-distribution prompt, 0.093 instead of 0.004. Every text prompt since 2026-11-23: it was
  //  added for --dump-ids only, so a run of the same text went without it (mejoudeh's 140T, #84: "prompt: 19529
  //  tokens" for 19,530 dumped ids). Ids given with --tokens stay as given, but --dump-ids, as before)
  auto bos_first = [&]() {
    GgufFile g(model);
    Vocab v(g);
    if (g.get_int("tokenizer.ggml.add_bos_token", 0) != 0 && v.bos >= 0 && (toks.empty() || toks[0] != v.bos))
      toks.insert(toks.begin(), v.bos);
  };
  if (!text_prompt.empty()) {  // the vocabulary is read from the GGUF before the engine loads
    GgufFile g(model);
    toks = Vocab(g).encode(text_prompt);
    bos_first();
  }
  std::vector<int> fed;  // (--first-layers: the tokens of --bench-pp's steps)
  // (before anything loads. A file that is missing or empty too: not the made-up ids in its place)
  if (bench_pp > 0 && (prompt_given || !toks.empty())) {
    if ((int)toks.size() < bench_pp) {
      zlog::eprintf("--bench-pp %d: the text has only %zu tokens; give a longer one or a smaller N\n", bench_pp,
                    toks.size());
      return 1;
    }
    if (eo.first_layers > 0) {  // (the text's own next tokens for the steps: a wrong one changes the experts used)
      const size_t want = (size_t)n_gen * (prof_gen ? 2 : 1);
      fed.assign(toks.begin() + bench_pp, toks.begin() + std::min(toks.size(), bench_pp + want));
      if (fed.size() < want) {
        zlog::eprintf("--first-layers: the text has only %zu tokens after the prompt, %zu wanted\n", fed.size(), want);
        return 1;
      }
    }
    toks.resize(bench_pp);
  }
  if (!dump_ids.empty()) {
    bos_first();  // (ids from --tokens too, as before)
    FILE* fo = open_out(dump_ids, "w");
    for (size_t i = 0; i < toks.size(); ++i) fprintf(fo, i ? ",%d" : "%d", toks[i]);
    close_out(fo, dump_ids);
    printf("%zu tokens -> %s\n", toks.size(), dump_ids.c_str());
    return 0;
  }
  // (audit 2026-11-12 #1: 0 divided the text into chunks by zero, a negative value gave 0 chunks; a chunk needs a
  //  scored position: j from ppl_ctx / 2 up to ppl_ctx - 1, so at least 3; 2 printed nan)
  if (!ppl_file.empty() && ppl_ctx < 3) throw std::runtime_error("--ppl-ctx must be at least 3");
  // (--bench-pp with --prof-gen: the tokens generated twice, profiled then plain)
  const int need = std::max((bench_pp > 0 ? bench_pp : (int)toks.size()) + n_gen * (bench_pp > 0 && prof_gen ? 2 : 1) +
                                16 + (bench_batch > 1 ? 1024 : 0),
                            ppl_file.empty() ? 0 : ppl_ctx + 16);
  if (!ppl_file.empty() && chunk == 0) chunk = std::min(ppl_ctx, 8192);  // (longer chunks: fed in pieces of 8192)
  // (--spill-scan: room for its longest pass, one chunk of the largest the engine picks on its own and a token after
  //  it, from position 0 and from --spill-depth; two slots, for the batched forms)
  eo.ctx = std::max(ctx, spill_scan ? std::max(need, spill_depth + 8192 + 64) : need);
  if (kernel_kit) eo.ctx = std::max(eo.ctx, 4096 + 64);  // (a chunk of up to 4,096 tokens and the token after it)
  eo.chunk = chunk;
  // (a run that measures or checks starts from the experts the last chat used and leaves their list as it was: the next
  //  run starts alike, and a benchmark does not cost the next chat's first prompt its experts)
  eo.expert_list_fixed = bench_pp > 0 || bench_batch > 1 || !kl_ref.empty() || !dump_logits.empty() ||
                         !ppl_file.empty() || spill_scan || kernel_kit || ckpt_check || slots_check || sample_check ||
                         snap_test;
  std::vector<std::string> scan_dropped;  // (--spill-scan: what the memory plan left out, said as "not reached")
  bool scan_slots = false;
  if (spill_scan) {
    // (a tensor split: run_tp_spill_scan, below. No dry probe there: each shard holds a share of the weights and of
    //  the context, so the one-GPU plan's sizes do not apply; a load that does not fit says so, and the kit's retry
    //  without the second slot (--spill-no-batch) is the same as on one GPU)
    if (gpus > 1 && split_mode == "layer") {
      zlog::eprintf("--spill-scan: the tensor split only for now (--split layer's stages not scanned yet)\n");
      return 1;
    }
    if (gpus > 1) {
      if (!spill_batch) scan_dropped.push_back("batched slots (--spill-no-batch)");
      scan_slots = spill_batch;
      eo.slots = std::max(eo.slots, scan_slots ? 2 : 1);
      zrt::spill_scan_on = true;
    }
  }
  if (kernel_kit && gpus > 1) {
    zlog::eprintf("--kernel-kit: one GPU only\n");
    return 1;
  }
  if (spill_scan && gpus > 1) {
    warn_gpu_neighbours();
    return run_tp_spill_scan(model, eo, gpus, spill_depth, scan_slots, spill_dry, scan_dropped);
  }
  if (spill_scan) {
    // (the memory plan first, a dry load as --ctx auto's: a 16 GB card with the 27B or Inkling may not hold the depth
    //  pass's context and a second slot, and a scan that fails to load loses that card's whole scan (the Researcher's
    //  review). So the depth pass, then the second slot, then both are left out until it fits, each said as "not
    //  reached: ... (memory)". A model that does not fit even so is scanned as it is: its load says so)
    const int base_ctx = std::max(ctx, std::max(need, 8192 + 64));
    EngineOptions e2 = eo;
    e2.dry = true;
    Engine probe(model, e2);
    const double lim = (double)probe.device_mem() - Engine::driver_slack();
    auto need_at = [&](int c, int s) {
      return (double)probe.gpu_bytes - (double)probe.ctx_bytes(probe.ctx) + (double)probe.ctx_bytes(c) +
             (double)(s - 1) * (double)probe.slot_bytes(c);
    };
    const double GiB = 1073741824.0;
    int c = eo.ctx, s = spill_batch ? 2 : 1;
    if (!spill_batch) scan_dropped.push_back("batched slots (--spill-no-batch)");
    if (need_at(c, s) > lim) {
      if (need_at(c, 1) <= lim) s = 1;
      else if (need_at(base_ctx, 2) <= lim) c = base_ctx;
      else { c = base_ctx; s = 1; }
      if (c != eo.ctx)
        scan_dropped.push_back("position " + std::to_string(spill_depth) + " (memory: " +
                               std::to_string(need_at(eo.ctx, 1) / GiB).substr(0, 5) + " GiB for its context, " +
                               std::to_string(lim / GiB).substr(0, 5) + " GiB to hold it)");
      if (s == 1 && spill_batch) scan_dropped.push_back("batched slots (memory: a second slot does not fit)");
      if (c != eo.ctx) spill_depth = 0;
      eo.ctx = c;
    }
    scan_slots = s == 2;
    eo.slots = std::max(eo.slots, s);
    zrt::spill_scan_on = true;  // (from the load on: its start checks' kernels are forms this GPU takes too)
  }
  // (ARC_KL_PACK=OUT [ARC_KL_PACK_K=128] with --kl-ref FULL: the full reference written as the compact one, read_kl_ref,
  //  the vocabulary's size from the model's token_embd; nothing run on the GPU. 512: Flash Next's prose KL 0.00894 against the
  //  full reference's 0.00914 (128: 0.00860), 1 MB a prompt)
  if (const char* pack = getenv("ARC_KL_PACK")) {
    const GgufFile g(model);
    const GgufTensor* te = g.find("token_embd.weight");
    if (!te || kl_ref.empty()) { zlog::eprintf("ARC_KL_PACK: needs --kl-ref and a model with token_embd\n"); return 1; }
    const size_t V = (size_t)te->dims[1], K = getenv("ARC_KL_PACK_K") ? std::clamp(atoi(getenv("ARC_KL_PACK_K")), 2, 4096) : 512;
    const std::vector<float> ref = read_kl_ref(kl_ref, V);
    if (ref.empty() || ref.size() % V) { zlog::eprintf("ARC_KL_PACK: %s is not a reference of %zu-token rows\n", kl_ref.c_str(), V); return 1; }
    FILE* fo = fopen(pack, "wb");
    if (!fo) { zlog::eprintf("cannot write %s\n", pack); return 1; }
    const uint32_t h[4] = {1u, (uint32_t)V, (uint32_t)(ref.size() / V), (uint32_t)K};
    fwrite("IZKL", 1, 4, fo);
    fwrite(h, 4, 4, fo);
    std::vector<int32_t> idx(V);
    double worst_tail = 0;
    for (size_t r = 0; r < ref.size() / V; ++r) {
      const float* row = ref.data() + r * V;
      for (size_t i = 0; i < V; ++i) idx[i] = (int32_t)i;
      std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), [&](int32_t a, int32_t b) { return row[a] > row[b]; });
      std::vector<float> lp(K);
      double top = 0;
      for (size_t k = 0; k < K; ++k) lp[k] = row[idx[k]], top += std::exp((double)lp[k]);
      const double rest = std::max(0.0, 1.0 - top);
      const float tail = rest > 0 ? (float)std::log(rest) : -1e38f;
      worst_tail = std::max(worst_tail, rest);
      fwrite(idx.data(), 4, K, fo);
      fwrite(lp.data(), 4, K, fo);
      fwrite(&tail, 4, 1, fo);
    }
    close_out(fo, pack);
    printf("ARC_KL_PACK: %zu positions, top %zu each, the most probability left outside them %.4f\n", ref.size() / V, K, worst_tail);
    return 0;
  }
  warn_gpu_neighbours();
  // (the last stage drives the split, its calls mirrored)
  if (gpus > 1 && split_mode == "layer" && (snap_test || slots_check)) {
    if (slots_check) eo.slots = 2;
    PpEngine pp(model, eo, gpus, split_shares);
    pp.serve();
    return slots_check ? run_slots_check(pp.last(), toks, n_gen) : run_snap_test(pp.last(), toks, true);
  }
  if (gpus > 1 && split_mode == "layer") {
    return run_pp(model, eo, gpus, split_shares, toks, n_gen, bench_pp, dump_logits, show, prof || prof_gen, prof_gen,
                  must_fit, kl_ref);
  }
  if (gpus > 1) {
    if (snap_test) {  // (run_snap_test on shard 0, as the server drives a split: its calls mirrored on every shard)
      TpEngine tp(model, eo, gpus);
      tp.serve();
      return run_snap_test(tp.shard(0), toks, true);
    }
    if (slots_check) {
      eo.slots = 2;
      TpEngine tp(model, eo, gpus);
      tp.serve();
      return run_slots_check(tp.shard(0), toks, n_gen);
    }
    if (bench_batch > 1) eo.slots = std::min(bench_batch, Engine::kMaxSlots);  // (a split model's slots: made at load)
    return run_tp(model, eo, gpus, toks, n_gen, bench_pp, dump_logits, show, kl_ref, bench_batch, prof || prof_gen, prof_gen, must_fit);
  }
  // (--bench-batch on one GPU: the engine sized for its slots at load, as the split model's above, so forward_batch's
  //  rows are not capped at 1 + drafts; add_slots below then finds them made. hibagus, #48, 2026-11-22)
  if (bench_batch > 1) eo.slots = std::min(bench_batch, Engine::kMaxSlots);
  // (no --budget: the server's first form, every layer matrix's decoded copy resident, where it fits the GPU with this
  //  run's context and buffers (a dry probe, as --ctx auto's); else the engine's default budget as before. The fixed
  //  9 GB budget left the 9B (5.71 GiB file + 6.61 GiB copy) just in time in runz while serverz kept it resident:
  //  jac2424's runz numbers were not the server's. Follow-up of item 3 C, the user, 2026-12-02: "the resident can be
  //  set as big as memory allow". The copy is decode_w8's, the same as just in time: logits bit for bit)
  if (!eo.w8_budget_set && !eo.dry) {
    EngineOptions e2 = eo;
    e2.dry = true;
    e2.w8_budget_gb = 1e9;
    Engine probe(model, e2);
    const double room = (double)probe.device_mem() - Engine::driver_slack();
    if (probe.w8_resident_bytes() > 0 && probe.device_mem() > 0 && (double)probe.gpu_bytes <= room) eo.w8_budget_gb = 1e9;
  }
  // (a discrete card the model nearly fills, plan_tight with weights in host memory: the plan's room is an estimate,
  //  and where the load it gives does not fit the share, more of the weights go to host memory: a dry load, as
  //  serverz's --ctx auto sizes its load, then the share in host memory raised by the overflow and 0.25 GiB. A B580's
  //  27B: runz planned 0.52 GiB there and needed 11.43 GiB of an 11.33 GiB card ("does not fit", paging) where serverz
  //  fitted with its encoders' reserve; #123, 2026-12-03. Not past the RAM free less 4 GiB at ~4 bytes of RAM a byte
  //  (the raw bytes and the CPU's int8 copy, ARC_HOST_CPU); ARC_HOST_WEIGHTS_GB=N decides it instead)
  if (!eo.dry && eo.host_weights_gb < 0 && !getenv("ARC_HOST_WEIGHTS_GB")) {
    EngineOptions e2 = eo;
    e2.dry = true;
    Engine probe(model, e2);
    if (!zrt::integrated() && probe.tight() && probe.host_weight_bytes() > 0 && !probe.fits_share()) {
      const double GiB = 1073741824.0, over = (double)probe.gpu_bytes - (double)probe.device_mem();
      const double host = (double)probe.host_weight_bytes() + std::max(0.0, over) + 0.25 * GiB;
      const double ram = (double)plat::ram_available() - 4.0 * GiB;
      if (host * 4.0 <= ram) {
        eo.host_weights_gb = host / GiB;
        zlog::eprintf("inferzero: the tight plan needs %.2f GiB of GPU memory, over the %.2f GiB card: %.2f GiB of the "
                      "weights in host memory instead of %.2f (a dry load, as serverz's --ctx auto; ARC_HOST_WEIGHTS_GB=N "
                      "sets it)\n", probe.gpu_bytes / GiB, probe.device_mem() / GiB, host / GiB,
                      probe.host_weight_bytes() / GiB);
      }
    }
  }
  Engine eng(model, eo);
  if (eo.first_layers > 0)
    printf("TEST, not a speed of this model: --first-layers, %d of its %d layers\n", eo.first_layers, eng.hp.n_layer);
  if (const double w8b = eng.w8_resident_bytes(); w8b > 0)
    zlog::eprintf("inferzero: W8 resident for faster prompts: %.2f GiB of %s hold the decoded weights (a speed choice, not "
                  "a leak; --budget 0 decodes them just in time)\n",
                  w8b / 1073741824.0, zrt::integrated() ? "system RAM (the GPU's share)" : "GPU memory");
  // (the logits that are tokens: Inkling 2's head has rows past its vocabulary, -inf; ref_forward writes the vocabulary)
  const size_t VK = eng.hp.inkling ? (size_t)eng.ink_vocab() : (size_t)eng.hp.n_vocab;
  // (every position's logits are read after the prompt: no 8-token passes, see Engine::keep_rows; a reference of
  //  the last position only, or --kl-decode, keeps the passes the server takes)
  if (!ppl_file.empty()) eng.keep_rows = true;
  if (!kl_ref.empty() && !kl_decode) {
    std::error_code ec;
    const uintmax_t rb = std::filesystem::file_size(kl_ref, ec);
    eng.keep_rows = !ec && rb != (uintmax_t)VK * 4;
  }
  Vocab vocab(eng.gguf());
  printf("loaded: %d layers, n_embd %d, vocab %d | GPU buffers %.2f GiB | W8 %s | chunk %d | ctx %d | load %.0f ms\n",
         eng.hp.n_layer, eng.hp.n_embd, eng.hp.n_vocab, eng.gpu_bytes / 1073741824.0,
         eng.w8_resident ? "resident" : "just-in-time", eng.max_chunk, eng.ctx, eng.load_ms);
  if (eng.att_rings())  // (the shared attention's rings, Muse Glimmer: a sliding layer's rows, its window and a chunk)
    printf("rings: %d rows a sliding layer (its window and a chunk of %d)\n", eng.att_ring_rows(), eng.max_chunk);
  {  // (the model's words for scripts/options.tsv's applies column, as serverz --list-models gives them (model_words,
     //  tools/server_catalog.h): bench/contrib_kit's spill scan takes only the switch sets that apply to this model)
    const std::string& ar = eng.hp.arch;
    const bool moe = eng.hp.moe;
    std::string w = moe ? "moe" : "dense";
    if (moe && ar == "qwen35moe") w += " moe_std";
    if (eng.hp.qsa_heads > 0) w += " qsa";
    if (ar == "qwen4exp" || ar == "nemochonk") w += " flashnext";
    // (mtp: the file's nextn block, as the catalog's nextn, whether or not this run drafts: has_mtp is set only with --mtp)
    // (not a block this engine does not run: Engine::has_nextn)
    const bool runs_nextn = !eng.hp.one_mixer;
    if (eng.has_mtp || (runs_nextn && GgufFile(model).get_int(ar + ".nextn_predict_layers", 0) > 0)) w += " mtp";
    if (!moe && ar == "qwen35") w += " h8";
    printf("model words: %s\n", w.c_str());
  }
  // (2026-12-20: on discrete cards the kit hung the GPU: two B70s, a B70 on Windows, a B580 (#123, a page fault), each
  //  right after the load, kernel=gemm grid=8704x8x1 local=32x8x1. Refused there until the fix is checked on a card;
  //  iGPUs share the computer's memory and ran it)
  // (ARC_KIT_DISCRETE=1: run it anyway, to check the fix on a card: since 2026-12-20 the kit offers only the tile forms
  //  the kernel's rule allows, and names each form before its launch)
  static const bool kit_discrete = getenv("ARC_KIT_DISCRETE") && atoi(getenv("ARC_KIT_DISCRETE")) != 0;
  if (kernel_kit && !zrt::integrated() && !kit_discrete) {
    zlog::eprintf("--kernel-kit: not on discrete cards for now: one of its forms hung B-series cards (2026-12-20, "
                  "#123); integrated GPUs only until the fix is checked (ARC_KIT_DISCRETE=1 runs it: the fixed kit, "
                  "for that check)\n");
    return 1;
  }
  if (kernel_kit) {  // (zero/kernel_kit.h: one prompt chunk and one token, each kernel's forms timed at its launch)
    std::vector<int> t = toks;
    if (t.empty()) {
      const int vmax = (int)std::min<size_t>(VK, 50000);
      for (int i = 0; i < 4096; ++i) t.push_back(1000 % vmax + (i * 7919) % std::max(1, vmax - 1000 % vmax));
      printf("kernel kit: no text given, made-up ids: a MoE model's experts route unlike on real text "
             "(--text-file FILE)\n");
    }
    const int T = std::min({eng.max_chunk, 4096, eng.ctx - 64});
    const size_t n0 = t.size();
    if ((int)n0 < T + 2) printf("kernel kit: the text has %zu tokens, repeated to %d\n", n0, T + 2);
    for (size_t i = 0; (int)t.size() < T + 2; ++i) t.push_back(t[i % n0]);
    eng.reset();
    eng.kit_begin("a prompt chunk of " + std::to_string(T) + " tokens");
    eng.forward(t.data(), T);
    eng.kit_end();
    eng.forward(&t[T], 1);  // (a token first, not recorded: the generation's kernels built)
    eng.kit_begin("a generated token after " + std::to_string(T + 1));
    eng.forward(&t[T + 1], 1);
    eng.kit_end();
    return 0;
  }
  {  // (more GPU memory than the share less the driver's part: Windows pages GPU memory and everything slows down many
     //  times over, Qwen3.8 27B with a 131K context on the laptop's 16.5 GiB share: 16.5 GiB used, prompt 8.6 instead of
     //  ~120 tok/s. The server's --ctx auto stays inside; runz takes the context it is given)
    const double GiB = 1073741824.0, share = (double)eng.device_mem();
    fflush(stdout);
    if (getenv("ARC_FIT_PARTS")) {  // (diagnostics: the memory count the fit check reads, by part)
      const auto m = eng.mem_parts(eng.ctx);
      zlog::eprintf("inferzero: memory: GPU %.3f GiB = loaded %.3f (weights %.3f, MTP %.3f, buffers %.3f, context %.3f at %d) + "
                    "after the load %.3f; ctx_bytes / %d tokens\n",
                    eng.gpu_bytes / GiB, eng.loaded_bytes() / GiB, m.weights / GiB, m.mtp / GiB, m.buffers / GiB,
                    m.context / GiB, eng.ctx, ((double)eng.gpu_bytes - (double)eng.loaded_bytes()) / GiB, eng.ctx);
    }
    if (!eng.fits_share()) {
      const int fit = eng.max_fitting_ctx();
      zlog::eprintf("inferzero: does not fit: %.2f GiB of GPU memory for a context of %d%s%s, over the %.2f GiB share "
                      "less %.1f for the driver; expect paging and far lower speeds (%s)\n",
              eng.gpu_bytes / GiB, eng.ctx, eo.mtp ? " with drafting" : "",
              eng.host_weight_bytes() ? (", " + std::to_string((int)(eng.host_weight_bytes() / 1048576)) + " MiB of the weights in host memory too").c_str() : "",
              share / GiB, Engine::driver_slack() / GiB,
              fit > 0 ? ("--ctx " + std::to_string(fit) + " fits with every weight on the GPU").c_str() : "no context fits: a smaller model or fewer weights on the GPU");
      if (must_fit) return 6;  // (code 6, not 3: 3 is a GPU hang since 2026-11-23, docs/gpu-failsafe.md. --must-fit: bench\website_bench.ps1 records the size as not fitting)
    }
  }

  // ARC_PP_MARKS=1 (a test): the prompt's progress as serverz takes it (Engine::progress, a mark after each layer,
  // zrt::mark_add), counted, so --dump-logits compares the logits and --bench-pp the speed with the marks and without
  if (getenv("ARC_PP_MARKS") && atoi(getenv("ARC_PP_MARKS")) != 0)
    eng.progress = [calls = 0, last = 0, back = 0](int d, int total) mutable {
      back += d < last || d > total;
      ++calls;
      last = d;
      if (d < total) return;
      zlog::eprintf("ARC_PP_MARKS: %d counts, the last %d of %d, %d out of order\n", calls, d, total, back);
      calls = last = back = 0;
    };

  // --spill-scan (docs/spills.md): the kernel forms this model takes on this GPU, each with the driver's spill bytes.
  // The load's are recorded already (its start and self-checks included); then short passes of each row class the
  // engine tells apart: 1 (generation), 2, 4, 8 (the 2-8-row GEMVs and expert forms), 9, 16 (the smallest GEMM and
  // tile forms), 512 and the engine's chunk (the prompt tiles, decode + GEMM), and one token after the chunk (the
  // decode attention over a context). Then, where the model has them: drafting (the engine's warm-up, forced: every
  // draft count's drafter and verification passes), two slots in one batched pass, and the chunk and a token from
  // position --spill-depth (default 20,000: the forms past 16K, attn_dsplit's among them; the values there are not
  // the model's, a kernel's build does not depend on them). Real passes, so each form is the one the engine picks, the
  // routing and the expert cache included; no text is made. What it could not reach is said by name ("not reached").
  // A spill is reported, not an error: exit 0. The switches read once a process (ARC_*) are a run each:
  // bench/contrib_kit's step S runs this once per set
  if (spill_scan) {
    zrt::spill_scan_phase = 1;
    // (--spill-dry: from here on kernels are made, not run. The load above ran as always: its self-checks read their
    //  results. A MoE model's passes run: the host reads the routing (the expert cache's hits, Inkling's per-layer
    //  routing, the prompt's expert lists), and dry it would read what no kernel wrote; resident or streamed alike)
    // (and a model with weights in host memory (a card too small for it, plan_tight): the CPU's one-token GEMVs of
    //  those read the activations back from the GPU, and pieces of the GPU's own GEMVs follow them; passes run, as the
    //  B580's 27B needed (#123, 2026-12-03))
    const bool moe = eng.hp.moe || eng.hp.n_expert > 0, hostw = eng.host_weight_bytes() > 0;
    const bool dry = spill_dry && !moe && !eng.expert_cache() && !hostw;
    if (spill_dry && !dry)
      printf("spill-scan: passes run (--spill-dry: not with %s)\n",
             moe ? "a MoE model, the host reads its routing" : "weights in host memory, the CPU reads the activations");
    if (dry) {
      zrt::sync();  // (the load's last work done first)
      zrt::launch_dry = true;
    }
    const int vmax = (int)std::min<size_t>(VK, 50000);
    auto ids = [&](int T) {
      std::vector<int> t(T);
      for (int i = 0; i < T; ++i) t[i] = 1000 % vmax + (i * 7919) % std::max(1, vmax - 1000 % vmax);
      return t;
    };
    std::vector<int> Ts = {1, 2, 4, 8, 9, 16, 512, eng.max_chunk};
    std::sort(Ts.begin(), Ts.end());
    Ts.erase(std::unique(Ts.begin(), Ts.end()), Ts.end());
    std::vector<std::string> not_reached = scan_dropped;  // (what the memory plan left out, first)
    const auto t0 = std::chrono::steady_clock::now();
    int last = 0;
    for (int T : Ts) {
      if (T > eng.max_chunk || T + 2 > eng.ctx) {
        not_reached.push_back("a pass of " + std::to_string(T) + " rows (chunk " + std::to_string(eng.max_chunk) +
                              ", ctx " + std::to_string(eng.ctx) + ")");
        continue;
      }
      const std::vector<int> t = ids(T);
      eng.reset();
      eng.forward(t.data(), T);
      last = T;
    }
    const int tok = 1000 % vmax;
    if (last > 1) eng.forward(&tok, 1);  // (one token after the longest pass: generation's attention over that context)
    eng.reset();
    if (eng.has_mtp) eng.warm_up_once(tok, false, std::string(), true);  // (drafting: every draft count, forced)
    else not_reached.push_back("drafting (no drafter loaded: --mtp, --dflash or --dspark)");
    if (scan_slots) try {  // (two slots in one batched pass: the server's batched forms)
      eng.add_slots(2);
      if (eng.batch_ok()) {
        const std::vector<int> t = ids(16);
        for (int s = 0; s < 2; ++s) {
          eng.bind(s);
          eng.reset();
          eng.forward(t.data(), 16);
        }
        eng.forward_batch({0, 1}, {tok, tok});
      } else {
        not_reached.push_back("batched slots (no batched pass for this model or these options)");
      }
      eng.bind(0);
    } catch (const std::exception& e) {
      not_reached.push_back(std::string("batched slots (") + e.what() + ")");
      eng.bind(0);
    }
    if (spill_depth > 0 && spill_depth + eng.max_chunk + 2 <= eng.ctx) {
      try {  // (the chunk and a token from position spill_depth: the caches zeroed first, so every value is finite)
        const std::vector<int> t = ids(eng.max_chunk);
        eng.reset();
        eng.zero_context();
        eng.pos = spill_depth;
        eng.forward(t.data(), eng.max_chunk);
        const std::vector<float>& lg = eng.forward(&tok, 1);
        size_t bad = 0;
        for (size_t i = 0; i < std::min(lg.size(), VK); ++i) bad += !std::isfinite(lg[i]);
        if (bad && !dry) printf("spill-scan: depth pass: non-finite values (%zu of the last token's %zu logits)\n", bad, std::min(lg.size(), VK));
      } catch (const std::exception& e) {
        not_reached.push_back("position " + std::to_string(spill_depth) + " (" + e.what() + ")");
      }
      eng.reset();
    } else if (spill_depth > 0) {
      not_reached.push_back("position " + std::to_string(spill_depth) + " (ctx " + std::to_string(eng.ctx) + ")");
    }
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    zrt::launch_dry = false;
    spill_report(s, eng.max_chunk, eng.ctx, Ts, dry, eng.has_mtp, scan_slots && eng.batch_ok(),
                 spill_depth > 0 && spill_depth + eng.max_chunk + 2 <= eng.ctx ? spill_depth : 0, not_reached);
    return 0;
  }
  if (snap_test) return run_snap_test(eng, toks, false);  // (--snap-test: run_snap_test, above)
  if (bench_batch > 1) {  // batched decoding (forward_batch) over 1..N slots holding the prompt, against one slot alone
    const int NS = bench_batch;
    if ((int)toks.size() < NS + 8) { zlog::eprintf("--bench-batch %d: the prompt needs at least %d tokens\n", NS, NS + 8); return 1; }
    eng.add_slots(NS);
    if (!eng.batch_ok()) { zlog::eprintf("--bench-batch: no batched decoding for this model\n"); return 1; }
    bool tops_same = true;
    {  // (2026-11-19) the check the split model's form has: K greedy steps of every slot in one pass against each
       // slot alone, logits compared bit for bit; where they differ, the largest difference and the top tokens.
       // With a drafter each slot drafts one step before them and one after, as a chat does that others join and leave:
       // the drafts and their verified rows are compared too
      const int K = 8;
      std::vector<std::vector<std::vector<float>>> alone(NS);
      auto argmax = [](const std::vector<float>& l, size_t off, size_t V) {
        return (int)(std::max_element(l.begin() + off, l.begin() + off + V) - (l.begin() + off));
      };
      // slot s: the prompt less its last s tokens (each slot its own conversation)
      auto feed = [&](int s) -> const std::vector<float>& {
        eng.bind(s);
        eng.reset();
        eng.reset_drafter_choice();  // (as the server does for a conversation that starts over)
        return eng.forward(toks.data(), (int)toks.size() - s);
      };
      size_t V = 0;
      struct Drafted { std::vector<int> drafts; std::vector<float> rows; };
      std::vector<Drafted> before[2], after[2];  // [0] each slot alone, [1] around the batched steps
      // the bound slot drafts after token t, its accepted drafts settled; returns the token to go on with
      auto draft_step = [&](int t, std::vector<Drafted>& to) {
        if (!eng.has_mtp) return t;
        Drafted d;
        d.drafts = eng.mtp_draft(t, eng.opt.mtp_drafts);
        if (d.drafts.empty()) {
          d.rows = eng.forward(&t, 1);
          to.push_back(d);
          return argmax(d.rows, 0, V);
        }
        d.rows = eng.verify(t, d.drafts);
        d.rows.resize((1 + d.drafts.size()) * V);
        int acc = 0;
        while (acc < (int)d.drafts.size() && argmax(d.rows, acc * V, V) == d.drafts[acc]) ++acc;
        eng.verify_done(acc);
        to.push_back(d);
        return argmax(d.rows, acc * V, V);
      };
      for (int s = 0; s < NS; ++s) {
        const std::vector<float>& l0 = feed(s);
        V = l0.size();
        int t = draft_step(argmax(l0, 0, V), before[0]);
        for (int k = 0; k < K; ++k) {
          const std::vector<float>& l = eng.forward(&t, 1);
          alone[s].push_back(l);
          t = argmax(l, 0, V);
        }
        draft_step(t, after[0]);
      }
      // the slots of a pass: all of them, then from three slots on sets as a server's chats leave them: every other one
      // (a chat between two has ended), and three out of order
      std::vector<std::vector<int>> sets(1);
      for (int s = 0; s < NS; ++s) sets[0].push_back(s);
      if (NS >= 3) {
        sets.emplace_back();
        for (int s = 0; s < NS; s += 2) sets.back().push_back(s);
        sets.push_back({2, 0, 1});
      }
      for (const std::vector<int>& sl : sets) {
        const int B = (int)sl.size();
        std::vector<int> tk(B);
        before[1].clear();
        after[1].clear();
        for (int b = 0; b < B; ++b) tk[b] = draft_step(argmax(feed(sl[b]), 0, V), before[1]);
        int diff_rows = 0, top_same = 0;
        double max_d = 0;
        for (int k = 0; k < K; ++k) {
          const std::vector<float>& l = eng.forward_batch(sl, tk);
          for (int b = 0; b < B; ++b) {
            const float* r = l.data() + (size_t)b * V;
            const std::vector<float>& a = alone[sl[b]][k];
            if (memcmp(a.data(), r, V * 4)) ++diff_rows;
            for (size_t i = 0; i < V; ++i) max_d = std::max(max_d, (double)std::fabs(a[i] - r[i]));
            tk[b] = argmax(l, (size_t)b * V, V);
            top_same += tk[b] == argmax(a, 0, V);
          }
        }
        tops_same = tops_same && top_same == B * K;
        std::string which;
        if (&sl != &sets[0]) {
          which = " (slots";
          for (int x : sl) which += " " + std::to_string(x);
          which += ")";
        }
        if (!diff_rows)
          printf("batched vs each slot alone, %d slots x %d steps%s: logits bit-identical\n", B, K, which.c_str());
        else
          printf("batched vs each slot alone, %d slots x %d steps%s: logits DIFFER in %d of %d rows (largest "
                 "difference %.4f), top token the same in %d / %d\n",
                 B, K, which.c_str(), diff_rows, B * K, max_d, top_same, B * K);
        if (!eng.has_mtp) continue;
        int bad_d = 0, bad_r = 0;
        for (int b = 0; b < B; ++b) {
          eng.bind(sl[b]);
          draft_step(tk[b], after[1]);
          const Drafted &b0 = before[0][sl[b]], &a0 = after[0][sl[b]];
          bad_d += b0.drafts != before[1][b].drafts || a0.drafts != after[1][b].drafts;
          bad_r += b0.rows != before[1][b].rows || a0.rows != after[1][b].rows;
        }
        printf("drafted steps before and after them, %d slots%s: drafts %s, verified rows %s\n", B, which.c_str(),
               bad_d ? "DIFFER" : "the same", bad_r ? "DIFFER" : "bit-identical");
        tops_same = tops_same && bad_d == 0;
      }
      if (NS >= 3) {  // (slots that join and leave between steps: every third step without each, one alone after four)
        std::vector<int> tk(NS), at(NS, 0);
        for (int s = 0; s < NS; ++s) tk[s] = draft_step(argmax(feed(s), 0, V), before[1]);  // (as alone[s] began)
        int diff_rows = 0, rows = 0, passes = 0;
        for (int k = 0; *std::min_element(at.begin(), at.end()) < K; ++k) {
          std::vector<int> sl, in;
          for (int s = 0; s < NS; ++s)
            if ((k + s) % 3 != 0 && at[s] < K && (k % 5 != 4 || sl.empty())) sl.push_back(s), in.push_back(tk[s]);
          if (sl.empty()) continue;
          const bool alone1 = sl.size() == 1;
          if (alone1) eng.bind(sl[0]);
          const std::vector<float>& l = alone1 ? eng.forward(in.data(), 1) : eng.forward_batch(sl, in);
          ++passes;
          for (size_t b = 0; b < sl.size(); ++b, ++rows) {
            const int s = sl[b];
            if (memcmp(alone[s][at[s]++].data(), l.data() + b * V, V * 4)) ++diff_rows;
            tk[s] = argmax(l, b * V, V);
          }
        }
        tops_same = tops_same && !diff_rows;
        printf("batched vs each slot alone, slots joining and leaving, %d passes: logits %s (%d of %d rows differ)\n",
               passes, diff_rows ? "DIFFER" : "bit-identical", diff_rows, rows);
      }
    }
    for (int s = 0; s < NS; ++s) {
      eng.bind(s);
      eng.reset();
      eng.forward(toks.data(), (int)toks.size());
    }
    eng.bind(0);
    const int reps = 16;
    for (int B = 1; B <= std::min(NS, eng.batch_rows()); ++B) {
      double best = 1e30, one = 1e30;
      uint64_t ln_best = UINT64_MAX;  // (ARC_LAUNCH_STATS: a batched step's launches, the round with the fewest)
      std::vector<int> sl, tk;
      for (int b = 0; b < B; ++b) { sl.push_back(b); tk.push_back(toks[b]); }
      for (int round = 0; round < 3; ++round) {
        const uint64_t ln0 = zrt::launch_n;
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; ++r) eng.forward_batch(sl, tk);
        ln_best = std::min<uint64_t>(ln_best, zrt::launch_n - ln0);
        best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps);
        t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; ++r) eng.forward(&tk[0], 1);
        one = std::min(one, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps);
      }
      printf("B %d: %.1f ms per batched step (%.1f tok/s together) | one slot alone %.1f ms (%.1f tok/s): %.2fx\n", B, best,
             1000.0 * B / best, one, 1000.0 / one, one * B / best);
      zrt::print_launches("slots-" + std::to_string(B), (double)ln_best / reps, "a batched step");
      if (prof_gen) {  // (--prof-gen: GPU time per kernel of a step, alone and batched, over `reps` steps each)
        std::map<std::string, double> a, b;
        std::map<std::string, int> nb;  // (launches, all of the batched steps)
        auto run_prof = [&](std::map<std::string, double>& out, bool batched) {
          eng.prof_clear();
          eng.profile = true;
          for (int r = 0; r < reps; ++r) {
            if (batched) eng.forward_batch(sl, tk);
            else eng.forward(&tk[0], 1);
          }
          eng.profile = false;
          for (auto& [n, ms] : eng.prof_ms) out[n] = ms / reps;
          if (batched) nb = eng.prof_n;
        };
        run_prof(a, false);
        run_prof(b, true);
        std::vector<std::pair<double, std::string>> rows;
        double ta = 0, tb = 0;
        for (auto& [n, ms] : b) rows.push_back({ms, n});
        for (auto& [n, ms] : a) {
          ta += ms;
          if (!b.count(n)) rows.push_back({0, n});
        }
        for (auto& [n, ms] : b) tb += ms;
        std::sort(rows.rbegin(), rows.rend());
        printf("  GPU ms per step by kernel: alone %.1f, batched %.1f (B x alone %.1f)\n", ta, tb, B * ta);
        for (auto& [ms, n] : rows)
          if (ms > 0.2 || a[n] > 0.2)
            printf("    %-20s alone %7.2f  batched %7.2f  (%.2fx), %.0f launches\n", n.c_str(), a[n], ms,
                   a[n] > 0 ? ms / a[n] : 0.0, (double)nb[n] / reps);
      }
    }
    // two slots with drafts (as many as fit one pass; none accepted, the same work every step), where the model takes
    // two slots' drafts in one pass (Qwen4 and Flash Next do not)
    if (const int B = 2; eng.batch_verify_ok() && NS >= B && 2 * B <= eng.batch_verify_rows()) {
      const int nd = std::min(eng.opt.mtp_drafts, eng.batch_verify_rows() / B - 1);
      double alt = 1e30, bat = 1e30;
      for (int round = 0; round < 3; ++round) {
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps / 2; ++r)
          for (int b = 0; b < B; ++b) {  // each slot alone, in turn
            eng.bind(b);
            eng.verify(toks[b], eng.mtp_draft(toks[b], nd));
            eng.verify_done(0);
          }
        alt = std::min(alt, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / (reps / 2));
        t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps / 2; ++r) {  // the drafts of every slot, one verification pass, each settled
          std::vector<int> sl;
          std::vector<std::vector<int>> rows;
          for (int b = 0; b < B; ++b) {
            eng.bind(b);
            std::vector<int> row{toks[b]};
            for (int d : eng.mtp_draft(toks[b], nd)) row.push_back(d);
            sl.push_back(b);
            rows.push_back(row);
          }
          eng.verify_batch(sl, rows);
          for (int b = 0; b < B; ++b) {
            eng.bind(b);
            eng.verify_done(0);
          }
        }
        bat = std::min(bat, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / (reps / 2));
      }
      eng.bind(0);
      printf("B %d with %d drafts each: %.1f ms per step of every slot in turn, %.1f ms batched: %.2fx\n", B, nd, alt, bat,
             alt / bat);
    }
    return tops_same ? 0 : 1;  // (another token than the slot alone: a failure; rounding in the logits is only said)
  }
  if (sample_check) {
    // docs/design-step-waits.md step 5: every generated row (n_gen one-token steps, then with --mtp n_gen verify
    // passes) compacted on the GPU six ways and read in full: the GPU's cut, candidates and gathered logits must
    // equal the CPU's from the full row, and each sampler setting of the grid (pairs with the same seed) must take the
    // same token from the compacted row (or fall back to the full one) as from the full row. The text is the greedy
    // one; the penalties' recent tokens are the prompt's last 64 and the generated ones.
    if (!eng.compact_ok()) { printf("sample check: no compaction on this engine (a split model, or rows not n_vocab)\n"); return 1; }
    if (toks.empty()) { zlog::eprintf("--sample-check needs a prompt\n"); return 1; }
    const int V = eng.hp.n_vocab;
    std::vector<SamplingParams> grid;
    {
      const float temps[] = {0.0f, 0.6f, 1.0f};
      const int ks[] = {20, -1, 0};
      int c = 0;
      for (float t : temps)
        for (int k : ks)
          for (int pen = 0; pen < 5; ++pen) {
            SamplingParams p;
            p.temperature = t;
            p.top_k = k;
            p.top_p = (c % 2) ? 0.8f : 0.95f;
            p.min_p = (c % 3 == 1) ? 0.05f : 0.0f;
            if (pen == 1) p.presence_penalty = 1.5f;
            if (pen == 2) p.frequency_penalty = 0.5f, p.repeat_penalty = 1.1f;
            if (pen == 3) p.logit_bias = {{13, 5.0f}, {198, -100.0f}, {(int)(c * 7919 % V), 3.0f}}, p.presence_penalty = -0.5f;
            if (pen == 4) p.repeat_penalty = 1.1f, p.repeat_last_n = 64;  // (a window shorter than the recent tokens)
            for (uint64_t seed : {1ull, 2ull}) {
              p.seed = seed;
              p.has_seed = true;
              grid.push_back(p);
            }
            ++c;
          }
    }
    std::vector<Sampler> fs, ss;
    for (const auto& p : grid) fs.emplace_back(p), ss.emplace_back(p);
    std::vector<int> rec(toks.end() - std::min<size_t>(64, toks.size()), toks.end());
    eng.reset();
    std::vector<float> full = eng.forward(toks.data(), (int)toks.size());
    auto argmax = [&](const std::vector<float>& l) { return (int)(std::max_element(l.begin(), l.end()) - l.begin()); };
    int tok = argmax(full);
    // the compactions of each row: (dmax, need beyond the touched tokens); need 0: the cut is max - dmax
    constexpr int NC = 6;
    const float dmaxs[NC] = {0.0f, 40.0f * 0.6f, 40.0f + 2.0f, 64.0f, 64.0f, 64.0f};
    const uint32_t needs[NC] = {0, 0, 0, 21, 257, 2};
    long rows = 0, gpu_bad = 0, draws = 0, exact = 0, bad = 0, fallback_rows = 0, am_eq = 0, am_bad = 0, am_none = 0;
    std::vector<long> win06, win10;  // (per row: the logits within 24 / 40 of the max)
    std::map<std::string, long> why_full;  // (the draws that took the full row, by sample_sparse's reason)
    std::vector<Engine::CompactRow> cr[NC];
    struct Undefer { Engine& e; ~Undefer() { e.defer_logits = false; } } undefer{eng};
    // one deferred pass's rows: the four compactions checked against the full rows, then the grid sampled per row
    auto check_rows = [&](int R, const std::vector<int>& row_rec_extra) {
      std::vector<int> extra;
      {
        // (as the server gathers them: row r's recent tokens are rec + the chain's first r, so its penalty window lies
        //  within rec's window and the chain: touched(rec), and the chain where a penalty is on)
        bool pen = false;
        for (auto& s : ss) {
          const auto t = s.touched(rec, V);
          extra.insert(extra.end(), t.begin(), t.end());
          pen = pen || s.penalizes();
        }
        if (pen)
          for (int t : row_rec_extra)
            if (t >= 0 && t < V) extra.push_back(t);
        std::sort(extra.begin(), extra.end());
        extra.erase(std::unique(extra.begin(), extra.end()), extra.end());
      }
      for (int d = 0; d < NC; ++d) eng.compact_logits(R, dmaxs[d], needs[d], extra, cr[d]);
      std::vector<uint8_t> in_p(V, 0);
      for (int t : extra) in_p[t] = 1;
      std::vector<std::vector<float>> fr(R);
      for (int r = 0; r < R; ++r)
        if (!eng.full_row(r, fr[r])) { printf("sample check: full_row(%d) refused right after the compaction\n", r); ++gpu_bad; return; }
      for (int r = 0; r < R; ++r) {
        ++rows;
        const auto& l = fr[r];
        // (the GPU's: the max and the histogram over the tokens not gathered, in_p; NaN anywhere)
        float mx = -std::numeric_limits<float>::infinity(), mx_all = mx;
        bool nan = false;
        for (int i = 0; i < V; ++i) {
          const float v = l[i];
          nan = nan || std::isnan(v);
          if (!in_p[i]) mx = v > mx ? v : mx;
          mx_all = v > mx_all ? v : mx_all;
        }
        size_t n06 = 0, n10 = 0;  // (the sampler's 40 T window at T 0.6 and 1.0, from the row's max)
        for (float v : l) n06 += v >= mx_all - 24.0f, n10 += v >= mx_all - 40.0f;
        win06.push_back((long)n06);
        win10.push_back((long)n10);
        uint32_t hist[256] = {};
        for (int i = 0; i < V; ++i) {
          const float dd = (mx - l[i]) * 4.0f;
          if (!in_p[i] && dd < 256.0f) ++hist[(uint32_t)dd];
        }
        for (int d = 0; d < NC; ++d) {
          const auto& c = cr[d][r];
          float delta = dmaxs[d];
          if (needs[d]) {
            const uint32_t need = needs[d];
            uint32_t cum = 0;
            for (uint32_t b = 0; b < 256; ++b)
              if ((cum += hist[b]) >= need) { delta = std::min(dmaxs[d], (float)(b + 1) * 0.25f); break; }
          }
          const float cut = mx - delta;
          size_t n_ge = 0;
          for (float v : l) n_ge += v >= cut;
          const bool want_complete = !nan && n_ge <= 16384;  // (engine_compact.h kCompactCap)
          bool ok = c.V == V && std::memcmp(&c.cut, &cut, 4) == 0 && c.complete == want_complete;
          if (c.complete) {
            size_t j = 0;
            for (int i = 0; i < V && ok; ++i)
              if (l[i] >= cut) ok = j < c.cand.size() && c.cand[j].first == i && std::memcmp(&c.cand[j].second, &l[i], 4) == 0, ++j;
            ok = ok && j == c.cand.size();
          } else fallback_rows += !nan;
          for (const auto& [t, v] : c.extra) ok = ok && std::memcmp(&v, &l[t], 4) == 0;
          if (!ok && gpu_bad++ < 5)
            printf("sample check: row %ld, compaction %d (cut %.4f, the CPU's %.4f, %zu candidates): the GPU's differs from the CPU's\n",
                   rows, d, c.cut, cut, c.cand.size());
        }
        std::vector<int> rr = rec;
        rr.insert(rr.end(), row_rec_extra.begin(), row_rec_extra.begin() + r);
        for (size_t g = 0; g < grid.size(); ++g) {
          // (greedy: the cut holding 2 + the touched; a top k: the cut holding k + 1 + the touched, then 40 T's; no
          //  top k: 40 T's; then the full row)
          const float T = grid[g].temperature;
          const int k40 = T < 0.7f ? 1 : 2;
          std::vector<int> tries;
          if (T <= 0.0f) tries = {5, 0};
          else if (grid[g].top_k > 0) tries = {3, k40};
          else if (grid[g].top_k == 0) tries = {4, k40};
          else tries = {k40};
          const int b = fs[g].sample(l, rr);
          int a = -1;
          ++draws;
          bool got = false;
          for (int d : tries) {
            Sampler::SparseRow s;
            s.V = cr[d][r].V, s.cut = cr[d][r].cut, s.complete = cr[d][r].complete, s.cand = cr[d][r].cand, s.extra = cr[d][r].extra;
            if ((got = ss[g].sample_sparse(s, rr, a))) break;
          }
          if (got) ++exact;
          else ++why_full[ss[g].sparse_why()], a = ss[g].sample(l, rr);
          if (a != b && bad++ < 5) printf("sample check: row %ld, setting %zu: %d from the compacted row, %d from the full one\n", rows, g, a, b);
        }
      }
    };
    for (int i = 0; i < n_gen; ++i) {
      eng.defer_logits = true;
      eng.forward(&tok, 1);
      eng.defer_logits = false;
      check_rows(1, {});
      std::vector<float> l;
      eng.full_row(0, l);
      rec.push_back(tok);
      tok = argmax(l);
      // (the head's own argmax, decode.cl -DHEAD_AMAX: max_element's token, or none where the head has no such form)
      if (int ht = -1; !eng.head_argmax(ht)) {
        ++am_none;
      } else if (ht == tok) {
        ++am_eq;
      } else if (am_bad++ < 5) {
        printf("sample check: row %d: the head's argmax %d, max_element %d\n", i, ht, tok);
      }
    }
    printf("sample check: the head's own argmax: %ld equal to max_element, %ld differ, %ld rows without it\n", am_eq, am_bad,
           am_none);
    gpu_bad += am_bad;
    if (am_eq + am_bad > 0) {  // (the same key on synthetic rows: ties across work-groups, negatives, -0 / +0, -inf)
      const std::string why = eng.amax_selfcheck();
      printf("sample check: the head's argmax on synthetic rows: %s\n", why.empty() ? "equal to max_element" : why.c_str());
      if (!why.empty()) ++gpu_bad;
    }
    {  // a full row is refused once another head has written the logits
      const std::vector<float> nl = eng.forward(&tok, 1);
      std::vector<float> l;
      const bool stale = !eng.full_row(0, l);
      printf("sample check: a full row refused after the next pass: %s\n", stale ? "yes" : "NO");
      gpu_bad += !stale;
      rec.push_back(tok);
      tok = argmax(nl);
    }
    if (eng.has_mtp) {
      for (int i = 0; i < n_gen; ++i) {
        const std::vector<int> drafts = eng.mtp_draft(tok, std::max(1, eng.opt.mtp_drafts));
        if (drafts.empty()) break;
        eng.defer_logits = true;
        eng.verify(tok, drafts);
        eng.defer_logits = false;
        std::vector<int> chain{tok};
        chain.insert(chain.end(), drafts.begin(), drafts.end());
        check_rows(1 + (int)drafts.size(), chain);
        size_t acc = 0;
        std::vector<float> l;
        for (;;) {
          eng.full_row((int)acc, l);
          const int t = argmax(l);
          if (acc < drafts.size() && t == drafts[acc]) { ++acc; continue; }
          rec.insert(rec.end(), chain.begin(), chain.begin() + 1 + acc);
          tok = t;
          break;
        }
        eng.verify_done((int)acc);
      }
    }
    printf("sample check: %ld rows, 6 compactions each: the GPU's equal to the CPU's: %s (%ld rows past the cap)\n", rows,
           gpu_bad ? "NO" : "yes", fallback_rows);
    printf("sample check: %zu settings, %ld draws: %ld from the compacted row, %ld differ\n", grid.size(), draws, exact, bad);
    for (const auto& [why, n] : why_full) printf("sample check: the full row, %ld draws: %s\n", n, why.c_str());
    for (auto* w : {&win06, &win10})
      if (!w->empty()) {
        std::sort(w->begin(), w->end());
        printf("sample check: logits within %d of the row's max (the 40 T window at T %.1f): median %ld, p90 %ld, max %ld of %d\n",
               w == &win06 ? 24 : 40, w == &win06 ? 0.6 : 1.0, (*w)[w->size() / 2], (*w)[w->size() * 9 / 10], w->back(), V);
      }
    printf("sample check: %s\n", gpu_bad || bad ? "FAILED" : "passed");
    return gpu_bad || bad ? 1 : 0;
  }
  if (ckpt_check) {
    // the server's prompt checkpoints (#147) at every chunk's end: chunk by chunk (ckpt_take after each call), then
    // gathered inside one call layer by layer (ckpt_inside, zero/engine_prompt.h). Then the prompt's rest from each
    const int n = (int)toks.size(), mc = eng.max_chunk;
    std::vector<int> at;
    for (int p = mc; p < n; p += mc) at.push_back(p);
    if (at.empty() || (eng.hp.ssm_d_state <= 0 && !eng.att_rings())) {
      printf("ckpt check: skipped (%s)\n",
             at.empty() ? "a prompt longer than a chunk is needed" : "no recurrent layers or rings");
      return 0;
    }
    // (the times: with the places the server takes, prompt_plan::jit_inside)
    const std::vector<int> few = prompt_plan::jit_inside(0, (size_t)n, (size_t)mc, (size_t)eng.prompt_seg_len());
    auto take_inside = [&](const std::vector<int>& places) {
      eng.reset();
      if (!places.empty()) eng.ckpt_inside(places);
      const auto t0 = std::chrono::steady_clock::now();
      const std::vector<float> l = eng.forward(toks.data(), n);
      zlog::eprintf("ckpt check: one call, checkpoints %s: %.1f ms (%zu places)\n", places.empty() ? "off" : "on",
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(),
                    places.size());
      return l;
    };
    eng.reset();
    std::vector<float> lc;
    for (int p = 0; p < n; p += mc) {
      lc = eng.forward(toks.data() + p, std::min(mc, n - p));
      if (p + mc < n) eng.ckpt_take();
    }
    // (the RAM budget is worked out from ckpt_one_bytes before any is taken: it must be what one takes. The shared
    //  attention's rings: one taken before the window has filled holds the positions so far, a part of it)
    size_t want = 0;
    const size_t one = eng.ckpt_one_bytes(), att = eng.att_take_bytes_at(1 << 30);
    for (int i = 0; i < eng.ckpt_count(); ++i) want += one - att + eng.att_take_bytes_at(eng.ckpt_pos(i));
    const bool size_ok = eng.ckpt_bytes() == want;
    if (!size_ok)
      printf("ckpt check: %d checkpoints take %zu bytes, counted %zu (%zu each at most)\n", eng.ckpt_count(),
             eng.ckpt_bytes(), want, one);
    if (eng.hp.ssm_d_state <= 0) {
      // (the shared attention's rings, Muse Glimmer: no states to gather inside a call; its server takes checkpoints
      //  between calls, chunk by chunk, with resident weights. Each carries the rings' window: the prompt's rest from
      //  the first, a middle and the last one, after the whole prompt overwrote their windows)
      int bad = !size_ok;
      const int cnt = eng.ckpt_count();
      for (int i : std::set<int>{0, cnt / 2, cnt - 1}) {
        if (i < 0 || i >= cnt) continue;
        const int p = eng.ckpt_pos(i);
        if (!eng.ckpt_restore(i)) { ++bad; printf("ckpt check: %d not restored\n", p); continue; }
        std::vector<float> l;
        for (int q = p; q < n; q += mc) l = eng.forward(toks.data() + q, std::min(mc, n - q));
        if (l != lc) ++bad, printf("ckpt check: resumed at %d, the logits differ\n", p);
      }
      printf("ckpt check: %d checkpoints of %zu bytes (the rings' window) between chunks of %d: %s\n", cnt,
             eng.ckpt_one_bytes(), mc, bad || cnt == 0 ? "FAILED" : "the logits resumed from them bit-identical");
      return bad || cnt == 0 ? 1 : 0;
    }
    const auto a = eng.ckpt_move_out();
    for (int k = 0; k < 2; ++k)  // (the times: off, on, on, off, twice)
      for (bool on : {false, true, true, false}) take_inside(on ? few : std::vector<int>());
    const std::vector<float> ls = take_inside(at);
    auto b = eng.ckpt_move_out();
    int bad = !size_ok, inside = 0;
    if (ls != lc) ++bad, printf("ckpt check: the two orders' logits differ\n");
    for (const auto& c : a) {
      const auto it = std::find_if(b.begin(), b.end(), [&](const auto& x) { return x.pos == c.pos; });
      if (it == b.end()) {  // (a segment's own end: the caller's, not gathered)
        if (c.pos % eng.prompt_seg_len() != 0) ++bad, printf("ckpt check: none at %d\n", c.pos);
        continue;
      }
      ++inside;
      const std::string d = Engine::ckpt_diff(c, *it);
      if (!d.empty()) ++bad, printf("ckpt check: at %d: %s differs\n", c.pos, d.c_str());
    }
    // (the KV rows before each are the whole prompt's, as in the server; the first, a middle and the last one)
    take_inside(at);
    for (int i : std::set<int>{0, eng.ckpt_count() / 2, eng.ckpt_count() - 1}) {
      if (i < 0 || i >= eng.ckpt_count()) continue;
      const int p = eng.ckpt_pos(i);
      if (!eng.ckpt_restore(i)) { ++bad; printf("ckpt check: %d not restored\n", p); continue; }
      std::vector<float> l;
      for (int q = p; q < n; q += mc) l = eng.forward(toks.data() + q, std::min(mc, n - q));
      if (l != lc) ++bad, printf("ckpt check: resumed at %d, the logits differ\n", p);
    }
    printf("ckpt check: %d checkpoints of %zu bytes inside segments of %d tokens, chunk %d: %s\n", inside,
           eng.ckpt_one_bytes(), eng.prompt_seg_len(), mc, bad || inside == 0 ? "FAILED" : "byte for byte equal");
    return bad || inside == 0 ? 1 : 0;
  }
  if (slots_check) return run_slots_check(eng, toks, n_gen);

  if (!ppl_file.empty()) {
    // Perplexity like llama-perplexity: split the tokenized text into ppl_ctx chunks, evaluate each from an
    // empty state and score the second half (logits at j predict token j+1, j in [ctx/2, ctx-1)).
    std::ifstream fin(ppl_file, std::ios::binary);
    std::stringstream ss;
    ss << fin.rdbuf();
    const std::vector<int> all = vocab.encode(ss.str(), false);
    const bool add_bos = eng.gguf().get_int("tokenizer.ggml.add_bos_token", 0) != 0;
    int nchunks = (int)(all.size() / ppl_ctx);
    if (ppl_chunks > 0) nchunks = std::min(nchunks, ppl_chunks);
    if (nchunks <= 0)  // (a text shorter than one chunk: nothing to score, the result would be nan)
      throw std::runtime_error("--perplexity: the text has " + std::to_string(all.size()) + " tokens, fewer than one chunk of --ppl-ctx " + std::to_string(ppl_ctx));
    if (!ppl_dump.empty()) {  // write the chunks' token ids (one comma-separated line per chunk) for ref_forward
      FILE* fo = open_out(ppl_dump, "w");
      for (int ch = 0; ch < nchunks; ++ch) {
        for (int j = 0; j < ppl_ctx; ++j) fprintf(fo, j ? ",%d" : "%d", all[(size_t)ch * ppl_ctx + j]);
        fprintf(fo, "\n");
      }
      close_out(fo, ppl_dump);
      return 0;
    }
    double nll = 0;
    long count = 0;
    // (--ppl-kl-save F / --ppl-kl F: per scored token the base run's top 64 probabilities, and KL(base || this)
    //  over those 64 plus the rest of the mass as one bucket; also how often the top token is the same)
    constexpr int KT = 64;
    FILE* kls = ppl_kl_save.empty() ? nullptr : open_out(ppl_kl_save);
    FILE* klr = ppl_kl.empty() ? nullptr : fopen(ppl_kl.c_str(), "rb");
    double kl_sum = 0, kl_max = 0;
    long same_top = 0;
    std::vector<float> lpv;
    std::vector<int> idx;
    auto t0 = std::chrono::steady_clock::now();
    for (int ch = 0; ch < nchunks; ++ch) {
      // like llama-perplexity: a model that expects BOS gets it as the first token of every chunk
      std::vector<int> chunk_toks(all.begin() + (size_t)ch * ppl_ctx, all.begin() + (size_t)(ch + 1) * ppl_ctx);
      if (add_bos && vocab.bos >= 0) chunk_toks[0] = vocab.bos;
      const int* tk = chunk_toks.data();
      eng.reset();
      // (fed in pieces of the chunk size: logits_at reads rows of the last piece only. --ppl-score-last N: only the
      //  last N positions are scored; --ppl-score-step S: those are fed S tokens at a time (S <= 8: the generation
      //  kernels), the rest in prompt chunks)
      const int piece = std::max(1, chunk);
      const int from = ppl_score_last > 0 ? std::max(1, ppl_ctx - 1 - ppl_score_last) : ppl_ctx / 2;
      for (int o = 0; o < ppl_ctx;) {
        const int n = o < from ? std::min(piece, from - o) : std::min(ppl_score_step > 0 ? ppl_score_step : piece, ppl_ctx - o);
        eng.forward(tk + o, n);
        for (int j = std::max(o, from); j < std::min(o + n, ppl_ctx - 1); ++j) {
          const auto& lg = eng.logits_at(j - o);
          const double mx = *std::max_element(lg.begin(), lg.end());
          double z = 0;
          for (float l : lg) z += std::exp((double)l - mx);
          nll += -((double)lg[tk[j + 1]] - mx - std::log(z));
          ++count;
          if (kls || klr) {
            const double lz = mx + std::log(z);
            if (kls) {
              idx.resize(lg.size());
              for (size_t i = 0; i < idx.size(); ++i) idx[i] = (int)i;
              std::partial_sort(idx.begin(), idx.begin() + KT, idx.end(), [&](int a, int b) { return lg[a] > lg[b]; });
              for (int k = 0; k < KT; ++k) {
                const float lp = (float)(lg[idx[k]] - lz);
                fwrite(&idx[k], 4, 1, kls);
                fwrite(&lp, 4, 1, kls);
              }
            } else {
              int id[KT];
              float bl[KT];
              for (int k = 0; k < KT; ++k) {
                if (fread(&id[k], 4, 1, klr) != 1 || fread(&bl[k], 4, 1, klr) != 1) { zlog::eprintf("--ppl-kl: file too short\n"); return 1; }
              }
              double kl = 0, pb_top = 0, pq_top = 0;
              for (int k = 0; k < KT; ++k) {
                const double pb = std::exp((double)bl[k]), lq = lg[id[k]] - lz;
                kl += pb * (bl[k] - lq);
                pb_top += pb;
                pq_top += std::exp(lq);
              }
              const double tb = std::max(1e-12, 1 - pb_top), tq = std::max(1e-12, 1 - pq_top);
              kl += tb * std::log(tb / tq);
              kl_sum += kl;
              kl_max = std::max(kl_max, kl);
              same_top += (std::max_element(lg.begin(), lg.end()) - lg.begin()) == id[0];
            }
          }
        }
        o += n;
      }
      if (klr) printf("[%d] %.4f  KL %.5f  same top %.2f %%\n", ch + 1, std::exp(nll / count), kl_sum / count, 100.0 * same_top / count);
      else printf("[%d] %.4f\n", ch + 1, std::exp(nll / count));
      fflush(stdout);
    }
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("perplexity: %.4f over %d chunks of %d (%ld scored tokens, %zu tokens in file) in %.1f s\n", std::exp(nll / count),
           nchunks, ppl_ctx, count, all.size(), s);
    if (klr) printf("KL vs base: mean %.5f, max %.4f, same top token %.2f %%\n", kl_sum / count, kl_max, 100.0 * same_top / count);
    close_out(kls, ppl_kl_save);
    if (klr) fclose(klr);
    return 0;
  }
  if (bench_pp > 0) {
    const std::vector<int> bt = bench_prompt(toks, bench_pp);
    const char* const note = bench_note(bench_pp, toks);
    int tok = 1000;  // (the first token fed back: a text's own next one, set below)
    eng.forward(bt.data(), std::min(bench_pp, 64));  // warm-up (kernel JIT, page-in)
    // (the one-token kernels too, as the server warms up before serving: the prompt pass above builds only the prompt
    //  path, so a first generated token paid their compilation inside tg: a B580's 35B, step 0 4,224.9 ms against a
    //  12.6 ms median, tg128 21.5 tok/s for a ~79 tok/s steady state; tenken, issue #53. warm_up_once leaves the
    //  engine reset, and every prompt run below resets it too. Reset before it: its first-run passes start from the
    //  position the pass above left, and with --n 16 or less they reached past the context, sized for the prompt and
    //  the tokens only: "context overflow" on the first run after a build, #125)
    eng.reset();
    if (n_gen > 0) eng.warm_up_once(bt[0], false);
    // (the PLE table's warm-up done before timing, Engine::ple_warm_wait: overlapping the runs, its SSD reads slowed a
    //  token's cold rows; a model without a PLE table, or with the warm-up skipped, waits for nothing)
    if (const double w = eng.ple_warm_wait(); w > 0)
      printf("(waited %.1f s for the PLE table's warm-up before timing)\n", w / 1e3);
    // (ARC_BENCH_RUNS: prompt runs, default 3; long prompts: 1)
    const int runs = getenv("ARC_BENCH_RUNS") ? std::max(1, atoi(getenv("ARC_BENCH_RUNS"))) : 3;
    for (int r = 0; r < runs; ++r) {
      eng.reset();
      eng.prof_clear();
      eng.profile = prof && r == runs - 1;
      const uint64_t ab0 = gemm::act_bytes_n.load(), pln0 = zrt::launch_n, prd0 = eng.prompt_expert_reads();
      auto t0 = std::chrono::steady_clock::now();
      const std::vector<float>& lg = eng.forward(bt.data(), bench_pp);
      const uint64_t pln = zrt::launch_n - pln0, prd = eng.prompt_expert_reads() - prd0;
      double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      printf("pp%d run %d: %.1f ms  ->  %.1f tokens/s%s\n", bench_pp, r, ms, bench_pp / ms * 1000.0, note);
      if (!toks.empty()) tok = (int)logit_scan::first_max(lg.data(), lg.size());
      // (ARC_LAUNCH_STATS: the planned products' activation bytes of the prompt, a pass of bench_pp rows; the last run's)
      if (zrt::launch_stats && r == runs - 1)
        printf("activation bytes: %llu a %d-row prompt (the planned products)\n",
               (unsigned long long)(gemm::act_bytes_n.load() - ab0), bench_pp);
      if (r == runs - 1)  // (a prompt that read experts under a name of its own: a run without misses is not one)
        zrt::print_launches(prd ? "prompt-misses" : "prompt", (double)pln,
                            std::to_string(bench_pp) + " rows, " + std::to_string(prd) + " experts read");
    }
    fflush(stdout);
    eng.placement_recheck("after the prompt runs");  // (ARC_XPLACE=3 only, issue #123)
    // (--prof: the table is the last prompt pass alone. Profiling stayed on before 2026-12-03, so the plain tokens
    //  below joined the table (a 512 chunk's launches counted with the generated tokens', test_launch_budget's chunk
    //  column) and were timed with an event and a wait a kernel)
    eng.profile = false;
    // (--prof-gen: the per-kernel profile below is of generation instead. Its steps carry an event a kernel and a wait
    //  each, so the tokens are generated twice: first profiled, for the table and the kernels' sum, then plain, timed
    //  and counted as without it (tg, ARC_LAUNCH_STATS' lines, GPU idle = the plain step less the kernels); the
    //  Researcher's review of step 0, design-step-waits.md)
    double prof_k_ms = 0;
    // (a step and its greedy token: the GPU's argmax where the engine compacts rows (docs/design-step-waits.md step 5:
    //  the row's maximum and the first token holding it, as max_element; a NaN row is read whole), else the row read;
    //  ARC_LOGITS_FULL=1: the row read, as before)
    std::vector<Engine::CompactRow> amax;
    std::vector<float> amax_row;
    size_t fed_at = 0;
    auto gen_step = [&](int t) {
      if (fed_at < fed.size()) t = fed[fed_at++];
      if (!eng.compact_ok()) {
        const auto& lg = eng.forward(&t, 1);
        return (int)logit_scan::first_max(lg.data(), lg.size());
      }
      struct Undefer { Engine& e; ~Undefer() { e.defer_logits = false; } } undefer{eng};
      eng.defer_logits = true;
      const auto& lg = eng.forward(&t, 1);
      eng.defer_logits = false;
      if (!eng.compact_pending()) return (int)logit_scan::first_max(lg.data(), lg.size());
      // (the head's own argmax first: no launch of its own; else, as before, lg_max / lg_compact)
      if (int ht = -1; eng.head_argmax(ht)) return ht;
      eng.compact_logits(1, 0.0f, 0, {}, amax);
      if (amax[0].complete && !amax[0].cand.empty()) return amax[0].cand[0].first;
      eng.full_row(0, amax_row);
      return (int)logit_scan::first_max(amax_row.data(), amax_row.size());
    };
    if (prof_gen && n_gen > 0) {
      eng.prof_clear();
      prof = true;
      eng.profile = true;
      for (int i = 0; i < n_gen; ++i) tok = gen_step(tok);
      eng.profile = false;
      for (auto& [nm, kms] : eng.prof_ms)
        if (nm.size() < 6 || nm.compare(nm.size() - 6, 6, " (CPU)") != 0) prof_k_ms += kms;  // (the host CPU's rows: not GPU)
    }
    const uint64_t b0 = eng.rd_bytes;
    std::vector<double> step_ms;
    const uint64_t ds0 = zrt::dep_steps.count();
    const uint64_t ln0 = zrt::launch_n, lt0 = zrt::launch_ns, sa0 = zrt::setarg_ns, sy0 = zrt::sync_n;
    const uint64_t ab0 = gemm::act_bytes_n.load();
    const std::vector<zrt::WhySnap> why0 = zrt::why_snap();
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < n_gen; ++i) {
      const auto ts = std::chrono::steady_clock::now();
      tok = gen_step(tok);
      step_ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts).count());
    }
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    // (--n 0: the prompt only; the summary reads step_ms[0], which crashed before the pp lines were flushed, 2026-11-12)
    if (n_gen > 0) {
      printf("tg%d: %.1f ms  ->  %.2f tokens/s%s\n", n_gen, ms, n_gen / ms * 1000.0, note);
      // (--bench-pp's generation is one token a step, never drafted: with --mtp it measured plain decoding plus the MTP
      //  block's upkeep, and an A770 owner read it as MTP losing to plain; issue #45, 2026-11-18)
      if (eng.has_mtp)
        printf("(tg%d is plain decoding even with --mtp: MTP's speed comes from a prompt, e.g. runz <model> \"<text>\" --n 256 --mtp)\n", n_gen);
      if (zrt::launch_stats)  // (ARC_LAUNCH_STATS: the host's share of a step)
        printf("launches: %.0f per token, host waits %.1f; host %.2f ms appending + %.2f ms setting arguments per token (%.1f us per launch)\n",
               (double)(zrt::launch_n - ln0) / n_gen, (double)(zrt::sync_n - sy0) / n_gen, (zrt::launch_ns - lt0) / 1e6 / n_gen, (zrt::setarg_ns - sa0) / 1e6 / n_gen,
               (zrt::launch_ns - lt0 + zrt::setarg_ns - sa0) / 1e3 / std::max<uint64_t>(1, zrt::launch_n - ln0));
      zrt::print_launches("token", (double)(zrt::launch_n - ln0) / n_gen, "a generated token");
      if (zrt::launch_stats)  // (the planned products' activation bytes a token, gemm_op.h act_bytes)
        printf("activation bytes: %.0f per token (the planned products)\n",
               (double)(gemm::act_bytes_n.load() - ab0) / n_gen);
      print_dep_steps(ds0, n_gen);
      if (zrt::launch_stats) print_step_waits(why0, n_gen);
      if (prof_gen)  // (GPU idle per token: the plain step against its kernels' own times, from the profiled pass)
        printf("GPU idle per token: %.2f ms of a %.2f ms step (the plain tg%d above; its kernels %.2f ms in the profiled "
               "pass before it, %.0f %% busy%s)\n",
               (ms - prof_k_ms) / n_gen, ms / n_gen, n_gen, prof_k_ms / n_gen, ms > 0 ? 100.0 * prof_k_ms / ms : 0.0,
               prof_k_ms > ms ? "; below 0: no idle to measure, a profiled kernel runs a little longer than a plain one" : "");
      {  // (a whole slow run or single slow steps)
        std::vector<double> st = step_ms;
        std::sort(st.begin(), st.end());
        printf("tg steps: min %.1f, median %.1f, max %.1f ms; first 8:", st.front(), st[st.size() / 2], st.back());
        for (int i = 0; i < 8 && i < (int)step_ms.size(); ++i) printf(" %.1f", step_ms[i]);
        printf("\n");
        // (a first step far slower than the rest, which the tg line includes: the first run after an update builds the
        //  generation kernels there, 14.7 s on a B580's Qwen4, 2026-12-04, #123; the next run reads them from the cache)
        const double med = st[st.size() / 2];
        if (step_ms.size() > 2 && step_ms[0] > 1000.0 && step_ms[0] > 20 * med)
          printf("(the first step took %.0f ms, likely the generation kernels built on the first run after an update; "
                 "without it: %.2f tokens/s. A second run has no such step)\n",
                 step_ms[0], (n_gen - 1) / (ms - step_ms[0]) * 1000.0);
      }
      const double gb = (eng.rd_bytes - b0) / 1e9;
      printf("weights read: %.0f MB per token, %.1f GB/s%s\n", gb * 1000 / n_gen, gb / ms * 1000,
             peak_note(eng, gb / ms * 1000).c_str());
    }
    // (the experts line and its host times after --bench-pp too, as after a text prompt: a MoE model's cache hits,
    //  reads and ARC_XCPU's times; the Researcher, #57, 2026-11-22)
    if (!eng.expert_stats().empty()) printf("%s\n", eng.expert_stats().c_str());
  } else {
    if (toks.empty()) { zlog::eprintf("no tokens\n"); return 1; }
    if (kl_decode && getenv("ARC_KL_SAVE")) {
      // (ARC_KL_SAVE=F, 2026-11-23: this run's own log-probs of every decoded position, f32 x vocab, the file --kl-ref
      //  reads: a long-context reference made by the GPU's default path, for a switch's KL against it where an f32 CPU
      //  reference of 16K+ tokens would take hours (bench/dec_attn_kl.ps1). ARC_KL_FROM=N: the first N tokens as a
      //  prompt, positions N.. decoded one by one and saved)
      const size_t V = VK;
      const size_t from = getenv("ARC_KL_FROM") ? std::min<size_t>(atoi(getenv("ARC_KL_FROM")), toks.size() - 1) : 0;
      // (each position is the whole vocabulary in f32, ~1 MB for the 27B: at most 2,048 of them, so a missing ARC_KL_FROM
      //  does not write 16 GB; the Researcher's review)
      if (toks.size() - from > 2048) {
        zlog::eprintf("ARC_KL_SAVE: %zu positions to save (give ARC_KL_FROM so that at most 2,048 are)\n", toks.size() - from);
        return 1;
      }
      FILE* fo = fopen(getenv("ARC_KL_SAVE"), "wb");
      if (!fo) { zlog::eprintf("cannot write %s\n", getenv("ARC_KL_SAVE")); return 1; }
      if (from > 0) eng.forward(toks.data(), (int)from);
      std::vector<float> lp(V);
      for (size_t r = from; r < toks.size(); ++r) {
        const auto& l = eng.forward(&toks[r], 1);
        const double mx = *std::max_element(l.begin(), l.begin() + V);
        double z = 0;
        for (size_t i = 0; i < V; ++i) z += std::exp((double)l[i] - mx);
        const double lz = std::log(z);
        for (size_t i = 0; i < V; ++i) lp[i] = (float)((double)l[i] - mx - lz);
        if (fwrite(lp.data(), 4, V, fo) != V) { fclose(fo); zlog::eprintf("cannot write %s\n", getenv("ARC_KL_SAVE")); return 1; }
      }
      close_out(fo, getenv("ARC_KL_SAVE"));
      printf("ARC_KL_SAVE: %zu positions (%zu..%zu) of %zu log-probs written to %s\n", toks.size() - from, from,
             toks.size() - 1, V, getenv("ARC_KL_SAVE"));
      return 0;
    }
    if (kl_decode) {
      // the single-token (decode) path at every prompt position against the reference log-probs of that position
      const size_t V = VK;
      const std::vector<float> ref = read_kl_ref(kl_ref, V);
      if (ref.empty()) { zlog::eprintf("cannot read %s\n", kl_ref.c_str()); return 1; }
      const size_t got = ref.size();
      // (ARC_KL_FROM=N: the reference holds positions N.. only (tools/ref_forward REF_ALL_FROM); the tokens before N go
      //  in as a prompt, the rest one by one)
      const size_t from = getenv("ARC_KL_FROM") ? std::min<size_t>(atoi(getenv("ARC_KL_FROM")), toks.size() - 1) : 0;
      if (got != ref.size() || ref.size() != V * (toks.size() - from)) { zlog::eprintf("reference must hold every position\n"); return 1; }
      double sum = 0, mxk = 0, sum_t = 0, mxk_t = 0;
      int agree = 0, agree_t = 0;
      const size_t half = from + (toks.size() - from) / 2;  // (the second half apart, as run_tp's)
      g_kl_tail_from = half;
      g_kl_tail = KlTies();
      if (from > 0) eng.forward(toks.data(), (int)from);
      for (size_t r = from; r < toks.size(); ++r) {
        const auto& l = eng.forward(&toks[r], 1);
        const double mx = *std::max_element(l.begin(), l.end());
        double z = 0;
        for (float v : l) z += std::exp((double)v - mx);
        const float* rr = ref.data() + (r - from) * V;
        double kl = 0;
        for (size_t i = 0; i < V; ++i)  // (a reference log-prob of -inf adds nothing)
          if (rr[i] > -1e30f) kl += std::exp((double)rr[i]) * (rr[i] - (l[i] - mx - std::log(z)));
        kl += kl_tail(l.data(), rr);  // (a compact reference's rest, read_kl_ref)
        sum += kl;
        kl_show(r, kl, rr, V, "");
        mxk = std::max(mxk, kl);
        const bool same = (std::max_element(l.begin(), l.end()) - l.begin()) == (std::max_element(rr, rr + V) - rr);
        agree += same;
        kl_flip(r, l.data(), rr, V);
        if (r >= half) {
          sum_t += kl;
          mxk_t = std::max(mxk_t, kl);
          agree_t += same;
        }
      }
      const size_t n = toks.size() - from;
      printf("KL decode path (ref || inferzero) = %.5f (mean over %zu positions, max %.5f), top-1 agreement %d/%zu%s\n",
             sum / n, n, mxk, agree, n, kl_ties().c_str());
      if (toks.size() > half)
        printf("KL decode tail, positions %zu-%zu = %.5f (max %.5f), top-1 agreement %d/%zu, without near-ties: %zu / %zu (%.1f %%)\n",
               half, toks.size() - 1, sum_t / (double)(toks.size() - half), mxk_t, agree_t, toks.size() - half,
               g_kl_tail.ok, g_kl_tail.n, g_kl_tail.n ? 100.0 * (double)g_kl_tail.ok / (double)g_kl_tail.n : 0.0);
      g_kl_tail_from = (size_t)-1;
      return 0;
    }
    // warm-up so kernel compilation is not counted in the time to first token
    // (with MTP, the server's warm-up: after an update every draft count's verification and drafting kernels are
    //  built once before the timed run (warm_up_once, a marker in the kernel cache). Without it the first run after a
    //  build compiled them inside the generation: the laptop's 35B 21.3 tok/s plain, 4.6 with MTP that first time
    //  and ~35 after; a B70's 27B 8.4-8.7 tok/s in its first MTP round, issue #27, 2026-11-18)
    if (eng.has_mtp) eng.warm_up_once(toks[0], false);
    else {  // (a short prompt and a token: their kernels loaded, as warm_up_once does)
      const std::vector<int> w(std::max(1, std::min({32, eng.max_chunk, eng.ctx - 2})), toks[0]);
      eng.forward(w.data(), (int)w.size());
      if (eng.pos + 1 < eng.ctx) eng.forward(w.data(), 1);
      eng.reset();
    }
    // (ARC_PROMPT_WARM=N: N untimed runs of the whole prompt first, e.g. to fill the expert cache)
    for (int r = 0, nw = getenv("ARC_PROMPT_WARM") ? atoi(getenv("ARC_PROMPT_WARM")) : 0; r < nw; ++r) {
      auto tw = std::chrono::steady_clock::now();
      eng.forward(toks.data(), (int)toks.size());
      eng.reset();
      printf("warm-up prompt run %d: %.1f ms\n", r,
             std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw).count());
    }
    eng.profile = prof;
    auto t0 = std::chrono::steady_clock::now();
    // --feed-step N: the prompt goes through in pieces of N tokens (N <= 8: the single-token / small-batch kernels)
    if (feed_step > 0)
      for (size_t i = 0; i + feed_step < toks.size(); i += feed_step) eng.forward(toks.data() + i, feed_step);
    const size_t rest0 = feed_step > 0 ? (toks.size() - 1) / feed_step * feed_step : 0;
    // (ARC_DUMP_ROWS=file: the residual row of the last prompt token after each block, f32, for tools/ref_forward REF_DUMP)
    const char* dump_rows = getenv("ARC_DUMP_ROWS");
    eng.dbg_rows = dump_rows != nullptr;
    const auto& lg = eng.forward(toks.data() + rest0, (int)(toks.size() - rest0));
    if (dump_rows) {
      FILE* fd = open_out(dump_rows);
      for (const auto& r : eng.dbg_) fwrite(r.data(), 4, r.size(), fd);
      close_out(fd, dump_rows);
      eng.dbg_rows = false;
    }
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    printf("prompt: %zu tokens | time to first token %.1f ms (%.1f t/s)\n", toks.size(), ms, toks.size() / ms * 1000.0);
    std::vector<std::pair<int, float>> tk;
    top_k(lg, 10, tk);
    printf("top-10 next token:");
    for (auto& [id, p] : tk) printf(" %d(%.4f)", id, p);
    if (!kl_ref.empty()) {
      // KL(reference || inferzero) over the full vocabulary; the reference file holds f32 log-probs of the last
      // position, or of every prompt position (then the KL is averaged over the prompt; single-chunk prompts).
      const size_t V = eng.hp.inkling ? VK : lg.size();
      auto kl_of = [&](const std::vector<float>& l, const float* ref) {
        const double mx = *std::max_element(l.begin(), l.end());
        double z = 0;
        for (float v : l) z += std::exp((double)v - mx);
        double kl = 0;
        for (size_t i = 0; i < V; ++i)  // (a reference log-prob of -inf adds nothing)
          if (ref[i] > -1e30f) kl += std::exp((double)ref[i]) * (ref[i] - (l[i] - mx - std::log(z)));
        return kl + kl_tail(l.data(), ref);
      };
      const std::vector<float> ref = read_kl_ref(kl_ref, VK);
      // (ARC_KL_FROM=N: the reference holds positions N.. only; they must lie in the last chunk, which x_ holds)
      // (kl_c0: the first position whose logits the last forward() left: the last call starts at rest0 (--feed-step),
      //  and of its rows x_ holds the last chunk. It was the chunk's start counted from 0, so with --feed-step the rows
      //  of the last piece were scored against the reference's first positions, then logits_at threw: issue #23)
      const size_t kl_from = getenv("ARC_KL_FROM") ? std::min<size_t>(atoi(getenv("ARC_KL_FROM")), toks.size() - 1) : 0,
                   kl_c0 = rest0 + (toks.size() - rest0 - 1) / eng.max_chunk * eng.max_chunk;
      if (ref.size() == V) {
        printf("\nKL(ref || inferzero) = %.5f", kl_of(lg, ref.data()));
      } else if (ref.size() == V * (toks.size() - kl_from) && kl_from >= kl_c0) {
        const std::vector<float> last(lg.begin(), lg.end());  // logits_at() overwrites the shared logits buffer
        double sum = 0, mx = 0;
        int agree = 0;  // (positions whose top token is the reference's)
        // (the logits' size against the reference's, each row's mean taken out: log-probs and logits differ by a constant)
        double d2 = 0, r2 = 0, worst_cos = 1, top5 = 0;
        size_t mx_at = 0;  // (the position of the largest KL)
        std::vector<int> ia(V), ib(V);
        for (size_t r = kl_from; r < toks.size(); ++r) {
          const std::vector<float>& l = eng.logits_at((int)(r - kl_c0));
          const float* rr = ref.data() + (r - kl_from) * V;
          const double k = kl_of(l, rr);
          {
            double ma = 0, mb = 0;
            for (size_t i = 0; i < V; ++i) ma += l[i], mb += rr[i];
            ma /= (double)V, mb /= (double)V;
            double ab = 0, aa = 0, bb = 0;
            for (size_t i = 0; i < V; ++i) {
              const double x = l[i] - ma, y = rr[i] - mb;
              ab += x * y, aa += x * x, bb += y * y, d2 += (x - y) * (x - y);
            }
            r2 += bb;
            worst_cos = std::min(worst_cos, ab / std::sqrt(aa * bb));
            for (size_t i = 0; i < V; ++i) ia[i] = ib[i] = (int)i;
            std::partial_sort(ia.begin(), ia.begin() + 5, ia.end(), [&](int a, int b) { return l[a] > l[b]; });
            std::partial_sort(ib.begin(), ib.begin() + 5, ib.end(), [&](int a, int b) { return rr[a] > rr[b]; });
            for (int a = 0; a < 5; ++a) top5 += std::find(ib.begin(), ib.begin() + 5, ia[a]) != ib.begin() + 5 ? 0.2 : 0.0;
          }
          if (getenv("ARC_KL_SHOW") && k > atof(getenv("ARC_KL_SHOW"))) {  // (ARC_KL_SHOW=x: positions above x)
            // (with each side's top token and its probability of the prompt's next token: which one the text agrees with)
            double lm = *std::max_element(l.begin(), l.end()), z = 0;
            for (float v : l) z += std::exp((double)v - lm);
            const size_t te = std::max_element(l.begin(), l.end()) - l.begin(), tr = std::max_element(rr, rr + V) - rr;
            if (r + 1 < toks.size()) {
              const int nx = toks[r + 1];
              printf("pos %zu KL %.3f | next %d: inferzero p %.4f, ref p %.4f | top inferzero %zu (%.3f), ref %zu (%.3f)\n", r, k,
                     nx, std::exp((double)l[nx] - lm) / z, std::exp((double)rr[nx]), te, std::exp((double)l[te] - lm) / z, tr,
                     std::exp((double)rr[tr]));
            } else {
              printf("pos %zu KL %.3f\n", r, k);
            }
          }
          sum += k;
          if (k > mx) mx = k, mx_at = r;
          agree += std::max_element(l.begin(), l.end()) - l.begin() == std::max_element(rr, rr + V) - rr;
          kl_flip(r, l.data(), rr, V);
        }
        const size_t n = toks.size() - kl_from;
        printf("\nKL(ref || inferzero) = %.5f (mean over %zu positions, max %.5f), top token agrees %d / %zu%s",
               sum / n, n, mx, agree, n, kl_ties().c_str());
        printf("\nlargest KL at position %zu", mx_at);  // (a line of its own: scripts read the line above as it was)
        if (g_ref_tail.empty())  // (a compact reference has no full rows to compare: read_kl_ref)
          printf("\nlogits against the reference: relative L2 %.3f %%, worst cosine %.6f, top-5 overlap %.3f",
                 100.0 * std::sqrt(d2 / r2), worst_cos, top5 / (double)n);
        std::copy(last.begin(), last.end(), const_cast<float*>(lg.data()));
      } else if (ref.size() == V * (toks.size() - kl_from)) {
        printf("\n--kl-ref: the reference starts at position %zu, but only positions %zu.. are left to read (the last "
               "%s); give ARC_KL_FROM=%zu and a reference of those positions (ref_forward with REF_ALL_FROM=%zu)",
               kl_from, kl_c0, feed_step > 0 ? "--feed-step piece's last chunk" : "prompt chunk", kl_c0, kl_c0);
        printf("\n");
        return 1;  // (nothing compared: it went on and ended with code 0)
      } else {
        printf("\n--kl-ref: %s holds %zu floats, not one position (%zu) or positions %zu..%zu (%zu)", kl_ref.c_str(),
               ref.size(), V, kl_from, toks.size() - 1, V * (toks.size() - kl_from));
        printf("\n");
        return 1;
      }
    }
    eng.profile = prof_gen;
    if (prof_gen) { eng.prof_clear(); prof = true; }
    std::vector<int> gen;
    int tok = tk[0].first;
    const uint64_t rb0 = eng.rd_bytes;
    const uint64_t g_ds0 = zrt::dep_steps.count();
    const uint64_t g_ln0 = zrt::launch_n, g_lt0 = zrt::launch_ns, g_sa0 = zrt::setarg_ns, g_sy0 = zrt::sync_n;  // (ARC_LAUNCH_STATS)
    const std::vector<zrt::WhySnap> g_why0 = zrt::why_snap();
    auto t1 = std::chrono::steady_clock::now();
    int steps = 0, accepted = 0, drafted = 0, copy_steps = 0, copy_drafted = 0, copy_accepted = 0;
    int acc_hist[17] = {};  // (passes by their accepted drafts)
    double mtp_draft_ms = 0, mtp_verify_ms = 0, mtp_done_ms = 0;  // (where an MTP step's time goes, 2026-11-18)
    // (ARC_LAUNCH_STATS=1: each part's launches and host waits; the verification passes by their rows)
    struct StepPart { uint64_t ln = 0, sy = 0; } sp_draft, sp_verify, sp_done;
    std::map<int, int> verify_rows;
    // (the fewest launches of a step's drafting, and of a check by its rows: those without expert misses)
    uint64_t draft_low = UINT64_MAX;
    std::map<int, uint64_t> check_low;
    const auto sp_add = [](StepPart& p, uint64_t& ln, uint64_t& sy) {
      const uint64_t l = zrt::launch_n, s = zrt::sync_n, n = l - ln;
      p.ln += n, p.sy += s - sy;
      ln = l, sy = s;
      return n;
    };
    if (eng.has_mtp) {
      // Speculative decoding with the MTP block: up to two drafts per step, verified by one main-model pass.
      const size_t V = eng.hp.n_vocab;
      // (--dump-logits: the prompt's logits, then each verification pass's rows that chose a token: the same rows,
      //  in the same order, as the plain loop below writes, so the two files compare bitwise)
      FILE* dl = dump_logits.empty() ? nullptr : open_out(dump_logits);
      OutGuard close_dl{dl};
      if (dl) fwrite(lg.data(), sizeof(float), lg.size(), dl);
      std::vector<int> hist(toks.begin(), toks.end());  // (the tokens before `tok`: copy drafting's context, R1)
      uint64_t part_ln = 0, part_sy = 0;
      const MtpRunStats stats = run_mtp_generation(
          gen, tok, n_gen, vocab.eos, V, dl,
          [&](int token, const std::vector<int>& generated) {
            const auto c0 = std::chrono::steady_clock::now();
            part_ln = zrt::launch_n, part_sy = zrt::sync_n;
            hist.resize(toks.size());
            hist.insert(hist.end(), generated.begin(), generated.end() - 1);
            MtpPass pass;
            pass.drafts = eng.mtp_draft(token, eng.opt.mtp_drafts, &hist);
            pass.copied = eng.last_draft_copy();
            const auto c1 = std::chrono::steady_clock::now();
            const uint64_t dl = sp_add(sp_draft, part_ln, part_sy);
            if (!pass.drafts.empty()) draft_low = std::min(draft_low, dl);  // (a step that drafted nothing is not one)
            const std::vector<float>& logits = eng.verify(token, pass.drafts);
            const auto c2 = std::chrono::steady_clock::now();
            const int rows = 1 + (int)pass.drafts.size();
            uint64_t& low = check_low.try_emplace(rows, UINT64_MAX).first->second;
            low = std::min(low, sp_add(sp_verify, part_ln, part_sy));
            ++verify_rows[rows];
            pass.draft_ms = std::chrono::duration<double, std::milli>(c1 - c0).count();
            pass.verify_ms = std::chrono::duration<double, std::milli>(c2 - c1).count();
            pass.logits = &logits;
            return pass;
          },
          [&](int accepted) {
            eng.verify_done(accepted);
            sp_add(sp_done, part_ln, part_sy);
          });
      steps = stats.steps, accepted = stats.accepted, drafted = stats.drafted;
      copy_steps = stats.copy_steps, copy_drafted = stats.copy_drafted, copy_accepted = stats.copy_accepted;
      mtp_draft_ms = stats.draft_ms, mtp_verify_ms = stats.verify_ms, mtp_done_ms = stats.done_ms;
      std::copy(std::begin(stats.acc_hist), std::end(stats.acc_hist), acc_hist);
      close_out(dl, dump_logits);
    } else {
      FILE* dl = dump_logits.empty() ? nullptr : open_out(dump_logits);
      OutGuard close_dl{dl};
      if (dl) fwrite(lg.data(), sizeof(float), lg.size(), dl);  // the prompt's logits first
      for (int i = 0; i < n_gen; ++i) {
        gen.push_back(tok);
        if (tok == vocab.eos) break;
        const auto& l2 = eng.forward(&tok, 1);
        if (dl) fwrite(l2.data(), sizeof(float), l2.size(), dl);
        tok = (int)logit_scan::first_max(l2.data(), l2.size());
      }
      close_out(dl, dump_logits);
    }
    double gms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
    printf("\ngreedy:");
    for (int id : gen) printf(" %d", id);
    printf("\ngeneration: %zu tokens in %.1f ms (%.2f t/s)\n", gen.size(), gms, gen.size() / gms * 1000.0);
    // (ARC_LAUNCH_STATS=1: the same lines as --bench-pp's tg, per generated token; plain generation printed none,
    //  2026-12-10. With --mtp a step makes more than one token: per token still)
    if (zrt::launch_stats && !gen.empty()) {
      const double ng = (double)gen.size();
      printf("launches: %.0f per token, host waits %.1f; host %.2f ms appending + %.2f ms setting arguments per token (%.1f us per launch)\n",
             (double)(zrt::launch_n - g_ln0) / ng, (double)(zrt::sync_n - g_sy0) / ng, (zrt::launch_ns - g_lt0) / 1e6 / ng,
             (zrt::setarg_ns - g_sa0) / 1e6 / ng,
             (zrt::launch_ns - g_lt0 + zrt::setarg_ns - g_sa0) / 1e3 / std::max<uint64_t>(1, zrt::launch_n - g_ln0));
      print_dep_steps(g_ds0, ng);
      print_step_waits(g_why0, (int)gen.size());
    }
    if (!eng.expert_stats().empty()) printf("%s\n", eng.expert_stats().c_str());
    {
      const double gb = (eng.rd_bytes - rb0) / 1e9;
      printf("weights read: %.0f MB per pass, %.1f GB/s%s (drafter weights not counted)\n",
             gb * 1000 / std::max<size_t>(1, steps ? (size_t)steps : gen.size()), gb / gms * 1000,
             peak_note(eng, gb / gms * 1000).c_str());
    }
    if (steps) printf("MTP: %d drafts, %d accepted (%.1f %%), %.2f tokens per main-model pass (%d passes)\n", drafted,
                      accepted, 100.0 * accepted / std::max(drafted, 1), (double)gen.size() / steps, steps);
    if (steps) {  // (passes by their accepted drafts, accepted:passes)
      printf("accepted a pass:");
      for (int a = 0; a <= 16; ++a)
        if (acc_hist[a]) printf(" %d:%d", a, acc_hist[a]);
      printf("\n");
    }
    if (copy_steps)
      printf("copy drafting: %d of %d steps, %d drafts, %d accepted (%.1f %%)\n", copy_steps, steps, copy_drafted,
             copy_accepted, 100.0 * copy_accepted / std::max(copy_drafted, 1));
    if (steps)
      printf("MTP time: drafting %.1f ms, verification %.1f ms (%.1f ms a pass), verify_done %.1f ms\n", mtp_draft_ms,
             mtp_verify_ms, mtp_verify_ms / steps, mtp_done_ms);
    if (steps && (zrt::launch_stats || prof_gen)) {
      std::string vr;
      for (const auto& [r, n] : verify_rows)
        vr += (vr.empty() ? "" : ", ") + std::to_string(n) + " of " + std::to_string(r) + " rows";
      printf("drafted steps: %d; verification passes: %s\n", steps, vr.c_str());
    }
    if (steps && zrt::launch_stats) {
      const double ns = steps;
      printf("per drafted step%s: drafting %.1f launches, %.1f host waits; verification %.1f, %.1f; "
             "verify_done %.1f, %.1f\n", prof_gen ? " (the profile's own waits included)" : "", sp_draft.ln / ns,
             sp_draft.sy / ns, sp_verify.ln / ns, sp_verify.sy / ns, sp_done.ln / ns, sp_done.sy / ns);
      if (draft_low != UINT64_MAX)  // (none drafted: no line)
        zrt::print_launches("draft", (double)draft_low, "a step's drafting, the fewest");
      for (const auto& [r, n] : check_low)
        zrt::print_launches("check-" + std::to_string(r), (double)n,
                            "a check of " + std::to_string(r) + " rows, the fewest");
    }
    if (prof_gen) eng.collect_profile_pub(), prof_steps = steps;  // (the last verify_done's launches)
    if (eng.dsp_on() && eng.dsp_cmp_n_)  // (ARC_DSP_CMP=1: the GPU chain's drafts against the host's)
      printf("DSpark compare: %llu of %llu drafts the same on the GPU chain as on the host's (up to the first that differs)\n",
             (unsigned long long)eng.dsp_cmp_same_, (unsigned long long)eng.dsp_cmp_n_);
    if (eng.dsp_on() && eng.dsp_checks_)  // (ARC_DSP_CHECK=1: the conv-state rollback against ink_conv_state)
      printf("DSpark check: %llu verifications, the conv states %s\n", (unsigned long long)eng.dsp_checks_,
             eng.dsp_check_bad_ ? ("DIFFER in " + std::to_string(eng.dsp_check_bad_)).c_str() : "the same bit for bit every time");
    if (show) printf("----- text -----\n%s\n----------------\n", vocab.decode(gen).c_str());
  }
  if (prof) {
    double total = 0;
    for (auto& [n, ms] : eng.prof_ms) total += ms;
    std::vector<std::pair<double, std::string>> rows;
    for (auto& [n, ms] : eng.prof_ms) rows.push_back({ms, n});
    std::sort(rows.rbegin(), rows.rend());
    printf("GPU time by kernel (last profiled forward): total %.1f ms\n", total);
    printf("  (each kernel's bytes read + written a call, its GB/s and its share of this GPU's %s; a GEMM's\n"
           "   int8 TOPS%s;\n   \"-\": its bytes are not known to the code that launches it)\n", gbs_note(eng).c_str(),
           tops_note(eng).c_str());
    for (auto& [ms, n] : rows)
      printf("  %-20s %8.2f ms  %5.1f%%  (%d launches)%s\n", n.c_str(), ms, 100 * ms / total, eng.prof_n[n],
             prof_bw(eng, n, ms).c_str());
    print_grf_names(eng, rows);
    print_expert_types(eng);
    if (prof_steps) print_draft_parts(eng, prof_steps);
  }
  eng.placement_recheck("after the generation");  // (ARC_XPLACE=3 only, #125; last, so that no figure counts its reads)
  return 0;
}
