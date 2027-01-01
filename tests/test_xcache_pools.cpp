// The expert cache's pool grouping (zero/xcache.h, xpools), host only: Qwen3.8 Flash Next's and Qwen3.6 35B's record
// sizes, the cache at a few sizes, one pool of the largest record (before) against xpools::choose (after).
// Build: .\build.ps1 tests\test_xcache_pools.cpp   Run: .\bin\test_xcache_pools.exe   (prints ALL OK)
#define XCACHE_POOLS_ONLY
#include "../zero/xcache.h"
#include <cstdio>
#include <string>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)
static const double GiB = 1073741824.0;

// one expert's record: gate + up (640 rows x 10 superblocks each) and down (2560 rows x 3 superblocks), GPU raw
// superblock bytes, rounded up to 4 KB
static uint64_t flash_rec(int gu_sb, int down_sb) {
  const uint64_t s = 2ull * 640 * 10 * gu_sb + 2560ull * 3 * down_sb;
  return (s + 4095) / 4096 * 4096;
}

// mix: what one pool of the largest record (before) and choose (after) make of a cache of `bytes`
static void report(const char* name, const std::vector<uint64_t>& lrec, int NE, uint64_t bytes) {
  const uint64_t real = xpools::real_bytes(lrec, NE);
  auto show = [&](const char* tag, const xpools::Plan& P) {
    // padding: slot bytes the cached records leave unused (each pool's slots filled in its layers' proportion)
    double pad = 0, padded_all = 0;
    for (size_t g = 0; g < P.rec.size(); ++g) {
      uint64_t sum = 0;
      for (size_t l = 0; l < lrec.size(); ++l) if (P.pool_of[l] == (int)g) sum += lrec[l];
      pad += (double)P.n[g] * (P.rec[g] - (double)sum / P.layers[g]);
      padded_all += (double)P.rec[g] * NE * P.layers[g];
    }
    printf("  %-6s %zu pools (", tag, P.rec.size());
    for (size_t g = 0; g < P.rec.size(); ++g) printf("%s%.3f MB x%d: %d", g ? ", " : "", P.rec[g] / 1e6, P.layers[g], P.n[g]);
    printf(")\n         %5d slots (%.1f %% of experts), %.2f GiB used, padding %.2f GiB (%.1f %%), all experts padded %.2f GiB\n",
           P.slots, 100.0 * P.slots / (NE * (double)(P.pool_of.size() - std::count(P.pool_of.begin(), P.pool_of.end(), -1))),
           P.bytes / GiB, pad / GiB, P.bytes ? 100.0 * pad / P.bytes : 0.0, padded_all / GiB);
  };
  printf("%s, cache %.2f GiB (experts %.2f GiB):\n", name, bytes / GiB, real / GiB);
  const auto d = xpools::sizes(lrec);
  xpools::Plan one = xpools::group(lrec, std::vector<uint64_t>(1, d.back()));
  xpools::size_shares(one, NE, bytes);  // (as set_cache sized the one pool before)
  show("before", one);
  const xpools::Plan P = xpools::choose(lrec, NE, bytes);
  show("after", P);
  // invariants: a layer's pool record holds its record, a layer per pool, at most all, within the cache
  CHECK(P.slots >= one.slots);
  CHECK(P.bytes <= std::max(bytes, xpools::min_bytes(lrec, NE)));
  for (size_t l = 0; l < lrec.size(); ++l) {
    CHECK((lrec[l] == 0) == (P.pool_of[l] < 0));
    if (lrec[l]) CHECK(P.rec[P.pool_of[l]] >= lrec[l]);
  }
  for (size_t g = 0; g < P.rec.size(); ++g) CHECK(P.n[g] >= NE && P.n[g] <= NE * P.layers[g]);
}

// A prompt over the cache's list, every expert used by every chunk: per layer and chunk the hits in order, the misses
// to the back, then the next layer's missing experts read ahead to the back (as XCache::ensure and prefetch_deep, which
// need a GPU; the order itself is their SegmentOrder). segs segments of nch chunks, nch 1: chunk by chunk. old: the
// order before 2026-12-11, without the segments. Returns the experts read
static int prompt_reads(int NL, int NE, int slots, int segs, int nch, bool old) {
  std::vector<int> list;  // (front first)
  std::vector<uint8_t> fresh((size_t)NL * NE, 0), in((size_t)NL * NE, 0);
  SegmentOrder seg;
  seg.in.assign((size_t)NL * NE, 0);
  for (int e = 0; e < NE; ++e)
    for (int l = 0; l < NL && (int)list.size() < slots; ++l) list.push_back(l * NE + e), in[l * NE + e] = 1;
  int reads = 0;
  auto add = [&](int key, int cur, int next) {
    if ((int)list.size() >= slots) {
      size_t i = list.size();
      while (i > 0 && (list[i - 1] / NE == cur || list[i - 1] / NE == next)) --i;
      if (i == 0) return false;
      in[list[i - 1]] = fresh[list[i - 1]] = 0;
      list.erase(list.begin() + (i - 1));
    }
    list.push_back(key);
    in[key] = 1;
    seg.enter(key);
    ++reads;
    return true;
  };
  for (int s = 0; s < segs; ++s) {
    if (nch > 1 && !old) seg.begin();
    for (int l = 0; l < NL; ++l)
      for (int c = 0; c < nch; ++c) {
        std::vector<int> miss;
        for (int k = l * NE; k < (l + 1) * NE; ++k) {
          if (!in[k]) { miss.push_back(k); continue; }
          list.erase(std::find(list.begin(), list.end(), k));
          list.insert(seg.back(k, true, fresh[k] != 0, false) ? list.end() : list.begin(), k);
          fresh[k] = 0;
        }
        for (int k : miss) CHECK(add(k, l, -1));
        for (int k = (l + 1) * NE; l + 1 < NL && k < (l + 2) * NE; ++k)
          if (!in[k] && add(k, l, l + 1)) fresh[k] = 1;
      }
    seg.end();
  }
  return reads;
}

static void segment_order() {
  // 41 layers of 64 experts, 81 % cached (the laptop's Qwen4 at a quarter of its experts): 507 are missing at the
  // start. A sweep over the layers has to read about that many; two chunks a segment are one sweep, not two
  const int NL = 41, NE = 64, slots = 2117, missing = NL * NE - slots;
  const int chunks = prompt_reads(NL, NE, slots, 4, 1, false), now = prompt_reads(NL, NE, slots, 2, 2, false),
            before = prompt_reads(NL, NE, slots, 2, 2, true);
  printf("a prompt of 4 chunks, %d of %d experts missing: %d read chunk by chunk, %d in 2 segments (%d before)\n",
         missing, NL * NE, chunks, now, before);
  CHECK(now <= 2 * missing * 11 / 10);
  CHECK(now < chunks);
  CHECK(before > 2 * now);
  // the mark ends with its segment, however that ends, and is nobody else's
  SegmentOrder o;
  o.in.assign(2, 0);
  CHECK(!o.back(0, true, false, false) && o.back(0, true, true, false));
  o.begin();
  o.enter(0);
  CHECK(o.back(0, true, false, false) && !o.back(1, true, false, false));
  CHECK(!o.back(0, false, true, false) && !o.back(0, true, true, true));  // (generation; Inkling's keep_front)
  o.end();
  CHECK(!o.back(0, true, false, false));
  o.begin();
  CHECK(!o.back(0, true, false, false));
}

// A pool with some slots held by fills in flight, and a layer's call of `wanted` distinct experts, `hits` of them
// cached: whether every miss finds a slot, after the commit if commit_fills_first asks for one (or never: old)
static bool slots_suffice(bool prompt, int slots, int held, int wanted, int hits, bool old) {
  if (!old && commit_fills_first(prompt, held > 0, held, slots, (size_t)wanted)) held = 0;
  return slots - held - hits >= wanted - hits;
}
static void fills_in_flight() {
  // issue #214: 512 slots for one layer's 512 experts, 20 held, 504 wanted, 484 of them cached
  CHECK(!slots_suffice(true, 512, 20, 504, 484, true));
  CHECK(slots_suffice(true, 512, 20, 504, 484, false));
  for (bool prompt : {false, true})
    for (int held = 0; held <= 512; ++held)
      for (int wanted = 1; wanted <= 512; ++wanted) CHECK(slots_suffice(prompt, 512, held, wanted, 0, false));
  CHECK(commit_fills_first(true, 1, 0, 512, 10));    // (a prompt: those of other pools too)
  CHECK(!commit_fills_first(false, 31, 20, 512, 10));  // (a token or a few rows that fit: left to fill_commit_at)
  CHECK(!commit_fills_first(false, 31, 0, 512, 512));
  CHECK(!commit_fills_first(true, 0, 0, 512, 512));
}

int main() {
  segment_order();
  // Qwen3.8 Flash Next (512 experts, 48 MoE layers + the MTP layer without experts), the type mix of
  // Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S per layer: gate/up A,a IQ2_S (88 B), B,b IQ3_XXS (104), C,c IQ3_S (112),
  // D IQ4_XS (136); down upper case IQ4_NL (144), lower case Q2_0 (72)
  const std::string mix = "BaAAAAABaAaAbaBABCBAbcBAACACCCbBABACaBBACBBBCCBD-";
  std::vector<uint64_t> flash;
  for (char c : mix) {
    const int gu = c == 'A' || c == 'a' ? 88 : c == 'B' || c == 'b' ? 104 : c == 'C' || c == 'c' ? 112 : 136;
    flash.push_back(c == '-' ? 0 : flash_rec(gu, c >= 'a' ? 72 : 144));
  }
  const int NE = 512;
  CHECK(xpools::sizes(flash).size() == 7);
  CHECK(xpools::real_bytes(flash, NE) == 55983476736ull - 4096);  // (the expert file less its 4 KB header)
  for (double gb : {6.0, 7.94, 8.0, 10.0}) report("Flash Next", flash, NE, (uint64_t)(gb * GiB));
  // the whole cache: one pool per size, every expert
  {
    const xpools::Plan P = xpools::choose(flash, NE, xpools::real_bytes(flash, NE));
    CHECK(P.rec.size() == 7 && P.slots == 48 * NE && P.bytes == xpools::real_bytes(flash, NE));
  }
  // too small for anything but one pool (the engine never asks for less than min_bytes)
  {
    const xpools::Plan P = xpools::choose(flash, NE, xpools::min_bytes(flash, NE));
    CHECK(P.rec.size() == 1 && P.slots == NE);
  }

  // Qwen3.6 35B A3B UD-Q3_K_M (256 experts, 40 layers + MTP): 4 record sizes
  std::vector<uint64_t> q35(41, 1409024);
  q35[34] = q35[38] = 1736704;
  q35[39] = 1998848;
  q35[40] = 1507328;
  for (double gb : {3.0, 6.0, 10.0}) report("Qwen3.6 35B", q35, 256, (uint64_t)(gb * GiB));

  // Qwen4 35B A3B IQ3_XXS (256 experts, 41 layers): 34 large layers and 7 small ones. At 1.6 GiB the per-size pools
  // each paid a layer's 256 slots and starved the many-layer pool; the useful-slots choice keeps at most two pools
  // and most of the slots on the 34-layer one.
  {
    std::vector<uint64_t> q4(41, 1770000);
    for (int l = 34; l < 38; ++l) q4[l] = 1050000;
    q4[38] = 750000, q4[39] = 920000, q4[40] = 1020000;
    const xpools::Plan P = xpools::choose(q4, 256, (uint64_t)(1.6 * GiB));
    CHECK(P.rec.size() <= 2);
    for (int l = 0; l < 34; ++l) CHECK(P.pool_of[l] == P.pool_of[0]);
    CHECK(P.n[P.pool_of[0]] >= 700);
  }

  // Qwen4 35B A3B: layers 0-23 1.02 MB, 24-39 1.15 MB, the in-file MTP block (layer 40) 1.77 MB. With no
  // drafter the MTP layer is not loaded, so its record is 0: at 0.84 GiB the two sizes fit with no padding (841 slots);
  // including it made a 1.77 MB pool for the 16 medium layers (padding, 653 slots).
  {
    std::vector<uint64_t> q2(41, 1020000);
    for (int l = 24; l < 40; ++l) q2[l] = 1150000;
    q2[40] = 0;
    const xpools::Plan P = xpools::choose(q2, 256, (uint64_t)(0.84 * GiB));
    CHECK(P.rec.size() == 2 && P.rec[0] == 1020000 && P.rec[1] == 1150000);
    CHECK(P.pool_of[40] == -1 && P.slots > 820);
    std::vector<uint64_t> with_mtp = q2;
    with_mtp[40] = 1770000;
    const xpools::Plan Q = xpools::choose(with_mtp, 256, (uint64_t)(0.84 * GiB));
    CHECK(Q.slots < P.slots);
  }

  // one or two sizes: one pool per size, split by their share of the bytes
  {
    std::vector<uint64_t> two(41, 1409024);
    two[40] = 1507328;
    const uint64_t bytes = (uint64_t)(6 * GiB);
    const xpools::Plan P = xpools::choose(two, 256, bytes);
    CHECK(P.rec.size() == 2 && P.rec[0] == 1409024 && P.rec[1] == 1507328 && P.pool_of[40] == 1 && P.pool_of[0] == 0);
    // (the MTP layer's pool: its share, 111 slots, is below its layer's 256: it takes the 256, the 40 layers the rest;
    //  before 2026-12-20 both shares and the floor on top, 0.20 GiB past the cache)
    const uint64_t m0 = 1409024ull * 256 * 40;
    CHECK(P.n[1] == 256);
    CHECK(P.n[0] == std::min(40 * 256, (int)((double)(bytes - 1507328ull * 256) * m0 / m0 / 1409024)));
    CHECK(P.bytes <= bytes && bytes - P.bytes < 1409024);
    CHECK(xpools::min_bytes(two, 256) == (1409024ull + 1507328) * 256);
    // (no share below its floor: the arithmetic as before 2026-12-20)
    std::vector<uint64_t> half(40, 1409024);
    for (int l = 20; l < 40; ++l) half[l] = 1507328;
    const uint64_t all = xpools::real_bytes(half, 256), h0 = 1409024ull * 256 * 20, h1 = 1507328ull * 256 * 20;
    const xpools::Plan H = xpools::choose(half, 256, bytes);
    CHECK(H.n[0] == std::min((int)(h0 / 1409024), std::max(256, (int)((double)bytes * h0 / all / 1409024))));
    CHECK(H.n[1] == std::min((int)(h1 / 1507328), std::max(256, (int)((double)bytes * h1 / all / 1507328))));
    // (within the cache at every size from the floors up; the floors alone when the cache is smaller)
    for (double gb = 0.25; gb <= 16.0; gb += 0.25) {
      const uint64_t b = (uint64_t)(gb * GiB);
      const xpools::Plan T = xpools::choose(two, 256, b);
      CHECK(T.bytes <= std::max(b, xpools::min_bytes(two, 256)));
      CHECK(T.n[0] >= 256 && T.n[1] >= 256 && T.n[0] <= 40 * 256 && T.n[1] <= 256);
    }
  }
  {  // (which experts shrink() keeps for the current layer)
    const std::vector<uint8_t> s = xpools::seen_of({2, 5, 0, 1, 7, 1, 1, 3, 2, 1}, 8);  // (the third is past the count)
    CHECK(s.size() == 8 && s[5] == 1 && s[7] == 1 && s[3] == 0 && s[0] == 0);
    CHECK(xpools::seen_of({0}, 8) == std::vector<uint8_t>(8, 0));
    CHECK(xpools::seen_of({1, 8, 0, 1}, 8) == std::vector<uint8_t>(8, 0));  // (no such expert)
    CHECK(xpools::in_use(4 * 8 + 5, 8, 4, s) && !xpools::in_use(4 * 8 + 3, 8, 4, s));
    CHECK(!xpools::in_use(3 * 8 + 5, 8, 4, s) && !xpools::in_use(-1, 8, 4, s) && !xpools::in_use(5, 8, -1, s));
    CHECK(!xpools::in_use(4 * 8 + 5, 8, 4, {}));  // (no layer noted yet)
    // (the earlier layers of a recorded list: kept while that list is the one being recorded)
    xpools::ListLayers q;
    q.ended(-1, {}, 1);  // (no layer before the first)
    CHECK(q.v.empty());
    q.ended(2, std::vector<uint8_t>(8, 2), 1);
    q.ended(4, s, 1);
    CHECK(q.in_use(2 * 8 + 3, 8, 1) && q.in_use(4 * 8 + 5, 8, 1));
    CHECK(!q.in_use(4 * 8 + 3, 8, 1) && !q.in_use(3 * 8 + 5, 8, 1) && !q.in_use(-1, 8, 1));
    CHECK(!q.in_use(2 * 8 + 3, 8, 2));  // (another list failed: this one has run)
    q.ended(6, s, 2);  // (layer 6 ended in list 2: the layers that ended in list 1 are done)
    CHECK(q.v.size() == 1 && q.in_use(6 * 8 + 7, 8, 2) && !q.in_use(4 * 8 + 5, 8, 2));
  }
  fills_in_flight();
  printf(fails ? "%d FAILED\n" : "ALL OK\n", fails);
  return fails ? 1 : 0;
}
