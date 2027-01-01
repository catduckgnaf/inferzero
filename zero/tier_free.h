// inferzero: the free space of the RAM tier's pieces in complement mode (zero/expert_store.h, issue #133), host
// logic only (tests/test_tier_free.cpp, no GPU).
// Before 2026-12-08 a free record went on a list for its own size and only a demotion of that size took it again. In a
// file whose layers have records of two or more sizes (a K-quant mix), the records of one size could sit free while
// demotions of another found the tier full and evicted experts (StealthDrifter's B580, the 35B Q3_K_M: a 7.5 GiB tier
// over a 6.85 GiB complement full and evicting, ~0.69 GB of it allocated but not holding an expert). Here a free
// record is a range of its piece, merged with the free ranges beside it, and a record of any size is cut from the
// smallest free range that holds it; among equals the first by (piece, offset), the pieces numbered in the order they
// were made, never by address: the same choices every run, so the tier's contents follow the calls only (ARC_XCPU's
// choice of experts follows the tier). Ranges never merge across pieces (each is an allocation of its own). Records
// are multiples of 4 KB, so every cut stays 4 KB aligned.
#pragma once
#include <cstdint>
#include <iterator>
#include <map>
#include <set>
#include <tuple>

struct TierFree {
  // a piece [p, p + n) of the tier (none of it free yet: put() gives its free space)
  void add_piece(char* p, uint64_t n) { pieces_[p] = {p + n, made_++}; }
  // the piece that starts at p goes, its free ranges with it: its bytes (0: no such piece)
  uint64_t drop_piece(char* p) {
    const auto pc = pieces_.find(p);
    if (pc == pieces_.end()) return 0;
    char* const end = pc->second.first;
    for (auto it = by_addr_.lower_bound(p); it != by_addr_.end() && it->first < end; it = by_addr_.lower_bound(p)) {
      const uint64_t n = it->second;
      erase(it->first, n);
      bytes_ -= n;
    }
    pieces_.erase(pc);
    return (uint64_t)(end - p);
  }
  // the file's record sizes (2026-12-08, #133): with two or more, a cut leaves no sliver (below); with one, none of
  // this applies and every choice is the plain best fit of before
  void set_sizes(uint64_t smallest, uint64_t largest) { min_rec_ = smallest < largest ? smallest : 0; }
  // the smallest free range of at least n bytes whose rest is none or at least the smallest record (no sliver that
  // holds no record: the merged ranges of before left StealthDrifter's 7.5 GiB tier 0.39 GB free in 1,157 ranges, the
  // largest 1.38 MB, with records of 1.38 and 1.51 MB); none such: the smallest that holds n, as before. Its first n
  // bytes taken; nullptr: none holds n
  char* take(uint64_t n) {
    auto it = by_size_.lower_bound({n, 0, nullptr});
    if (it == by_size_.end()) return nullptr;
    if (min_rec_)
      for (auto j = it; j != by_size_.end(); ++j) {
        const uint64_t rest = std::get<0>(*j) - n;
        if (rest == 0 || rest >= min_rec_) { it = j; break; }
      }
    const uint64_t sz = std::get<0>(*it);
    char* p = std::get<2>(*it);
    erase(p, sz);
    if (sz > n) insert(p + n, sz - n);
    bytes_ -= n;
    return p;
  }
  // [p, p + n) free again (inside one piece), merged with the free ranges either side within that piece
  void put(char* p, uint64_t n) {
    bytes_ += n;
    const auto pc = piece(p);
    auto nx = by_addr_.find(p + n);
    if (nx != by_addr_.end() && p + n < pc.first) {
      const uint64_t m = nx->second;
      erase(p + n, m);
      n += m;
    }
    auto pv = by_addr_.lower_bound(p);
    if (pv != by_addr_.begin()) {
      --pv;
      if (pv->first + pv->second == p && pv->first >= pc.second) {
        char* q = pv->first;
        const uint64_t m = pv->second;
        erase(q, m);
        p = q, n += m;
      }
    }
    insert(p, n);
  }
  uint64_t piece_bytes(char* p) const {  // (of the piece that starts at p; 0: no such piece)
    const auto it = pieces_.find(p);
    return it == pieces_.end() ? 0 : (uint64_t)(it->second.first - p);
  }
  uint64_t bytes() const { return bytes_; }  // (free bytes in all)
  size_t ranges() const { return by_addr_.size(); }
  uint64_t largest() const { return by_size_.empty() ? 0 : std::get<0>(*std::prev(by_size_.end())); }
  uint64_t fits(uint64_t n) const {  // (records of n bytes the free space holds as it is cut now)
    uint64_t k = 0;
    for (auto it = by_size_.lower_bound({n, 0, nullptr}); it != by_size_.end(); ++it) k += std::get<0>(*it) / n;
    return k;
  }
  void clear() { by_addr_.clear(), by_size_.clear(), pieces_.clear(), bytes_ = 0, made_ = 0; }
  uint64_t min_rec_ = 0;  // (the smallest record where sizes differ; 0: one size)

 private:
  // (p's piece: its end and its start)
  std::pair<char*, char*> piece(char* p) const {
    auto it = pieces_.upper_bound(p);
    if (it == pieces_.begin()) return {nullptr, nullptr};
    --it;
    return {it->second.first, it->first};
  }
  uint64_t rank(char* p) const {  // (piece number, then offset in it)
    auto it = std::prev(pieces_.upper_bound(p));
    return (it->second.second << 40) | (uint64_t)(p - it->first);
  }
  void insert(char* p, uint64_t n) { by_addr_[p] = n, by_size_.insert({n, rank(p), p}); }
  void erase(char* p, uint64_t n) { by_addr_.erase(p), by_size_.erase({n, rank(p), p}); }
  std::map<char*, uint64_t> by_addr_;                          // (start -> bytes)
  std::set<std::tuple<uint64_t, uint64_t, char*>> by_size_;     // (bytes, rank, start): the best fit
  std::map<char*, std::pair<char*, uint64_t>> pieces_;         // (start -> its end, its number)
  uint64_t bytes_ = 0;
  uint64_t made_ = 0;  // (the pieces made so far: a number is never given twice)
};
