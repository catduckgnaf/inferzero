// Experts in ordinary RAM (ARC_XRAM_PLAIN, issue #131): what neither the GPU's expert cache nor the pinned RAM tier
// holds, where the free RAM does. Windows lets the GPUs map only so much RAM, counted once a GPU of a split model, so
// four B60s with 973 GiB free had a pinned tier 11.5 GiB a GPU short, and those experts came through the OS file cache
// each time. A record read from the expert file is copied here once and stays; the next read of it is a copy into the
// staging by several threads. No GPU call in this file: tests/test_plain_tier.cpp checks it without one.
#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <system_error>
#include <thread>
#include <vector>

class PlainTier {
 public:
  struct Copy { void* to; const void* from; size_t n; };
  // what the copies moved and how long they took (each call's own time: two callers at once count twice)
  struct Moved {
    std::atomic<uint64_t> bytes{0}, ns{0};
    double gb() const { return bytes / 1e9; }
    double ms() const { return ns / 1e6; }
    double rate() const { return ns ? (double)bytes / (double)ns : 0.0; }  // GB/s
  };

  // cap: bytes at most, taken in pieces as records come. threads: of a copy
  void init(size_t keys, uint64_t cap, int threads) {
    rec_.reset(new std::atomic<char*>[keys]);
    for (size_t i = 0; i < keys; ++i) rec_[i].store(nullptr, std::memory_order_relaxed);
    keys_ = keys, cap_ = cap, threads_ = std::max(1, threads);
  }
  bool on() const { return rec_ != nullptr; }
  // records are taken from here on, not before: the load's fill reads what the GPU's cache and the pinned tier hold,
  // which would leave no room for the others
  void open() { open_.store(true, std::memory_order_relaxed); }
  // the RAM it may still take
  uint64_t room() const {
    std::lock_guard<std::mutex> g(mu_);
    return cap_ - used_;
  }
  uint64_t bytes() const {
    std::lock_guard<std::mutex> g(mu_);
    return used_;
  }
  // the record of a key, or nullptr: not here (yet)
  const char* find(size_t key) const {
    if (key >= keys_) return nullptr;
    const char* p = rec_[key].load(std::memory_order_acquire);
    return p == kPending ? nullptr : p;
  }
  // room for a key's record, to be filled and published by the caller; nullptr: full, there, or another call has it
  char* take(size_t key, size_t n) {
    if (key >= keys_ || !open_.load(std::memory_order_relaxed)) return nullptr;
    std::lock_guard<std::mutex> g(mu_);
    if (rec_[key].load(std::memory_order_relaxed) || used_ + n > cap_) return nullptr;
    if (left_ < n) {
      const size_t piece = std::max(n, piece_bytes);
      std::unique_ptr<char[]> p(new (std::nothrow) char[piece]);
      if (!p) {  // (no more RAM: it stays as it is)
        cap_ = used_;
        return nullptr;
      }
      next_ = p.get(), left_ = piece;
      pieces_.push_back(std::move(p));
    }
    char* r = next_;
    next_ += n, left_ -= n, used_ += n;
    rec_[key].store(kPending, std::memory_order_relaxed);
    return r;
  }
  void publish(size_t key, char* p) { rec_[key].store(p, std::memory_order_release); }

  // the copies, cut in blocks that the threads take in turn; a thread the system refuses: fewer of them
  void copy(const std::vector<Copy>& c, Moved& m) const {
    if (c.empty()) return;
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<Copy> b;
    for (const Copy& x : c)
      for (size_t at = 0; at < x.n; at += kBlock)
        b.push_back({(char*)x.to + at, (const char*)x.from + at, std::min(kBlock, x.n - at)});
    for (const Copy& x : c) m.bytes += x.n;
    std::atomic<size_t> next{0};
    const auto work = [&] {
      for (size_t i; (i = next.fetch_add(1, std::memory_order_relaxed)) < b.size();) memcpy(b[i].to, b[i].from, b[i].n);
    };
    std::vector<std::thread> th;
    const size_t more = std::min(b.size(), (size_t)threads_);
    th.reserve(more);
    try {
      for (size_t i = 1; i < more; ++i) th.emplace_back(work);
    } catch (const std::system_error&) {
    }
    work();
    for (std::thread& t : th) t.join();
    const auto took = std::chrono::steady_clock::now() - t0;
    m.ns += (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(took).count();
  }

  std::atomic<uint64_t> hits{0};
  Moved out, in;  // (records taken from here; records read from the file and kept here)
  size_t piece_bytes = (size_t)1 << 30;

 private:
  static inline char* const kPending = (char*)1;
  static constexpr size_t kBlock = (size_t)4 << 20;
  std::unique_ptr<std::atomic<char*>[]> rec_;  // (key -> its record, kPending while it is copied, nullptr)
  std::vector<std::unique_ptr<char[]>> pieces_;
  size_t keys_ = 0, left_ = 0;
  char* next_ = nullptr;
  uint64_t cap_ = 0, used_ = 0;
  int threads_ = 1;
  std::atomic<bool> open_{false};
  mutable std::mutex mu_;
};
