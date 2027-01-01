#pragma once
// A few threads that stay, for the expert file's reads on Linux (ExpertStore::read_ssd, ARC_XREAD_THREADS): a read
// there returns when it is done, so one thread has one read in flight; Windows has sixteen from one thread.
//
// run(n, f) calls f(i, w) once for each i below n, on the caller (w = 0) and the pool's threads (w from 1), and
// returns when all have ended. Two callers may run at once: a thread helps the older call first. The first exception
// stops the calls not yet begun and is thrown in the caller, with no f still running.
#include <algorithm>
#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

class ReadPool {
 public:
  ReadPool() = default;
  ReadPool(const ReadPool&) = delete;
  ReadPool& operator=(const ReadPool&) = delete;
  ~ReadPool() {
    {
      std::lock_guard<std::mutex> g(mu_);
      stop_ = true;
    }
    work_.notify_all();
    for (std::thread& t : threads_) t.join();
  }
  // helpers: the threads beside the caller, started at the first call that has work for them
  void run(size_t n, int helpers, const std::function<void(size_t, int)>& f) {
    Call c{n, &f};
    std::unique_lock<std::mutex> g(mu_);
    if (n > 1 && helpers > 0) {
      try {
        while ((int)threads_.size() < helpers) {
          const int w = (int)threads_.size() + 1;
          threads_.emplace_back([this, w] { help(w); });
        }
      } catch (const std::system_error&) {  // (no more threads: with those there are)
      }
      calls_.push_back(&c);
      work_.notify_all();
    }
    take(c, 0, g);
    std::erase(calls_, &c);
    done_.wait(g, [&] { return c.in == 0; });
    if (c.err) std::rethrow_exception(c.err);
  }

 private:
  struct Call {
    size_t n;
    const std::function<void(size_t, int)>* f;
    size_t next = 0;
    int in = 0;  // (threads inside f)
    std::exception_ptr err;
  };
  void take(Call& c, int w, std::unique_lock<std::mutex>& g) {  // (g held, but not while f runs)
    while (c.next < c.n) {
      const size_t i = c.next++;
      ++c.in;
      g.unlock();
      std::exception_ptr e;
      try {
        (*c.f)(i, w);
      } catch (...) {
        e = std::current_exception();
      }
      g.lock();
      if (e) {
        c.next = c.n;
        if (!c.err) c.err = e;
      }
      if (--c.in == 0) done_.notify_all();
    }
  }
  void help(int w) {
    std::unique_lock<std::mutex> g(mu_);
    for (;;) {
      Call* c = nullptr;
      work_.wait(g, [&] {
        const auto it = std::find_if(calls_.begin(), calls_.end(), [](const Call* x) { return x->next < x->n; });
        c = it == calls_.end() ? nullptr : *it;
        return stop_ || c;
      });
      if (!c) return;
      take(*c, w, g);
    }
  }
  std::mutex mu_;
  std::condition_variable work_, done_;
  std::vector<Call*> calls_;
  std::vector<std::thread> threads_;
  bool stop_ = false;
};
