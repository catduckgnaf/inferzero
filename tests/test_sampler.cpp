// CPU-only tests of the token sampler (tools/sampler.h): greedy and seeded sampling unchanged with the default
// parameters, the presence penalty in greedy decoding, logit_bias -100 as a ban, and sample_allowed (constrained
// output) choosing exactly as the implementation before it (kept below as OldSampler, the reference).
// Build: .\build.ps1 tests\test_sampler.cpp, run: .\bin\test_sampler.exe
#include "../tools/sampler.h"
#include <chrono>
#include <cstdio>
#include <set>

static int fails = 0;
static void expect(bool ok, const char* what) {
  printf("%s %s\n", ok ? "ok  " : "FAIL", what);
  if (!ok) ++fails;
}

// ---- the reference: class Sampler of tools/server.cpp before the change (commit 2112264), verbatim but its name
class OldSampler {
 public:
  explicit OldSampler(const SamplingParams& p) : p_(p), rng_(p.seed ? p.seed : std::random_device{}()) {}
  int sample(const std::vector<float>& raw, const std::vector<int>& recent) {
    const std::vector<float>& logits = adjusted(raw, recent);
    if (p_.temperature <= 0.0f) return (int)(std::max_element(logits.begin(), logits.end()) - logits.begin());
    const int V = (int)logits.size(), k = p_.top_k > 0 ? std::min<int>(p_.top_k, V) : 256;
    const float pp = p_.presence_penalty;
    std::vector<char> seen;
    if (pp != 0.0f) {
      seen.assign(V, 0);
      for (int t : recent)
        if (t >= 0 && t < V) seen[t] = 1;
    }
    std::vector<std::pair<float, int>> c;
    auto penalize = [&] {
      if (pp != 0.0f)
        for (auto& e : c)
          if (seen[e.second]) e.first -= pp;
    };
    // Only the top k (penalized) logits are drawn from. Candidates: tokens within 40 temperatures of the best logit
    // (widened by a negative penalty, a boost). Every other token ends below that threshold after its penalty, so
    // when at least k candidates stay at or above it, they contain the exact top k: the result is the same as
    // sorting the whole vocabulary, without building a pair for each of its ~262K entries per token.
    const float best = *std::max_element(logits.begin(), logits.end()), thr = best - 40.0f * p_.temperature;
    const float cut = thr - std::max(0.0f, -pp);
    for (int i = 0; i < V; ++i)
      if (logits[i] >= cut) c.push_back({logits[i], i});
    penalize();
    int above = 0;
    for (const auto& e : c) above += e.first >= thr;
    if (above < k) {  // not enough: the whole vocabulary
      c.clear();
      c.reserve(V);
      for (int i = 0; i < V; ++i) c.push_back({logits[i], i});
      penalize();
    }
    std::partial_sort(c.begin(), c.begin() + k, c.end(), [](auto& a, auto& b) { return a.first > b.first; });
    c.resize(k);
    const float mx = c[0].first;
    double z = 0;
    std::vector<double> pr(k);
    for (int i = 0; i < k; ++i) z += pr[i] = std::exp((c[i].first - mx) / p_.temperature);
    int n = k;
    double cum = 0;
    for (int i = 0; i < k; ++i) {
      pr[i] /= z;
      if (p_.min_p > 0 && pr[i] < p_.min_p * pr[0]) { n = std::max(1, i); break; }
      cum += pr[i];
      if (cum >= p_.top_p) { n = i + 1; break; }
    }
    double tot = 0;
    for (int i = 0; i < n; ++i) tot += pr[i];
    std::uniform_real_distribution<double> u(0.0, tot);
    double r = u(rng_);
    for (int i = 0; i < n; ++i) {
      r -= pr[i];
      if (r <= 0) return c[i].second;
    }
    return c[n - 1].second;
  }
  // A token the predicate allows (constrained output), drawn like sample() from the allowed ones: candidates are
  // tested from the most likely down until top_k (1 when greedy) are found. -1 when no token is allowed.
  int sample_allowed(const std::vector<float>& raw, const std::vector<int>& recent, const std::function<bool(int)>& ok) {
    const std::vector<float>& logits = adjusted(raw, recent);
    const int V = (int)logits.size();
    const int need = p_.temperature <= 0.0f ? 1 : (p_.top_k > 0 ? std::min(p_.top_k, V) : 40);
    std::vector<char> seen;
    if (p_.presence_penalty != 0.0f) {
      seen.assign(V, 0);
      for (int t : recent)
        if (t >= 0 && t < V) seen[t] = 1;
    }
    auto val = [&](int i) { return logits[i] - (seen.empty() || !seen[i] ? 0.0f : p_.presence_penalty); };
    std::vector<int> idx(V);
    for (int i = 0; i < V; ++i) idx[i] = i;
    const int head = std::min(V, 512);
    std::partial_sort(idx.begin(), idx.begin() + head, idx.end(), [&](int a, int b) { return val(a) > val(b); });
    std::vector<int> c;
    for (int r = 0; r < V && (int)c.size() < need; ++r) {
      if (r == head) std::sort(idx.begin() + head, idx.end(), [&](int a, int b) { return val(a) > val(b); });
      if (ok(idx[r])) c.push_back(idx[r]);
    }
    if (c.empty()) return -1;
    if (p_.temperature <= 0.0f || c.size() == 1) return c[0];
    const float mx = val(c[0]);
    std::vector<double> pr(c.size());
    double z = 0;
    for (size_t i = 0; i < c.size(); ++i) z += pr[i] = std::exp((val(c[i]) - mx) / p_.temperature);
    size_t n = c.size();
    double cum = 0;
    for (size_t i = 0; i < c.size(); ++i) {
      pr[i] /= z;
      if (p_.min_p > 0 && pr[i] < p_.min_p * pr[0]) { n = std::max<size_t>(1, i); break; }
      cum += pr[i];
      if (cum >= p_.top_p) { n = i + 1; break; }
    }
    double tot = 0;
    for (size_t i = 0; i < n; ++i) tot += pr[i];
    std::uniform_real_distribution<double> u(0.0, tot);
    double r = u(rng_);
    for (size_t i = 0; i < n; ++i) {
      r -= pr[i];
      if (r <= 0) return c[i];
    }
    return c[n - 1];
  }
  // The logits after the frequency / repeat penalties and the logit bias (the input itself when none is set; the
  // presence penalty is applied in sample() on the candidates only)
  const std::vector<float>& adjusted(const std::vector<float>& logits, const std::vector<int>& recent) {
    const bool fp = p_.frequency_penalty != 0.0f, rp = p_.repeat_penalty != 1.0f && p_.repeat_penalty > 0.0f &&
                                                       p_.repeat_last_n != 0;
    if (!fp && !rp && p_.logit_bias.empty()) return logits;
    adj_ = logits;
    const int V = (int)adj_.size();
    for (const auto& [t, b] : p_.logit_bias)
      if (t >= 0 && t < V) adj_[t] += b;
    if (fp) {
      std::unordered_map<int, int> cnt;
      for (int t : recent) ++cnt[t];
      for (const auto& [t, n] : cnt)
        if (t >= 0 && t < V) adj_[t] -= p_.frequency_penalty * (float)n;
    }
    if (rp) {
      const size_t n = p_.repeat_last_n < 0 ? recent.size() : std::min(recent.size(), (size_t)p_.repeat_last_n);
      std::unordered_set<int> seen(recent.end() - n, recent.end());
      for (int t : seen)
        if (t >= 0 && t < V) adj_[t] = adj_[t] > 0.0f ? adj_[t] / p_.repeat_penalty : adj_[t] * p_.repeat_penalty;
    }
    return adj_;
  }

 private:
  SamplingParams p_;
  std::mt19937_64 rng_;
  std::vector<float> adj_;
};

// ---- random inputs
// mode 0: continuous logits; 1: a few levels (many exact ties); 2: mostly one value with some higher ones
static std::vector<float> rand_logits(std::mt19937_64& g, int V, int mode) {
  std::normal_distribution<float> nd(0.0f, 3.0f);
  std::uniform_int_distribution<int> lv(0, 7), pick(0, 99);
  std::vector<float> l(V);
  for (int i = 0; i < V; ++i) {
    if (mode == 0) l[i] = nd(g);
    else if (mode == 1) l[i] = 0.5f * (float)lv(g);
    else l[i] = pick(g) < 3 ? 1.0f + 0.25f * (float)lv(g) : -2.0f;
  }
  return l;
}
static std::vector<int> rand_recent(std::mt19937_64& g, int V) {
  std::uniform_int_distribution<int> n(0, 80), t(0, V - 1);
  std::vector<int> r(n(g));
  for (auto& x : r) x = t(g);
  return r;
}
// random sampling parameters; penalties / bias only when asked (default: none of them)
static SamplingParams rand_params(std::mt19937_64& g, int V, bool penalties) {
  SamplingParams p;
  const float temps[] = {0.0f, 0.3f, 0.7f, 1.0f, 1.5f};
  const int ks[] = {1, 5, 20, 40, 0};
  const float tps[] = {0.8f, 0.95f, 1.0f};
  const float mps[] = {0.0f, 0.0f, 0.05f};
  p.temperature = temps[g() % 5];
  p.top_k = ks[g() % 5];
  if (p.top_k == 0 && V < 256) p.top_k = 20;  // (top_k 0 draws from 256: needs that many tokens)
  p.top_p = tps[g() % 3];
  p.min_p = mps[g() % 3];
  p.seed = g() | 1;
  if (penalties) {
    if (g() % 2) p.frequency_penalty = 0.3f;
    if (g() % 2) p.repeat_penalty = 1.1f, p.repeat_last_n = (g() % 2) ? -1 : 64;
    if (g() % 2) p.presence_penalty = (g() % 2) ? 0.7f : -0.4f;
    if (g() % 2) p.logit_bias.push_back({(int)(g() % V), 2.5f});
    if (g() % 2) p.logit_bias.push_back({(int)(g() % V), -7.0f});
  }
  return p;
}

int main() {
  std::mt19937_64 g(12345);
  // ---- greedy, default parameters: the argmax, as before
  {
    bool same = true;
    for (int c = 0; c < 300; ++c) {
      const int V = 2 + (int)(g() % 5000);
      const auto l = rand_logits(g, V, c % 3);
      const auto rec = rand_recent(g, V);
      SamplingParams p;
      p.temperature = 0.0f;
      Sampler s(p);
      OldSampler o(p);
      const int a = s.sample(l, rec), b = o.sample(l, rec);
      same = same && a == b && a == (int)(std::max_element(l.begin(), l.end()) - l.begin());
    }
    expect(same, "greedy, default parameters: the same argmax as before (300 cases)");
  }
  // ---- greedy with presence_penalty
  {
    std::vector<float> l(100, 0.0f);
    l[0] = 5.0f, l[1] = 4.9f, l[2] = 4.0f;
    SamplingParams p;
    p.temperature = 0.0f;
    p.presence_penalty = 0.5f;
    Sampler s(p);
    OldSampler o(p);
    expect(o.sample(l, {0, 0, 7}) == 0, "greedy + presence_penalty: the old sampler ignored it (reference)");
    expect(s.sample(l, {0, 0, 7}) == 1, "greedy + presence_penalty: a token already generated loses the argmax");
    // (both penalized once: 4.5 against 4.4; per occurrence, 0 would end at 3.5)
    expect(s.sample(l, {0, 0, 0, 1}) == 0, "greedy + presence_penalty: once per token, not per occurrence");
    expect(s.sample(l, {3}) == 0, "greedy + presence_penalty: other tokens unaffected");
    p.presence_penalty = 0.05f;
    Sampler s2(p);
    expect(s2.sample(l, {0}) == 0, "greedy + small presence_penalty: argmax kept");
    p.presence_penalty = -2.0f;  // (negative: a boost)
    Sampler s3(p);
    expect(s3.sample(l, {2}) == 2, "greedy + negative presence_penalty: a generated token is boosted");
    p.presence_penalty = 0.5f;
    Sampler s4(p);
    expect(s4.sample_allowed(l, {0}, [](int) { return true; }) == 1, "greedy sample_allowed + presence_penalty");
    // (exempt tokens: the server's line breaks in Qwen's reasoning)
    std::vector<uint8_t> ex(100, 0);
    ex[0] = 1;
    s4.set_presence_penalty(0.5f, &ex);
    expect(s4.sample(l, {0}) == 0, "greedy + presence_penalty: an exempt token keeps its logit");
    expect(s4.sample(l, {0, 1}) == 0, "greedy + presence_penalty: the others are still penalized");
    s4.set_presence_penalty(0.5f);
    expect(s4.sample(l, {0}) == 1, "greedy + presence_penalty: no exemption once it is cleared");
  }
  // ---- logit_bias -100: banned
  {
    const int V = 1000;
    std::vector<float> l = rand_logits(g, V, 0);
    l[3] = 1000.0f;  // (far above every other: subtracting 100 alone would keep it the argmax)
    SamplingParams p;
    p.temperature = 0.0f;
    p.logit_bias.push_back({3, -100.0f});
    {
      OldSampler o(p);
      expect(o.sample(l, {}) == 3, "logit_bias -100: the old sampler still chose it (reference)");
      Sampler s(p);
      expect(s.sample(l, {}) != 3, "logit_bias -100: never the greedy choice");
      expect(s.sample_allowed(l, {}, [](int t) { return t == 3 || t == 7; }) == 7, "logit_bias -100: greedy sample_allowed skips it");
      expect(s.sample_allowed(l, {}, [](int t) { return t == 3; }) == -1, "logit_bias -100: the only allowed token banned: -1");
    }
    p.logit_bias[0].second = -250.0f;
    p.presence_penalty = -5000.0f;  // (a boost: still banned)
    {
      Sampler s(p);
      expect(s.sample(l, {3}) != 3, "logit_bias -250 with a presence boost: still banned");
    }
    p.presence_penalty = 0.0f;
    p.logit_bias[0].second = -100.0f;
    p.temperature = 1.0f;
    p.top_k = 20;
    p.seed = 99;
    {
      Sampler s(p);
      bool never = true;
      for (int i = 0; i < 2000; ++i) {
        never = never && s.sample(l, {}) != 3;
        never = never && s.sample_allowed(l, {}, [](int t) { return t < 30; }) != 3;
      }
      expect(never, "logit_bias -100: never drawn when sampling (2000 draws)");
    }
    {  // (most of the vocabulary banned: banned tokens reach the top k, still never drawn)
      SamplingParams q;
      q.temperature = 1.5f;
      q.top_k = 20;
      q.top_p = 1.0f;
      q.seed = 7;
      for (int t = 0; t < 290; ++t) q.logit_bias.push_back({t, -100.0f});
      const auto l2 = rand_logits(g, 300, 0);
      Sampler s(q);
      bool never = true;
      for (int i = 0; i < 3000; ++i) never = never && s.sample(l2, {}) >= 290;
      expect(never, "logit_bias -100 on 290 of 300 tokens: only the 10 others drawn");
      q.temperature = 0.0f;
      Sampler s2(q);
      expect(s2.sample(l2, {}) >= 290, "logit_bias -100 on 290 of 300 tokens: greedy");
    }
    {  // +100: a large positive bias, as before
      SamplingParams q;
      q.temperature = 0.0f;
      q.logit_bias.push_back({5, 100.0f});
      Sampler s(q);
      OldSampler o(q);
      expect(s.sample(l, {}) == o.sample(l, {}), "logit_bias +100: as before");
      std::vector<float> l3(50, 0.0f);
      l3[9] = 50.0f;
      expect(s.sample(l3, {}) == 5, "logit_bias +100: chosen over a logit 50 higher");
    }
  }
  // ---- seeded sampling: as before (default parameters, then with penalties and non-banning biases)
  for (int pen = 0; pen < 2; ++pen) {
    int bad = 0, n = 0;
    for (int c = 0; c < 400; ++c) {
      const int V = c % 50 == 0 ? 248320 : 64 + (int)(g() % 6000);
      // (with penalties: continuous logits only; with the presence penalty, the order among exactly equal logits
      //  may differ from before, see tools/sampler.h)
      const auto l = rand_logits(g, V, pen ? 0 : c % 3);
      SamplingParams p = rand_params(g, V, pen == 1);
      if (p.temperature <= 0.0f) p.presence_penalty = 0.0f;  // (greedy + presence_penalty: changed on purpose, above)
      Sampler s(p);
      OldSampler o(p);
      std::vector<int> rec = rand_recent(g, V);
      for (int d = 0; d < 6; ++d, ++n) {  // (several draws: the random generators stay in step)
        const int a = s.sample(l, rec), b = o.sample(l, rec);
        bad += a != b;
        rec.push_back(a);
      }
    }
    char what[160];
    snprintf(what, sizeof what, "sample(): %s: the same tokens as before for the same seed (%d draws, %d differ)",
             pen ? "with penalties / bias" : "default parameters", n, bad);
    expect(bad == 0, what);
  }
  // ---- sample_allowed: the same token and the same predicate calls as before
  for (int pen = 0; pen < 2; ++pen) {
    int bad = 0, badcalls = 0, n = 0, wide = 0, tails = 0;
    for (int c = 0; c < 1500; ++c) {
      const int V = c % 100 == 0 ? 248320 : c % 7 == 0 ? 1 + (int)(g() % 600) : 64 + (int)(g() % 20000);
      const auto l = rand_logits(g, V, c % 3);
      SamplingParams p = rand_params(g, V, pen == 1);
      const int dens[] = {1000, 500, 50, 5, 1, 0};  // allowed per 1000 tokens
      const int den = dens[g() % 6];
      const uint64_t salt = g();
      auto allowed = [&](int t) { return (std::mt19937_64(salt ^ (uint64_t)t)() % 1000) < (uint64_t)den; };
      std::vector<int> calls_new, calls_old;
      Sampler s(p);
      OldSampler o(p);
      std::vector<int> rec = rand_recent(g, V);
      for (int d = 0; d < 3; ++d, ++n) {
        calls_new.clear();
        calls_old.clear();
        const int a = s.sample_allowed(l, rec, [&](int t) { calls_new.push_back(t); return allowed(t); });
        const int b = o.sample_allowed(l, rec, [&](int t) { calls_old.push_back(t); return allowed(t); });
        bad += a != b;
        // (a negligible tail is no longer tested: then the calls stop after the first 512, a prefix of the old ones)
        const bool cut = calls_new.size() < calls_old.size() && calls_new.size() <= 512 &&
                         std::equal(calls_new.begin(), calls_new.end(), calls_old.begin());
        badcalls += calls_new != calls_old && !cut;
        tails += cut;
        wide += calls_old.size() > 512;
        if (a >= 0) rec.push_back(a);
      }
    }
    char what[260];
    snprintf(what, sizeof what, "sample_allowed(): %s: the same tokens and predicate calls as before (%d draws, %d "
             "past the first 512, %d of them a negligible tail skipped; %d tokens, %d call sequences differ)",
             pen ? "with penalties / bias" : "default parameters", n, wide, tails, bad, badcalls);
    expect(bad == 0 && badcalls == 0, what);
  }
  // ---- sample_first (#145, 2026-12-10, llama.cpp's order): greedy, sample_allowed()'s token; drawn, an allowed token
  //      always, -1 exactly where sample_allowed() finds none; everything allowed, sample()'s token for the same seed
  //      with one predicate call (sampled; greedy is sample_allowed() itself). Its own generator: the tests after it
  //      see the inputs they saw before
  for (int pen = 0; pen < 2; ++pen) {
    std::mt19937_64 g1(20261210 + pen);
    int n = 0, greedy_bad = 0, not_allowed = 0, none_bad = 0, all_bad = 0, calls_bad = 0;
    for (int c = 0; c < 800; ++c) {
      const int V = c % 7 == 0 ? 1 + (int)(g1() % 600) : 64 + (int)(g1() % 20000);
      const auto l = rand_logits(g1, V, c % 3);
      SamplingParams p = rand_params(g1, V, pen == 1);
      const int dens[] = {1000, 500, 50, 5, 1, 0};
      const int den = dens[g1() % 6];
      const uint64_t salt = g1();
      auto allowed = [&](int t) { return (std::mt19937_64(salt ^ (uint64_t)t)() % 1000) < (uint64_t)den; };
      std::vector<int> rec = rand_recent(g1, V);
      Sampler a(p), b(p), s(p), f(p);
      for (int d = 0; d < 3; ++d, ++n) {
        const int x = a.sample_first(l, rec, allowed), y = b.sample_allowed(l, rec, allowed);
        if (p.temperature <= 0.0f) greedy_bad += x != y;
        not_allowed += x >= 0 && !allowed(x);
        none_bad += (x < 0) != (y < 0);
        int calls = 0;
        const int u = s.sample(l, rec), v = f.sample_first(l, rec, [&](int) { ++calls; return true; });
        bool ban = false;
        for (const auto& [bt, bv] : p.logit_bias) ban = ban || (bt == u && bv <= -100.0f);
        if (!ban && p.temperature > 0.0f) all_bad += u != v, calls_bad += calls != 1;
        if (x >= 0) rec.push_back(x);
      }
    }
    char what[260];
    snprintf(what, sizeof what, "sample_first(): %s: greedy as sample_allowed, allowed tokens only, sample()'s draw when "
             "all are allowed (%d draws; %d / %d / %d / %d / %d wrong)", pen ? "with penalties / bias" : "default parameters",
             n, greedy_bad, not_allowed, none_bad, all_bad, calls_bad);
    expect(greedy_bad == 0 && not_allowed == 0 && none_bad == 0 && all_bad == 0 && calls_bad == 0, what);
  }
  // ---- sample_sparse() (docs/design-step-waits.md step 5): from a row compacted as the GPU does (every token with
  //      raw >= max - delta, the touched tokens' raw logits), the same tokens and random draws as sample() on the
  //      full row, or false and nothing drawn (the caller then samples the full row). Ties (mode 1), a caller's
  //      override (set), NaN rows, and deltas below / at / above 40 T.
  for (int pen = 0; pen < 2; ++pen) {
    int n = 0, exact = 0, bad = 0, bad_first = 0, lazy = 0, cpu_exact = 0, bad_cpu = 0, bad_ref = 0, n_plain = 0, plain_exact = 0;
    for (int c = 0; c < 600; ++c) {
      const int V = 300 + (int)(g() % 5000);
      SamplingParams p = rand_params(g, V, pen != 0);
      if (pen && g() % 4 == 0) p.logit_bias.push_back({(int)(g() % V), -100.0f});
      Sampler full(p), sp(p), ff(p), fs(p), cs(p), fr(p);  // (ff / fs: sample_first on the full row / with the compacted one, #151;
      // cs: compact_row on the CPU, then sample_sparse; fr: sample_first as it was, sample() on the full row first)
      const uint64_t salt = 0x9e3779b97f4a7c15ull * (uint64_t)(c + 1) + (uint64_t)pen;  // (not from g: the tests after see their inputs)
      const int den = (int)(salt % 3) * 450 + 100;  // (100, 550 or 1000 of 1000 tokens allowed)
      auto allowed = [&](int t) { return (std::mt19937_64(salt ^ (uint64_t)t)() % 1000) < (uint64_t)den; };
      std::vector<int> rec = rand_recent(g, V);
      for (int step = 0; step < 4; ++step) {
        std::vector<float> l = rand_logits(g, V, (c + step) % 3);
        if (c % 50 == 7 && step == 2) l[g() % V] = NAN;
        const int over = (c % 5 == 3) ? (int)(g() % V) : -1;  // (the server's tool_choice none on one token)
        const float deltas[] = {0.0f, 40.0f * p.temperature, 40.0f * p.temperature + 3.0f, 5.0f, 1.0f, 2.5f};
        const float delta = deltas[g() % 6];
        Sampler::SparseRow s;
        s.V = V;
        // (masked, as the GPU's lg_max: R from the tokens the sampler leaves alone, the touched ones out of it, so a
        //  penalized or biased token at the top moves neither R nor the cut; every token >= the cut is still a
        //  candidate, touched or not. Else R over the whole row)
        const std::vector<int> tch = sp.touched(rec, V);
        const bool masked = (c + step) % 2 == 1;
        std::vector<uint8_t> in_p(V, 0);
        if (masked)
          for (int t : tch) in_p[t] = 1;
        float R = -INFINITY;
        bool nan = false;
        for (int i = 0; i < V; ++i) {
          nan = nan || std::isnan(l[i]);
          if (!in_p[i]) R = std::max(R, l[i]);
        }
        if (R == -INFINITY) R = l[0];  // (every token touched: any cut; the rules decide)
        s.cut = R - delta;
        s.complete = !nan;
        for (int i = 0; i < V; ++i)
          if (l[i] >= s.cut) s.cand.push_back({i, l[i]});
        for (int t : tch) s.extra.push_back({t, l[t]});
        if (over >= 0) { l[over] = -1e30f; s.set(over, -1e30f); }
        int a = -1;
        const int b = full.sample(l, rec);
        ++n;
        if (sp.sample_sparse(s, rec, a)) ++exact;
        else a = sp.sample(l, rec);
        bad += a != b;
        int reads = 0;
        const int x = ff.sample_first(l, rec, allowed);
        const int y = fs.sample_first(&s, [&]() -> const std::vector<float>& { ++reads; return l; }, rec, allowed);
        bad_first += x != y, lazy += reads == 0;
        {
          Sampler::SparseRow r;
          cs.compact_row(l, rec, r);
          int z = -1;
          const bool plain = (c + step) % 3 == 0 && p.temperature > 0.0f && !(c % 50 == 7 && step == 2);
          n_plain += plain;  // (no built-in ties, no NaN, sampled: the row decides nearly all; a chance tie in the top 257 not)
          if (cs.sample_sparse(r, rec, z)) ++cpu_exact, plain_exact += plain;
          else z = cs.sample(l, rec);
          bad_cpu += z != b;
          int w = p.temperature <= 0.0f ? fr.sample_allowed(l, rec, allowed) : fr.sample(l, rec);  // (greedy: as it was)
          bool banned = false;
          for (const auto& [bt, bb] : p.logit_bias) banned = banned || (bt == w && bb <= -100.0f);
          if (p.temperature > 0.0f && (w < 0 || banned || !allowed(w))) w = fr.sample_allowed(l, rec, allowed);
          bad_ref += w != x;
        }
        rec.push_back(b);
      }
    }
    char what[320];
    snprintf(what, sizeof what, "sample_sparse(): %s: the same tokens and draws as sample() (%d steps, %d from the "
             "compacted row, %d differ)", pen ? "with penalties / bias" : "default parameters", n, exact, bad);
    expect(bad == 0 && exact > n / 4, what);
    snprintf(what, sizeof what, "sample_first() with the compacted row (#151): %s: the full row's tokens (%d steps, %d "
             "without reading the full row, %d differ)", pen ? "with penalties / bias" : "default parameters", n, lazy, bad_first);
    expect(bad_first == 0 && lazy > 0, what);
    snprintf(what, sizeof what, "compact_row() (#151, the full row compacted on the CPU): %s: sample()'s tokens and draws "
             "(%d steps, %d from the CPU's row, %d of %d without ties / NaN / greedy; %d differ; sample_first against its old form: %d differ)",
             pen ? "with penalties / bias" : "default parameters", n, cpu_exact, plain_exact, n_plain, bad_cpu, bad_ref);
    expect(bad_cpu == 0 && bad_ref == 0 && n_plain > 0 && plain_exact >= n_plain - n_plain / 100, what);
  }
  // ---- compact_row()'s time on a real vocabulary (#151): the widest cut it takes (top k 0, i.e. 256, top p 1.0,
  //      T 1.5) and the default (top k 20, T 0.7), compact_row + sample_sparse (the full row when it can't) no slower
  //      than sample() itself; no top k: incomplete at once (sample() as before). Same tokens throughout
  {
    const int V = 248320, N = 60;
    std::mt19937_64 gr(11);
    std::normal_distribution<float> nd(0.0f, 2.5f);
    std::vector<std::vector<float>> rows(4, std::vector<float>(V));
    for (auto& r : rows) {
      for (auto& x : r) x = nd(gr);
      r[gr() % V] = 18.0f, r[gr() % V] = 16.0f;
    }
    struct Case { const char* name; int k; float top_p, T; };
    const Case cases[] = {{"top k 0, top p 1.0, T 1.5", 0, 1.0f, 1.5f}, {"top k 20, top p 0.95, T 0.7", 20, 0.95f, 0.7f}};
    for (const Case& cs : cases) {
      SamplingParams p;
      p.temperature = cs.T, p.top_k = cs.k, p.top_p = cs.top_p, p.has_seed = true, p.seed = 5;
      p.presence_penalty = 1.0f;
      std::vector<int> rec;
      for (int i = 0; i < 200; ++i) rec.push_back((int)(gr() % V));
      Sampler a(p), b(p);
      Sampler::SparseRow s;
      int bad = 0;
      double ta = 1e30, tb = 1e30;  // (the faster of three rounds each: less noise from the machine)
      for (int round = 0; round < 3; ++round) {
        double ra = 0, rb = 0;
        for (int it = 0; it < N; ++it) {
          const auto& r = rows[it % rows.size()];
          const auto t0 = std::chrono::steady_clock::now();
          const int x = a.sample(r, rec);
          const auto t1 = std::chrono::steady_clock::now();
          b.compact_row(r, rec, s);
          int y = -1;
          if (!b.sample_sparse(s, rec, y)) y = b.sample(r, rec);
          const auto t2 = std::chrono::steady_clock::now();
          ra += std::chrono::duration<double, std::milli>(t1 - t0).count();
          rb += std::chrono::duration<double, std::milli>(t2 - t1).count();
          bad += x != y;
        }
        ta = std::min(ta, ra / N), tb = std::min(tb, rb / N);
      }
      char what[240];
      snprintf(what, sizeof what, "compact_row() time, 248,320 logits, %s, presence 1.0: sample() %.2f ms, the CPU's "
               "row %.2f ms a token (%d differ)", cs.name, ta, tb, bad);
      expect(bad == 0 && tb <= ta, what);
    }
    SamplingParams p;
    p.temperature = 1.5f, p.top_k = -1;
    Sampler c(p);
    Sampler::SparseRow s;
    c.compact_row(rows[0], {}, s);
    expect(!s.complete && s.cand.empty(), "compact_row() without a top k: incomplete, nothing read (sample() as before)");
  }
  // ---- no top-k over a large vocabulary (#145): draw_wide() against draw()'s sort of every pair (the reference below,
  //      draw() as it was), the same tokens; rows with ties (mode 1) take draw() itself
  {
    auto ref = [](const std::vector<float>& l, const SamplingParams& p, std::mt19937_64& rng) {
      const float best = *std::max_element(l.begin(), l.end()), thr = best - 40.0f * p.temperature;
      std::vector<std::pair<float, int>> c;
      for (int i = 0; i < (int)l.size(); ++i)
        if (l[i] >= thr) c.push_back({l[i], i});
      const int k = (int)c.size();
      std::partial_sort(c.begin(), c.begin() + k, c.end(), [](auto& a, auto& b) { return a.first > b.first; });
      const float mx = c[0].first;
      double z = 0;
      std::vector<double> pr(k);
      for (int i = 0; i < k; ++i) z += pr[i] = std::exp((c[i].first - mx) / p.temperature);
      int n = k;
      double cum = 0;
      for (int i = 0; i < k; ++i) {
        pr[i] /= z;
        if (p.min_p > 0 && pr[i] < p.min_p * pr[0]) { n = std::max(1, i); break; }
        cum += pr[i];
        if (cum >= p.top_p) { n = i + 1; break; }
      }
      double tot = 0;
      for (int i = 0; i < n; ++i) tot += pr[i];
      std::uniform_real_distribution<double> u(0.0, tot);
      double r = u(rng);
      for (int i = 0; i < n; ++i) {
        r -= pr[i];
        if (r <= 0) return c[i].second;
      }
      return c[n - 1].second;
    };
    int n = 0, bad = 0, wide = 0;
    for (int row = 0; row < 120; ++row) {
      const int V = 4000 + (int)(g() % 60000);
      std::vector<float> l = rand_logits(g, V, row % 3 == 1 ? 1 : 0);
      if (row % 3 == 2)  // (a peaked row: a few tokens far above the rest, as a model's logits)
        for (int j = 0; j < 8; ++j) l[g() % V] += 12.0f + (float)(g() % 8);
      SamplingParams p;
      const float temps[] = {0.3f, 0.8f, 1.0f, 1.5f};
      const float tps[] = {0.9f, 0.95f, 1.0f};
      const float mps[] = {0.0f, 0.05f, 0.1f};
      p.temperature = temps[g() % 4];
      p.top_p = tps[g() % 3];
      p.min_p = mps[g() % 3];
      p.top_k = -1;
      p.seed = g() | 1;
      p.has_seed = true;
      Sampler s(p);
      std::mt19937_64 rr(p.seed);
      for (int step = 0; step < 6; ++step) {
        const int a = s.sample(l, {}), b = ref(l, p, rr);
        ++n;
        bad += a != b;
      }
      wide += s.wide_draws();
    }
    char what[200];
    snprintf(what, sizeof what, "no top-k, large rows: draw_wide() draws the same tokens as the full sort (%d draws, %d "
             "without the sort, %d differ)", n, wide, bad);
    expect(bad == 0 && wide > n / 2, what);
  }
  // ---- sample_allowed() with no top-k (#145): allowed_wide() against the loop over the sorted vocabulary (set_wide
  //      off), the same tokens; predicates that allow most tokens (a JSON string), a few, or only far-down ones
  {
    int n = 0, bad = 0, wide = 0;
    for (int row = 0; row < 150; ++row) {
      const int V = 600 + (int)(g() % 40000);
      std::vector<float> l = rand_logits(g, V, row % 3 == 1 ? 1 : 0);
      if (row % 3 == 2)
        for (int j = 0; j < 8; ++j) l[g() % V] += 12.0f + (float)(g() % 8);
      SamplingParams p;
      const float temps[] = {0.3f, 0.8f, 1.0f, 1.5f};
      const float tps[] = {0.9f, 0.95f, 1.0f};
      const float mps[] = {0.0f, 0.05f, 0.1f};
      p.temperature = temps[g() % 4];
      p.top_p = tps[g() % 3];
      p.min_p = mps[g() % 3];
      p.top_k = -1;
      p.seed = g() | 1;
      p.has_seed = true;
      if (row % 5 == 4) p.logit_bias.push_back({(int)(g() % V), -100.0f});
      const int kind = row % 4, mod = 2 + (int)(g() % 7);
      auto ok = [&](int t) {
        return kind == 0 ? t % 13 != 0 : kind == 1 ? t % mod == 0 : kind == 2 ? (t * 7919) % 1000 < 3 : true;
      };
      Sampler s(p), o(p);
      o.set_wide(false);
      const auto rec = rand_recent(g, V);
      for (int step = 0; step < 4; ++step) {
        const int a = s.sample_allowed(l, rec, ok), b = o.sample_allowed(l, rec, ok);
        ++n;
        bad += a != b;
      }
      wide += s.wide_draws();
    }
    char what[200];
    snprintf(what, sizeof what, "sample_allowed(), no top-k: allowed_wide() takes the same tokens as the sorted loop "
             "(%d draws, %d without the sort, %d differ)", n, wide, bad);
    expect(bad == 0 && wide > n / 3, what);
  }
  {  // a model's own ban (the GGUF's suppress_tokens, first in the list) holds against a request's bias for that token
    std::vector<float> l(300, 0.0f);
    l[3] = 9.0f, l[7] = 8.0f;
    bool never = true;
    for (float temp : {0.0f, 1.0f}) {
      SamplingParams p;
      p.temperature = temp;
      p.seed = 11;
      p.logit_bias = {{3, -100.0f}, {3, 100.0f}};
      Sampler s(p);
      for (int i = 0; i < 500; ++i) never = never && s.sample(l, {}) != 3;
    }
    expect(never, "logit_bias: a ban holds against a later +100 for the same token");
  }
  {  // NaN logits: never drawn while another token is left; a row of nothing else is an error, not a crash
    int bad = 0;
    for (int top_k : {-1, 1, 40, 0}) {
      SamplingParams p;
      p.temperature = 0.7f;
      p.top_k = top_k;
      p.seed = 5;
      std::vector<float> l(3000, std::numeric_limits<float>::quiet_NaN());
      for (int i : {7, 1500, 2999}) l[(size_t)i] = 1.0f + i * 1e-4f;
      Sampler s(p);
      for (int step = 0; step < 50; ++step) {
        const int t = s.sample(l, {});
        bad += t != 7 && t != 1500 && t != 2999;
      }
      std::fill(l.begin(), l.end(), std::numeric_limits<float>::quiet_NaN());
      try {
        s.sample(l, {});
        ++bad;
      } catch (const std::runtime_error&) {
      }
    }
    expect(bad == 0, "sample(): NaN logits are never drawn, a row of them alone is an error");
  }
  if (fails) {
    printf("%d FAILED\n", fails);
    return 1;
  }
  printf("ALL OK\n");
  return 0;
}
