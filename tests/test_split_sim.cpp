// A model split over 2, 3 and 4 GPUs gives the logits of one GPU, for a one-mixer model (Nemotron-H MoE): what a tensor
// split divides and does not sum again shows here. (Found 2026-12-24: over 2 GPUs each held one of the 2 kv heads and
// the halves of the attention were never summed, KL up to 9.9; over 3 and 4 the heads do not divide and stay whole.)
// It makes a small random model (bin/make_tiny_nemotron, every expert used, so no rounding changes a choice), runs
// bin/runz on one GPU and split with ARC_TP_SIM=1 (every part on that GPU), and compares each row's probabilities.
// Needs a GPU, so it is not one of the unit tests. Run it after a change to zero/mgpu/ or to what a shard holds.
// Build: .\build.ps1 tests\test_split_sim.cpp tools\make_tiny_nemotron.cpp zero\runz.cpp
//        (Linux: ./build.sh test_split_sim make_tiny_nemotron runz)
// Run:   bin/test_split_sim EMPTY_FOLDER [RUNZ]     (from the repository; RUNZ: another build's; prints ALL OK)
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
static constexpr int kVocab = 512, kSteps = 24;  // (make_tiny_nemotron's vocabulary)
static constexpr double kMaxKl = 1e-4;

static void set_env(const char* name, const char* value) {
#ifdef _WIN32
  _putenv_s(name, value);
#else
  setenv(name, value, 1);
#endif
}
static std::string quoted(const fs::path& p) { return "\"" + p.string() + "\""; }
static int run(const std::string& command, const fs::path& log) {
  std::string line = command + " > " + quoted(log) + " 2>&1";
#ifdef _WIN32
  line = "\"" + line + "\"";  // (cmd.exe takes the outer pair off a line that starts with a quote)
#endif
  return std::system(line.c_str());
}
static std::vector<float> floats_of(const fs::path& p) {
  std::error_code ec;
  const auto bytes = fs::file_size(p, ec);
  std::vector<float> v(ec ? 0 : bytes / sizeof(float));
  std::ifstream(p, std::ios::binary).read((char*)v.data(), (std::streamsize)(v.size() * sizeof(float)));
  return v;
}
static std::vector<double> log_probs(const float* row) {
  const double top = *std::max_element(row, row + kVocab);
  double sum = 0.0;
  for (int i = 0; i < kVocab; ++i) sum += std::exp(row[i] - top);
  std::vector<double> lp(kVocab);
  for (int i = 0; i < kVocab; ++i) lp[i] = row[i] - top - std::log(sum);
  return lp;
}

int main(int argc, char** argv) {
  if (argc < 2) {
    printf("usage: test_split_sim EMPTY_FOLDER [RUNZ]\n");
    return 2;
  }
  const fs::path dir = fs::absolute(argv[1]);
  fs::create_directories(dir);
  if (!fs::is_empty(dir)) {
    printf("FAIL: %s is not empty\n", dir.string().c_str());
    return 1;
  }
#ifdef _WIN32
  const std::string exe = ".exe";
#else
  const std::string exe;
#endif
  const fs::path bin = fs::absolute("bin"), runz = argc > 2 ? fs::absolute(argv[2]) : bin / ("runz" + exe);
  const fs::path model = dir / "tiny.gguf";
  set_env("ARC_DATA_DIR", (dir / "data").string().c_str());
  set_env("ARC_TP_SIM", "1");
  set_env("ARC_FN_PRECISE", "1");
  if (run(quoted(bin / ("make_tiny_nemotron" + exe)) + " " + quoted(model) + " --mats-type q8_0 --experts-used 16",
          dir / "make.log")) {
    printf("FAIL: the model was not made (make.log)\n");
    return 1;
  }
  int fails = 0;
  std::vector<float> one;
  for (int gpus = 1; gpus <= 4; ++gpus) {
    const std::string name = "gpus" + std::to_string(gpus);
    const fs::path dump = dir / (name + ".bin");
    const int rc = run(quoted(runz) + " " + quoted(model) + " --tokens 116,240,200,212,200,156,176,396,212,496,216" +
                           " --ctx 512 --n " + std::to_string(kSteps) + " --dump-logits " + quoted(dump) +
                           (gpus > 1 ? " --gpus " + std::to_string(gpus) : std::string()),
                       dir / (name + ".log"));
    const std::vector<float> got = floats_of(dump);
    if (rc || got.size() < (size_t)kSteps * kVocab || (gpus > 1 && got.size() != one.size())) {
      printf("FAIL %d GPU(s): exit code %d, %zu logits (%s.log)\n", gpus, rc, got.size(), name.c_str());
      ++fails;
      if (gpus == 1) break;
      continue;
    }
    if (gpus == 1) {
      one = got;
      continue;
    }
    double worst = 0.0;
    int rows = 0;
    for (const int n = (int)(one.size() / kVocab); rows < n;) {
      const std::vector<double> p = log_probs(&one[(size_t)rows * kVocab]), q = log_probs(&got[(size_t)rows * kVocab]);
      double kl = 0.0;
      for (int i = 0; i < kVocab; ++i) kl += std::exp(p[i]) * (p[i] - q[i]);
      worst = std::max(worst, std::isfinite(kl) ? kl : 1e9);
      ++rows;
      // (another token written: the rows after it answer another text)
      if (std::max_element(p.begin(), p.end()) - p.begin() != std::max_element(q.begin(), q.end()) - q.begin()) break;
    }
    const bool ok = worst <= kMaxKl;
    printf("%s %d GPUs: KL to one GPU at most %.6f over %d rows\n", ok ? "ok  " : "FAIL", gpus, worst, rows);
    fails += !ok;
  }
  if (fails) printf("%d FAILED\n", fails);
  else printf("ALL OK\n");
  return fails ? 1 : 0;
}
