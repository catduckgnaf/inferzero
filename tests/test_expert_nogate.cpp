// The expert file of a model whose experts have no gate matrix (ffn_up_exps and ffn_down_exps only: NemoChonk,
// Nemotron-H), host only, on small GGUFs the test writes itself:
// - the file's layers are the blocks with experts and no others; a record is the up rows, then the down rows, in the
//   GPU raw form (a block with a gate in the same model: gate, up, down, as ever);
// - down_rows, a model kept at a padded width: zero rows after the file's down rows, and a file name of its own;
// - float experts written as Q8_0 records;
// - a second open takes the same file instead of writing it again, and so does the package made from it;
// - a split model whose second part (its experts) is replaced: the file is written again from the new part.
// Build: .\build.ps1 tests\test_expert_nogate.cpp      Linux: ./build.sh test_expert_nogate
// Run:   .\bin\test_expert_nogate.exe EMPTY_FOLDER     (its GGUFs and data folder go there; prints ALL OK)
#include "../tools/tiny_gguf.h"
#include "../zero/expert_store.h"
#include "../zero/gguf_pack.h"
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <vector>

using namespace tiny_gguf;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { printf("FAIL line %d (%s): %s\n", __LINE__, what.c_str(), #c); ++fails; } } while (0)

static constexpr int kLayers = 4, kExperts = 5, kWidth = 320;

// matrix t's rows of expert e as a record of type `ty` holds them, zeros up to `part` bytes
static std::vector<uint8_t> want_part(const GgufTensor& t, int e, uint32_t ty, uint64_t part) {
  const int K = (int)t.dims[0], rows = (int)t.dims[1], Kp = padded_k(K);
  const size_t sbb = gguf_sb_bytes(ty), bp = raw_padded_sb_bytes(ty), nsb = (size_t)rows * (Kp / 256);
  std::vector<uint8_t> out(nsb * bp), rowsb;
  const uint8_t* src = t.data + t.nbytes / t.dims[2] * e;
  if (ty != t.type) {
    std::vector<float> x((size_t)rows * Kp, 0.0f);
    for (int r = 0; r < rows; ++r) dequant_row(t.type, src + t.nbytes / t.dims[2] / rows * r, K, &x[(size_t)r * Kp]);
    rowsb = quantize_rows_q8_0(x.data(), rows, Kp);
    src = rowsb.data();
  } else if (K % 256) {
    rowsb.resize(nsb * sbb);
    pad_small_block_rows(ty, src, rows, K, rowsb.data());
    src = rowsb.data();
  }
  for (size_t s = 0; s < nsb; ++s) gpu_raw_sb(ty, src + s * sbb, out.data() + s * bp);
  if (out.size() > part) return {};
  out.resize(part, 0);
  return out;
}

// block 0 has no experts, block 2 a gate too, blocks 1 and 3 up and down alone
// (part 2 of a split model with split.no 1: the seed gives other weights of the same sizes)
static void write_model(const std::string& path, uint32_t type, int ff, bool part2 = false, int seed = 7) {
  Rng rng(seed);
  Model m;
  if (part2) m.u32("split.no", 1), m.u32("split.count", 2);
  m.str("general.architecture", "nogate");
  m.u32("nogate.block_count", kLayers);
  m.u32("nogate.expert_count", kExperts);
  auto put = [&](const std::string& name, int n, int k) {
    F x((size_t)kExperts * n * k);
    for (float& v : x) v = (float)rng.normal() * 0.05f;
    m.tensor(name, x, type, {(uint64_t)kExperts, (uint64_t)n, (uint64_t)k});
  };
  F norm(kWidth, 1.0f);
  for (int il = 0; il < kLayers; ++il) {
    const std::string p = "blk." + std::to_string(il) + ".";
    m.tensor(p + "ffn_norm.weight", norm, GGML_F32, {(uint64_t)kWidth});
    if (il == 0) continue;
    if (il == 2) put(p + "ffn_gate_exps.weight", ff, kWidth);
    put(p + "ffn_up_exps.weight", ff, kWidth);
    put(p + "ffn_down_exps.weight", kWidth, ff);
  }
  m.write(path);
}

// every record of the open store `st` against the model's own rows
static void check_records(const std::string& what, const GgufFile& f, const ExpertStore& st,
                          const std::vector<std::string>& pre, uint32_t down_rows) {
  std::ifstream in(st.path, std::ios::binary);
  for (int il = 0; il < kLayers; ++il) {
    const ExpertStore::LayerInfo& L = st.layers[il];
    CHECK((L.rec > 0) == !pre[il].empty());
    if (!L.rec) continue;
    const GgufTensor* gate = f.find(pre[il] + "ffn_gate_exps.weight");
    const GgufTensor *t[3] = {gate, &f.get(pre[il] + "ffn_up_exps.weight"), &f.get(pre[il] + "ffn_down_exps.weight")};
    CHECK((L.part[0] == 0) == !gate);
    CHECK(L.type[0] == L.type[1]);
    CHECK(L.rec % ExpertStore::kAlign == 0 && L.rec >= L.part[0] + L.part[1] + L.part[2]);
    const uint64_t row = (uint64_t)padded_k((int)t[2]->dims[0]) / 256 * raw_padded_sb_bytes(L.type[2]);
    CHECK(L.part[2] == row * std::max<uint64_t>(kWidth, down_rows));
    std::vector<uint8_t> rec(L.rec);
    for (int e = 0; e < kExperts; ++e) {
      in.seekg((std::streamoff)(L.off + e * L.rec));
      in.read((char*)rec.data(), (std::streamsize)rec.size());
      size_t at = 0;
      for (int i = 0; i < 3; ++i) {
        if (!t[i]) continue;
        const auto w = want_part(*t[i], e, L.type[i], L.part[i]);
        if (!in || w.empty() || memcmp(rec.data() + at, w.data(), w.size())) {
          printf("FAIL %s: layer %d expert %d matrix %d is not the model's rows\n", what.c_str(), il, e, i);
          ++fails;
        }
        at += L.part[i];
      }
    }
  }
}

int main(int argc, char** argv) {
  if (argc < 2) {
    printf("usage: test_expert_nogate EMPTY_FOLDER\n");
    return 2;
  }
  namespace fs = std::filesystem;
  const fs::path dir = fs::absolute(argv[1]);
  fs::create_directories(dir);
  if (!fs::is_empty(dir)) {
    printf("%s is not empty\n", dir.string().c_str());
    return 2;
  }
  // (the expert files and the package go to the data folder: the test's own, before anything asks for it)
#ifdef _WIN32
  _wputenv_s(L"ARC_DATA_DIR", (dir / "data").wstring().c_str());
#else
  setenv("ARC_DATA_DIR", (dir / "data").string().c_str(), 1);
#endif
  struct Case { const char* name; uint32_t type; int ff; bool q8; };
  // (ff 64: rows padded to whole superblocks; the K-quants need 256; the float ones as Q8_0 records)
  const Case cases[] = {{"q8_0", GGML_Q8_0, 64, false}, {"iq4_nl", GGML_IQ4_NL, 64, false},
                        {"q4_1", GGML_Q4_1, 64, false}, {"iq4_nl_256", GGML_IQ4_NL, 256, false},
                        {"bf16", GGML_BF16, 64, true}, {"f32", GGML_F32, 256, true}};
  for (const Case& c : cases) {
    const std::string gguf = (dir / (std::string(c.name) + ".gguf")).string();
    write_model(gguf, c.type, c.ff);
    GgufFile f(gguf);
    std::vector<std::string> pre(kLayers + 1);
    {
      const std::string what = c.name;
      for (int il = 0; il < kLayers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        CHECK(ExpertStore::has_experts(f, p) == (il > 0));
        CHECK(ExpertStore::no_gate(f, p) == (il == 1 || il == 3));
        if (il > 0) pre[il] = p;
      }
    }
    std::string first;
    for (uint32_t down : {0u, (uint32_t)kWidth + 32}) {
      const std::string what = std::string(c.name) + (down ? " padded down" : "");
      std::string path;
      for (int open = 0; open < 2; ++open) {
        ExpertStore st;
        st.float_to_q8 = c.q8;
        st.down_rows = down;
        st.open_or_build(f, gguf, pre, kExperts);
        CHECK(st.built == (open == 0));  // (the second open: the same file, not written again)
        CHECK(open == 0 || st.path == path);
        path = st.path;
        check_records(what, f, st, pre, down);
      }
      CHECK(path != first);
      if (!down) first = path;
    }
    if (c.q8) continue;  // (a package's float experts: only the models gguf_pack.h names)
    const std::string what = std::string(c.name) + " package";
    const zpack::Result r = zpack::make_package(gguf);
    GgufFile pk(r.gguf);
    ExpertStore st;
    st.open_or_build(pk, r.gguf, pre, kExperts);
    CHECK(!st.built && fs::equivalent(st.path, r.experts));
    check_records(what, f, st, pre, 0);
  }
  {
    const std::string what = "split";
    const std::string a = (dir / "s-00001-of-00002.gguf").string(), b = (dir / "s-00002-of-00002.gguf").string();
    {
      Model m;
      m.str("general.architecture", "nogate");
      m.u32("nogate.block_count", kLayers);
      m.u32("nogate.expert_count", kExperts);
      m.u32("split.no", 0), m.u32("split.count", 2);
      m.tensor("output_norm.weight", F(kWidth, 1.0f), GGML_F32, {(uint64_t)kWidth});
      m.write(a);
    }
    std::vector<std::string> pre(kLayers + 1);
    for (int il = 1; il < kLayers; ++il) pre[il] = "blk." + std::to_string(il) + ".";
    // (part 2 at each step: the first, the same again, other weights, the same again; the even steps write the file)
    for (int step = 0; step < 4; ++step) {
      if (step % 2 == 0) {
        write_model(b, GGML_Q8_0, 64, true, 7 + step);
        // (the file systems' clocks tick coarsely: the new part's time set past the expert file's by hand; a time after
        //  now, which the new expert file takes over, so step 3 does not write it again)
        if (step) fs::last_write_time(b, fs::file_time_type::clock::now() + std::chrono::seconds(2));
      }
      GgufFile f(a);
      ExpertStore st;
      st.open_or_build(f, a, pre, kExperts);
      CHECK(st.built == (step % 2 == 0));
      check_records(what, f, st, pre, 0);
    }
  }
  if (!fails) printf("ALL OK (%d models)\n", (int)(sizeof cases / sizeof cases[0]));
  return fails ? 1 : 0;
}
