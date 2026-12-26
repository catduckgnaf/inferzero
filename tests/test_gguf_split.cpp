// A model in two GGUF files whose fused matrix lies in the second part (Qwen4's attn_qkv_gate): part 2 has no
// architecture keys, so only part 1 may split it. CPU only, on files it writes itself.
#include "../src/gguf.h"
#include <cstdio>
#include <filesystem>
#include <fstream>

template <typename T> static void put(std::string& s, T v) { s.append((const char*)&v, sizeof v); }
static void put_str(std::string& s, const std::string& v) { put<uint64_t>(s, v.size()), s += v; }
static void kv_u32(std::string& s, const char* k, uint32_t v) { put_str(s, k), put<uint32_t>(s, 4), put(s, v); }

static void write_part(const std::string& path, int no, const std::string& tensor, uint64_t cols, uint64_t rows) {
  std::string s = "GGUF";
  put<uint32_t>(s, 3), put<uint64_t>(s, 1), put<uint64_t>(s, no ? 2 : 4);
  kv_u32(s, "split.no", no), kv_u32(s, "split.count", 2);
  if (!no) {
    put_str(s, "general.architecture"), put<uint32_t>(s, 8), put_str(s, "qwen4exp");
    kv_u32(s, "qwen4exp.ssm.inner_size", 2);
  }
  put_str(s, tensor), put<uint32_t>(s, 2), put(s, cols), put(s, rows), put<uint32_t>(s, 0), put<uint64_t>(s, 0);
  s.resize((s.size() + 31) / 32 * 32);
  for (uint64_t i = 0; i < cols * rows; ++i) put<float>(s, (float)i);
  std::ofstream(path, std::ios::binary) << s;
}

// (two tensors of 8 floats, the second `at` bytes after the first: 32 is right, less runs into the first one)
static bool overlap_refused(const std::string& path, uint64_t at) {
  std::string s = "GGUF";
  put<uint32_t>(s, 3), put<uint64_t>(s, 2), put<uint64_t>(s, 0);
  for (int i = 0; i < 2; ++i)
    put_str(s, i ? "b" : "a"), put<uint32_t>(s, 1), put<uint64_t>(s, 8), put<uint32_t>(s, 0), put<uint64_t>(s, i * at);
  s.resize((s.size() + 31) / 32 * 32 + 64);
  std::ofstream(path, std::ios::binary) << s;
  try {
    const GgufFile g(path);
  } catch (const std::exception& e) {
    return std::string(e.what()).find("a (type 0) runs into b") != std::string::npos;
  }
  return false;
}

int main() try {
  const auto dir = std::filesystem::temp_directory_path() / "inferzero-gguf-split";
  std::filesystem::create_directories(dir);
  const std::string a = (dir / "m-00001-of-00002.gguf").string(), b = (dir / "m-00002-of-00002.gguf").string();
  write_part(a, 0, "blk.0.attn_norm.weight", 8, 1);
  write_part(b, 1, "blk.0.attn_qkv_gate.weight", 8, 6);
  bool ok = false;
  {
    const GgufFile g(a);
    const GgufTensor &q = g.get("blk.0.attn_qkv.weight"), &t = g.get("blk.0.attn_gate.weight");
    ok = q.dims[1] == 4 && t.dims[1] == 2 && ((const float*)q.data)[0] == 0.0f && ((const float*)t.data)[0] == 32.0f;
  }
  const std::string c = (dir / "overlap.gguf").string();
  ok = ok && !overlap_refused(c, 32) && overlap_refused(c, 16) && overlap_refused(c, 0);
  std::filesystem::remove(c);
  std::filesystem::remove(a), std::filesystem::remove(b), std::filesystem::remove(dir);
  puts(ok ? "test_gguf_split: ALL OK" : "test_gguf_split: FAILED");
  return ok ? 0 : 1;
} catch (const std::exception& e) {
  printf("test_gguf_split: FAILED: %s\n", e.what());
  return 1;
}
