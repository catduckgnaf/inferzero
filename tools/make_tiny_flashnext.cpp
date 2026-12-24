// A small Qwen3.8 Flash Next (`qwen4exp`) GGUF with the real layout and random weights, for checking the engine's path
// against tools/ref_forward without the real files (2026-12-24, for ARC_FN_QWEN4; after tools/make_tiny_glimmer.cpp).
//
// The widths are the real model's (docs/flash-next-spec.md), because the kernels are built from them:
//  - n_embd 2,560 in 4 residual streams, mixers of rank 320 in BF16;
//  - 24 q heads over 2 kv heads of 256 (12 a kv head, where Qwen4 has 8), DeltaNet with 16 k and 48 v heads;
//  - expert and shared FFN of 640, the down projections in IQ4_NL.
// Smaller: 4 layers (3 DeltaNet, 1 attention; the PLE block at layer 1), 16 experts of which 4 are used, a vocabulary
// of 512, a PLE table of 16 small heads, and an indexer that keeps the top 64 keys, so that a prompt past 64 tokens
// runs the sparse attention.
// --dense: the indexer keeps 2,048 keys, as the real one: full attention for a short prompt.
//
// usage: make_tiny_flashnext OUT.gguf [--seed N] [--mats-type T] [--tensor-type SUBSTR=T] [--dense] [--byte-vocab]
#include "tiny_gguf.h"  // (Rng, the encoders, Model: the GGUF writer)
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace tiny_gguf;

const int E = 2560, HC = 4, LR = 320, NL = 4, H = 24, HKV = 2, D = 256, NK = 16, NVH = 48, DS = 128;
const int NE = 16, NEU = 4, FF = 640, PHD = 160, NPH = 16, NV = 512;
MatTypes g_types;  // (--mats-type T, --tensor-type SUBSTR=T)

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2 || !strcmp(argv[1], "-h") || !strcmp(argv[1], "--help")) {
    LOG_ERR("usage: make_tiny_flashnext OUT.gguf [--seed N] [--mats-type T] [--tensor-type SUBSTR=T] [--dense] "
            "[--byte-vocab]\n");
    return 2;
  }
  const std::string out = argv[1];
  uint64_t seed = 1;
  bool byte_vocab = false;
  int topk = 64;
  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--seed" && i + 1 < argc) seed = strtoull(argv[++i], nullptr, 10);
    else if (a == "--dense") topk = 2048;
    else if (a == "--byte-vocab") byte_vocab = true;
    else {
      std::string err;
      if (!g_types.option(a, i + 1 < argc ? argv[i + 1] : nullptr, err)) err = "unknown option " + a;
      else ++i;
      if (err.empty()) continue;
      LOG_ERR("make_tiny_flashnext: %s\n", err.c_str());
      return 2;
    }
  }
  try {
    Rng rng(seed);
    Model w;
    w.retype = [](const std::string& n, uint32_t t, const std::vector<uint64_t>& s) { return g_types.type(n, t, s); };
    const std::string p = "qwen4exp.";
    auto mat = [&](size_t n_out, int n_in, double scale = 1.0) {  // [n_out][n_in], outputs of about unit size
      F v(n_out * n_in);
      const double s = scale / std::sqrt((double)n_in);
      for (auto& x : v) x = (float)(rng.normal() * s);
      return v;
    };
    auto normw = [&](size_t n, double c = 1.0, double sd = 0.1) {
      F v(n);
      for (auto& x : v) x = (float)(c + sd * rng.normal());
      return v;
    };
    typedef std::vector<uint64_t> S;
    const uint64_t uE = E, uHD = (uint64_t)HC * E, uLR = LR, uV = NV, uF = FF, uNE = NE, uDi = (uint64_t)NVH * DS;
    const uint64_t uC = 2ull * NK * DS + uDi, uQ = (uint64_t)H * D, uKV = (uint64_t)HKV * D;

    w.str("general.architecture", "qwen4exp");
    w.str("general.name", "Qwen3.8 Flash Next tiny (random weights, inferzero test)");
    w.u32("general.alignment", 32);
    w.u32(p + "block_count", NL);
    w.u32(p + "context_length", 4096);
    w.u32(p + "embedding_length", E);
    w.u32(p + "attention.head_count", H);
    w.u32(p + "attention.head_count_kv", HKV);
    w.u32(p + "attention.key_length", D);
    w.u32(p + "attention.value_length", D);
    w.f32(p + "attention.layer_norm_rms_epsilon", 1e-6);
    w.arr(p + "rope.dimension_sections", 5, std::vector<int64_t>{11, 11, 10, 0});
    w.u32(p + "rope.dimension_count", 64);
    w.f32(p + "rope.freq_base", 1e7);
    w.u32(p + "expert_count", NE);
    w.u32(p + "expert_used_count", NEU);
    w.u32(p + "expert_feed_forward_length", FF);
    w.u32(p + "expert_shared_feed_forward_length", FF);
    w.u32(p + "ssm.conv_kernel", 4);
    w.u32(p + "ssm.state_size", DS);
    w.u32(p + "ssm.group_count", NK);
    w.u32(p + "ssm.time_step_rank", NVH);
    w.u32(p + "ssm.inner_size", (int64_t)uDi);
    w.u32(p + "full_attention_interval", 4);
    w.u32(p + "hyper_connection.count", HC);
    w.u32(p + "hyper_connection.low_rank", LR);
    w.u32(p + "attention.indexer.head_count", 4);
    w.u32(p + "attention.indexer.key_length", 128);
    w.u32(p + "attention.indexer.top_k", topk);
    w.arr(p + "attention.compress_ratios", 5, std::vector<int64_t>{0, 0, 0, 4});
    // the PLE block: 2- and 3-grams hashed into 16 heads of the table, each of its own (prime) size
    const std::vector<int64_t> sizes = {101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179};
    std::vector<int64_t> offs;
    int64_t rows = 0;
    for (int64_t n : sizes) offs.push_back(rows), rows += n;
    w.arr(p + "ple.layers", 5, std::vector<int64_t>{1});
    w.u32(p + "ple.ngram_size", 3);
    w.u32(p + "ple.heads_per_ngram", NPH / 2);
    w.u32(p + "ple.conv_kernel", 4);
    w.u32(p + "ple.eos_token_id", NV - 1);
    w.u32(p + "embedding_length_per_layer_input", PHD);
    w.arr(p + "ple.layer_multipliers", 11, std::vector<int64_t>{23703573157769, 20109073645365, 8052911324071});
    w.arr(p + "ple.head_offsets", 11, offs);
    w.arr(p + "ple.head_vocab_sizes", 11, sizes);

    const std::vector<std::string> specials = {"<|im_start|>", "<|im_end|>", "<|endoftext|>"};
    std::vector<std::string> toks;
    std::vector<int64_t> ttype;
    vocab_tokens(NV, specials, byte_vocab, toks, ttype);
    w.str("tokenizer.ggml.model", "gpt2");
    w.str("tokenizer.ggml.pre", "qwen35");
    w.arr("tokenizer.ggml.tokens", 8, toks);
    w.arr("tokenizer.ggml.token_type", 5, ttype);
    w.arr("tokenizer.ggml.merges", 8, std::vector<std::string>{});
    w.u32("tokenizer.ggml.eos_token_id", NV - 2);
    w.u32("tokenizer.ggml.padding_token_id", NV - 1);
    w.b("tokenizer.ggml.add_bos_token", false);

    const uint32_t F32 = GGML_F32, F16 = GGML_F16, BF = GGML_BF16, Q80 = GGML_Q8_0, Q4K = GGML_Q4_K, Q5K = GGML_Q5_K;
    const uint32_t IQ4XS = GGML_IQ4_XS, IQ4NL = GGML_IQ4_NL;
    // a mixer: norm, down to the low rank, up to a gate a value; the blocks' ones also give each stream's weight
    auto mixer = [&](const std::string& n, bool inject) {
      w.tensor(n + "_norm.weight", normw(uHD), F32, S{uHD});
      w.tensor(n + "_down.weight", mat(LR, HC * E, HC), BF, S{uLR, uHD});
      w.tensor(n + "_up.weight", mat(uHD, LR), BF, S{uHD, uLR});
      if (inject) w.tensor(n + "_inject.weight", mat(HC, HC * E, HC), BF, S{(uint64_t)HC, uHD});
    };
    w.tensor("token_embd.weight", mat(NV, E, std::sqrt((double)E)), Q5K, S{uV, uE});
    mixer("output_hc", false);
    w.tensor("output.weight", mat(NV, E, 4.0), GGML_Q6_K, S{uV, uE});
    for (int il = 0; il < NL; ++il) {
      const std::string b = "blk." + std::to_string(il) + ".";
      mixer(b + "hc_attn", true);
      if (il == 1) {
        w.tensor(b + "ple_key.weight", mat(uHD, E), BF, S{uHD, uE});
        w.tensor(b + "ple_value.weight", mat(E, E), BF, S{uE, uE});
        for (const char* n : {"ple_norm_key", "ple_norm_query", "ple_norm_conv"})
          w.tensor(b + n + ".weight", normw(uHD), F32, S{uHD});
        w.tensor(b + "ple_conv1d.weight", mat(uHD, 4), F16, S{uHD, 4});
      }
      if (il % 4 != 3) {
        w.tensor(b + "attn_qkv.weight", mat(uC, E), Q5K, S{uC, uE});
        w.tensor(b + "attn_gate.weight", mat(uDi, E), Q5K, S{uDi, uE});
        w.tensor(b + "ssm_alpha.weight", mat(NVH, E), BF, S{(uint64_t)NVH, uE});
        w.tensor(b + "ssm_beta.weight", mat(NVH, E), BF, S{(uint64_t)NVH, uE});
        w.tensor(b + "ssm_dt.bias", normw(NVH, -2.0, 0.5), F32, S{(uint64_t)NVH});
        w.tensor(b + "ssm_a", normw(NVH, -1.0, 0.1), F32, S{(uint64_t)NVH});  // (below 0: the state decays)
        w.tensor(b + "ssm_conv1d.weight", mat(uC, 4), F32, S{uC, 4});
        w.tensor(b + "ssm_norm.weight", normw(DS), F32, S{(uint64_t)DS});
        w.tensor(b + "ssm_out.weight", mat(E, (int)uDi), Q80, S{uE, uDi});
      } else {
        w.tensor(b + "attn_q.weight", mat(2 * uQ, E), Q80, S{2 * uQ, uE});  // (q and the gate, head by head)
        w.tensor(b + "attn_k.weight", mat(uKV, E), Q80, S{uKV, uE});
        w.tensor(b + "attn_v.weight", mat(uKV, E), Q80, S{uKV, uE});
        w.tensor(b + "attn_q_norm.weight", normw(D), F32, S{(uint64_t)D});
        w.tensor(b + "attn_k_norm.weight", normw(D), F32, S{(uint64_t)D});
        w.tensor(b + "attn_output.weight", mat(E, (int)uQ), Q80, S{uE, uQ});
        w.tensor(b + "indexer.k_proj.weight", mat(128, E), BF, S{128, uE});
        w.tensor(b + "indexer.q_proj.weight", mat(512, E), BF, S{512, uE});
        w.tensor(b + "indexer.k_norm.weight", normw(128), F32, S{128});
        w.tensor(b + "indexer.q_norm.weight", normw(128), F32, S{128});
      }
      mixer(b + "hc_ffn", true);
      w.tensor(b + "ffn_gate_inp.weight", mat(NE, E, 2.0), BF, S{uNE, uE});
      w.tensor(b + "ffn_gate_inp_shexp.weight", mat(1, E), F32, S{uE});
      w.tensor(b + "ffn_gate_exps.weight", mat((size_t)NE * FF, E), IQ4XS, S{uNE, uF, uE});
      w.tensor(b + "ffn_up_exps.weight", mat((size_t)NE * FF, E), IQ4XS, S{uNE, uF, uE});
      w.tensor(b + "ffn_down_exps.weight", mat((size_t)NE * E, FF), IQ4NL, S{uNE, uE, uF});
      w.tensor(b + "ffn_gate_shexp.weight", mat(FF, E), Q4K, S{uF, uE});
      w.tensor(b + "ffn_up_shexp.weight", mat(FF, E), Q4K, S{uF, uE});
      w.tensor(b + "ffn_down_shexp.weight", mat(E, FF), IQ4NL, S{uE, uF});
    }
    w.tensor("per_layer_token_embd.weight", mat((size_t)rows, PHD, std::sqrt((double)PHD)), IQ4NL,
             S{(uint64_t)rows, (uint64_t)PHD});
    w.write(out);
    printf("%s: %d layers, n_embd %d in %d streams, %d q / %d kv heads of %d, %d experts (%d used), top %d keys\n",
           out.c_str(), NL, E, HC, H, HKV, D, NE, NEU, topk);
  } catch (const std::exception& e) {
    LOG_ERR("make_tiny_flashnext: %s\n", e.what());
    return 1;
  }
  return 0;
}
