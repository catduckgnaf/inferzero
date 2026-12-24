// A small Gemma 4 (`gemma4`) GGUF with the real layout and random weights, for checking the engine's path on every
// shape and weight type of the family against tools/ref_forward without the real models (after
// tools/make_tiny_glimmer.cpp; the random numbers, encoders and writer are tools/tiny_gguf.h).
//
// The keys, tensor names and types of Google's QAT Q4_0 files, one --kind a branch of the family:
//  - dense (the 12B, 31B): 16 q heads over 8 kv heads in the sliding layers and over 1 in the global ones; the global
//    layers have no attn_v (V is the K projection);
//  - moe (the 26B-A4B): 16 q heads over 8 / 2 kv heads, no global attn_v, a dense FFN next to routed experts (gate and
//    up in one tensor), both widths not whole superblocks (576 and 448; the real 2,112 and 704), so their padding runs;
//  - ple (E2B / E4B): 8 q heads over 2 kv heads, per-layer embeddings, the last 3 layers on the KV of layers 1 and 2.
// Common to all: head size 256 sliding / 512 global as the real models' (the q head counts too, so the attention
// kernels are built with the same options); 6 layers, the sliding-window pattern 1 1 0 1 1 0 (the real one is
// 1 1 1 1 1 0), a window of 16 so that a prompt of ~40 tokens passes it; n_embd 256; RoPE on the first quarter of a
// global head's dims (rope_freqs 1, then 1e30); q / k norms as the real ones (1 and 0.125 / 0.0625); a logit softcap of
// 30; the head tied to the embeddings. Types: matrices Q4_0, embeddings Q6_K, per_layer_model_proj F16, the rest F32.
// The vocabulary (512): the real specials, the 256 byte tokens <0xXX> (any text encodes), then plain tokens.
//
// A KL test on --kind ple runs with ARC_G4_Q2MM=1, or checks only the KL: the one int8 pass that E2B / E4B take by
// default misses the 98 % same-top-token rule on random weights (the real E4B passes it), so the default mode is for
// bit-for-bit checks.
//
// --mats-type T, --tensor-type SUBSTR=T, --scale S: as make_tiny_glimmer's; the experts' matrices too.
//
// usage: make_tiny_gemma4 OUT.gguf [--kind dense|moe|ple] [--seed N] [--mats-type T] [--tensor-type SUBSTR=T]
//        [--scale S]
#include "tiny_gguf.h"  // (Rng, the encoders, MatTypes, Model: the GGUF writer)
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace tiny_gguf;

const int E = 256, NL = 6, HD = 512, HD_SWA = 256, SWA = 16, NV = 512, NPL = 256;
const int NE = 32, NE_USED = 8, FF_EXP = 448;
const std::vector<int64_t> SWA_PATTERN = {1, 1, 0, 1, 1, 0};
const char* USAGE = "usage: make_tiny_gemma4 OUT.gguf [--kind dense|moe|ple] [--seed N] [--mats-type T] "
                    "[--tensor-type SUBSTR=T] [--scale S]\n";

// what differs between the family's branches
struct Kind {
  int heads, kv_swa, kv_full, ff;
  bool full_v;    // the global layers have an attn_v
  int shared_kv;  // the last layers that read another layer's KV
  bool moe, ple;
};
bool kind_of(const std::string& s, Kind& k) {
  if (s == "dense") k = {16, 8, 1, 1024, false, 0, false, false};
  else if (s == "moe") k = {16, 8, 2, 576, false, 0, true, false};
  else if (s == "ple") k = {8, 2, 2, 1024, true, 3, false, true};
  else return false;
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2 || !strcmp(argv[1], "-h") || !strcmp(argv[1], "--help")) {
    LOG_ERR("%s", USAGE);
    return 2;
  }
  const std::string out = argv[1];
  std::string kind = "dense";
  Kind k;
  kind_of(kind, k);
  uint64_t seed = 1;
  double init = 1.0;
  MatTypes types;
  types.experts = true;
  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    std::string err;
    if (a == "--seed" && i + 1 < argc) seed = strtoull(argv[++i], nullptr, 10);
    else if (a == "--scale" && i + 1 < argc) init = std::max(0.01, atof(argv[++i]));
    else if (a == "--kind" && i + 1 < argc) {
      kind = argv[++i];
      if (!kind_of(kind, k)) err = "--kind: dense, moe or ple";
    } else if (!types.option(a, i + 1 < argc ? argv[i + 1] : nullptr, err)) err = "unknown option " + a;
    else ++i;
    if (!err.empty()) {
      LOG_ERR("make_tiny_gemma4: %s\n", err.c_str());
      return 2;
    }
  }
  try {
    Rng rng(seed);
    Model w;
    w.retype = [&](const std::string& n, uint32_t t, const std::vector<uint64_t>& s) { return types.type(n, t, s); };
    const std::string p = "gemma4.";
    auto randn = [&](size_t n, double sd) {
      F v(n);
      for (auto& x : v) x = (float)(rng.normal() * sd * init);
      return v;
    };
    auto mat = [&](int n_out, int n_in, double scale = 1.0) {  // [n_out][n_in], outputs of about unit size
      return randn((size_t)n_out * n_in, scale / std::sqrt((double)n_in));
    };
    auto normw = [&](size_t n, double c = 1.0, double sd = 0.1) {
      F v(n);
      for (auto& x : v) x = (float)(c + sd * rng.normal());
      return v;
    };
    typedef std::vector<uint64_t> S;

    w.str("general.architecture", "gemma4");
    w.str("general.name", "Gemma 4 tiny " + kind + " (random weights, inferzero test)");
    w.u32("general.alignment", 32);
    w.u32(p + "block_count", NL);
    w.u32(p + "context_length", 4096);
    w.u32(p + "embedding_length", E);
    w.u32(p + "feed_forward_length", k.ff);
    w.u32(p + "attention.head_count", k.heads);
    if (k.kv_swa == k.kv_full) {
      w.u32(p + "attention.head_count_kv", k.kv_swa);
    } else {
      std::vector<int64_t> kv;
      for (int64_t s : SWA_PATTERN) kv.push_back(s ? k.kv_swa : k.kv_full);
      w.arr(p + "attention.head_count_kv", 5, kv);
    }
    w.f32(p + "rope.freq_base", 1000000.0);
    w.f32(p + "rope.freq_base_swa", 10000.0);
    w.f32(p + "attention.layer_norm_rms_epsilon", 1e-6);
    if (k.moe) {
      w.u32(p + "expert_count", NE);
      w.u32(p + "expert_used_count", NE_USED);
      w.u32(p + "expert_feed_forward_length", FF_EXP);
    }
    w.u32(p + "attention.key_length", HD);
    w.u32(p + "attention.value_length", HD);
    w.f32(p + "final_logit_softcapping", 30.0);
    w.u32(p + "attention.sliding_window", SWA);
    w.u32(p + "attention.shared_kv_layers", k.shared_kv);
    w.u32(p + "embedding_length_per_layer_input", k.ple ? NPL : 0);
    w.arr(p + "attention.sliding_window_pattern", 7, SWA_PATTERN);
    w.u32(p + "attention.key_length_swa", HD_SWA);
    w.u32(p + "attention.value_length_swa", HD_SWA);
    w.u32(p + "rope.dimension_count", HD);
    w.u32(p + "rope.dimension_count_swa", HD_SWA);

    // (the real files' first ids: <pad> 0, <eos> 1, <bos> 2, <unk> 3, <mask> 4; token types 3 control, 6 byte, 1 plain)
    std::vector<std::string> toks = {"<pad>", "<eos>", "<bos>", "<unk>", "<mask>"};
    std::vector<int64_t> ttype(toks.size(), 3);
    for (int b = 0; b < 256; ++b) {
      char s[8];
      snprintf(s, sizeof s, "<0x%02X>", b);
      toks.push_back(s);
      ttype.push_back(6);
    }
    while ((int)toks.size() < NV) {
      toks.push_back("t" + std::to_string(toks.size()));
      ttype.push_back(1);
    }
    w.str("tokenizer.ggml.model", "gemma4");
    w.arr("tokenizer.ggml.tokens", 8, toks);
    w.arr("tokenizer.ggml.scores", 6, std::vector<double>(NV, -1000.0));
    w.arr("tokenizer.ggml.token_type", 5, ttype);
    w.arr("tokenizer.ggml.merges", 8, std::vector<std::string>{});
    w.u32("tokenizer.ggml.bos_token_id", 2);
    w.u32("tokenizer.ggml.eos_token_id", 1);
    w.u32("tokenizer.ggml.unknown_token_id", 3);
    w.u32("tokenizer.ggml.padding_token_id", 0);
    w.u32("tokenizer.ggml.mask_token_id", 4);
    w.b("tokenizer.ggml.add_space_prefix", false);
    w.b("tokenizer.ggml.add_bos_token", true);

    const uint32_t F32 = GGML_F32, F16 = GGML_F16, Q40 = GGML_Q4_0, Q6K = GGML_Q6_K;
    const uint64_t uE = E, uF = k.ff, uV = NV, uP = NPL, uN = NE, uX = FF_EXP;
    // (the head is the embeddings: with rows as large as a layer's output every position's top token was its own input
    //  token at a probability of 1, whatever the layers computed, and a KL would have passed a broken engine. So the
    //  rows are small, 0.3 a value after the engine's sqrt(n_embd), and the output norm brings the logits to ~3)
    w.tensor("token_embd.weight", mat(NV, E, 0.3), Q6K, S{uV, uE});
    w.tensor("output_norm.weight", normw(E, 10.0, 1.0), F32, S{uE});
    F freqs(HD / 2, 1e30f);
    std::fill(freqs.begin(), freqs.begin() + HD / 8, 1.0f);
    w.tensor("rope_freqs.weight", freqs, F32, S{HD / 2});
    if (k.ple) {
      const uint64_t uA = (uint64_t)NL * NPL;
      w.tensor("per_layer_token_embd.weight", randn((size_t)NV * NL * NPL, 1 / std::sqrt((double)NPL)), Q6K, S{uV, uA});
      w.tensor("per_layer_model_proj.weight", mat(NL * NPL, E), F16, S{uA, uE});
      w.tensor("per_layer_proj_norm.weight", normw(NPL), F32, S{uP});
    }
    for (int il = 0; il < NL; ++il) {
      const std::string b = "blk." + std::to_string(il) + ".";
      const bool swa = SWA_PATTERN[il] != 0, own_kv = il < NL - k.shared_kv;
      const int hd = swa ? HD_SWA : HD, nq = k.heads * hd, nk = (swa ? k.kv_swa : k.kv_full) * hd;
      const uint64_t uH = hd, uQ = nq, uK = nk;
      w.tensor(b + "attn_norm.weight", normw(E), F32, S{uE});
      w.tensor(b + "attn_q.weight", mat(nq, E), Q40, S{uQ, uE});
      w.tensor(b + "attn_q_norm.weight", F(hd, 1.0f), F32, S{uH});
      if (own_kv) {
        w.tensor(b + "attn_k.weight", mat(nk, E), Q40, S{uK, uE});
        w.tensor(b + "attn_k_norm.weight", F(hd, swa ? 0.125f : 0.0625f), F32, S{uH});
        if (swa || k.full_v) w.tensor(b + "attn_v.weight", mat(nk, E), Q40, S{uK, uE});
      }
      w.tensor(b + "attn_output.weight", mat(E, nq), Q40, S{uE, uQ});
      w.tensor(b + "post_attention_norm.weight", normw(E), F32, S{uE});
      w.tensor(b + "ffn_norm.weight", normw(E), F32, S{uE});
      w.tensor(b + "ffn_gate.weight", mat(k.ff, E), Q40, S{uF, uE});
      w.tensor(b + "ffn_up.weight", mat(k.ff, E), Q40, S{uF, uE});
      w.tensor(b + "ffn_down.weight", mat(E, k.ff), Q40, S{uE, uF});
      w.tensor(b + "post_ffw_norm.weight", normw(E), F32, S{uE});
      w.tensor(b + "layer_output_scale.weight", normw(1, 0.9, 0.05), F32, S{1});
      if (k.moe) {
        // (the router's input has values of 1 / sqrt(n_embd): logits of ~2, so no expert takes all the weight)
        w.tensor(b + "ffn_gate_inp.weight", randn((size_t)NE * E, 2.0), F32, S{uN, uE});
        w.tensor(b + "ffn_gate_inp.scale", normw(E), F32, S{uE});
        w.tensor(b + "ffn_gate_up_exps.weight", randn((size_t)NE * 2 * FF_EXP * E, 1 / std::sqrt((double)E)), Q40,
                 S{uN, 2 * uX, uE});
        w.tensor(b + "ffn_down_exps.weight", randn((size_t)NE * E * FF_EXP, 1 / std::sqrt((double)FF_EXP)), Q40,
                 S{uN, uE, uX});
        w.tensor(b + "ffn_down_exps.scale", normw(NE, 1.0, 0.01), F32, S{uN});
        w.tensor(b + "pre_ffw_norm_2.weight", normw(E), F32, S{uE});
        w.tensor(b + "post_ffw_norm_1.weight", normw(E), F32, S{uE});
        w.tensor(b + "post_ffw_norm_2.weight", normw(E), F32, S{uE});
      }
      if (k.ple) {
        w.tensor(b + "inp_gate.weight", mat(NPL, E), Q40, S{uP, uE});
        w.tensor(b + "proj.weight", mat(E, NPL), Q40, S{uE, uP});
        w.tensor(b + "post_norm.weight", normw(E), F32, S{uE});
      }
    }
    w.write(out);
    printf("%s: %s, %d layers, n_embd %d, %d q / %d and %d kv heads of %d and %d, FFN %d, vocabulary %d%s%s\n",
           out.c_str(), kind.c_str(), NL, E, k.heads, k.kv_swa, k.kv_full, HD_SWA, HD, k.ff, NV,
           types.all != kNoType ? ", matrices " : "", types.all != kNoType ? ggml_type_name(types.all) : "");
  } catch (const std::exception& e) {
    LOG_ERR("make_tiny_gemma4: %s\n", e.what());
    return 1;
  }
  return 0;
}
