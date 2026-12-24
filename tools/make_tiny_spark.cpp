// A small Spark-X2.6 (`spark2_5`) GGUF with the real layout and random weights, for checking the engine's path on every
// weight type against tools/ref_forward without the real files (its random numbers, encoders and writer are
// tools/tiny_gguf.h).
//
// The keys and tensor names of the real GGUF, smaller sizes, chosen so that the splits run on 2, 3 and 4 GPUs:
//  - 4 layers, sliding, sliding, sliding, full, the window 64 keys (the real one 512): a prompt of a few hundred
//    tokens leaves the window, and its ring wraps with a small --chunk;
//  - 16 query heads over 4 KV heads of 256 dims, as the real model; q, k and v in one matrix, one gate value a head;
//  - RoPE over 64 dims at base 5,000,000 in the full layer, over all 256 at 10,000 in the sliding ones; eps 1e-6;
//  - n_embd 256, FFN 1,024 (4 units of 256: the tensor split over 4), the embeddings the output head;
//  - a vocabulary of 512, the real file's specials at its end (their real ids are 0 and 130,972 on), pre spark2_5.
// The matrices as the IQ4_XS file has them: attn_qkv Q5_K, the embeddings Q6_K, the others IQ4_XS; norms F32.
// --byte-vocab: the first 256 tokens are the bytes, so any text encodes (serverz tests). --mats-type T, --tensor-type
// SUBSTR=T, --scale S: as make_tiny_glimmer's.
//
// --dspark FILE: a tiny DSpark drafter for the model too, laid out as Spark-X2.6-4B-DSpark.gguf (arch dflash: 2 layers,
// a block of 7 with drafts from its first row, 3 target layers, a gate a head, fc_norm, the Markov matrices and the
// confidence head; BF16). Random weights: its drafts test the machinery, they are not good guesses.
//
// usage: make_tiny_spark OUT.gguf [--seed N] [--byte-vocab] [--mats-type T] [--tensor-type SUBSTR=T] [--scale S]
//                        [--dspark FILE]
#include "tiny_gguf.h"  // (Rng, the encoders, Model: the GGUF writer)
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace tiny_gguf;

const int E = 256, NL = 4, H = 16, HKV = 4, D = 256, FF = 1024, NV = 512, SWA = 64;
double g_init = 1.0;  // (--scale S)
MatTypes g_types;     // (--mats-type T, --tensor-type SUBSTR=T)

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2 || !strcmp(argv[1], "-h") || !strcmp(argv[1], "--help")) {
    LOG_ERR("usage: make_tiny_spark OUT.gguf [--seed N] [--byte-vocab] [--mats-type T] [--tensor-type SUBSTR=T] "
            "[--scale S] [--dspark FILE]\n");
    return 2;
  }
  const std::string out = argv[1];
  std::string dspark;
  uint64_t seed = 2604;
  bool byte_vocab = false;
  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--seed" && i + 1 < argc) seed = strtoull(argv[++i], nullptr, 10);
    else if (a == "--scale" && i + 1 < argc) g_init = std::max(0.01, atof(argv[++i]));
    else if (a == "--dspark" && i + 1 < argc) dspark = argv[++i];
    else if (a == "--byte-vocab") byte_vocab = true;
    else {
      std::string err;
      if (!g_types.option(a, i + 1 < argc ? argv[i + 1] : nullptr, err)) err = "unknown option " + a;
      else ++i;
      if (err.empty()) continue;
      LOG_ERR("make_tiny_spark: %s\n", err.c_str());
      return 2;
    }
  }
  try {
    Rng rng(seed);
    Model w;
    w.retype = [](const std::string& n, uint32_t t, const std::vector<uint64_t>& s) { return g_types.type(n, t, s); };
    const std::string p = "spark2_5.";
    auto mat = [&](int n_out, int n_in, double scale = 1.0) {  // [n_out][n_in], outputs of about unit size
      F v((size_t)n_out * n_in);
      const double s = scale * g_init / std::sqrt((double)n_in);
      for (auto& x : v) x = (float)(rng.normal() * s);
      return v;
    };
    auto normw = [&](size_t n) {
      F v(n);
      for (auto& x : v) x = (float)(1.0 + 0.1 * rng.normal());
      return v;
    };
    typedef std::vector<uint64_t> S;

    w.str("general.architecture", "spark2_5");
    w.str("general.name", "Spark-X2.6 tiny (random weights, inferzero test)");
    w.u32("general.alignment", 32);
    w.u32(p + "block_count", NL);
    w.u32(p + "context_length", 4096);
    w.u32(p + "embedding_length", E);
    w.u32(p + "feed_forward_length", FF);
    w.u32(p + "attention.head_count", H);
    w.u32(p + "attention.head_count_kv", HKV);
    w.u32(p + "attention.key_length", D);
    w.u32(p + "attention.value_length", D);
    w.f32(p + "attention.layer_norm_rms_epsilon", 1e-6);
    w.f32(p + "rope.freq_base", 5000000.0);
    w.u32(p + "rope.dimension_count", 64);
    w.f32(p + "rope.freq_base_swa", 10000.0);
    w.u32(p + "rope.dimension_count_swa", D);
    w.u32(p + "attention.sliding_window", SWA);
    w.arr(p + "attention.sliding_window_pattern", 5, std::vector<int64_t>{1, 1, 1, 0});
    w.f32("general.sampling.temp", 1.0);
    w.f32("general.sampling.top_p", 0.95);

    const std::string bar = "\xEF\xBD\x9C", sp = "\xE2\x96\x81";
    const std::vector<std::string> specials = {
        "<" + bar + "start" + sp + "of" + sp + "sentence" + bar + ">", "<" + bar + "end" + sp + "of" + sp + "sentence" +
        bar + ">", "<" + bar + sp + "pad" + sp + bar + ">", "<think>", "</think>", "<|System|>", "<|User|>", "<|Tool|>",
        "<|Bot|>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>", "<arg_key>", "</arg_key>",
        "<arg_value>", "</arg_value>"};
    const int s0 = NV - (int)specials.size();
    std::vector<std::string> toks;
    std::vector<int64_t> ttype;
    vocab_tokens(NV, specials, byte_vocab, toks, ttype);
    for (int i = s0 + 3; i < NV; ++i) ttype[i] = 4;  // (user-defined, as the file's: only the first three are control)
    w.str("tokenizer.ggml.model", "gpt2");
    w.str("tokenizer.ggml.pre", "spark2_5");
    w.arr("tokenizer.ggml.tokens", 8, toks);
    w.arr("tokenizer.ggml.token_type", 5, ttype);
    w.arr("tokenizer.ggml.merges", 8, std::vector<std::string>{});
    w.u32("tokenizer.ggml.bos_token_id", s0);
    w.u32("tokenizer.ggml.eos_token_id", s0 + 1);
    w.u32("tokenizer.ggml.padding_token_id", s0 + 2);
    w.b("tokenizer.ggml.add_bos_token", false);

    const uint32_t F32 = GGML_F32, Q5K = GGML_Q5_K, Q6K = GGML_Q6_K, IQ4XS = GGML_IQ4_XS;
    const uint64_t uE = E, uQ = (uint64_t)H * D, uQKV = (uint64_t)(H + 2 * HKV) * D, uF = FF, uV = NV;
    // (the table is the head too: rows of unit size, so the logits stay a few units wide)
    w.tensor("token_embd.weight", mat(NV, E, 2.0), Q6K, S{uV, uE});
    w.tensor("output_norm.weight", normw(E), F32, S{uE});
    for (int il = 0; il < NL; ++il) {
      const std::string b = "blk." + std::to_string(il) + ".";
      w.tensor(b + "attn_norm.weight", normw(E), F32, S{uE});
      w.tensor(b + "attn_qkv.weight", mat((H + 2 * HKV) * D, E), Q5K, S{uQKV, uE});
      w.tensor(b + "attn_gate.weight", mat(H, E), IQ4XS, S{(uint64_t)H, uE});
      w.tensor(b + "attn_output.weight", mat(E, H * D), IQ4XS, S{uE, uQ});
      w.tensor(b + "ffn_norm.weight", normw(E), F32, S{uE});
      w.tensor(b + "ffn_gate.weight", mat(FF, E), IQ4XS, S{uF, uE});
      w.tensor(b + "ffn_up.weight", mat(FF, E), IQ4XS, S{uF, uE});
      w.tensor(b + "ffn_down.weight", mat(E, FF), IQ4XS, S{uE, uF});
    }
    w.write(out);
    const bool mt = g_types.all != kNoType;
    printf("%s: %d layers (window %d), n_embd %d, %d q / %d kv heads of %d, FFN %d, vocabulary %d%s%s\n", out.c_str(),
           NL, SWA, E, H, HKV, D, FF, NV, mt ? ", matrices " : "", mt ? ggml_type_name(g_types.all) : "");
    if (!dspark.empty()) {
      const int DL = 2, DH = 16, DKV = 4, DF = 512, DR = 32, DB = 7;
      const std::vector<int64_t> taps = {1, 3, 4};  // (counted from the embeddings: the layers 0, 2 and 3)
      const uint64_t nt = taps.size(), uDQ = (uint64_t)DH * D, uDK = (uint64_t)DKV * D;
      const uint32_t BF = GGML_BF16;
      Model d;
      const std::string q = "dflash.";
      d.str("general.architecture", "dflash");
      d.str("general.name", "Spark-X2.6 tiny DSpark drafter (random weights, inferzero test)");
      d.u32("general.alignment", 32);
      d.u32(q + "block_count", DL);
      d.u32(q + "context_length", 4096);
      d.u32(q + "embedding_length", E);
      d.u32(q + "feed_forward_length", DF);
      d.u32(q + "attention.head_count", DH);
      d.u32(q + "attention.head_count_kv", DKV);
      d.u32(q + "attention.key_length", D);
      d.u32(q + "attention.value_length", D);
      d.f32(q + "rope.freq_base", 10000.0);
      d.u32(q + "rope.dimension_count", D);
      d.f32(q + "attention.layer_norm_rms_epsilon", 1e-6);
      d.u32(q + "vocab_size", NV);
      d.u32(q + "attention.sliding_window", SWA);
      d.arr(q + "attention.sliding_window_pattern", 5, std::vector<int64_t>{1, 1});
      d.u32(q + "block_size", DB);
      d.arr(q + "target_layers", 5, taps);
      d.b(q + "sample_from_anchor", true);
      d.b(q + "attention.causal", false);
      d.str(q + "hidden_activation", "gelu");
      d.u32("tokenizer.ggml.mask_token_id", s0 + 2);
      const uint64_t uR = DR, uDF = DF;
      F fn;
      for (uint64_t i = 0; i < nt; ++i) {
        const F n = normw(E);
        fn.insert(fn.end(), n.begin(), n.end());
      }
      d.tensor("fc.weight", mat(E, E * (int)nt), BF, S{uE, uE * nt});
      d.tensor("fc_norm.weight", fn, F32, S{nt, uE});
      d.tensor("enc.output_norm.weight", normw(E), F32, S{uE});
      d.tensor("output_norm.weight", normw(E), F32, S{uE});
      d.tensor("markov_w1.weight", mat(NV, DR, 2.0), BF, S{uV, uR});
      d.tensor("markov_w2.weight", mat(NV, DR, 2.0), BF, S{uV, uR});
      d.tensor("conf_proj.weight", mat(1, E + DR), BF, S{1, uE + uR});
      d.tensor("conf_proj.bias", F{0.5f}, F32, S{1});
      for (int il = 0; il < DL; ++il) {
        const std::string b = "blk." + std::to_string(il) + ".";
        d.tensor(b + "attn_norm.weight", normw(E), F32, S{uE});
        d.tensor(b + "attn_q.weight", mat(DH * D, E), BF, S{uDQ, uE});
        d.tensor(b + "attn_k.weight", mat(DKV * D, E), BF, S{uDK, uE});
        d.tensor(b + "attn_v.weight", mat(DKV * D, E), BF, S{uDK, uE});
        d.tensor(b + "attn_gate.weight", mat(DH, E), BF, S{(uint64_t)DH, uE});
        d.tensor(b + "attn_output.weight", mat(E, DH * D), BF, S{uE, uDQ});
        d.tensor(b + "ffn_norm.weight", normw(E), F32, S{uE});
        d.tensor(b + "ffn_gate.weight", mat(DF, E), BF, S{uDF, uE});
        d.tensor(b + "ffn_up.weight", mat(DF, E), BF, S{uDF, uE});
        d.tensor(b + "ffn_down.weight", mat(E, DF), BF, S{uE, uDF});
      }
      d.write(dspark);
      printf("%s: a DSpark drafter, %d layers, a block of %d, %zu target layers\n", dspark.c_str(), DL, DB,
             taps.size());
    }
  } catch (const std::exception& e) {
    LOG_ERR("make_tiny_spark: %s\n", e.what());
    return 1;
  }
  return 0;
}
