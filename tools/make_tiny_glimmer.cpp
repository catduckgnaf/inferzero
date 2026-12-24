// A small Muse Glimmer 1.5 (`muse-glimmer`) GGUF with the real layout and random weights, for checking the engine's
// path on every weight type against tools/ref_forward without the 16 GB model (Glimmer's G-c, 2026-12-21; after
// tools/make_tiny_inkling2.cpp, whose random numbers, encoders and writer are tools/tiny_gguf.h).
//
// The keys and tensor names of unsloth/Muse-Glimmer-1.5-30B-GGUF's UD-IQ4_XS, smaller sizes, chosen so that a prompt
// of ~40 tokens reaches every case and the splits run on 2, 3 and 4 GPUs:
//  - 6 layers, the sliding-window pattern 1 1 0 1 1 0 (the real one starts 1 1 1 0 1 1): sliding layers with RoPE and
//    full layers without, a window of 16 so that a prompt passes it;
//  - head size 128 as the real model's, 8 query heads over 2 KV heads (GQA 4; the real 32 / 2): over 3 or 4 GPUs the
//    tensor split divides a kv-head's q-heads, 2 a GPU at least (256 q rows, its products' blocks);
//  - n_embd 256, FFN 1,024 (4 units of 256: the tensor split over 4), a vocabulary of 512 (the head's rows over 4
//    GPUs);
//  - the real file's types by default: q / k / v Q5_K, the output gate, attn_output, gate / up and the head Q4_K, down
//    IQ3_S, the embeddings IQ4_XS, norms F32; the real logit scale (0.196) and softcap (20).
// --mats-type T: every 2D matrix (the embeddings and the head too) of type T where its rows are whole blocks of it, the
//   rest of the default mix; the check of every type the engine reads (CONTRIBUTING.md 3.2).
// --tensor-type SUBSTR=T: the 2D matrices whose name holds SUBSTR of type T (after --mats-type; several, the last match
//   wins), e.g. attn_gate=q5_k: a mix's types one at a time.
// --scale S: every matrix drawn S times its default size.
// --byte-vocab: tokens 0..255 are GPT-2's byte characters, so text encodes (serverz tests).
//
// usage: make_tiny_glimmer OUT.gguf [--seed N] [--mats-type T] [--tensor-type SUBSTR=T] [--scale S] [--byte-vocab]
#include "tiny_gguf.h"  // (Rng, the encoders, Model: the GGUF writer)
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace tiny_gguf;

const int E = 256, NL = 6, H = 8, HKV = 2, D = 128, FF = 1024, SWA = 16, NV = 512;
const std::vector<int64_t> SWA_PATTERN = {1, 1, 0, 1, 1, 0};
double g_init = 1.0;                // (--scale S)
MatTypes g_types;                   // (--mats-type T, --tensor-type SUBSTR=T)

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2 || !strcmp(argv[1], "-h") || !strcmp(argv[1], "--help")) {
    LOG_ERR("usage: make_tiny_glimmer OUT.gguf [--seed N] [--mats-type T] [--tensor-type SUBSTR=T] [--scale S] "
            "[--byte-vocab]\n");
    return 2;
  }
  const std::string out = argv[1];
  uint64_t seed = 1;
  bool byte_vocab = false;
  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--seed" && i + 1 < argc) seed = strtoull(argv[++i], nullptr, 10);
    else if (a == "--scale" && i + 1 < argc) g_init = std::max(0.01, atof(argv[++i]));
    else if (a == "--byte-vocab") byte_vocab = true;
    else {
      std::string err;
      if (!g_types.option(a, i + 1 < argc ? argv[i + 1] : nullptr, err)) err = "unknown option " + a;
      else ++i;
      if (err.empty()) continue;
      LOG_ERR("make_tiny_glimmer: %s\n", err.c_str());
      return 2;
    }
  }
  try {
    Rng rng(seed);
    Model w;
    w.retype = [](const std::string& n, uint32_t t, const std::vector<uint64_t>& s) { return g_types.type(n, t, s); };
    const std::string p = "muse-glimmer.";
    auto mat = [&](int n_out, int n_in, double scale = 1.0) {  // [n_out][n_in], outputs of about unit size
      F v((size_t)n_out * n_in);
      const double s = scale * g_init / std::sqrt((double)n_in);
      for (auto& x : v) x = (float)(rng.normal() * s);
      return v;
    };
    auto normw = [&](size_t n, double c = 1.0, double sd = 0.1) {
      F v(n);
      for (auto& x : v) x = (float)(c + sd * rng.normal());
      return v;
    };
    typedef std::vector<uint64_t> S;

    w.str("general.architecture", "muse-glimmer");
    w.str("general.name", "Muse Glimmer tiny (random weights, inferzero test)");
    w.u32("general.alignment", 32);
    w.u32(p + "block_count", NL);
    w.u32(p + "context_length", 4096);
    w.u32(p + "embedding_length", E);
    w.u32(p + "feed_forward_length", FF);
    w.u32(p + "attention.head_count", H);
    w.u32(p + "attention.head_count_kv", HKV);
    w.f32(p + "rope.freq_base", 500000.0);
    w.f32(p + "attention.layer_norm_rms_epsilon", 1e-5);
    w.u32(p + "attention.key_length", D);
    w.u32(p + "attention.value_length", D);
    w.f32(p + "final_logit_softcapping", 20.0);
    w.f32(p + "logit_scale", 0.1961161345243454);
    w.u32(p + "attention.sliding_window", SWA);
    w.arr(p + "attention.sliding_window_pattern", 7, SWA_PATTERN);

    // the real file's specials and ids in their order (begin / end of text, <|eot|>, the chat format's markers and the
    // picture's), at the vocabulary's end
    const std::vector<std::string> specials = {"<|begin_of_text|>", "<|end_of_text|>", "<|eom|>", "<|eot|>",
                                               "<|finetune_right_pad|>", "<|start|>", "<|message|>", "<|patch|>",
                                               "<|video|>", "<|image_start|>", "<|image_end|>"};
    const int s0 = NV - (int)specials.size();
    std::vector<std::string> toks;
    std::vector<int64_t> ttype;
    vocab_tokens(NV, specials, byte_vocab, toks, ttype);
    w.str("tokenizer.ggml.model", "gpt2");
    w.str("tokenizer.ggml.pre", "inkling2");
    w.arr("tokenizer.ggml.tokens", 8, toks);
    w.arr("tokenizer.ggml.token_type", 5, ttype);
    w.arr("tokenizer.ggml.merges", 8, std::vector<std::string>{});
    w.u32("tokenizer.ggml.bos_token_id", s0);
    w.u32("tokenizer.ggml.eos_token_id", s0 + 1);
    w.u32("tokenizer.ggml.eot_token_id", s0 + 3);
    w.u32("tokenizer.ggml.padding_token_id", s0 + 4);
    w.b("tokenizer.ggml.add_bos_token", true);

    const uint32_t F32 = GGML_F32, Q4K = GGML_Q4_K, Q5K = GGML_Q5_K, IQ3S = GGML_IQ3_S, IQ4XS = GGML_IQ4_XS;
    const uint64_t uE = E, uQ = (uint64_t)H * D, uKV = (uint64_t)HKV * D, uF = FF, uV = NV;
    w.tensor("token_embd.weight", mat(NV, E, std::sqrt((double)E)), IQ4XS, S{uV, uE});
    w.tensor("output_norm.weight", normw(E), F32, S{uE});
    // (the head drawn larger: the logit scale of 0.196 brings its logits back to a few units before the softcap)
    w.tensor("output.weight", mat(NV, E, 10.0), Q4K, S{uV, uE});
    for (int il = 0; il < NL; ++il) {
      const std::string b = "blk." + std::to_string(il) + ".";
      w.tensor(b + "attn_norm.weight", normw(E), F32, S{uE});
      w.tensor(b + "attn_q.weight", mat(H * D, E), Q5K, S{uQ, uE});
      w.tensor(b + "attn_k.weight", mat(HKV * D, E), Q5K, S{uKV, uE});
      w.tensor(b + "attn_v.weight", mat(HKV * D, E), Q5K, S{uKV, uE});
      w.tensor(b + "attn_gate.weight", mat(H * D, E), Q4K, S{uQ, uE});
      w.tensor(b + "attn_q_norm.weight", normw(D), F32, S{(uint64_t)D});
      w.tensor(b + "attn_k_norm.weight", normw(D), F32, S{(uint64_t)D});
      w.tensor(b + "attn_output.weight", mat(E, H * D), Q4K, S{uE, uQ});
      w.tensor(b + "post_attention_norm.weight", normw(E), F32, S{uE});
      w.tensor(b + "ffn_norm.weight", normw(E), F32, S{uE});
      w.tensor(b + "ffn_gate.weight", mat(FF, E), Q4K, S{uF, uE});
      w.tensor(b + "ffn_up.weight", mat(FF, E), Q4K, S{uF, uE});
      w.tensor(b + "ffn_down.weight", mat(E, FF), IQ3S, S{uE, uF});
      w.tensor(b + "post_ffw_norm.weight", normw(E), F32, S{uE});
    }
    w.write(out);
    const bool mt = g_types.all != kNoType;
    printf("%s: %d layers, n_embd %d, %d q / %d kv heads of %d, FFN %d, vocabulary %d%s%s\n", out.c_str(), NL, E, H,
           HKV, D, FF, NV, mt ? ", matrices " : "", mt ? ggml_type_name(g_types.all) : "");
  } catch (const std::exception& e) {
    LOG_ERR("make_tiny_glimmer: %s\n", e.what());
    return 1;
  }
  return 0;
}
