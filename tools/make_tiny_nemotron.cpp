// A small Nemotron-H MoE (NVIDIA Nemotron 3 Nano, Nemotron-Labs Cascade 3; `nemotron_h_moe`) GGUF with the real layout
// and random weights, for checking tools/ref_forward against llama.cpp and the engine's path on every weight type
// without the 17-63 GB files (after tools/make_tiny_nemochonk.cpp; the random numbers, encoders and writer are
// tools/tiny_gguf.h).
//
// The keys and tensor names of the published Cascade 3 GGUFs, smaller sizes:
//  - 9 layers, one mixer each: Mamba-2 (M), experts (E) or attention (A): M E M E M A E M E;
//  - n_embd 672 and an expert FFN of 928: whole blocks of 32 but not of 256, as the real 2,688 and 1,856, so the
//    K-quants and most IQ types fit only ssm_out (its rows are ssm.inner_size). --wide: 768 and 1,024, every type fits;
//  - Mamba-2: 16 heads of 64, state 128, 8 groups, a conv of 4 with bias; attention: 8 q heads of 128 on 2 kv heads;
//  - experts: 16, 6 a token, a shared expert of twice the FFN;
//  - the types of the real IQ4_XS file by default (IQ4_NL, ssm_out IQ4_XS, output Q8_0), norms, router and conv F32.
// --mats-type T: every matrix and the experts of type T where the rows are whole blocks of it (the check of every type
//   the engine reads, CONTRIBUTING.md 3.2). --tensor-type SUBSTR=T: the matrices whose name holds SUBSTR.
// --scale S: every matrix drawn S times its default size.
// --experts-used N: of the 16, 6 without it. 16: every expert runs, so no rounding can change the choice, and a
//   difference from ref_forward is the arithmetic's alone.
// --mtp-block: one more block after the layers, an MTP (nextn) block with experts, which the engine does not run: the
//   file loads without it.
// --byte-vocab: tokens 0..255 are GPT-2's byte characters, so text encodes (serverz tests).
//
// usage: make_tiny_nemotron OUT.gguf [--seed N] [--wide] [--mats-type T] [--tensor-type SUBSTR=T] [--scale S]
//                           [--experts-used N] [--byte-vocab] [--mtp-block]
#include "tiny_gguf.h"  // (Rng, the encoders, MatTypes, Model: the GGUF writer)
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace tiny_gguf;

static const char LAYERS[] = "MEMEMAEME" "E";  // (the last: --mtp-block's)
static const int NL = (int)sizeof(LAYERS) - 2, NV = 512;
static const int MH = 16, MV = 64, MD = 128, MG = 8, MI = MH * MV;  // (Mamba-2: heads, channels a head, state, groups)
static const int H = 8, HK = 2, HD = 128;                          // (attention: q heads, kv heads, head size)
static const int NE = 16;                                          // (experts)
static int NU = 6;                                                 // (used a token)

int main(int argc, char** argv) {
  const char* const usage = "usage: make_tiny_nemotron OUT.gguf [--seed N] [--wide] [--mats-type T] "
                            "[--tensor-type SUBSTR=T] [--scale S] "
                            "[--experts-used N] [--byte-vocab] [--mtp-block]\n";
  if (argc < 2 || !strcmp(argv[1], "-h") || !strcmp(argv[1], "--help")) {
    LOG_ERR("%s", usage);
    return 2;
  }
  const std::string out = argv[1];
  uint64_t seed = 1;
  bool byte_vocab = false;
  int nb = NL;  // (blocks in the file: the layers, and --mtp-block's)
  int E = 672, FE = 928;
  double init = 1.0;
  MatTypes types;
  types.experts = true;
  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    std::string err;
    if (a == "--seed" && i + 1 < argc) seed = strtoull(argv[++i], nullptr, 10);
    else if (a == "--scale" && i + 1 < argc) init = std::max(0.01, atof(argv[++i]));
    else if (a == "--experts-used" && i + 1 < argc) NU = std::max(1, std::min(NE, atoi(argv[++i])));
    else if (a == "--byte-vocab") byte_vocab = true;
    else if (a == "--mtp-block") nb = NL + 1;
    else if (a == "--wide") E = 768, FE = 1024;
    else if (types.option(a, i + 1 < argc ? argv[i + 1] : nullptr, err)) {
      ++i;
      if (!err.empty()) {
        LOG_ERR("%s\n", err.c_str());
        return 2;
      }
    } else {
      LOG_ERR("make_tiny_nemotron: unknown option %s\n%s", a.c_str(), usage);
      return 2;
    }
  }
  try {
    Rng rng(seed);
    Model w;
    w.retype = [&](const std::string& n, uint32_t t, const std::vector<uint64_t>& s) { return types.type(n, t, s); };
    const std::string p = "nemotron_h_moe.";
    auto mat = [&](size_t n_out, int n_in, double scale = 1.0) {  // [n_out][n_in], outputs of about unit size
      F v(n_out * n_in);
      const double s = scale * init / std::sqrt((double)n_in);
      for (auto& x : v) x = (float)(rng.normal() * s);
      return v;
    };
    auto normw = [&](size_t n, double c = 1.0, double sd = 0.1) {
      F v(n);
      for (auto& x : v) x = (float)(c + sd * rng.normal());
      return v;
    };
    typedef std::vector<uint64_t> S;
    auto per = [&](char c, int64_t v) {  // (an array of one value a layer: v at the layers of kind c)
      std::vector<int64_t> a(nb);
      for (int il = 0; il < nb; ++il) a[il] = LAYERS[il] == c ? v : 0;
      return a;
    };
    w.str("general.architecture", "nemotron_h_moe");
    w.str("general.name", "Nemotron-H MoE tiny (random weights, inferzero test)");
    w.u32("general.alignment", 32);
    w.u32(p + "block_count", nb);
    if (nb > NL) w.u32(p + "nextn_predict_layers", nb - NL);
    w.u32(p + "context_length", 8192);
    w.u32(p + "embedding_length", E);
    w.arr(p + "feed_forward_length", 5, per('E', FE));
    w.u32(p + "attention.head_count", H);
    w.arr(p + "attention.head_count_kv", 5, per('A', HK));
    w.f32(p + "rope.freq_base", 10000.0);
    w.f32(p + "attention.layer_norm_rms_epsilon", 1e-5);
    w.f32(p + "attention.layer_norm_epsilon", 1e-5);
    w.u32(p + "attention.key_length", HD);
    w.u32(p + "attention.value_length", HD);
    w.u32(p + "expert_count", NE);
    w.u32(p + "expert_used_count", NU);
    w.u32(p + "expert_group_count", 1);
    w.u32(p + "expert_group_used_count", 1);
    w.u32(p + "expert_feed_forward_length", FE);
    w.u32(p + "expert_shared_feed_forward_length", 2 * FE);
    w.u32(p + "expert_shared_count", 1);
    w.b(p + "expert_weights_norm", true);
    w.f32(p + "expert_weights_scale", 2.5);
    w.u32(p + "ssm.conv_kernel", 4);
    w.u32(p + "ssm.state_size", MD);
    w.u32(p + "ssm.group_count", MG);
    w.u32(p + "ssm.inner_size", MI);
    w.u32(p + "ssm.time_step_rank", MH);
    w.u32(p + "rope.dimension_count", E / H);
    w.b(p + "rope.scaling.finetuned", false);
    w.u32(p + "vocab_size", NV);

    // (the real tokenizer's first special tokens, at the vocabulary's end here)
    const std::vector<std::string> specials = {"<unk>", "<s>", "</s>", "<|im_start|>", "<|im_end|>"};
    const int s0 = NV - (int)specials.size();
    std::vector<std::string> toks;
    std::vector<int64_t> ttype;
    vocab_tokens(NV, specials, byte_vocab, toks, ttype);
    w.str("tokenizer.ggml.model", "gpt2");
    w.str("tokenizer.ggml.pre", "tekken");
    w.arr("tokenizer.ggml.tokens", 8, toks);
    w.arr("tokenizer.ggml.token_type", 5, ttype);
    w.arr("tokenizer.ggml.merges", 8, std::vector<std::string>{});
    w.u32("tokenizer.ggml.unknown_token_id", s0);
    w.u32("tokenizer.ggml.bos_token_id", s0 + 1);
    w.u32("tokenizer.ggml.eos_token_id", s0 + 4);
    w.u32("tokenizer.ggml.padding_token_id", s0 + 4);
    w.b("tokenizer.ggml.add_bos_token", true);

    // (f32 / f16 / bf16: the experts too, as the published bf16 file has them)
    const bool flt = types.all == GGML_F32 || types.all == GGML_F16 || types.all == GGML_BF16;
    const uint32_t F32 = GGML_F32, NL4 = flt ? types.all : GGML_IQ4_NL, Q8 = flt ? types.all : GGML_Q8_0;
    const uint64_t uE = E, uV = NV, uFE = FE, uI = MI, C = MI + 2 * MG * MD, P = MI + C + MH;
    w.tensor("token_embd.weight", mat(NV, E, std::sqrt((double)E)), NL4, S{uV, uE});
    w.tensor("output_norm.weight", normw(E), F32, S{uE});
    w.tensor("output.weight", mat(NV, E, 3.0), Q8, S{uV, uE});
    for (int il = 0; il < nb; ++il) {
      const std::string b = "blk." + std::to_string(il) + ".";
      if (il >= NL) {
        w.tensor(b + "nextn.eh_proj.weight", mat(E, 2 * E), NL4, S{uE, 2 * uE});
        w.tensor(b + "nextn.enorm.weight", normw(E), F32, S{uE});
        w.tensor(b + "nextn.hnorm.weight", normw(E), F32, S{uE});
      }
      w.tensor(b + "attn_norm.weight", normw(E), F32, S{uE});
      if (LAYERS[il] == 'M') {
        w.tensor(b + "ssm_in.weight", mat(P, E), NL4, S{P, uE});
        w.tensor(b + "ssm_conv1d.weight", normw(C * 4, 0.3, 0.5), F32, S{C, 4});
        w.tensor(b + "ssm_conv1d.bias", normw(C, 0.0), F32, S{C});
        // (as trained: a from -1 to -16, softplus(dt bias) from 0.001 to 0.1)
        F a(MH), dt(MH);
        for (int h = 0; h < MH; ++h) {
          a[h] = (float)-std::pow(2.0, 4.0 * h / (MH - 1));
          dt[h] = (float)std::log(std::expm1(std::pow(10.0, -3.0 + 2.0 * ((h * 7) % MH) / (MH - 1))));
        }
        w.tensor(b + "ssm_a", a, F32, S{MH, 1});
        w.tensor(b + "ssm_d", normw(MH), F32, S{MH, 1});
        w.tensor(b + "ssm_dt.bias", dt, F32, S{MH});
        w.tensor(b + "ssm_norm.weight", normw(MI), F32, S{MG, MI / MG});
        w.tensor(b + "ssm_out.weight", mat(E, MI), flt ? types.all : GGML_IQ4_XS, S{uE, uI});
      } else if (LAYERS[il] == 'A') {
        w.tensor(b + "attn_q.weight", mat(H * HD, E), NL4, S{H * HD, uE});
        w.tensor(b + "attn_k.weight", mat(HK * HD, E), NL4, S{HK * HD, uE});
        w.tensor(b + "attn_v.weight", mat(HK * HD, E), NL4, S{HK * HD, uE});
        w.tensor(b + "attn_output.weight", mat(E, H * HD), NL4, S{uE, H * HD});
      } else {
        w.tensor(b + "ffn_gate_inp.weight", mat(NE, E), F32, S{NE, uE});
        w.tensor(b + "exp_probs_b.bias", normw(NE, 0.0), F32, S{NE});
        w.tensor(b + "ffn_up_exps.weight", mat((size_t)NE * FE, E), NL4, S{NE, uFE, uE});
        w.tensor(b + "ffn_down_exps.weight", mat((size_t)NE * E, FE), NL4, S{NE, uE, uFE});
        w.tensor(b + "ffn_up_shexp.weight", mat(2 * FE, E), NL4, S{2 * uFE, uE});
        w.tensor(b + "ffn_down_shexp.weight", mat(E, 2 * FE), NL4, S{uE, 2 * uFE});
      }
    }
    w.write(out);
    const bool mt = types.all != kNoType;
    printf("%s: layers %.*s%s, n_embd %d, %d experts of %d (%d a token), vocabulary %d%s%s\n", out.c_str(), NL,
           LAYERS, nb > NL ? " + an MTP block" : "", E, NE, FE, NU, NV, mt ? ", matrices " : "",
           mt ? ggml_type_name(types.all) : "");
  } catch (const std::exception& e) {
    LOG_ERR("make_tiny_nemotron: %s\n", e.what());
    return 1;
  }
  return 0;
}
