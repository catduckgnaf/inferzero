// A small NemoChonk (Mistral 5 Nano; `nemochonk`) GGUF with the real layout and random weights, for checking
// tools/ref_forward against llama.cpp and the engine's path on every weight type without the 27-58 GB files (after
// tools/make_tiny_glimmer.cpp; the random numbers, encoders and writer are tools/tiny_gguf.h).
//
// The keys and tensor names of unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF's UD-IQ2_XXS, smaller sizes, chosen so that
// a prompt of ~80 tokens reaches every case and the splits run on 2 and 4 GPUs:
//  - 8 layers: recurrent (R) or attention (A) with a dense FFN (-), experts (E) or none: R- RE AE R RE AE R R-;
//  - n_embd 512, three residual streams with the converter's diagonal mixes;
//  - recurrent: 4 heads of k 128 / v 64 (the real sizes, the real 24 heads), three updates a token, a conv of 4;
//  - attention: 4 q heads of 256 on one kv head, an indexer of 4 heads of 128 over the top 32 keys (--top-k N). Random
//    weights often score several keys exactly 0, and a cut between equal scores is anyone's choice: llama.cpp and
//    ref_forward then differ (ref_forward counts such queries); seeds 4 and 6 have none at 60 tokens, --top-k 16;
//  - experts: 16, 4 a token, in a latent space of 256, FFN 512, the bias added to the sigmoids; a shared expert;
//  - the real file's types by default (Q4_K to Q8_0, experts IQ2_XXS up / IQ1_S down), norms, router and conv F32.
// --mats-type T: every 2D matrix and the experts of type T where the rows are whole blocks of it (the check of every
//   type the engine reads, CONTRIBUTING.md 3.2); the router, the indexer's proj and the conv stay F32 as in the file.
// --tensor-type SUBSTR=T: the matrices whose name holds SUBSTR of type T (after --mats-type; the last match wins).
// --scale S: every matrix drawn S times its default size.
// --real-widths: the real file's widths (n_embd 3,072, FFN 12,288, 24 recurrent heads, 16 q heads, experts 768 x 4,096,
//   10 a token) with the layers above and 32 experts: buffer sizes, kernel limits and splits as with the real model.
// --byte-vocab: tokens 0..255 are GPT-2's byte characters, so text encodes (serverz tests).
// --drafter FILE: also the model's drafter, a file of its own as the real mtp-NemoChonk-*.gguf: one block after the
//   model's (attention with the indexer, experts, the nextn.* tensors), Q8_0 with its experts in MXFP4 (--mats-type /
//   --tensor-type as the model's). The model's file is the same with or without it.
//
// --mmproj FILE: also an image encoder of the real one's type (pixtral) and head size, 2 layers of 256, in F16; the
//   model's vocabulary then ends with [IMG] and [IMG_END] too.
//
// usage: make_tiny_nemochonk OUT.gguf [--seed N] [--mats-type T] [--tensor-type SUBSTR=T] [--top-k N] [--scale S]
//                            [--real-widths] [--byte-vocab] [--drafter FILE] [--mmproj FILE]
#include "tiny_gguf.h"  // (Rng, the encoders, Model: the GGUF writer)
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace tiny_gguf;

const int NL = 8, D = 256, IH = 4, ID = 128, NV = 512;
const int GK = 128, GV = 64, GR = 3;            // (recurrent: k, v, updates a token)
int E = 512, H = 4, FF = 1024, GH = 4;          // (GH: the recurrent layers' heads)
int NE = 16, NU = 4, DL = 256, FE = 512;        // (experts: their count, used, latent width, FFN)
void real_widths() {
  E = 3072, H = 16, FF = 12288, GH = 24;
  NE = 32, NU = 10, DL = 768, FE = 4096;
}
const char* const LAYERS[NL] = {"R-", "RE", "AE", "R", "RE", "AE", "R", "R-"};
double g_init = 1.0;                // (--scale S)
uint32_t g_mats_type = kNoType;     // (--mats-type T)
// (--tensor-type SUBSTR=T, in order, the last match wins)
std::vector<std::pair<std::string, uint32_t>> g_tensor_types;

// (--mats-type T: a matrix of type T where its rows are whole blocks of it; the norms stay F32)
uint32_t chonk_type(const std::string& name, uint32_t type, const std::vector<uint64_t>& shape) {
  if (type == GGML_F32 || shape.size() < 2) return type;
  auto fits = [&](uint32_t t) {
    int blk = 0, bytes = 0;
    ggml_block_info(t, blk, bytes);
    return blk > 0 && shape.back() % (uint64_t)blk == 0;
  };
  if (g_mats_type != kNoType && fits(g_mats_type)) type = g_mats_type;
  for (const auto& tt : g_tensor_types)
    if (name.find(tt.first) != std::string::npos && fits(tt.second)) type = tt.second;
  return type;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2 || !strcmp(argv[1], "-h") || !strcmp(argv[1], "--help")) {
    LOG_ERR("usage: make_tiny_nemochonk OUT.gguf [--seed N] [--mats-type T] [--tensor-type SUBSTR=T] "
            "[--top-k N] [--scale S] [--real-widths] [--byte-vocab] [--drafter FILE] [--mmproj FILE]\n");
    return 2;
  }
  const std::string out = argv[1];
  std::string drafter, mmproj;
  uint64_t seed = 1;
  bool byte_vocab = false;
  int topk = 32;
  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--seed" && i + 1 < argc) seed = strtoull(argv[++i], nullptr, 10);
    else if (a == "--scale" && i + 1 < argc) g_init = std::max(0.01, atof(argv[++i]));
    else if (a == "--real-widths") real_widths();
    else if (a == "--byte-vocab") byte_vocab = true;
    else if (a == "--drafter" && i + 1 < argc) drafter = argv[++i];
    else if (a == "--mmproj" && i + 1 < argc) mmproj = argv[++i];
    else if (a == "--top-k" && i + 1 < argc) topk = std::max(1, atoi(argv[++i]));
    else if (a == "--mats-type" && i + 1 < argc) {
      g_mats_type = type_by_name(argv[++i]);
      if (g_mats_type == kNoType) {
        LOG_ERR("--mats-type: a GGUF type name (q4_k, iq2_xxs, mxfp4, f16, ...)\n");
        return 2;
      }
    } else if (a == "--tensor-type" && i + 1 < argc) {
      const std::string v = argv[++i];
      const size_t eq = v.find('=');
      const uint32_t t = eq == std::string::npos ? kNoType : type_by_name(v.substr(eq + 1));
      if (t == kNoType || eq == 0) {
        LOG_ERR("--tensor-type: SUBSTR=T, T a GGUF type name\n");
        return 2;
      }
      g_tensor_types.push_back({v.substr(0, eq), t});
    } else {
      LOG_ERR("make_tiny_nemochonk: unknown option %s\n", a.c_str());
      return 2;
    }
  }
  try {
    Rng rng(seed);
    const std::string p = "nemochonk.";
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

    auto keys = [&](Model& w, bool mtp) {  // (mtp: the drafter's file, its block after the model's)
      w.retype = chonk_type;
      auto per = [&](char c, int64_t v) {  // (an array of one value a layer: v where the layer's letters hold c)
        std::vector<int64_t> a(NL + mtp);
        for (int il = 0; il < NL + mtp; ++il) a[il] = strchr(il < NL ? LAYERS[il] : "AE", c) ? v : 0;
        return a;
      };
      w.str("general.architecture", "nemochonk");
      w.str("general.name", "NemoChonk tiny (random weights, inferzero test)");
      w.u32("general.alignment", 32);
      w.u32(p + "block_count", NL + mtp);
      if (mtp) w.u32(p + "nextn_predict_layers", 1);
      w.u32(p + "context_length", 8192);
      w.u32(p + "embedding_length", E);
      w.arr(p + "feed_forward_length", 5, per('-', FF));
      w.u32(p + "attention.head_count", H);
      w.arr(p + "attention.head_count_kv", 5, per('A', 1));
      w.f32(p + "rope.freq_base", 10000.0);
      w.f32(p + "attention.layer_norm_rms_epsilon", 1e-5);
      w.f32(p + "attention.layer_norm_epsilon", 1e-6);
      w.u32(p + "attention.key_length", D);
      w.u32(p + "attention.value_length", D);
      w.u32(p + "attention.indexer.head_count", IH);
      w.u32(p + "attention.indexer.key_length", ID);
      w.u32(p + "attention.indexer.top_k", topk);
      w.u32(p + "expert_count", NE);
      w.u32(p + "expert_used_count", NU);
      w.u32(p + "expert_shared_count", 1);
      w.arr(p + "expert_feed_forward_length", 5, per('E', FE));
      w.f32(p + "expert_weights_scale", 3.16);
      w.b(p + "expert_weights_norm", true);
      w.u32(p + "expert_gating_func", 2);
      w.u32(p + "moe_latent_size", DL);
      w.str(p + "router_bias_space", "score");
      w.u32(p + "ssm.conv_kernel", 4);
      w.u32(p + "ssm.group_count", GH);
      w.u32(p + "ssm.state_size", GK);
      w.u32(p + "ssm.time_step_rank", GH);
      w.u32(p + "ssm.inner_size", GH * GV);
      w.u32(p + "hyper_connection.count", 3);
      w.u32(p + "vocab_size", NV);

      // (the real tokenizer's first special tokens, at the vocabulary's end here)
      std::vector<std::string> specials = {"<unk>", "<s>", "</s>", "[INST]", "[/INST]", "<pad>"};
      if (!mmproj.empty()) specials.insert(specials.end(), {"[IMG]", "[IMG_END]"});
      const int s0 = NV - (int)specials.size();
      std::vector<std::string> toks;
      std::vector<int64_t> ttype;
      vocab_tokens(NV, specials, byte_vocab, toks, ttype);
      w.str("tokenizer.ggml.model", "gpt2");
      w.str("tokenizer.ggml.pre", "tekken-num3");
      w.arr("tokenizer.ggml.tokens", 8, toks);
      w.arr("tokenizer.ggml.token_type", 5, ttype);
      w.arr("tokenizer.ggml.merges", 8, std::vector<std::string>{});
      w.u32("tokenizer.ggml.unknown_token_id", s0);
      w.u32("tokenizer.ggml.bos_token_id", s0 + 1);
      w.u32("tokenizer.ggml.eos_token_id", s0 + 2);
      w.u32("tokenizer.ggml.padding_token_id", s0 + 5);
      w.b("tokenizer.ggml.add_bos_token", true);
    };
    Model w;
    keys(w, false);

    const uint32_t F32 = GGML_F32, Q4K = GGML_Q4_K, Q5K = GGML_Q5_K, Q6K = GGML_Q6_K, Q8 = GGML_Q8_0;
    const uint64_t uE = E, uD = (uint64_t)H * D, uGK = GH * GK, uGV = GH * GV;
    const uint64_t uF = FF, uV = NV, uFE = FE, uDL = DL, uNE = NE, uGH = GH;
    // the streams, as the converter writes them: read sigmoid(x), write 2 sigmoid(x), mix diag(1 - f sigmoid(x))
    auto sig = [&](double c) { return (float)(c / (1.0 + std::exp(-rng.normal()))); };
    auto three = [&](double c) { return F{sig(c), sig(c), sig(c)}; };
    auto diag = [&] {
      F m(9, 0.0f);
      for (int j = 0; j < 3; ++j) m[j * 4] = 1.0f - sig(0.5);
      return m;
    };
    auto rw = [&](const std::string& n) {
      w.tensor(n + "_read.weight", three(1.0), F32, S{3});
      w.tensor(n + "_write.weight", three(2.0), F32, S{3});
      w.tensor(n + "_mix.weight", diag(), F32, S{3, 3});
    };
    // an attention layer's and an expert layer's matrices; q5: the model's Q5_K ones (the drafter's: Q8_0)
    auto attention = [&](Model& w, const std::string& b, uint32_t q5, uint32_t q6) {
      w.tensor(b + "attn_q.weight", mat(H * D, E), q5, S{uD, uE});
      w.tensor(b + "attn_k.weight", mat(D, E), Q8, S{D, uE});
      w.tensor(b + "attn_v.weight", mat(D, E), Q8, S{D, uE});
      w.tensor(b + "attn_output.weight", mat(E, H * D), q5, S{uE, uD});
      w.tensor(b + "indexer.q_norm.weight", normw(E), F32, S{uE});
      w.tensor(b + "indexer.q_norm.bias", normw(E, 0.0), F32, S{uE});
      w.tensor(b + "indexer.k_norm.weight", normw(ID), F32, S{ID});
      w.tensor(b + "indexer.k_norm.bias", normw(ID, 0.0), F32, S{ID});
      w.tensor(b + "indexer.attn_q_b.weight", mat(IH * ID, E), q6, S{IH * ID, uE});
      w.tensor(b + "indexer.attn_k.weight", mat(ID, E), Q8, S{ID, uE});
      w.tensor(b + "indexer.proj.weight", mat(IH, E), F32, S{IH, uE});
    };
    auto experts = [&](Model& w, const std::string& b, uint32_t up, uint32_t down, uint32_t q5) {
      w.tensor(b + "ffn_pre_exp_norm.weight", normw(E), F32, S{uE});
      w.tensor(b + "ffn_gate_inp.weight", mat(NE, E), F32, S{uNE, uE});
      w.tensor(b + "exp_probs_b.bias", normw(NE, 0.0), F32, S{uNE});
      w.tensor(b + "ffn_latent_down.weight", mat(DL, E), Q8, S{uDL, uE});
      w.tensor(b + "ffn_latent_up.weight", mat(E, DL), Q8, S{uE, uDL});
      w.tensor(b + "ffn_routed_norm.weight", normw(DL), F32, S{uDL});
      w.tensor(b + "ffn_up_exps.weight", mat(NE * FE, DL), up, S{uNE, uFE, uDL});
      w.tensor(b + "ffn_down_exps.weight", mat(NE * DL, FE), down, S{uNE, uDL, uFE});
      w.tensor(b + "ffn_up_shexp.weight", mat(FE, E), q5, S{uFE, uE});
      w.tensor(b + "ffn_down_shexp.weight", mat(E, FE), q5, S{uE, uFE});
    };
    w.tensor("token_embd.weight", mat(NV, E, std::sqrt((double)E)), Q4K, S{uV, uE});
    w.tensor("output_norm.weight", normw(E), F32, S{uE});
    w.tensor("hc_head_read.weight", three(1.0), F32, S{3});
    w.tensor("output.weight", mat(NV, E, 3.0), Q5K, S{uV, uE});
    for (int il = 0; il < NL; ++il) {
      const std::string b = "blk." + std::to_string(il) + ".", kind = LAYERS[il];
      w.tensor(b + "attn_norm.weight", normw(E), F32, S{uE});
      rw(b + "hc_attn");
      if (kind[0] == 'R') {
        const int C = GH * (GK + GR * (GK + GV));
        w.tensor(b + "attn_q.weight", mat(GH * GK, E), Q5K, S{uGK, uE});
        w.tensor(b + "attn_k.weight", mat(GH * GK * GR, E), Q4K, S{uGK * GR, uE});
        w.tensor(b + "attn_v.weight", mat(GH * GV * GR, E), Q5K, S{uGV * GR, uE});
        w.tensor(b + "attn_output.weight", mat(E, GH * GV), Q6K, S{uE, uGV});
        w.tensor(b + "attn_gate.weight", mat(GH * GV, E), Q6K, S{uGV, uE});
        w.tensor(b + "ssm_conv1d.weight", normw((size_t)C * 4, 0.3, 0.5), F32, S{(uint64_t)C, 4});
        w.tensor(b + "ssm_alpha.weight", mat(GH, E), Q8, S{uGH, uE});
        w.tensor(b + "ssm_beta.weight", mat(GH * GR, E), Q8, S{uGH * GR, uE});
        w.tensor(b + "ssm_a.weight", normw(GH, -0.5), F32, S{uGH});
        w.tensor(b + "ssm_dt.bias", normw(GH, -2.0, 0.5), F32, S{uGH});
        w.tensor(b + "ssm_norm.weight", normw(GH * GV), F32, S{uGV});
      } else {
        attention(w, b, Q5K, Q6K);
      }
      if (kind.size() < 2) continue;
      w.tensor(b + "ffn_norm.weight", normw(E), F32, S{uE});
      rw(b + "hc_ffn");
      if (kind[1] == '-') {
        w.tensor(b + "ffn_up.weight", mat(FF, E), GGML_IQ4_XS, S{uF, uE});
        w.tensor(b + "ffn_down.weight", mat(E, FF), Q4K, S{uE, uF});
        continue;
      }
      w.tensor(b + "hc_moe_read.weight", three(1.0), F32, S{3});
      experts(w, b, GGML_IQ2_XXS, GGML_IQ1_S, Q5K);
    }
    w.write(out);
    if (!drafter.empty()) {
      Model d;
      keys(d, true);
      const std::string b = "blk." + std::to_string(NL) + ".";
      d.tensor(b + "attn_norm.weight", normw(E), F32, S{uE});
      attention(d, b, Q8, Q8);
      d.tensor(b + "ffn_norm.weight", normw(E), F32, S{uE});
      experts(d, b, GGML_MXFP4, GGML_MXFP4, Q8);
      d.tensor(b + "nextn.eh_proj.weight", mat(E, 2 * E), Q8, S{uE, 2 * uE});
      for (const char* n : {"enorm", "hnorm", "shared_head_norm"})
        d.tensor(b + "nextn." + n + ".weight", normw(E), F32, S{uE});
      d.write(drafter);
      printf("%s: its drafter\n", drafter.c_str());
    }
    if (!mmproj.empty()) {
      constexpr int VE = 256, VF = 512, VL = 2, VP = 14;
      const uint64_t e = VE, f = VF, pt = VP;
      Model v;
      v.str("general.architecture", "clip");
      v.str("general.type", "mmproj");
      v.u32("general.alignment", 32);
      v.b("clip.has_vision_encoder", true);
      v.str("clip.projector_type", "pixtral");
      v.u32("clip.vision.projection_dim", E);
      v.u32("clip.vision.image_size", 1540);
      v.u32("clip.vision.patch_size", VP);
      v.u32("clip.vision.embedding_length", VE);
      v.u32("clip.vision.feed_forward_length", VF);
      v.u32("clip.vision.block_count", VL);
      v.u32("clip.vision.attention.head_count", VE / 128);
      v.arr("clip.vision.image_mean", 6, std::vector<double>{0.481455, 0.457828, 0.408211});
      v.arr("clip.vision.image_std", 6, std::vector<double>{0.26863, 0.261303, 0.275777});
      v.f32("clip.vision.attention.layer_norm_epsilon", 1e-5);
      v.f32("clip.rope.freq_base", 10000.0);
      v.b("clip.use_silu", true);
      v.u32("clip.vision.preproc_image_size", 1540);
      v.str("clip.vision.image_resize_algo", "bicubic_opencv");
      v.u32("clip.vision.spatial_merge_size", 2);
      const uint32_t F16 = GGML_F16;
      v.tensor("v.patch_embd.weight", mat(VE, 3 * VP * VP), F16, S{e, 3, pt, pt});
      v.tensor("v.pre_ln.weight", normw(VE), F32, S{e});
      for (int il = 0; il < VL; ++il) {
        const std::string b = "v.blk." + std::to_string(il) + ".";
        v.tensor(b + "ln1.weight", normw(VE), F32, S{e});
        v.tensor(b + "ln2.weight", normw(VE), F32, S{e});
        for (const char* n : {"attn_q", "attn_k", "attn_v", "attn_out"})
          v.tensor(b + n + ".weight", mat(VE, VE), F16, S{e, e});
        v.tensor(b + "ffn_gate.weight", mat(VF, VE), F16, S{f, e});
        v.tensor(b + "ffn_up.weight", mat(VF, VE), F16, S{f, e});
        v.tensor(b + "ffn_down.weight", mat(VE, VF), F16, S{e, f});
      }
      v.tensor("mm.input_norm.weight", normw(VE), F32, S{e});
      v.tensor("mm.patch_merger.weight", mat(VE, 4 * VE), F16, S{e, 4 * e});
      v.tensor("mm.1.weight", mat(E, VE), F16, S{uE, e});
      v.tensor("mm.2.weight", mat(E, E), F16, S{uE, uE});
      v.tensor("v.token_embd.img_break", normw(E, 0.0), F32, S{uE});
      v.write(mmproj);
      printf("%s: its image encoder\n", mmproj.c_str());
    }
    const bool mt = g_mats_type != kNoType;
    printf("%s: %d layers, n_embd %d, %d q heads of %d on one kv head, top %d keys, %d experts (%d a token), "
           "vocabulary %d%s%s\n", out.c_str(), NL, E, H, D, topk, NE, NU, NV, mt ? ", matrices " : "",
           mt ? ggml_type_name(g_mats_type) : "");
  } catch (const std::exception& e) {
    LOG_ERR("make_tiny_nemochonk: %s\n", e.what());
    return 1;
  }
  return 0;
}
