// A small Nanbeige4.3 (`nanbeige`) GGUF with the real layout and random weights, for checking the engine's path on
// every weight type against tools/ref_forward without the real files (its random numbers, encoders and writer are
// tools/tiny_gguf.h). From PR #250 (chaples55), its vocabulary and its looped layers.
//
// The keys and tensor names of Xylolabs/Nanbeige4.3-3B-GGUF, smaller sizes, chosen so that the splits run on 2 and 4
// GPUs:
//  - 2 layers run twice, 4 for the engine, the output norm between the two runs;
//  - head size 128 as the real model's, 24 query heads over 4 KV heads (GQA 6; the real 48 / 8);
//  - n_embd 256, FFN 1,024 (4 units of 256: the tensor split over 4), RoPE base 120,000,000, eps 1e-5;
//  - a vocabulary of 512 for the score-based `llama` tokenizer: specials, the byte tokens, ASCII and common pieces, so
//    text encodes (serverz tests); the matrices IQ4_XS by default, norms F32.
// --no-loop: the layers run once. --skip-loop-norm: no norm between the two runs (skip_loop_final_norm).
// --mats-type T, --tensor-type SUBSTR=T, --scale S: as make_tiny_glimmer's.
//
// usage: make_tiny_nanbeige OUT.gguf [--seed N] [--no-loop] [--skip-loop-norm] [--mats-type T] [--tensor-type SUBSTR=T]
//                           [--scale S]
#include "tiny_gguf.h"  // (Rng, the encoders, Model: the GGUF writer)
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace tiny_gguf;

const int E = 256, NL = 2, H = 24, HKV = 4, D = 128, FF = 1024, NV = 512;
double g_init = 1.0;  // (--scale S)
MatTypes g_types;     // (--mats-type T, --tensor-type SUBSTR=T)

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2 || !strcmp(argv[1], "-h") || !strcmp(argv[1], "--help")) {
    LOG_ERR("usage: make_tiny_nanbeige OUT.gguf [--seed N] [--no-loop] [--skip-loop-norm] [--mats-type T] "
            "[--tensor-type SUBSTR=T] [--scale S]\n");
    return 2;
  }
  const std::string out = argv[1];
  uint64_t seed = 4303;
  int loops = 2;
  bool skip_norm = false;
  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--seed" && i + 1 < argc) seed = strtoull(argv[++i], nullptr, 10);
    else if (a == "--scale" && i + 1 < argc) g_init = std::max(0.01, atof(argv[++i]));
    else if (a == "--no-loop") loops = 1;
    else if (a == "--skip-loop-norm") skip_norm = true;
    else {
      std::string err;
      if (!g_types.option(a, i + 1 < argc ? argv[i + 1] : nullptr, err)) err = "unknown option " + a;
      else ++i;
      if (err.empty()) continue;
      LOG_ERR("make_tiny_nanbeige: %s\n", err.c_str());
      return 2;
    }
  }
  try {
    std::vector<std::string> toks(NV);
    std::vector<double> scores(NV, -1000.0);
    std::vector<int64_t> ttypes(NV, 1);
    toks[0] = "<unk>"; ttypes[0] = 3; scores[0] = -1000.0;
    toks[1] = "<s>";   ttypes[1] = 3; scores[1] = -1000.0;
    toks[2] = "</s>";  ttypes[2] = 3; scores[2] = -1000.0;
    for (int b = 0; b < 256; ++b) {
      char hex[8];
      snprintf(hex, sizeof hex, "<0x%02X>", b);
      toks[3 + b] = hex;
      ttypes[3 + b] = 6;
      scores[3 + b] = 0.0;
    }
    int next_id = 259;
    auto add_tok = [&](const std::string& s, double sc, int64_t ty = 1) {
      toks[next_id] = s;
      scores[next_id] = sc;
      ttypes[next_id] = ty;
      return next_id++;
    };
    add_tok("\xE2\x96\x81", -500.0);
    for (int c = 33; c <= 126; ++c) add_tok(std::string(1, (char)c), -400.0 - (double)(c - 33));
    add_tok("\n", -300.0);
    const char* subwords[] = {
        "he", "ll", "lo", "hel", "hell", "hello", "\xE2\x96\x81""hello",
        "wo", "rl", "ld", "wor", "worl", "world", "\xE2\x96\x81""world",
        "sy", "st", "em", "sys", "syst", "system",
        "us", "er", "user",
        "as", "si", "an", "nt", "ass", "assi", "assist", "assista", "assistan", "assistant",
        "Hi", "\xE2\x96\x81""Hi", "th", "the", "\xE2\x96\x81""the", "in", "ng", "ing", "and", "\xE2\x96\x81""and",
        "is", "\xE2\x96\x81""is", "to", "\xE2\x96\x81""to", "of", "\xE2\x96\x81""of",
        "re", "te", "test", "\xE2\x96\x81""test"
    };
    double sc = -10.0;
    for (const char* sw : subwords) {
      if (next_id >= 490) break;
      bool dup = false;
      for (int j = 259; j < next_id; ++j) if (toks[j] == sw) { dup = true; break; }
      if (!dup) { add_tok(sw, sc); sc -= 1.0; }
    }
    while (next_id < 500) add_tok("pad_" + std::to_string(next_id), -999.0, 5);
    const int id_im_start = add_tok("<|im_start|>", -1000.0, 3);
    const int id_im_end   = add_tok("<|im_end|>",   -1000.0, 3);
    add_tok("<|endoftext|>", -1000.0, 3);
    add_tok("<think>",       -1000.0, 4);
    add_tok("</think>",      -1000.0, 4);
    add_tok("<tool_call>",   -1000.0, 4);
    add_tok("</tool_call>",  -1000.0, 4);
    while (next_id < NV) add_tok("<|unused_" + std::to_string(next_id) + "|>", -1000.0, 5);

    Rng rng(seed);
    Model w;
    w.retype = [](const std::string& n, uint32_t t, const std::vector<uint64_t>& s) { return g_types.type(n, t, s); };
    const std::string p = "nanbeige.";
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

    w.str("general.architecture", "nanbeige");
    w.str("general.name", "Nanbeige4.3 tiny (random weights, inferzero test)");
    w.u32("general.alignment", 32);
    w.u32(p + "block_count", NL);
    w.u32(p + "num_loops", loops);
    w.b(p + "skip_loop_final_norm", skip_norm);
    w.u32(p + "context_length", 4096);
    w.u32(p + "embedding_length", E);
    w.u32(p + "feed_forward_length", FF);
    w.u32(p + "attention.head_count", H);
    w.u32(p + "attention.head_count_kv", HKV);
    w.u32(p + "attention.key_length", D);
    w.u32(p + "attention.value_length", D);
    w.u32(p + "rope.dimension_count", D);
    w.f32(p + "rope.freq_base", 120000000.0);
    w.f32(p + "attention.layer_norm_rms_epsilon", 1e-5);
    w.u32(p + "vocab_size", NV);
    w.f32("general.sampling.temp", 0.6);
    w.f32("general.sampling.top_p", 0.95);
    w.u32("general.sampling.top_k", 20);
    w.str("tokenizer.ggml.model", "llama");
    w.str("tokenizer.ggml.pre", "default");
    w.b("tokenizer.ggml.add_space_prefix", true);
    w.str("tokenizer.ggml.metaspace.prepend_scheme", "first");
    w.b("tokenizer.ggml.add_bos_token", true);
    w.b("tokenizer.ggml.add_eos_token", false);
    w.u32("tokenizer.ggml.bos_token_id", id_im_start);
    w.u32("tokenizer.ggml.eos_token_id", id_im_end);
    w.u32("tokenizer.ggml.unknown_token_id", 0);
    w.u32("tokenizer.ggml.padding_token_id", 0);
    w.arr("tokenizer.ggml.tokens", 8, toks);
    w.arr("tokenizer.ggml.scores", 6, scores);
    w.arr("tokenizer.ggml.token_type", 5, ttypes);

    const uint32_t F32 = GGML_F32, IQ4XS = GGML_IQ4_XS;
    const uint64_t uE = E, uQ = (uint64_t)H * D, uKV = (uint64_t)HKV * D, uF = FF, uV = NV;
    w.tensor("token_embd.weight", mat(NV, E, std::sqrt((double)E)), IQ4XS, S{uV, uE});
    w.tensor("output_norm.weight", normw(E), F32, S{uE});
    w.tensor("output.weight", mat(NV, E, 2.0), IQ4XS, S{uV, uE});
    for (int il = 0; il < NL; ++il) {
      const std::string b = "blk." + std::to_string(il) + ".";
      w.tensor(b + "attn_norm.weight", normw(E), F32, S{uE});
      w.tensor(b + "attn_q.weight", mat(H * D, E), IQ4XS, S{uQ, uE});
      w.tensor(b + "attn_k.weight", mat(HKV * D, E), IQ4XS, S{uKV, uE});
      w.tensor(b + "attn_v.weight", mat(HKV * D, E), IQ4XS, S{uKV, uE});
      w.tensor(b + "attn_output.weight", mat(E, H * D), IQ4XS, S{uE, uQ});
      w.tensor(b + "ffn_norm.weight", normw(E), F32, S{uE});
      w.tensor(b + "ffn_gate.weight", mat(FF, E), IQ4XS, S{uF, uE});
      w.tensor(b + "ffn_up.weight", mat(FF, E), IQ4XS, S{uF, uE});
      w.tensor(b + "ffn_down.weight", mat(E, FF), IQ4XS, S{uE, uF});
    }
    w.write(out);
    const bool mt = g_types.all != kNoType;
    printf("%s: %d layers run %d time(s)%s, n_embd %d, %d q / %d kv heads of %d, FFN %d, vocabulary %d%s%s\n",
           out.c_str(), NL, loops, skip_norm ? " with no norm between" : "", E, H, HKV, D, FF, NV,
           mt ? ", matrices " : "", mt ? ggml_type_name(g_types.all) : "");
  } catch (const std::exception& e) {
    LOG_ERR("make_tiny_nanbeige: %s\n", e.what());
    return 1;
  }
  return 0;
}
