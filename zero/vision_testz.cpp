// inferzero: the Gemma 4 vision encoder (gemma4v) on one image, for tools/gemma4v_ref (the f32 reference):
// writes <image>.g4v.bin (n_tok x n_out f32 embeddings) and <image>.g4v.rgb (the resized pixels).
// ARC_VIS_LM=file: then the model itself on "<image> Describe this image in detail." (Gemma 4 chat turns): 32 greedy
// steps, their log-probs (f32, vocab per step) to file and the chosen tokens to file.tok; ARC_VIS_LM_FORCE=file.tok
// takes those tokens instead of its own (teacher forcing): the KL between two runs' files (an encoder variant against
// the f32 one) is the encoder's effect on what the model says. ARC_VIS_EMB=file: the embeddings from that file (as
// written here or by tools/gemma4v_ref REF_VOUT) instead of the encoder's, for the model run.
// A Qwen3-VL mmproj (Qwen3.5 / 3.6 / 3.8): the same timing (ARC_PROF) and ARC_VIS_LM / ARC_VIS_LM_FORCE model run, the
// image placed as the server places it (causal rows, M-RoPE positions, the rotary shift after it); no .g4v files.
// Qwen4 (its system turn first, reasoning off) also writes, for tools/ref_forward (REF_EMB, REF_POS, REF_ALL):
// <image>.q4v.bin (the image rows, REF_EMB's header), .q4v.ids (the prompt, the image rows as ple.image_token_id, then
// the steps' tokens but the last) and .q4v.pos (every position's t, h, w), and prints REF_ALL_FROM.
// ARC_VIS_STATE=file (Qwen): the first run saves the prompt's state there, the next loads it in place of the prompt
// (a saved image conversation continued in a fresh process, as the server's session cache does): the same .lm files.
// --no-image (Qwen): the same words without the image's rows.
// ARC_VIS_TEXT=file (Qwen): that text after "Describe this image in detail", a longer prompt; ARC_VIS_CTX=n: the context.
// An audio clip (.wav / .mp3 ...) with a Gemma 4 mmproj that hears (gemma4ua: 12B, gemma4a: E2B / E4B): the clip
// encoded as the server encodes it, then always the model run of ARC_VIS_LM (default <clip>.g4a.lm) on
// "<audio> Transcribe ..." with the rows in causal pieces of max_chunk, as the server feeds them: 48 greedy steps, or
// with ARC_AUDIO_REPLY=text that reply's tokens forced (the text printed; log-probs per step to the file). For
// tools/ref_forward (REF_EMB, REF_ALL): <clip>.g4a.bin (header n_tok, n_out, the first row's position; f32 rows) and
// <clip>.g4a.ids (the prompt with 0 at the audio rows, then the steps' tokens but the last). ARC_AUDIO_PREP=1 (gemma4ua,
// whose encoder runs on the CPU): only those two files, with ARC_AUDIO_REPLY, no GPU (the reference can run first).
// ARC_AUDIO_EMB=file: the model run on rows from that file (same header; e.g. tools/gemma4a_ref's <clip>.g4a.ref.bin).
// --gpus N [--split layer] (Qwen): the model split as serverz splits it, the encoder on GPU 0 (ARC_TP_SIM=1: on one
// GPU): its .lm file against one GPU's. --inline (Qwen): text and image in one pass, as the server sends them to a
// model without a drafter (Engine::set_media); else the image as rows of its own (forward_embd), as with --mtp.
// --ask "words", --steps N: that request in place of "Describe this image in detail", N steps in place of 32.
// --compare: the encoder's forms on XMX against today's, in one run, whatever their switches say: each form's time a
// picture, how far its rows are from today's, and the KL and the top token of the model's answer on them, today's
// tokens forced (bench/small-text.png is a page for it). On a GPU without XMX only with ARC_VIT_XMX=2 (emulated).
// usage: vision_testz model.gguf mmproj.gguf image.(png|jpg) [max_tokens] [--gpus N [--split layer]] [--inline]
//                     [--ask "words"] [--steps N] [--compare]
//        vision_testz model.gguf mmproj.gguf clip.(wav|mp3|...)
// An Inkling 2 mmproj: the encoder, its files for tools/inkling2v_ref; ARC_VIS_LM with Inkling 2 itself: inkling_main.
// A Muse Glimmer mmproj: the encoder, its files for tools/glimmer_vit_ref (glimmer_main).
// NemoChonk's (pixtral): the same for tools/pixtral_vit_ref, whose <image>.g4v.rgb is the picture before its resize.
#include "engine.h"
#include "mgpu/engine_pp.h"
#include "mgpu/engine_tp.h"
#include "audio_gemma4a.h"
#include "audio_qwen3a.h"
#include "vision_gemma4v.h"
#include "vision_glimmer.h"
#include "vision_inkling2.h"
#include "vision_pixtral.h"
#include "vision_qwen3vl.h"
#include "encoder_bytes.h"
#include "../src/audio.h"
#include "../src/chat_glimmer.h"
#include "../src/chat_inkling.h"
#include "../src/chat_nemochonk.h"
#include "../src/tokenizer.h"
#include <chrono>
#include <cmath>
#include <cstdio>

static std::string g_ask = "Describe this image in detail";  // (--ask)
static int g_steps = 32;                                    // (--steps)
static bool g_compare = false;                              // (--compare)
// (the prompt's start, set where the model run begins: lm_steps prints the prompt's time from it)
static std::chrono::steady_clock::time_point g_prompt_t0 = std::chrono::steady_clock::now();
static double ms_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}
// The encoder's rows as one hash: a split, another build or a switch with equal rows prints the same
static void print_rows_hash(const std::vector<float>& emb) {
  uint64_t fnv = 1469598103934665603ull;
  for (size_t i = 0; i < emb.size() * 4; ++i) fnv = (fnv ^ ((const uint8_t*)emb.data())[i]) * 1099511628211ull;
  printf("rows' hash %016llx\n", (unsigned long long)fnv);
}

static std::vector<float> log_probs(const std::vector<float>& l) {
  const double mx = *std::max_element(l.begin(), l.end());
  double z = 0;
  for (float v : l) z += std::exp((double)v - mx);
  std::vector<float> lp(l.size());
  for (size_t i = 0; i < l.size(); ++i) lp[i] = (float)(l[i] - mx - std::log(z));
  return lp;
}

// --compare: encode() -> the picture's rows (ms: its time), answer(rows) -> the logits after the prompt
template <typename Encode, typename Answer>
static int compare_forms(Engine& eng, const Tokenizer& tok, Encode encode, Answer answer) {
  struct Form { const char* name; int bits; };
  std::vector<Form> forms{{"today's forms", 0}};
  const int can = eng.vit_forms_here();
  const bool products = can & 1, attention = can & 2;
  if (products) forms.push_back({"products on XMX", 1});
  if (attention) forms.push_back({"attention on XMX", 2});
  if (products && attention) forms.push_back({"both on XMX", 3});
  if (forms.size() == 1) {
    printf("--compare: this GPU has no XMX: nothing to compare\n");
    return 1;
  }
  forms.push_back({"today's forms again", 0});
  std::vector<float> rows0;
  std::vector<std::vector<float>> lp0;
  std::vector<int> toks;
  printf("\n%-20s %10s %12s %10s %10s %16s\n", "encoder", "ms", "rows differ", "KL mean", "KL max", "same top token");
  std::string text;
  for (const Form& f : forms) {
    eng.vit_forms = f.bits;
    std::vector<double> ms;
    std::vector<float> rows;
    for (int i = 0; i < 4; ++i) {  // (the first run builds the kernels)
      double t = 0;
      rows = encode(t);
      if (i) ms.push_back(t);
    }
    std::sort(ms.begin(), ms.end());
    const bool first = rows0.empty();
    if (first) rows0 = rows;
    double d2 = 0, n2 = 0;
    for (size_t i = 0; i < rows.size(); ++i)
      d2 += ((double)rows[i] - rows0[i]) * ((double)rows[i] - rows0[i]), n2 += (double)rows0[i] * rows0[i];
    std::vector<float> l = answer(rows);
    double kl = 0, worst = 0;
    int same = 0, clear = 0;  // (clear: the reference's top token leads by 0.08 nats or more)
    const int n = first ? g_steps : (int)toks.size();
    for (int s = 0; s < n; ++s) {
      const std::vector<float> lp = log_probs(l);
      const int top = (int)(std::max_element(lp.begin(), lp.end()) - lp.begin());
      if (first) {
        toks.push_back(top), lp0.push_back(lp), text += tok.piece(top);
        const std::string p = tok.piece(top);
        if (p.find("<|im_end|>") != std::string::npos || p.find("<turn|>") != std::string::npos) break;
      } else {
        double k = 0;
        float a = -1e9f, b = -1e9f;
        for (size_t i = 0; i < lp.size(); ++i) {
          const float r = lp0[s][i];
          if (r > -40.0f) k += std::exp((double)r) * ((double)r - lp[i]);
          if (r > a) b = a, a = r;
          else if (r > b) b = r;
        }
        kl += k, worst = std::max(worst, k);
        if (a - b >= 0.08f) ++clear, same += top == toks[s];
      }
      if (s + 1 < n) l = eng.forward(&toks[s], 1);
    }
    if (first)
      printf("%-20s %10.1f\n", f.name, ms[ms.size() / 2]);
    else
      printf("%-20s %10.1f %11.4f%% %10.5f %10.5f %9d / %d\n", f.name, ms[ms.size() / 2], 100 * std::sqrt(d2 / n2),
             kl / toks.size(), worst, same, clear);
    fflush(stdout);
  }
  eng.vit_forms = -1;
  printf("(against today's forms over %zu tokens of the answer, near-ties left out of the top token)\nthe answer: %s\n",
         toks.size(), text.c_str());
  return 0;
}

static ImageRGB read_image(const char* path) {
  FILE* f = fopen(path, "rb");
  if (!f) throw std::runtime_error("cannot open image");
  fseek(f, 0, SEEK_END);
  std::vector<uint8_t> b(ftell(f));
  fseek(f, 0, SEEK_SET);
  const bool ok = fread(b.data(), 1, b.size(), f) == b.size();
  fclose(f);
  if (!ok) throw std::runtime_error("cannot read image");
  return img::decode(b);
}
// for the f32 references: <image>.g4v.bin the embeddings (header n_tok, n_out, 0), <image>.g4v.rgb the resized picture
static void write_g4v(const std::string& image, const std::vector<float>& rows, int n_tok, int n_out,
                      const ImageRGB& px) {
  const int hdr[3] = {n_tok, n_out, 0}, dim[2] = {px.w, px.h};
  FILE* fb = fopen((image + ".g4v.bin").c_str(), "wb");
  FILE* fp = fopen((image + ".g4v.rgb").c_str(), "wb");
  if (!fb || !fp) throw std::runtime_error("cannot write " + image + ".g4v.*");
  fwrite(hdr, 4, 3, fb);
  fwrite(rows.data(), 4, rows.size(), fb);
  fwrite(dim, 4, 2, fp);
  fwrite(px.px.data(), 1, px.px.size(), fp);
  fclose(fb);
  fclose(fp);
}
// for tools/ref_forward: <base>.bin the picture's rows (REF_EMB: header n_tok, n_out, the first row's position) and
// <base>.ids the prompt and the steps' tokens
static void write_ref(const std::string& base, const std::vector<float>& rows, int n_tok, int first,
                      const std::vector<int>& ids) {
  const int hd[3] = {n_tok, (int)(rows.size() / n_tok), first};
  FILE* fb = fopen((base + ".bin").c_str(), "wb");
  FILE* fi = fopen((base + ".ids").c_str(), "w");
  if (!fb || !fi) throw std::runtime_error("cannot write " + base + ".*");
  fwrite(hd, 4, 3, fb);
  fwrite(rows.data(), 4, rows.size(), fb);
  for (size_t j = 0; j < ids.size(); ++j) fprintf(fi, j ? ",%d" : "%d", ids[j]);  // (ref_forward's @file form)
  fclose(fb);
  fclose(fi);
}
// ARC_PROF=1: the GPU time per kernel
static void print_profile(Engine& eng) {
  double total = 0;
  std::vector<std::pair<double, std::string>> rows;
  for (auto& [n, ms] : eng.prof_ms) total += ms, rows.push_back({ms, n});
  std::sort(rows.rbegin(), rows.rend());
  for (auto& [ms, n] : rows)
    printf("  %-14s %9.1f ms  %5.1f%%  (%d launches)\n", n.c_str(), ms, 100 * ms / total, eng.prof_n[n]);
}
// 32 greedy (or forced) steps from logits l, their log-probs to lm and the tokens to lm.tok; the text printed
static std::vector<int> lm_steps(Engine& eng, const Tokenizer& tok, std::vector<float> l, const char* lm) {
  std::vector<int> steps;
  std::vector<int> forced;
  if (const char* ff = getenv("ARC_VIS_LM_FORCE")) {
    FILE* f = fopen(ff, "rb");
    if (!f) throw std::runtime_error("cannot open ARC_VIS_LM_FORCE");
    for (int t; fread(&t, 4, 1, f) == 1;) forced.push_back(t);
    fclose(f);
  }
  const double prompt_ms = ms_since(g_prompt_t0);
  // (ARC_VIS_LM_REF=file: another run's log-probs, e.g. one GPU's while this is a split, forced on the same tokens:
  //  KL(ref || this) per step, and the top token, also without the reference's near-ties (top-2 margin < 0.08 nats))
  FILE* fr = nullptr;
  if (const char* rf = getenv("ARC_VIS_LM_REF")) {
    fr = fopen(rf, "rb");
    if (!fr) throw std::runtime_error("cannot open ARC_VIS_LM_REF");
  }
  double kl_sum = 0, kl_max = 0;
  int same = 0, ties = 0, same_no_tie = 0, compared = 0;
  std::vector<float> ref;
  FILE* fl = fopen(lm, "wb");
  FILE* ft = fopen((std::string(lm) + ".tok").c_str(), "wb");
  std::string text;
  const auto t_gen = std::chrono::steady_clock::now();
  for (int step = 0; step < g_steps; ++step) {
    const double mx = *std::max_element(l.begin(), l.end());
    double z = 0;
    for (float v : l) z += std::exp((double)v - mx);
    std::vector<float> lp(l.size());
    for (size_t i = 0; i < l.size(); ++i) lp[i] = (float)(l[i] - mx - std::log(z));
    fwrite(lp.data(), 4, lp.size(), fl);
    ref.resize(lp.size());
    if (fr && fread(ref.data(), 4, ref.size(), fr) == ref.size()) {
      double kl = 0;
      size_t rt = 0, mt = 0;
      float r2 = -INFINITY;
      for (size_t i = 0; i < lp.size(); ++i) {
        if (ref[i] > -60) kl += std::exp((double)ref[i]) * ((double)ref[i] - lp[i]);
        if (lp[i] > lp[mt]) mt = i;
        if (ref[i] > ref[rt]) r2 = ref[rt], rt = i;
        else if (ref[i] > r2) r2 = ref[i];
      }
      const bool tie = ref[rt] - r2 < 0.08f;
      kl_sum += kl, kl_max = std::max(kl_max, kl), ++compared;
      same += rt == mt, ties += tie, same_no_tie += !tie && rt == mt;
    }
    const int t = step < (int)forced.size() ? forced[step] : (int)(std::max_element(l.begin(), l.end()) - l.begin());
    fwrite(&t, 4, 1, ft);
    steps.push_back(t);
    text += tok.piece(t);
    l = eng.forward(&t, 1);
  }
  fclose(fl);
  fclose(ft);
  printf("model: %s\n", text.c_str());
  printf("prompt %.1f ms, generation: %d steps in %.1f ms\n", prompt_ms, g_steps, ms_since(t_gen));
  if (fr) {
    fclose(fr);
    if (compared == 0) throw std::runtime_error("ARC_VIS_LM_REF: no step of the same vocabulary in the file");
    printf("against ARC_VIS_LM_REF: KL mean %.5f max %.5f; same top token %d / %d, without near-ties %d / %d "
           "(%.1f %%)\n", kl_sum / compared, kl_max, same, compared, same_no_tie, compared - ties,
           compared - ties > 0 ? 100.0 * same_no_tie / (compared - ties) : 100.0);
  }
  return steps;
}

// The whole prompt in one forward(), the image's rows and every position given (Engine::set_media), as server_chat.h
// sends it; shift: the rotary positions' after the image
static std::vector<float> in_text_prompt(Engine& eng, const std::vector<int>& pre, const std::vector<int>& post,
                                         const std::vector<float>& emb, const std::vector<int>& rp, int shift) {
  const size_t t = pre.size(), n_tok = rp.size() / 3, E = emb.size() / n_tok;
  std::vector<int> ids = pre;
  ids.insert(ids.end(), n_tok, -1);  // (a placeholder, as the server's)
  ids.insert(ids.end(), post.begin(), post.end());
  std::vector<const float*> rows(ids.size(), nullptr);
  std::vector<int> ps(ids.size() * 3);
  for (size_t j = 0; j < ids.size(); ++j) {
    const bool img = j >= t && j < t + n_tok;
    if (img) rows[j] = emb.data() + (j - t) * E;
    for (int c = 0; c < 3; ++c) ps[3 * j + c] = img ? rp[3 * (j - t) + c] : (int)j + (j < t ? 0 : shift);
  }
  eng.set_media(ids.data(), ids.size(), &rows, &ps);
  const std::vector<float> l = eng.forward(ids.data(), (int)ids.size());
  eng.clear_media();
  return l;
}

static int qwen_main(Engine& eng, const char* mmproj, const ImageRGB& im, const char* image, bool in_text,
                     bool no_image, int img_max) {
  VisionQwen3VL vis(mmproj, eng);
  if (img_max > 0) vis.max_tokens = img_max, vis.min_tokens = std::min(vis.min_tokens, img_max);
  int n_tok = 0, gw = 0, gh = 0;
  std::vector<float> emb = vis.encode(im, n_tok, gw, gh);
  eng.profile = getenv("ARC_PROF") != nullptr;
  emb = vis.encode(im, n_tok, gw, gh);  // (the second run: kernels built)
  printf("image %dx%d -> %d tokens (%d x %d), GPU encoder %.1f ms\n", im.w, im.h, n_tok, gw, gh, vis.encode_ms);
  print_rows_hash(emb);
  if (eng.profile) print_profile(eng);
  eng.profile = false;
  const char* lm = getenv("ARC_VIS_LM");
  if (lm || g_compare) {
    Tokenizer tok(eng.gguf());
    eng.reset();
    g_prompt_t0 = std::chrono::steady_clock::now();
    eng.rope_shift = 0;
    // (Qwen4: its template's system turn always comes first; reasoning off, as the closed <think> below)
    const std::string sys = eng.hp.qwen4 ? "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n" : "";
    const std::vector<int> pre = tok.encode(sys + "<|im_start|>user\n<|vision_start|>", true);
    // (ARC_VIS_TEXT=file: that text after the request, as a longer conversation; UTF-8)
    std::string extra;
    if (const char* tf = getenv("ARC_VIS_TEXT")) {
      FILE* f = fopen(tf, "rb");
      if (!f) throw std::runtime_error("cannot open ARC_VIS_TEXT");
      char buf[65536];
      for (size_t k; (k = fread(buf, 1, sizeof buf, f)) > 0;) extra.append(buf, k);
      fclose(f);
      extra = ", then say how it relates to this text:\n\n" + extra;
    }
    const std::vector<int> post = tok.encode("<|vision_end|>" + g_ask + extra +
                                                 (extra.empty() ? "." : "") +
                                                 "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", true);
    if (no_image) {  // (the same words alone: what a split changes without the image)
      std::vector<int> ids = pre;
      ids.insert(ids.end(), post.begin(), post.end());
      printf("prompt: %zu tokens, no image\n", ids.size());
      lm_steps(eng, tok, eng.forward(ids.data(), (int)ids.size()), lm);
      return 0;
    }
    printf("prompt: %zu + %d image + %zu tokens\n", pre.size(), n_tok, post.size());
    if (!in_text && !g_compare) eng.forward(pre.data(), (int)pre.size());
    const int t = (int)pre.size();  // (t, t + row, t + column), as the server writes them
    std::vector<int> rp((size_t)n_tok * 3);
    for (int i = 0; i < n_tok; ++i) {
      rp[3 * i] = t;
      rp[3 * i + 1] = t + i / gw;
      rp[3 * i + 2] = t + i % gw;
    }
    if (g_compare)
      return compare_forms(eng, tok, [&](double& ms) {
        int n = 0, w = 0, h = 0;
        std::vector<float> e = vis.encode(im, n, w, h);
        ms = vis.encode_ms;
        return e;
      }, [&](const std::vector<float>& e) {
        eng.reset();
        eng.rope_shift = 0;
        eng.forward(pre.data(), (int)pre.size());
        eng.forward_embd(e.data(), n_tok, false, false, rp.data());
        eng.rope_shift = std::max(gw, gh) - n_tok;
        return std::vector<float>(eng.forward(post.data(), (int)post.size()));
      });
    // (ARC_VIS_STATE=file: a saved image conversation, as the server's session cache keeps one. No file yet: the
    //  prompt's state is saved there with its last logits after the prompt; the file there: the prompt is not run,
    //  the state and logits are loaded instead (a fresh process, its image encoded as the server would) and the
    //  steps go on from them. The two runs' .lm files are then the same bit for bit)
    const char* sf = getenv("ARC_VIS_STATE");
    FILE* fin = sf ? fopen(sf, "rb") : nullptr;
    std::vector<float> l0;
    if (fin) {
      eng.reset();
      int32_t nl = 0;
      const bool ok = fread(&nl, 4, 1, fin) == 1 && nl == eng.hp.n_vocab &&
                      (l0.resize(nl), fread(l0.data(), 4, l0.size(), fin) == l0.size()) && eng.load_state(fin);
      fclose(fin);
      if (!ok) throw std::runtime_error("ARC_VIS_STATE: cannot load " + std::string(sf));
      printf("loaded the saved conversation from %s at position %d\n", sf, eng.pos);
    } else {
      if (in_text) {
        l0 = in_text_prompt(eng, pre, post, emb, rp, std::max(gw, gh) - n_tok);
      } else {
        eng.forward_embd(emb.data(), n_tok, false, false, rp.data());
        eng.rope_shift = std::max(gw, gh) - n_tok;
        l0 = eng.forward(post.data(), (int)post.size());
      }
      if (sf) {
        FILE* fo = fopen(sf, "wb");
        const int32_t nl = (int32_t)l0.size();
        const bool ok = fo && fwrite(&nl, 4, 1, fo) == 1 && fwrite(l0.data(), 4, l0.size(), fo) == l0.size() &&
                        eng.save_state(fo, eng.pos);
        if (fo) fclose(fo);
        if (!ok) throw std::runtime_error("ARC_VIS_STATE: cannot save " + std::string(sf) + " (precise mode saves none: ARC_FN_PRECISE=0)");
        printf("saved the conversation to %s at position %d\n", sf, eng.pos);
      }
    }
    eng.rope_shift = std::max(gw, gh) - n_tok;  // (as the server sets it from the request's images)
    const std::vector<int> steps = lm_steps(eng, tok, l0, lm);
    if (eng.hp.qwen4) {
      // for tools/ref_forward (REF_EMB, REF_POS, REF_ALL; 2026-12-04): <image>.q4v.bin the image rows (header n_tok,
      // n_out, the first row's position), .q4v.ids the prompt (the image rows as ple.image_token_id, the id the
      // n-gram hash takes for them) and the steps' tokens but the last, .q4v.pos every position's (t, h, w)
      const std::string base = std::string(image) + ".q4v";
      std::vector<int> ids = pre;
      ids.insert(ids.end(), (size_t)n_tok, eng.hp.ple_img >= 0 ? eng.hp.ple_img : 0);
      ids.insert(ids.end(), post.begin(), post.end());
      const size_t n_prompt = ids.size();
      ids.insert(ids.end(), steps.begin(), steps.end() - 1);
      std::vector<int> ps(ids.size() * 3);
      for (size_t j = 0; j < ids.size(); ++j) {
        const bool img = j >= (size_t)t && j < (size_t)(t + n_tok);
        const int sh = j >= (size_t)(t + n_tok) ? eng.rope_shift : 0;
        ps[3 * j] = img ? rp[3 * (j - t)] : (int)j + sh;
        ps[3 * j + 1] = img ? rp[3 * (j - t) + 1] : (int)j + sh;
        ps[3 * j + 2] = img ? rp[3 * (j - t) + 2] : (int)j + sh;
      }
      write_ref(base, emb, n_tok, t, ids);
      FILE* fp = fopen((base + ".pos").c_str(), "wb");
      if (!fp) throw std::runtime_error("cannot write " + base + ".pos");
      fwrite(ps.data(), 4, ps.size(), fp);
      fclose(fp);
      printf("%s.bin / .ids / .pos: %zu positions, the steps from REF_ALL_FROM=%zu\n", base.c_str(), ids.size(), n_prompt - 1);
    }
  }
  return 0;
}

// A Muse Glimmer mmproj: the encoder, timed, its files for tools/glimmer_vit_ref (any model that loads will do). With
// ARC_VIS_LM and Muse Glimmer itself the model run too, its prompt as the server renders it (thinking off, a fixed
// date), the picture as <|image_start|>, its rows, <|image_end|>; the next token's top 5, and with ARC_VIS_LOGITS=file
// its logits (f32) for comparing two runs: the encoder's rows and the reference's (ARC_VIS_EMB, REF_VOUT's file).
// ARC_VIS_GEN=n: n more tokens, greedy, or (ARC_VIS_STEPS=file, written by a run without it) the file's tokens; the
// logits of every step appended (the KL over a whole answer). Without ARC_VIS_LOGITS and ARC_VIS_GEN: the answer's
// steps as the other models', ARC_VIS_LM the log-probs' file (lm_steps: ARC_VIS_LM_FORCE / ARC_VIS_LM_REF, the forms
// bench/vision_split.ps1 compares a split with one GPU by, 2026-12-21)
// NemoChonk (pixtral) the same way: its model's prompt, thinking low, the picture as its rows, then [IMG_END]
static int glimmer_main(Engine& eng, const char* mmproj, const ImageRGB& im, const std::string& image, int max_tokens) {
  const bool chonk = VisionPixtral::usable(GgufFile(mmproj));
  std::unique_ptr<ImageGridEncoder> enc;
  if (chonk) enc = std::make_unique<VisionPixtral>(mmproj, eng);
  else enc = std::make_unique<VisionGlimmer>(mmproj, eng);
  ImageGridEncoder& vis = *enc;
  if (max_tokens > 0) vis.max_tokens = max_tokens;
  int n_tok, gw, gh, W, H;
  std::vector<float> rows = vis.encode(im, n_tok, gw, gh);
  eng.profile = getenv("ARC_PROF") != nullptr;
  rows = vis.encode(im, n_tok, gw, gh);  // (the second run: kernels built)
  vis.plan(im.w, im.h, W, H);
  printf("image %dx%d -> %dx%d, %d x %d = %d tokens, GPU encoder %.1f ms\n", im.w, im.h, W, H, gw, gh, n_tok,
         vis.encode_ms);
  print_rows_hash(rows);
  if (eng.profile) print_profile(eng);
  // (NemoChonk's resize gives no bytes: its reference makes its own from the picture)
  write_g4v(image, rows, n_tok, vis.n_out, chonk || (W == im.w && H == im.h) ? im : img::resize_lanczos(im, W, H));
  if (!getenv("ARC_VIS_LM") && !g_compare) return 0;
  if (eng.hp.arch != (chonk ? "nemochonk" : "muse-glimmer") || vis.n_out != eng.hp.n_embd)
    throw std::runtime_error("ARC_VIS_LM: not this projector's model");
  eng.profile = false;
  if (const char* ef = getenv("ARC_VIS_EMB")) {
    FILE* f = fopen(ef, "rb");
    int hd[3] = {0, 0, 0};
    const bool ok = f && fread(hd, 4, 3, f) == 3 && hd[0] == n_tok && hd[1] == vis.n_out &&
                    fread(rows.data(), 4, rows.size(), f) == rows.size();
    if (f) fclose(f);
    if (!ok) throw std::runtime_error("ARC_VIS_EMB: not this image's embeddings");
  }
  const Tokenizer tok(eng.gguf());
  const Json msgs = Json::parse(R"([{"role":"user","content":[{"type":"image"},
                                     {"type":"text","text":"Describe this image in detail."}]}])");
  glimmer::Options o;
  o.thinking = false;
  o.current_date = "2026-12-20";
  if (tok.bos >= 0) o.bos = tok.piece(tok.bos);
  std::vector<int> ids;
  std::vector<const float*> media;
  nemochonk::Options co;
  co.effort = "low";
  const int ph = tok.token(chonk ? nemochonk::kImageToken : glimmer::kImageToken);
  const int beg = chonk ? -1 : tok.token("<|image_start|>"), end = tok.token(chonk ? "[IMG_END]" : "<|image_end|>");
  const std::string prompt = chonk ? nemochonk::render(msgs, Json(), Json(), co)
                                   : glimmer::render(msgs, Json(), Json(), o);
  for (int t : tok.encode(prompt, true)) {
    if (t != ph) {
      ids.push_back(t);
      media.push_back(nullptr);
      continue;
    }
    if (beg >= 0) ids.push_back(beg), media.push_back(nullptr);
    for (int r = 0; r < n_tok; ++r) ids.push_back(t), media.push_back(&rows[(size_t)r * vis.n_out]);
    ids.push_back(end), media.push_back(nullptr);
  }
  if (g_compare)
    return compare_forms(eng, tok, [&](double& ms) {
      int n = 0, w = 0, h = 0;
      std::vector<float> e = vis.encode(im, n, w, h);
      ms = vis.encode_ms;
      return e;
    }, [&](const std::vector<float>& e) {
      std::vector<const float*> m = media;
      for (size_t i = 0, r = 0; i < m.size(); ++i)
        if (m[i]) m[i] = &e[r++ * vis.n_out];
      eng.reset();
      eng.set_media(ids.data(), ids.size(), &m, nullptr);
      const std::vector<float> l = eng.forward(ids.data(), (int)ids.size());
      eng.clear_media();
      return l;
    });
  eng.reset();
  g_prompt_t0 = std::chrono::steady_clock::now();
  eng.set_media(ids.data(), ids.size(), &media, nullptr);
  const std::vector<float> l = eng.forward(ids.data(), (int)ids.size());
  eng.clear_media();
  if (!getenv("ARC_VIS_LOGITS") && !getenv("ARC_VIS_GEN")) {
    lm_steps(eng, tok, l, getenv("ARC_VIS_LM"));
    return 0;
  }
  std::vector<int> top(l.size());
  for (size_t i = 0; i < top.size(); ++i) top[i] = (int)i;
  std::partial_sort(top.begin(), top.begin() + 5, top.end(), [&](int a, int b) { return l[a] > l[b]; });
  printf("%zu positions; the next token's top 5:", ids.size());
  for (int i = 0; i < 5; ++i) printf(" '%s' %.3f", tok.piece(top[i]).c_str(), l[top[i]]);
  printf("\n");
  FILE* lf = getenv("ARC_VIS_LOGITS") ? fopen(getenv("ARC_VIS_LOGITS"), "wb") : nullptr;
  if (getenv("ARC_VIS_LOGITS") && !lf) throw std::runtime_error("cannot write ARC_VIS_LOGITS");
  auto put = [&](const std::vector<float>& v) {
    if (lf && fwrite(v.data(), 4, v.size(), lf) != v.size()) throw std::runtime_error("cannot write ARC_VIS_LOGITS");
  };
  put(l);
  const int n_gen = getenv("ARC_VIS_GEN") ? atoi(getenv("ARC_VIS_GEN")) : 0;
  if (n_gen > 0) {
    std::vector<int> steps;
    const char* sf = getenv("ARC_VIS_STEPS");
    FILE* fs = sf ? fopen(sf, "rb") : nullptr;
    if (fs) {
      int t;
      while ((int)steps.size() < n_gen && fread(&t, 4, 1, fs) == 1) steps.push_back(t);
      fclose(fs);
    }
    const bool forced = !steps.empty();
    std::vector<float> cur = l;
    std::string text;
    for (int i = 0; i < (forced ? (int)steps.size() : n_gen); ++i) {
      int t = forced ? steps[i] : (int)(std::max_element(cur.begin(), cur.end()) - cur.begin());
      if (!forced) steps.push_back(t);
      text += tok.piece(t);
      if (i + 1 == (forced ? (int)steps.size() : n_gen)) break;
      cur = eng.forward(&t, 1);
      put(cur);
    }
    printf("%zu steps%s: %s\n", steps.size(), forced ? " (given)" : "", text.c_str());
    if (sf && !forced) {
      FILE* fo = fopen(sf, "wb");
      if (!fo || fwrite(steps.data(), 4, steps.size(), fo) != steps.size())
        throw std::runtime_error("cannot write ARC_VIS_STEPS");
      fclose(fo);
    }
  }
  if (lf) fclose(lf);
  return 0;
}

// An Inkling 2 mmproj: the encoder, timed, its files for tools/inkling2v_ref (any model that loads will do). With
// ARC_VIS_LM and Inkling 2 itself the model run too, its prompt as the server renders it, and <image>.ink.bin / .ids
// for tools/ref_forward (REF_EMB, REF_ALL_FROM as printed)
static int inkling_main(Engine& eng, const char* mmproj, const ImageRGB& im, const std::string& image, int max_tokens,
                        bool in_text) {
  VisionInkling2 vis(mmproj, eng);
  if (max_tokens > 0) vis.max_tokens = max_tokens;
  int n_tok, gw, gh, W, H;
  std::vector<float> rows = vis.encode(im, n_tok, gw, gh);
  eng.profile = getenv("ARC_PROF") != nullptr;
  rows = vis.encode(im, n_tok, gw, gh);  // (the second run: kernels built)
  vis.plan(im.w, im.h, W, H, gw, gh);
  printf("image %dx%d -> %dx%d, %d x %d = %d tokens, GPU encoder %.1f ms\n", im.w, im.h, W, H, gw, gh, n_tok,
         vis.encode_ms);
  print_rows_hash(rows);
  if (eng.profile) print_profile(eng);
  write_g4v(image, rows, n_tok, vis.n_out, W == im.w && H == im.h ? im : img::resize_bicubic(im, W, H));
  const char* lm = getenv("ARC_VIS_LM");
  if (!lm) return 0;
  if (!eng.hp.inkling || vis.n_out != eng.hp.n_embd) throw std::runtime_error("ARC_VIS_LM: not this projector's model");
  eng.profile = false;
  if (const char* ef = getenv("ARC_VIS_EMB")) {  // (the rows of tools/inkling2v_ref's REF_VOUT instead)
    FILE* f = fopen(ef, "rb");
    int hd[3] = {0, 0, 0};
    const bool ok = f && fread(hd, 4, 3, f) == 3 && hd[0] == n_tok && hd[1] == vis.n_out &&
                    fread(rows.data(), 4, rows.size(), f) == rows.size();
    if (f) fclose(f);
    if (!ok) throw std::runtime_error("ARC_VIS_EMB: not this image's embeddings");
  }
  const Tokenizer tok(eng.gguf());
  const Json msgs = Json::parse(R"([{"role":"user","content":[{"type":"image"},
                                     {"type":"text","text":"Describe this image in detail."}]}])");
  std::vector<int> ids;
  std::vector<const float*> media;
  int first = 0;
  const int ph = tok.token(inkling::kImageToken);
  for (int t : tok.encode(inkling::render(msgs, Json()), true)) {
    const bool pic = t == ph;
    if (pic) first = (int)ids.size();
    for (int r = 0; r < (pic ? n_tok : 1); ++r) {
      ids.push_back(t);
      media.push_back(pic ? &rows[(size_t)r * vis.n_out] : nullptr);
    }
  }
  eng.reset();
  g_prompt_t0 = std::chrono::steady_clock::now();
  std::vector<float> l;
  if (in_text) {
    eng.set_media(ids.data(), ids.size(), &media, nullptr);
    l = eng.forward(ids.data(), (int)ids.size());
    eng.clear_media();
  } else {
    eng.forward(ids.data(), first);
    for (int o = 0; o < n_tok; o += eng.max_chunk)
      eng.forward_embd(&rows[(size_t)o * vis.n_out], std::min(eng.max_chunk, n_tok - o), false, false);
    l = eng.forward(&ids[first + n_tok], (int)ids.size() - first - n_tok);
  }
  const size_t n_prompt = ids.size();
  const std::vector<int> steps = lm_steps(eng, tok, l, lm);
  ids.insert(ids.end(), steps.begin(), steps.end() - 1);
  write_ref(image + ".ink", rows, n_tok, first, ids);
  printf("%s.ink.bin / .ids: %zu positions, the steps from REF_ALL_FROM=%zu\n", image.c_str(), ids.size(),
         n_prompt - 1);
  return 0;
}

// The clip's rows and the prompt around them; writes <clip>.g4a.bin and, once the steps' tokens are known, .g4a.ids.
struct AudioCase {
  std::vector<float> emb;
  int n_tok = 0, n_out = 0;
  std::vector<int> pre, post, forced;
  AudioCase(GemmaAudioEncoder& enc, const Tokenizer& tok, const std::string& clip) {
    const std::vector<float> s16 = audio::decode_16k_file(clip);
    if (const char* wv = getenv("ARC_AUDIO_WAV")) {  // (the decoded clip as 16-bit 16 kHz WAV: for llama.cpp, which reads no AAC)
      FILE* fw = fopen(wv, "wb");
      const uint32_t n = (uint32_t)s16.size() * 2, rate = 16000, br = 32000, chunk = 36 + n, fmt_len = 16;
      const uint16_t pcm = 1, ch = 1, align = 2, bits = 16;
      fwrite("RIFF", 1, 4, fw); fwrite(&chunk, 4, 1, fw); fwrite("WAVEfmt ", 1, 8, fw); fwrite(&fmt_len, 4, 1, fw);
      fwrite(&pcm, 2, 1, fw); fwrite(&ch, 2, 1, fw); fwrite(&rate, 4, 1, fw); fwrite(&br, 4, 1, fw);
      fwrite(&align, 2, 1, fw); fwrite(&bits, 2, 1, fw); fwrite("data", 1, 4, fw); fwrite(&n, 4, 1, fw);
      for (float v : s16) {
        const int16_t q = (int16_t)std::lround(std::clamp(v, -1.0f, 1.0f) * 32767.0f);
        fwrite(&q, 2, 1, fw);
      }
      fclose(fw);
    }
    emb = enc.encode(s16, n_tok);
    n_out = enc.out_dim();
    printf("audio %.1f s -> %d tokens\n", s16.size() / 16000.0, n_tok);
    pre = tok.encode("<bos><|turn>user\n<|audio>", true);
    post = tok.encode(
        "<audio|>Transcribe the speech in this audio exactly as spoken. Reply with the transcription only.<turn|>\n"
        "<|turn>model\n", true);
    if (const char* r = getenv("ARC_AUDIO_REPLY")) forced = tok.encode(r, false);
    if (const char* ef = getenv("ARC_AUDIO_EMB")) {  // (rows from a file in place of the encoder's, e.g. tools/gemma4a_ref)
      FILE* fe = fopen(ef, "rb");
      int h[3] = {0, 0, 0};
      if (!fe || fread(h, 4, 3, fe) != 3 || h[0] != n_tok || h[1] != n_out ||
          fread(emb.data(), 4, emb.size(), fe) != emb.size())
        throw std::runtime_error("ARC_AUDIO_EMB: not this clip's rows");
      fclose(fe);
      printf("rows from %s\n", ef);
      return;  // (the encoder's .g4a.bin kept)
    }
    FILE* fo = fopen((clip + ".g4a.bin").c_str(), "wb");
    int hdr[3] = {n_tok, n_out, (int)pre.size()};
    fwrite(hdr, 4, 3, fo);
    fwrite(emb.data(), 4, emb.size(), fo);
    fclose(fo);
  }
  void write_ids(const std::string& clip, const std::vector<int>& steps) const {
    std::vector<int> ids = pre;
    ids.insert(ids.end(), n_tok, 0);
    ids.insert(ids.end(), post.begin(), post.end());
    printf("prompt %zu tokens (REF_ALL_FROM=%zu), %zu steps\n", ids.size(), ids.size() - 1, steps.size());
    if (!steps.empty()) ids.insert(ids.end(), steps.begin(), steps.end() - 1);
    FILE* fo = fopen((clip + ".g4a.ids").c_str(), "wb");
    for (size_t i = 0; i < ids.size(); ++i) fprintf(fo, i ? ",%d" : "%d", ids[i]);
    fclose(fo);
  }
};

static int audio_main(Engine& eng, const char* mmproj, const std::string& clip) {
  const GgufFile mf(mmproj);
  if (mf.get_str("clip.audio.projector_type", mf.get_str("clip.projector_type", "")) == "qwen3a") {
    // (Qwen3-ASR's encoder alone: its rows as tools/ref_qwen3a writes them, <clip>.q3a.bin)
    AudioQwen3A enc(mmproj, eng);
    const std::vector<float> s16 = audio::decode_16k_file(clip);
    int n_tok = 0;
    std::vector<float> rows = enc.encode(s16, n_tok);
    rows = enc.encode(s16, n_tok);  // (the second run: kernels built)
    printf("audio %.1f s -> %d tokens, GPU encoder %.1f ms\n", s16.size() / 16000.0, n_tok, enc.encode_ms);
    FILE* fo = fopen((clip + ".q3a.bin").c_str(), "wb");
    if (!fo) throw std::runtime_error("cannot write " + clip + ".q3a.bin");
    fwrite(rows.data(), 4, rows.size(), fo);
    fclose(fo);
    return 0;
  }
  std::unique_ptr<GemmaAudioEncoder> enc;
  if (GgufFile(mmproj).get_str("clip.audio.projector_type", "") == "gemma4a") enc = std::make_unique<AudioGemma4A>(mmproj, eng);
  else enc = std::make_unique<AudioGemma4>(mmproj);
  if (enc->out_dim() != eng.hp.n_embd) throw std::runtime_error("the projector does not fit this model");
  Tokenizer tok(eng.gguf());
  const AudioCase c(*enc, tok, clip);
  eng.reset();
  eng.forward(c.pre.data(), (int)c.pre.size());
  for (int o = 0; o < c.n_tok;) {  // (causal pieces of max_chunk rows, as the server feeds audio)
    const int k = std::min(eng.max_chunk, c.n_tok - o);
    eng.forward_embd(c.emb.data() + (size_t)o * c.n_out, k, false, false);
    o += k;
  }
  std::vector<float> l = eng.forward(c.post.data(), (int)c.post.size());
  const char* lm = getenv("ARC_VIS_LM");
  FILE* fl = fopen(lm ? lm : (clip + ".g4a.lm").c_str(), "wb");
  std::vector<int> steps;
  std::string text;
  const int n_steps = c.forced.empty() ? 48 : (int)c.forced.size();
  for (int step = 0; step < n_steps; ++step) {
    const double mx = *std::max_element(l.begin(), l.end());
    double z = 0;
    for (float v : l) z += std::exp((double)v - mx);
    std::vector<float> lp(l.size());
    for (size_t i = 0; i < l.size(); ++i) lp[i] = (float)(l[i] - mx - std::log(z));
    fwrite(lp.data(), 4, lp.size(), fl);
    const int t = c.forced.empty() ? (int)(std::max_element(l.begin(), l.end()) - l.begin()) : c.forced[step];
    steps.push_back(t);
    text += tok.piece((int)(std::max_element(l.begin(), l.end()) - l.begin()));  // (its own choice, also when forced)
    l = eng.forward(&t, 1);
  }
  fclose(fl);
  printf("model: %s\n", text.c_str());
  c.write_ids(clip, steps);
  return 0;
}

// Whether this program has an encoder for the pair, read from the two files before the model loads (a whole model took
// minutes to load, then "not a Gemma 4 vision projector"); throws with the pairs it takes
static void check_pair(const GgufFile& model, const GgufFile& proj, bool audio) {
  const std::string arch = model.get_str("general.architecture", "");
  const std::string image = proj.get_str("clip.vision.projector_type", proj.get_str("clip.projector_type", ""));
  const std::string sound = proj.get_str("clip.audio.projector_type", proj.get_str("clip.projector_type", ""));
  const bool gemma = arch == "gemma4", qwen = arch.rfind("qwen", 0) == 0;
  if (audio ? (gemma && (sound == "gemma4a" || sound == "gemma4ua")) || (qwen && sound == "qwen3a")
            : (gemma && image == "gemma4v") || (qwen && VisionQwen3VL::usable(proj)) ||
                  VisionInkling2::usable(proj) ||  // (these three's encoders with any model that loads)
                  VisionGlimmer::usable(proj) || VisionPixtral::usable(proj))
    return;
  const std::string have = audio ? sound : image;
  throw std::runtime_error("vision_testz has no " + std::string(audio ? "audio" : "image") + " test for this model (" +
                           arch + ") with a projector of type \"" + (have.empty() ? "none" : have) +
                           "\". It takes, for images: Gemma 4 with its gemma4v projector; Qwen3.5, 3.6, 3.8, Qwen4 and "
                           "Flash Next with their qwen3vl_merger one; an inkling2v, muse-glimmer or NemoChonk's "
                           "pixtral one with any model; for audio: "
                           "Gemma 4 with gemma4a or gemma4ua, Qwen3-ASR with qwen3a");
}

int main(int argc, char** argv) {
  if (argc < 4) {
    zlog::eprintf("usage: vision_testz model.gguf mmproj.gguf image.(png|jpg) [max_tokens]\n");
    return 1;
  }
  try {
    EngineOptions eo;
    eo.ctx = getenv("ARC_VIS_CTX") ? atoi(getenv("ARC_VIS_CTX")) : 4096;  // (ARC_VIS_CTX: another context, e.g. a server's)
    eo.min_chunk = 2048;  // (an image in one chunk, as the server sets for Gemma with an image projector)
    std::string ext = std::filesystem::path(argv[3]).extension().string();
    for (char& c : ext) c = (char)tolower((unsigned char)c);
    const bool audio = ext != ".png" && ext != ".jpg" && ext != ".jpeg" && ext != ".webp" && ext != ".bmp" && ext != ".gif";
    check_pair(GgufFile(argv[1]), GgufFile(argv[2]), audio);
    if (audio && getenv("ARC_AUDIO_PREP")) {  // (gemma4ua on the CPU: the reference's files without the GPU)
      AudioGemma4 enc(argv[2]);
      const GgufFile mf(argv[1]);
      const Tokenizer tok(mf);
      const AudioCase c(enc, tok, argv[3]);
      c.write_ids(argv[3], c.forced);
      return 0;
    }
    int gpus = 1;
    bool layer = false, in_text = false, no_image = false;
    for (int i = 4; i < argc; ++i) {
      const std::string a = argv[i];
      if (a == "--gpus" && i + 1 < argc) gpus = atoi(argv[++i]);
      else if (a == "--split" && i + 1 < argc) layer = std::string(argv[++i]) == "layer";
      else if (a == "--inline") in_text = true;
      else if (a == "--no-image") no_image = true;
      else if (a == "--compare") g_compare = true;
      else if (a == "--ask" && i + 1 < argc) g_ask = argv[++i];
      else if (a == "--steps" && i + 1 < argc) g_steps = std::max(1, atoi(argv[++i]));
    }
    // (the encoders' room, as the server keeps it: without it the expert cache took that memory, a 1,980-token picture
    //  went past Windows' budget on two simulated GPUs, and the driver stood still: src/driver_watch.h)
    const int img_max = argc > 4 && argv[4][0] != '-' ? atoi(argv[4]) : 0;
    eo.stream_reserve =
        encoder_gpu_bytes(GgufFile(argv[1]).get_str("general.architecture", ""), GgufFile(argv[2]), img_max);
    std::unique_ptr<TpEngine> tp;
    std::unique_ptr<PpEngine> pp;
    std::unique_ptr<Engine> one;
    if (gpus > 1 && layer) pp.reset(new PpEngine(argv[1], eo, gpus)), pp->serve();
    else if (gpus > 1) tp.reset(new TpEngine(argv[1], eo, gpus)), tp->serve();
    else one.reset(new Engine(argv[1], eo));
    Engine& eng = tp ? tp->shard(0) : pp ? pp->last() : *one;
    if (audio) return audio_main(eng, argv[2], argv[3]);
    const ImageRGB im = read_image(argv[3]);
    if (VisionQwen3VL::usable(GgufFile(argv[2])))
      return qwen_main(eng, argv[2], im, argv[3], in_text, no_image, img_max);
    if (VisionInkling2::usable(GgufFile(argv[2]))) return inkling_main(eng, argv[2], im, argv[3], img_max, in_text);
    if (VisionGlimmer::usable(GgufFile(argv[2])) || VisionPixtral::usable(GgufFile(argv[2])))
      return glimmer_main(eng, argv[2], im, argv[3], img_max);
    VisionGemma4V vis(argv[2], eng);
    if (img_max > 0) vis.min_tokens = vis.max_tokens = img_max;
    int n_tok, W, H;
    vis.plan(im.w, im.h, W, H);
    std::vector<float> gpu = vis.encode(im, n_tok);
    eng.profile = getenv("ARC_PROF") != nullptr;  // (ARC_PROF=1: GPU time per kernel of the second run)
    gpu = vis.encode(im, n_tok);  // (the second run: kernels built)
    printf("image %dx%d -> %dx%d, %d tokens, GPU encoder %.1f ms\n", im.w, im.h, W, H, n_tok, vis.encode_ms);
    if (eng.profile) {
      print_profile(eng);
    }
    write_g4v(argv[3], gpu, n_tok, vis.n_out, img::resize_bicubic(im, W, H));
    const char* lm = getenv("ARC_VIS_LM");
    if (lm || g_compare) {
      Tokenizer tok(eng.gguf());
      std::vector<int> forced;
      if (const char* ff = getenv("ARC_VIS_LM_FORCE")) {
        FILE* f = fopen(ff, "rb");
        if (!f) throw std::runtime_error("cannot open ARC_VIS_LM_FORCE");
        for (int t; fread(&t, 4, 1, f) == 1;) forced.push_back(t);
        fclose(f);
      }
      // (ARC_VIS_EMB: embeddings from a file for the model run, e.g. tools/gemma4v_ref REF_VOUT; the .g4v.bin above
      //  keeps the encoder's own)
      if (const char* ef = getenv("ARC_VIS_EMB")) {
        FILE* f = fopen(ef, "rb");
        int hd[3] = {0, 0, 0};
        if (!f || fread(hd, 4, 3, f) != 3 || hd[0] != n_tok || hd[1] != vis.n_out ||
            fread(gpu.data(), 4, gpu.size(), f) != gpu.size())
          throw std::runtime_error("ARC_VIS_EMB: not this image's embeddings");
        fclose(f);
      }
      const std::vector<int> pre = tok.encode("<bos><|turn>user\n<|image>", true);
      const std::vector<int> post = tok.encode("<image|>" + g_ask + ".<turn|>\n<|turn>model\n", true);
      const auto answer = [&](const std::vector<float>& e) {
        eng.reset();
        eng.forward(pre.data(), (int)pre.size());
        // (E2B / E4B, with per-layer embeddings, read an image causally, as the server does; the others both ways)
        eng.forward_embd(e.data(), n_tok, eng.hp.n_ple == 0, false);
        return std::vector<float>(eng.forward(post.data(), (int)post.size()));
      };
      if (g_compare)
        return compare_forms(eng, tok, [&](double& ms) {
          int n = 0;
          std::vector<float> e = vis.encode(im, n);
          ms = vis.encode_ms;
          return e;
        }, answer);
      std::vector<float> l = answer(gpu);
      FILE* fl = fopen(lm, "wb");
      FILE* ft = fopen((std::string(lm) + ".tok").c_str(), "wb");
      std::string text;
      for (int step = 0; step < g_steps; ++step) {
        const double mx = *std::max_element(l.begin(), l.end());
        double z = 0;
        for (float v : l) z += std::exp((double)v - mx);
        std::vector<float> lp(l.size());
        for (size_t i = 0; i < l.size(); ++i) lp[i] = (float)(l[i] - mx - std::log(z));
        fwrite(lp.data(), 4, lp.size(), fl);
        const int t = step < (int)forced.size() ? forced[step] : (int)(std::max_element(l.begin(), l.end()) - l.begin());
        fwrite(&t, 4, 1, ft);
        text += tok.piece(t);
        l = eng.forward(&t, 1);
      }
      fclose(fl);
      fclose(ft);
      printf("model: %s\n", text.c_str());
    }
  } catch (const std::exception& e) {
    zlog::eprintf("error: %s\n", e.what());
    return 1;
  }
  return 0;
}
