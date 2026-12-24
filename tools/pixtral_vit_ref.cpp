// f32 CPU reference of NemoChonk's image encoder (mmproj projector type pixtral), written from the mmproj and what
// llama.cpp's tools/mtmd does with it (models/pixtral.cpp, mtmd_image_preprocessor_longest_edge):
//   - the picture's longer side brought down to 1,540 pixels, both sides up to a multiple of 28, resized by OpenCV's
//     bicubic (a = -0.75, 4 x 4 pixels) without rounding; past REF_MAX tokens (2,048, the server's) made smaller;
//   - patches of 14 x 14, (p / 255 - mean) / std, through the patch matrix; an RMS norm (pre_ln);
//   - 30 layers, no biases: x += attention(ln1(x)) . out, y = ln2(x), x += (silu(y . gate) * (y . up)) . down, RMS
//     norms; every patch sees every other; heads of 128 turned by 2-D rotary positions, neighbouring dims a pair: pair
//     i of the first 32 by row * 10000^(-2i / 64), of the last 32 by column * 10000^(-(2i + 1) / 64);
//   - an RMS norm (mm.input_norm); each 2 x 2 group of patches one row of 8,192 values, channel first (value c of patch
//     s at c * 4 + s), . patch_merger; then gelu_tanh(x . mm1) . mm2; [IMG_BREAK]'s embedding after every row of tokens
//     but the last.
// Compares with what bin/vision_testz.exe writes (<image>.g4v.bin, and the picture before its resize <image>.g4v.rgb).
// REF_VOUT=file writes the embeddings as vision_testz does, for its ARC_VIS_EMB (the model's KL on them).
// usage: pixtral_vit_ref mmproj.gguf image.png   (after: vision_testz model.gguf mmproj.gguf image.png)
#include "ref_vit.h"

namespace {

// a [M][K] . W^T
Vec linear(const std::string& name, const Vec& a, int M) { return apply(load_lin(name), a, M); }

// one pixel of the resized picture, the 4 x 4 pixels around it weighed (cv::resize, INTER_CUBIC)
float cubic(const std::vector<uint8_t>& px, int w, int h, double x, double y, int c) {
  auto weigh = [](double t) {  // (the distance to a pixel)
    const double a = -0.75, d = std::fabs(t);
    return d <= 1 ? ((a + 2) * d - (a + 3)) * d * d + 1 : d < 2 ? ((a * d - 5 * a) * d + 8 * a) * d - 4 * a : 0.0;
  };
  const int x0 = (int)std::floor(x), y0 = (int)std::floor(y);
  double v = 0;
  for (int j = y0 - 1; j <= y0 + 2; ++j)
    for (int i = x0 - 1; i <= x0 + 2; ++i)
      v += weigh(x - i) * weigh(y - j) *
           px[((size_t)std::clamp(j, 0, h - 1) * w + std::clamp(i, 0, w - 1)) * 3 + c];
  return (float)v;
}

int run(const char* mmproj, const std::string& img) {
  const auto t0 = Clk::now();
  GgufFile f(mmproj);
  G = &f;
  if (f.get_str("clip.vision.projector_type", f.get_str("clip.projector_type", "")) != "pixtral")
    throw std::runtime_error("not a pixtral mmproj");
  int w, h;
  const std::vector<uint8_t> px = read_rgb(img, w, h);
  const int E = (int)f.get_int("clip.vision.embedding_length", 0);
  const int nh = (int)f.get_int("clip.vision.attention.head_count", 0), hd = E / nh;
  const int P = (int)f.get_int("clip.vision.patch_size", 0), L = (int)f.get_int("clip.vision.block_count", 0);
  const int F = (int)f.get_int("clip.vision.spatial_merge_size", 2), K0 = 3 * P * P, U = P * F, S = F * F;
  const int edge = (int)f.get_int("clip.vision.preproc_image_size", 0);
  const float eps = (float)f.get_float("clip.vision.attention.layer_norm_epsilon", 1e-5);
  const double base = f.get_float("clip.rope.freq_base", 10000.0);
  // the grid of tokens
  int sw = w, sh = h;
  if (std::max(w, h) > edge) {
    const double r = (double)std::max(w, h) / edge;
    sw = std::max(1, (int)std::nearbyint(w / r)), sh = std::max(1, (int)std::nearbyint(h / r));
  }
  int gw = (sw + U - 1) / U, gh = (sh + U - 1) / U;
  const int cap = getenv("REF_MAX") ? atoi(getenv("REF_MAX")) : 2048;
  if (gw * gh > cap) {
    const double b = std::sqrt((double)sw * sh / ((double)cap * U * U));
    gw = std::max(1, (int)std::floor(sw / b / U)), gh = std::max(1, (int)std::floor(sh / b / U));
    if (gw * gh > cap) (gw > gh ? gw : gh) = std::max(1, cap / std::min(gw, gh));
  }
  const int nx = gw * F, ny = gh * F, N = nx * ny, W = nx * P, H = ny * P;
  const auto *mean = f.get_floats("clip.vision.image_mean"), *dev = f.get_floats("clip.vision.image_std");
  if (!mean || !dev || mean->size() < 3 || dev->size() < 3) throw std::runtime_error("no image_mean / image_std");
  // patches in raster order, each (channel, row, column)
  Vec pp((size_t)N * K0);
#pragma omp parallel for schedule(static)
  for (int n = 0; n < N; ++n)
    for (int c = 0; c < 3; ++c)
      for (int r = 0; r < P; ++r)
        for (int q = 0; q < P; ++q) {
          const int y = n / nx * P + r, x = n % nx * P + q;
          const float v = W == w && H == h ? (float)px[((size_t)y * w + x) * 3 + c]
                                           : cubic(px, w, h, (x + 0.5) * w / W - 0.5, (y + 0.5) * h / H - 0.5, c);
          pp[(size_t)n * K0 + (c * P + r) * P + q] = (v / 255.0f - (float)(*mean)[c]) / (float)(*dev)[c];
        }
  auto norm = [&](Vec& x, const std::string& name) { rms(x.data(), x.size() / E, E, tensor(name).data(), eps); };
  Vec x((size_t)N * E);
  gemm(pp.data(), N, K0, tensor("v.patch_embd.weight").data(), E, x.data());
  norm(x, "v.pre_ln.weight");
  auto rope = [&](float* r, int row, int col) {
    for (int i = 0; i < hd / 2; ++i) {  // (pair i: dims 2 i, 2 i + 1)
      const int q = hd / 4;
      const double a = i < q ? row * std::pow(base, -2.0 * i / (hd / 2))
                             : col * std::pow(base, -(2.0 * (i - q) + 1) / (hd / 2));
      const float c = (float)std::cos(a), s = (float)std::sin(a), u = r[2 * i], v = r[2 * i + 1];
      r[2 * i] = u * c - v * s;
      r[2 * i + 1] = u * s + v * c;
    }
  };
  for (int il = 0; il < L; ++il) {
    const std::string b = "v.blk." + std::to_string(il) + ".";
    Vec t = x;
    norm(t, b + "ln1.weight");
    const Vec q = linear(b + "attn_q", t, N), k = linear(b + "attn_k", t, N), v = linear(b + "attn_v", t, N);
    Vec o((size_t)N * E);
    for (int hh = 0; hh < nh; ++hh) {
      Vec qh((size_t)N * hd), kh(qh.size()), vh(qh.size()), oh(qh.size());
#pragma omp parallel for schedule(static)
      for (int p = 0; p < N; ++p) {
        const size_t src = (size_t)p * E + hh * hd, dst = (size_t)p * hd;
        memcpy(&qh[dst], &q[src], hd * 4), memcpy(&kh[dst], &k[src], hd * 4), memcpy(&vh[dst], &v[src], hd * 4);
        rope(&qh[dst], p / nx, p % nx), rope(&kh[dst], p / nx, p % nx);
        for (int d = 0; d < hd; ++d) qh[dst + d] /= std::sqrt((float)hd);  // (attention() does not scale)
      }
      attention(qh.data(), kh.data(), vh.data(), N, hd, oh.data(), false);
      for (int p = 0; p < N; ++p) memcpy(&o[(size_t)p * E + hh * hd], &oh[(size_t)p * hd], hd * 4);
    }
    Vec a = linear(b + "attn_out", o, N);
    for (size_t i = 0; i < x.size(); ++i) x[i] += a[i];
    t = x;
    norm(t, b + "ln2.weight");
    Vec g = linear(b + "ffn_gate", t, N);
    const Vec u = linear(b + "ffn_up", t, N);
    for (size_t i = 0; i < g.size(); ++i) g[i] = g[i] / (1.0f + std::exp(-g[i])) * u[i];
    a = linear(b + "ffn_down", g, N);
    for (size_t i = 0; i < x.size(); ++i) x[i] += a[i];
    zlog::eprintf("\rlayer %d / %d", il + 1, L);
  }
  norm(x, "mm.input_norm.weight");
  const int M = gw * gh;
  Vec g((size_t)M * S * E);
  for (int m = 0; m < M; ++m)
    for (int s = 0; s < S; ++s) {
      const size_t n = (size_t)(m / gw * F + s / F) * nx + m % gw * F + s % F;
      for (int c = 0; c < E; ++c) g[(size_t)m * S * E + (size_t)c * S + s] = x[n * E + c];
    }
  Vec y = linear("mm.1", linear("mm.patch_merger", g, M), M);
  for (float& v : y) v = gelu_tanh(v);
  y = linear("mm.2", y, M);
  const Vec brk = tensor("v.token_embd.img_break");
  const int no = (int)brk.size();
  Vec ref;
  for (int r = 0; r < gh; ++r) {
    if (r) ref.insert(ref.end(), brk.begin(), brk.end());
    ref.insert(ref.end(), y.begin() + (size_t)r * gw * no, y.begin() + (size_t)(r + 1) * gw * no);
  }
  zlog::eprintf("\rf32 reference in %.1f s (%d x %d tokens; matrix products %.1f s, attention %.1f s)\n",
                std::chrono::duration<double>(Clk::now() - t0).count(), gw, gh, t_gemm, t_att);
  compare(img, ref, (int)(ref.size() / no), no);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    zlog::eprintf("usage: pixtral_vit_ref mmproj.gguf image.png\n");
    return 1;
  }
  try {
    return run(argv[1], argv[2]);
  } catch (const std::exception& e) {
    zlog::eprintf("pixtral_vit_ref: %s\n", e.what());
    return 1;
  }
}
