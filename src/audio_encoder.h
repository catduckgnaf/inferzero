// An audio encoder of a language model, as the server holds it: 16 kHz samples -> n_tok x out_dim() embeddings, the
// rows the model reads in place of the clip (zero/audio_qwen3a.h).
#pragma once
#include <cstddef>
#include <vector>

class AudioEncoder {
 public:
  virtual ~AudioEncoder() = default;
  virtual int out_dim() const = 0;
  virtual size_t token_count(size_t samples) const = 0;
  virtual std::vector<float> encode(const std::vector<float>& s, int& n_tok) = 0;
};
