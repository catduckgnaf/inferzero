// Media parts of a chat prompt. Included inside class Server.
  struct ChatMedia {
    std::vector<std::string> urls;
    std::vector<std::vector<uint8_t>> clips;
    size_t ki = 0, ka = 0;
    bool empty() const { return urls.empty() && clips.empty(); }
    // Consume a part only at the placeholder emitted by this model's template.
    bool take(int t, int img_tok, int aud_tok, bool& is_img, std::vector<uint8_t>& bytes) {
      is_img = t == img_tok && ki < urls.size();
      if (!is_img && !(t == aud_tok && ka < clips.size())) return false;
      if (is_img) {
        std::string f;
        const std::string& u = urls[ki++];
        bytes = files::store().resolve(u, f) ? std::vector<uint8_t>(f.begin(), f.end()) : img::from_data_url(u);
      } else {
        bytes = std::move(clips[ka++]);
      }
      return true;
    }
  };
  struct MissingEncoder : std::runtime_error { using std::runtime_error::runtime_error; };
  ChatMedia chat_media(const Json& messages) const {
    ChatMedia media;
    for (const Json& m : messages.items())
      for (const Json& part : m["content"].items()) {
        const std::string ty = part["type"].str();
        if (ty == "image_url" || ty == "image") {
          const Json& u = part[ty];
          media.urls.push_back(u.is_string() ? u.str() : part["image_url"]["url"].str());
        } else if (ty == "input_audio" || ty == "audio") {
          // OpenAI: {"input_audio": {"data": <base64>, "format": "wav" | "mp3" ...}}; a data URL also works
          const Json& a = part[ty == "audio" ? "audio" : "input_audio"];
          const std::string d = a.is_string() ? a.str() : a["data"].str();
          std::string f;  // (the web UI's saved file: "/files/<id>", tools/server_files.h)
          if (files::store().resolve(d, f)) media.clips.emplace_back(f.begin(), f.end());
          else media.clips.push_back(d.rfind("data:", 0) == 0 ? img::from_data_url(d) : img::base64_decode(d));
        }
      }
    if (!media.urls.empty() && (!has_vision() || img_tok_ < 0))
      throw MissingEncoder("this model was loaded without an image encoder (mmproj)");
    if (!media.clips.empty() && !has_audio())
      throw MissingEncoder("this model was loaded without an audio encoder (mmproj with audio)");
    return media;
  }
  struct ImgSpan {
    size_t start;
    int n;
    std::shared_ptr<std::vector<float>> embd;
    bool causal = false;
    int gw = 0, gh = 0;  // Qwen images: grid for the M-RoPE positions
  };

  // Both callers plan the decoded media. Generation also encodes it and checks the plan before caching it.
  MediaEmb prepare_medium(bool image, const std::vector<uint8_t>& bytes, bool encode) {
    MediaEmb m;
    int actual = 0;
    const auto t0 = clk::now();
    if (image) {
      const auto im = img::decode(bytes);
      int w, h;
      m.rows = qvision_ ? qvision_->plan(im.w, im.h, w, h) : vision_->plan(im.w, im.h, w, h);
      if (encode) {
        m.e = std::make_shared<std::vector<float>>(
            qvision_ ? qvision_->encode(im, actual, m.gw, m.gh) : vision_->encode(im, actual));
        zlog::eprintf("image %dx%d -> %d tokens, encoded in %.0f ms\n", im.w, im.h, actual, ms_since(t0));
      }
    } else {
      const auto samples = audio::decode_16k(bytes);
      m.rows = (int)audio_->token_count(samples.size());
      if (encode) {
        m.e = std::make_shared<std::vector<float>>(audio_->encode(samples, actual));
        zlog::eprintf("audio %.1f s -> %d tokens, decoded and encoded in %.0f ms\n",
                      samples.size() / 16000.0, actual, ms_since(t0));
      }
    }
    if (encode) {
      const int width = image ? (qvision_ ? qvision_->n_out : vision_->out_dim()) : audio_->out_dim();
      if (actual != m.rows || m.e->size() != (size_t)m.rows * width)
        throw std::runtime_error(std::string(image ? "image" : "audio") + " encoder planned " + std::to_string(m.rows) +
                                 " rows of width " + std::to_string(width) + ", returned " + std::to_string(actual) +
                                 " rows and " + std::to_string(m.e->size()) + " values");
    }
    return m;
  }

  // With spans, replace placeholders with the actual input positions. Counting visits the same
  // positions without allocating embeddings or touching the engine or its media cache.
  size_t expand_media(ChatMedia media, std::vector<int>& ids, std::vector<ImgSpan>* spans = nullptr) {
    if (media.empty()) return ids.size();
    size_t count = 0;
    std::vector<int> expanded;
    auto append = [&](int token, size_t n = 1) {
      count += n;
      if (spans) expanded.insert(expanded.end(), n, token);
    };
    for (int t : ids) {
      bool image;
      std::vector<uint8_t> bytes;
      if (!media.take(t, img_tok_, aud_tok_, image, bytes)) { append(t); continue; }
      MediaEmb m;
      uint64_t hash = 0;  // (spans: the medium's, for its rows' placeholder ids)
      if (spans) {
        uint64_t h = 1469598103934665603ull;
        for (uint8_t b : bytes) h = (h ^ b) * 1099511628211ull;
        if (!image) h ^= 0x5bd1e995ull;
        auto it = img_cache_.find(h);
        if (it == img_cache_.end()) {
          m = prepare_medium(image, bytes, true);
          if (img_cache_.size() > 64 || img_cache_bytes_ + m.e->size() * 4 > (512u << 20)) {
            img_cache_.clear();
            img_cache_bytes_ = 0;
          }
          img_cache_bytes_ += m.e->size() * 4;
          img_cache_.emplace(h, m);
        } else {
          m = it->second;
        }
        hash = h;
      } else {
        m = prepare_medium(image, bytes, false);
      }
      const int beg = image ? img_beg_ : aud_beg_, end = image ? img_end_ : aud_end_;
      if (beg >= 0) append(beg);
      // (Inkling 2, Muse Glimmer, NemoChonk: a picture's rows take positions like text's, no grid. Glimmer's took
      //  Qwen's M-RoPE grid until 2026-12-20, before it was released: the text after a picture sat n - max(gw, gh)
      //  positions back, over the picture's, and the answers ignored the question and looped)
      const bool plain_pos = ink_ || glim_ || chonk_;
      if (spans)
        spans->push_back({count, m.rows, m.e, !image || qvision_ != nullptr || eng_.hp.n_ple != 0,
                          plain_pos ? 0 : m.gw, plain_pos ? 0 : m.gh});
      // placeholder ids: identical media (encoded to the same token count) match in the prefix cache. Each row takes
      // other bits of the 64-bit hash, so two pictures do not match by chance in 30 bits
      for (int r = 0; r < m.rows; ++r) {
        if (!spans) { append(0); continue; }
        uint64_t z = (hash ^ ((uint64_t)m.rows * 0x9e3779b97f4a7c15ull)) + (uint64_t)(r % 4) * 0x9e3779b97f4a7c15ull;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        append(-1 - (int)((z ^ (z >> 31)) & 0x3fffffff));
      }
      if (end >= 0) append(end);
    }
    if (spans) ids.swap(expanded);
    return count;
  }
