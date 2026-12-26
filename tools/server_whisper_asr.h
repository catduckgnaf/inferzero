// Qwen3-ASR in the speech service: loading Qwen3-ASR (zero/asr_qwen3.h), which model a request names,
// and running it into a whisper::Result. A part of class srvwh::Service (tools/server_whisper.h), included inside
// the class body (its private part): not a header of its own. docs/qwen3-asr.md.

 public:
  // ---------------------------------------------------------------- Qwen3-ASR next to Whisper (--asr)
  // zero/asr_qwen3.h on its own engine: a request (or a transcript's options) with "model" naming it ("qwen3-asr",
  // asr_id) is transcribed by it instead of Whisper. Its context holds parts of up to kAsrPartSeconds (longer audio is
  // cut at the quietest point near each; a meeting's tracks at pauses, kAsrTrackPartSeconds); one segment per part
  // (the model gives no timestamps).
  static constexpr int kAsrCtx = 6144;  // (f16 K and V: ~0.7 GB; shorter parts below instead of more GPU memory)
  // (a part's context: its audio (13 tokens a second), the system turn (glossary and prompt, cut to
  //  kAsrContextTokens), ~50 tokens of template and its text (speech 4.5-6 tokens a second, 7 kept free); split may
  //  cut 5 s past kAsrPartSeconds. 360-s parts left ~1,400 tokens for 6 minutes of text: their ends were lost)
  static constexpr int kAsrContextTokens = 512;
  static constexpr int kAsrTextPerSecond = 7;
  static constexpr double kAsrPartSeconds = 240;
  static_assert((kAsrPartSeconds + 5) * (AudioQwen3A::kChunkTok + kAsrTextPerSecond) + kAsrContextTokens + 64 <= kAsrCtx);
  // (a meeting's tracks: each cut at pauses into parts of about this long, so their segments interleave by time
  //  instead of 4-minute monologues one track after the other)
  static constexpr double kAsrTrackPartSeconds = 25;
  // (parts of a clip decoded together, a slot each: every step reads the weights once for all of them; a slot is a KV
  //  cache of kAsrCtx, ~0.66 GiB. The 14:09 recording in 4 parts: decoding 105.0 -> 55.4 s, the same text)
  static constexpr int kAsrSlots = 4;
  std::string asr_id;  // "qwen3-asr-1.7b"; empty: not loaded
  int asr_parts() const { return asr_eng_ ? q3asr::batch_parts(*asr_eng_) : 0; }
  // slots: parts decoded together (1-kAsrSlots; 0: up to kAsrSlots while the slots past the first take at most 15 % of
  // the GPU share less Engine::driver_slack(), the rest is the chat model's)
  void load_asr(const std::string& gguf, const std::string& kernel_dir, int slots = 0) {
    if (q3asr::find_mmproj(gguf).empty()) throw std::runtime_error("no Qwen3-ASR mmproj (projector qwen3a) next to " + gguf);
    EngineOptions eo;
    eo.ctx = kAsrCtx;
    eo.kernel_dir = kernel_dir;
    // (the GEMM form decoded just in time per 512-token chunk, not kept: 1.37 GiB less, the prompt as fast (2048
    //  tokens 927 vs 938 tok/s), KL unchanged; the 2:34 recording 24.0 s vs 29.3 s, the same text)
    eo.w8_budget_gb = 0;
    eo.side = true;  // (the chat model's ARC_BATCH default stays its own, Engine::init)
    eo.chunk = 512;
    // (kept only once all of it loaded: a throw frees what was made, the service goes on with Whisper alone)
    auto eng = std::make_unique<Engine>(gguf, eo);
    if (!eng->hp.qwen3) throw std::runtime_error(gguf + ": not a Qwen3-ASR text model");
    int ns = slots > 0 ? std::min(slots, kAsrSlots) : kAsrSlots;
    if (slots <= 0) {
      const double share = (double)eng->device_mem() - Engine::driver_slack();
      const double per = (double)(eng->slot_bytes(eng->ctx) - eng->snapshot_bytes());
      while (ns > 1 && (ns - 1) * per > 0.15 * share) --ns;
    }
    if (ns > 1) eng->add_slots(ns);
    const std::string mm = q3asr::find_mmproj(gguf, eng->hp.n_embd);  // (several: the one as wide as the model first)
    auto enc = std::make_unique<AudioQwen3A>(mm, *eng);
    if (enc->out_dim() != eng->hp.n_embd)
      throw std::runtime_error(mm + ": audio rows of " + std::to_string(enc->out_dim()) + ", " + gguf + " takes " +
                               std::to_string(eng->hp.n_embd) + " (the mmproj of another Qwen3-ASR size)");
    {  // (the encoder loads its weights and kernels on its first clip: here, not in the user's first transcript, which
       //  it made ~3.6 s slower: 60 s of a recording, encoder 4.1 s instead of 0.5)
      int nt = 0;
      enc->encode(std::vector<float>(16000, 0.0f), nt);
    }
    auto tok = std::make_unique<Tokenizer>(eng->gguf());
    asr_bytes_ = eng->gpu_bytes + AudioQwen3A::gpu_bytes(GgufFile(mm));
    asr_eng_ = std::move(eng);
    asr_enc_ = std::move(enc);
    asr_tok_ = std::move(tok);
    asr_gguf_ = gguf;  // (set_loaded loads it again from these)
    asr_slots_ = slots;
    snap();
    std::string n = std::filesystem::path(gguf).stem().string();
    for (char& c : n) c = (char)tolower((unsigned char)c);
    const size_t q = n.find("-q");  // (the quantization suffix: -q8_0, -q4_k_m ...)
    if (q != std::string::npos && q > 0) n.resize(q);
    asr_id = n;
  }
  // a "model" field naming Qwen3-ASR
  bool names_asr(std::string m) const {
    for (char& c : m) c = (char)tolower((unsigned char)c);
    return m.find("qwen3-asr") != std::string::npos || (!asr_id.empty() && m == asr_id);
  }
  // a "model" field naming Whisper itself ("whisper", its id); OpenAI's generic "whisper-1" is not: it takes the default
  bool names_whisper(std::string m) const {
    for (char& c : m) c = (char)tolower((unsigned char)c);
    // (id is empty with Qwen3-ASR alone: a request without a model is not one naming Whisper)
    return m == "whisper" || (!id.empty() && m == id) || m.rfind("whisper-large", 0) == 0 || m.rfind("faster-whisper", 0) == 0;
  }

 private:
  // Qwen3-ASR on 16 kHz samples as a whisper::Result: a segment per part (its time span; its language's code, Malay
  // as Indonesian when the request's languages have id and not ms: the model often names Indonesian speech Malay);
  // the progress callback after each part and about once a second while it decodes (false stops it: the text so far
  // is kept). The engine's calls take the Whisper engine's turn and the GPU lock, as Whisper's windows do; the engine
  // itself is held a group of parts at a time (asr_parts() of them decoded together, q3asr::transcribe_ranges; asr_turn:
  // a queued job lets a waiting clip or /v1/audio request in between its groups). pause_parts > 0: parts cut at pauses
  // once about that long (a meeting's track). A group that fails is tried once more from its first part not yet given
  // to on_part; then, with error, the segments so far are returned and error says what failed (else it throws).
  whisper::Result asr_run(const std::vector<float>& audio, const whisper::Options& opt, const whisper::Progress& cb,
                          bool queued = false, std::string* error = nullptr, double pause_parts = 0) {
    using clk = std::chrono::steady_clock;
    if (!asr_eng_) throw std::runtime_error("Qwen3-ASR is unloaded (the web UI's Settings load it again)");
    whisper::Result r;
    r.duration = (double)audio.size() / 16000;
    auto has = [&](const char* code) {
      const std::string l = "," + opt.language + ",";
      return l.find("," + std::string(code) + ",") != std::string::npos;
    };
    q3asr::Options o;
    std::string context = opt.terms;
    if (!opt.initial_prompt.empty()) context += (context.empty() ? "" : "\n") + opt.initial_prompt;
    if (std::vector<int> ids = asr_tok_->encode(context, false); (int)ids.size() > kAsrContextTokens) {
      ids.resize(kAsrContextTokens);  // (the glossary first, then the prompt: its end goes)
      context = asr_tok_->decode(ids);
      size_t i = context.size();  // (no UTF-8 character cut in two)
      while (i > 0 && ((unsigned char)context[i - 1] & 0xC0) == 0x80) --i;
      if (i > 0) {
        const unsigned char c = (unsigned char)context[i - 1];
        const size_t n = c < 0x80 ? 1 : c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : 2;
        if (i - 1 + n > context.size()) context.resize(i - 1);
      }
      zlog::eprintf("asr: the glossary and prompt cut to their first %d tokens\n", kAsrContextTokens);
    }
    o.context = context;
    // (the language: one code fixes it, the model's own "language X<asr_text>"; a list fixes its first, "id,en":
    //  Indonesian, whose text keeps the English words and terms as said (a 26-min meeting: the same jargon as
    //  detected, which named 6 of its 7 parts Malay); auto: the model names it per part)
    if (!opt.language.empty() && opt.language != "auto")
      o.language = q3asr::language_name(opt.language.substr(0, opt.language.find(',')));
    o.gpu = [this](const std::function<void()>& f) { turn_.run(false, [&] { gpu_turn(f); }); };
    double done = 0;
    bool stop = false;
    size_t next = 0;  // (the first part not given to on_part yet)
    auto last = clk::now();
    o.on_part = [&](const q3asr::Part& p) {
      ++next;
      done = p.end;
      if (p.cut)
        zlog::eprintf("asr: %.1f-%.1f s: no room left to decode (%d audio tokens, %d tokens): its text's end is lost\n",
                p.start, p.end, p.audio_tokens, p.tokens);
      if (!p.text.empty()) {
        whisper::Segment g;
        g.start = p.start;
        g.end = p.end;
        g.text = " " + p.text;
        g.lang = q3asr::language_code(p.language);
        if (g.lang == "ms" && has("id") && !has("ms")) g.lang = "id";
        r.segments.push_back(std::move(g));
      }
      if (cb && !stop) stop = !cb(done, r.duration, r.segments);
      last = clk::now();
    };
    o.cancelled = [&] {
      if (!stop && cb && clk::now() - last > std::chrono::seconds(1)) {
        stop = !cb(done, r.duration, r.segments);
        last = clk::now();
      }
      return stop;
    };
    const auto parts = q3asr::parts_at_pauses(audio, pause_parts, kAsrPartSeconds);
    double enc_ms = 0, pre_ms = 0, dec_ms = 0;
    int audio_tok = 0, tokens = 0, cut = 0;
    auto report = [&] {
      zlog::eprintf("asr: %.1f s of audio, %d parts%s: encoder %.0f ms, prompt %.0f ms (%d audio tokens), %d tokens in %.0f ms\n",
              r.duration, (int)parts.size(), cut ? " (some cut: see above)" : "", enc_ms, pre_ms, audio_tok, tokens, dec_ms);
    };
    const size_t B = (size_t)std::max(1, asr_parts());
    while (next < parts.size() && !stop) {
      const size_t g1 = std::min(parts.size(), next + B);
      q3asr::Result q;
      for (int attempt = 0; next < g1; ++attempt) {
        const std::vector<std::pair<size_t, size_t>> group(parts.begin() + next, parts.begin() + g1);
        const double a = group.front().first / 16000.0, b = group.back().second / 16000.0;
        try {
          asr_turn(queued, [&] {
            last = clk::now();
            q = q3asr::transcribe_ranges(*asr_eng_, *asr_enc_, *asr_tok_, audio, group, o);
          });
          break;
        } catch (const std::exception& e) {
          LOG_WRN("Qwen3-ASR: %.1f-%.1f s of the audio failed%s: %s\n", a, b, attempt ? "" : " (trying once more)", e.what());
          if (attempt == 0) continue;
          if (!error) throw;
          char at[64];
          snprintf(at, sizeof at, "at %.0f-%.0f s: ", a, b);
          *error = at + std::string(e.what());
          report();
          return r;
        }
      }
      enc_ms += q.encode_ms;
      pre_ms += q.prefill_ms;
      dec_ms += q.decode_ms;
      audio_tok += q.audio_tokens;
      tokens += q.tokens;
      for (const q3asr::Part& p : q.parts) cut += p.cut;
    }
    report();
    return r;
  }
  // The Qwen3-ASR engine for f (a part): one caller at a time, a queued job only when no other caller waits.
  template <class F>
  void asr_turn(bool queued, F&& f) {
    std::unique_lock<std::mutex> lk(asr_mu_);
    if (!queued) ++asr_waiting_;
    asr_cv_.wait(lk, [&] { return !asr_busy_ && (!queued || asr_waiting_ == 0); });
    if (!queued) --asr_waiting_;
    asr_busy_ = true;
    lk.unlock();
    struct Done {
      Service& s;
      ~Done() {
        std::lock_guard<std::mutex> g(s.asr_mu_);
        s.asr_busy_ = false;
        s.asr_cv_.notify_all();
      }
    } done{*this};
    f();
  }

  std::unique_ptr<Engine> asr_eng_;
  std::unique_ptr<AudioQwen3A> asr_enc_;
  std::unique_ptr<Tokenizer> asr_tok_;
  size_t asr_bytes_ = 0;
  std::mutex asr_mu_;
  std::condition_variable asr_cv_;
  bool asr_busy_ = false;
  int asr_waiting_ = 0;  // (callers other than the queue waiting for the engine)
