// A part of class Engine (zero/engine.h), included inside the class body at the place it was cut from (the class is
// the same text), not a header of its own: the shared attention's rings (gemm::AttnLayer::ring, Muse Glimmer's
// sliding layers; their rows Engine::att_cap, the window and a prompt chunk). Which positions they still hold, a
// rewind into them, a snapshot's window copied to host memory before the rings overwrite it and put back by position,
// and the window a saved conversation keeps. The engine's own functions call these (rewind, snapshot, restore,
// ring_guard, rewind_floor, the saved state's layout); every state is per engine, so each shard of a split keeps its
// own through the mirrored calls. Gemma 4 (swa_rings, ring_segs) and Inkling 2 (ink_ring_*) keep their own until
// they move onto this one (QUEUE, Muse Glimmer's G4).

  int att_hi_ = 0;  // positions written to the ring layers + 1 (a verification pass's drafts, a cancelled chunk's)
  int att_lo_ = 0;  // the rings hold nothing of this sequence below it (a snapshot's window put back: att_restore)

 public:
  bool att_rings() const {  // (the server: a prefix is reused by rewind(), not by snapshots alone)
    for (const gemm::AttnLayer& a : hp.attn_layers)
      if (a.ring) return true;
    return false;
  }
  int att_ring_rows() const { return att_rings() ? att_ring_cap() : 0; }  // (runz --snap-test: tokens to wrap them)
  // (runz --ckpt-check: the rings' bytes a host snapshot at p copies, att_take: the positions before p up to a window)
  size_t att_take_bytes_at(int p) const {
    if (!att_rings()) return 0;
    const size_t wb = (size_t)(att_ring_win() + 15) / 16;
    return att_take_bytes() / wb * std::min(wb, (size_t)std::max(0, p) / 16);
  }

 private:
  // the ring layers' longest window and fewest rows (Glimmer: one of each, 2,048 keys and att_cap)
  int att_ring_win() const {
    int w = 0;
    for (const gemm::AttnLayer& a : hp.attn_layers)
      if (a.ring) w = std::max(w, a.window);
    return w;
  }
  int att_ring_cap() const {
    int c = ctx;
    for (const gemm::AttnLayer& a : hp.attn_layers)
      if (a.ring) c = std::min(c, att_cap(a, ctx));
    return c;
  }
  // the first position P whose window [P - window, P) every ring still holds: a ring holds the positions from
  // att_hi_ - its rows on (later writes took the slots of earlier ones), and none of this sequence below att_lo_
  int att_floor() const {
    if (!att_rings()) return 0;
    const int w = att_ring_win();
    return std::max({0, att_hi_ - att_ring_cap() + w, att_lo_ > 0 ? att_lo_ + w : 0});
  }
  void att_wrote(int hi) { att_hi_ = std::max(att_hi_, hi); }  // (layer_attn: a ring layer's keys of [pos, hi) written)

  // whether the rings still hold the window before P, at or below the position (a restore without its copy)
  bool att_holds(int P) const { return P >= 0 && P <= pos && P >= att_floor(); }
  // back to position P (rewind): while every ring still holds the window before it. Not with recurrent layers, whose
  // state goes back only through a snapshot (restore)
  bool att_rewind(int P) {
    for (const Layer& L : layers_)
      if (hp.recurrent(L.il)) return false;
    if (!att_holds(P)) return false;
    pos = P;
    last_drafts_.clear();  // (a verification pass's drafts past P: not this sequence's any more)
    return true;
  }
  // the device ranges of the ring layers' slots for positions [p - window, p), whole 16-key blocks, in state_segs'
  // order; the other layers keep every position and need none. whole: from p - window even below att_lo_ (a host
  // snapshot's copy, att_take / att_put, whose window is this sequence's when taken)
  std::vector<Seg> att_segs(int p, bool whole = false, std::vector<int>* unit = nullptr) {
    const auto kl = kv_layers();
    const int lo = std::max({0, p - att_ring_win(), whole ? 0 : att_lo_}) / 16;
    std::vector<std::pair<int, int>> br;
    for (const KvGeom& k : kl)
      br.push_back(k.L->att.ring ? std::pair{lo, std::max(lo, (p + 15) / 16)} : std::pair{0, 0});
    return state_segs(kl, br, {}, true, unit);
  }
  // a snapshot at pos (snapshot): its window's copy is taken only when a pass is about to overwrite it (att_guard);
  // most turns never get that far. Not for slot 1, the prompt's end: the next request diverges at a turn start (slot
  // 0 or 2) or within what a rewind reaches
  void att_snapshot(Snap& s, int slot) {
    s.att.clear();
    s.att_ok = false;
    s.att_want = att_rings() && slot != 1 && pos > 0 && pos >= att_floor();
  }
  // before a pass writes positions [pos, pos + T) (ring_guard): a snapshot whose window those writes would overwrite
  // gets its copy now, if the rings still hold it (else it is no longer usable)
  void att_guard(int T) {
    if (!att_rings()) return;
    const int w = att_ring_win(), cap = att_ring_cap();
    for (Snap& s : snaps_) {
      if (s.pos < 0 || !s.att_want || s.att_ok) continue;
      if (pos + T - 1 - cap < s.pos - w) continue;  // (not reached yet)
      s.att_want = false;
      if (s.pos < att_floor()) continue;  // (gone)
      att_copy(s.pos, s.att);
      s.att_ok = true;
    }
  }
  // a conversation about to be saved: the copies its snapshots still wait for, taken now, so that they are saved too
  void att_keep() {
    if (!att_rings()) return;
    for (Snap& s : snaps_) {
      if (s.pos < 0 || !s.att_want || s.att_ok || !att_holds(s.pos)) continue;
      att_copy(s.pos, s.att);
      s.att_want = false;
      s.att_ok = true;
    }
  }
  // restore: the window's copy back to its slots, or, with none taken yet, the rings as they are while they still hold
  // it; restore() then puts the position and any recurrent state back. False: neither (the caller goes on from another
  // point). Until 2026-12-24 the copy's ranges were cut at att_lo_, which a later snapshot's restore had raised since:
  // the sizes did not match, and the server read the whole conversation again (#239)
  bool att_restore(Snap& s) {
    if (s.att_ok) return att_put(s.pos, s.att);
    if (!s.att_want || !att_holds(s.pos)) return false;
    last_drafts_.clear();
    return true;
  }
  // a host snapshot (snapshot_host; a prompt checkpoint, a saved conversation's host snapshot): the window before pos
  // copied now, whole, while the rings hold it (Glimmer's 39 sliding layers: ~42 MB); none where they do not. One
  // vector per KV range in position order (a range the ring's end cuts in two is joined), so a run whose rings have
  // another size (another chunk) puts it back too
  void att_take(std::vector<std::vector<uint8_t>>& out) {
    out.clear();
    if (att_rings() && att_holds(pos)) att_copy(pos, out);
  }
  // (the window before p, which the rings hold)
  void att_copy(int p, std::vector<std::vector<uint8_t>>& out) {
    out.clear();
    std::vector<int> unit;
    const auto segs = att_segs(p, true, &unit);
    out.resize(unit.empty() ? 0 : unit.back() + 1);
    std::vector<size_t> at(out.size(), 0);
    for (size_t i = 0; i < segs.size(); ++i) out[unit[i]].resize(out[unit[i]].size() + segs[i].n);
    for (size_t i = 0; i < segs.size(); ++i) {
      CL_CHECK(clEnqueueReadBuffer(cl_.queue, segs[i].b, CL_FALSE, segs[i].off, segs[i].n,
                                   out[unit[i]].data() + at[unit[i]], 0, nullptr, nullptr));
      at[unit[i]] += segs[i].n;
    }
    clFinish(cl_.queue);
  }
  // ... put back by position at p (restore_host, att_restore): false where the sizes do
  // not match this cache (nothing written then)
  bool att_put(int p, const std::vector<std::vector<uint8_t>>& in) {
    std::vector<int> unit;
    const auto segs = att_segs(p, true, &unit);
    std::vector<size_t> n(in.size(), 0), at(in.size(), 0);
    if ((unit.empty() ? 0 : (size_t)unit.back() + 1) != in.size()) return false;
    for (size_t i = 0; i < segs.size(); ++i) n[unit[i]] += segs[i].n;
    for (size_t u = 0; u < in.size(); ++u)
      if (n[u] != in[u].size()) return false;
    for (size_t i = 0; i < segs.size(); ++i) {
      CL_CHECK(clEnqueueWriteBuffer(cl_.queue, segs[i].b, CL_FALSE, segs[i].off, segs[i].n,
                                    in[unit[i]].data() + at[unit[i]], 0, nullptr, nullptr));
      at[unit[i]] += segs[i].n;
    }
    clFinish(cl_.queue);
    att_hi_ = p;  // (the slots past it hold a later sequence's positions: never rewound into)
    // (the rings hold [p - window, p) of this sequence now, from its block: the slots below hold the abandoned one, so
    //  no rewind, snapshot or save may reach below it; lower or higher than the floor before)
    att_lo_ = std::max(0, p - att_ring_win()) / 16 * 16;
    last_drafts_.clear();
    return true;
  }
  // the bytes of one such copy on this GPU, before one is taken (ckpt_one_bytes): a whole window at a 16-aligned
  // position (a prompt checkpoint's, a chunk's end); one block more elsewhere
  size_t att_take_bytes() const {
    size_t rl = 0;
    for (const gemm::AttnLayer& a : hp.attn_layers) rl += a.ring ? 1 : 0;
    return rl * (size_t)((att_ring_win() + 15) / 16) * 16 * hp.n_head_kv * kv_pos_bytes();
  }
  // a saved conversation (save_layout): the first position the ring layers keep, the window before keep_from (the
  // earliest position it should be resumable at), block-aligned, no older than what the rings still hold
  int att_save_lo(int keep_from) const {
    const int need = std::max(0, std::min(keep_from, pos) - att_ring_win()) / 16 * 16;
    const int held = (std::max(0, std::max(pos, att_hi_) - att_ring_cap()) + 15) / 16 * 16;
    return std::max({need, held, (att_lo_ + 15) / 16 * 16});
  }
