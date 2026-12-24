// Dynamic non-ASCII full-head fallback for ARC_MTP_VOCAB (pure state/classifier helpers, no GPU dependency).
#pragma once
#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

struct MtpVocabTierState {
  int hold = 0;  // remaining drafting rounds forced onto the full lm_head_
  int arm = 0;   // remaining rounds after an isolated hit before it expires
  void reset() {
    hold = 0;
    arm = 0;
  }
};

// Maps ARC_MTP_VOCAB_TIER env value to hold rounds (1 -> 32 rounds, >1 -> custom rounds, <=0 -> disabled).
inline int mtp_vocab_tier_hold(int env_val) { return env_val == 1 ? 32 : env_val > 1 ? env_val : 0; }

// Returns true if the token string contains any codepoint outside ASCII (allowing GPT-2 byte-level BPE printable
// control/space slots U+0100..U+0121, or SentencePiece U+2581 when spm is true) or malformed UTF-8.
inline bool mtp_vocab_token_non_ascii(const std::string& s, bool spm) {
  for (size_t p = 0; p < s.size();) {
    const uint8_t b0 = (uint8_t)s[p];
    uint32_t cp = 0;
    if (b0 < 0x80) {
      cp = b0;
      p += 1;
    } else if ((b0 & 0xE0) == 0xC0 && p + 1 < s.size()) {
      const uint8_t b1 = (uint8_t)s[p + 1];
      if (b0 < 0xC2 || (b1 & 0xC0) != 0x80) return true;
      cp = ((uint32_t)(b0 & 0x1F) << 6) | (b1 & 0x3F);
      p += 2;
    } else if ((b0 & 0xF0) == 0xE0 && p + 2 < s.size()) {
      const uint8_t b1 = (uint8_t)s[p + 1], b2 = (uint8_t)s[p + 2];
      if ((b1 & 0xC0) != 0x80 || (b2 & 0xC0) != 0x80) return true;
      cp = ((uint32_t)(b0 & 0x0F) << 12) | ((uint32_t)(b1 & 0x3F) << 6) | (b2 & 0x3F);
      if (cp < 0x800 || (cp >= 0xD800 && cp <= 0xDFFF)) return true;
      p += 3;
    } else if ((b0 & 0xF8) == 0xF0 && p + 3 < s.size()) {
      const uint8_t b1 = (uint8_t)s[p + 1], b2 = (uint8_t)s[p + 2], b3 = (uint8_t)s[p + 3];
      if ((b1 & 0xC0) != 0x80 || (b2 & 0xC0) != 0x80 || (b3 & 0xC0) != 0x80) return true;
      cp = ((uint32_t)(b0 & 0x07) << 18) | ((uint32_t)(b1 & 0x3F) << 12) | ((uint32_t)(b2 & 0x3F) << 6) | (b3 & 0x3F);
      if (cp < 0x10000 || cp > 0x10FFFF) return true;
      p += 4;
    } else {
      return true;
    }
    const bool ascii = spm ? (cp < 128 || cp == 0x2581) : (cp < 128 || (cp >= 256 && cp <= 289));
    if (!ascii) return true;
  }
  return false;
}

// Marks out-of-subset tokens whose UTF-8 text is non-ASCII (or missing/malformed) as fallback triggers.
inline std::vector<uint8_t> build_mtp_vocab_triggers(int V, const std::vector<char>& in_subset,
                                                     const std::vector<std::string>* tokens, bool spm,
                                                     int* out_count = nullptr) {
  std::vector<uint8_t> trig((size_t)std::max(0, V), 0);
  int count = 0;
  for (int id = 0; id < V; ++id) {
    if (id < (int)in_subset.size() && in_subset[id]) continue;
    if (!tokens || id >= (int)tokens->size() || mtp_vocab_token_non_ascii((*tokens)[id], spm)) {
      trig[id] = 1;
      ++count;
    }
  }
  if (out_count) *out_count = count;
  return trig;
}

// Updates per-slot fallback state with 2-hit hysteresis so isolated symbols/emoji in English/code do not switch heads.
inline void mtp_vocab_tier_note(const int* toks, int n, const std::vector<uint8_t>& trig, int hold_rounds,
                                MtpVocabTierState& st, int arm_window = 4) {
  if (hold_rounds <= 0 || trig.empty() || n <= 0) return;
  int hits = 0;
  for (int i = 0; i < n; ++i) {
    const int id = toks[i];
    if (id >= 0 && id < (int)trig.size() && trig[id] != 0) ++hits;
    if (hits >= 2) break;
  }
  if (hits >= 2) {
    st.hold = hold_rounds;
    st.arm = 0;
  } else if (hits == 1) {
    if (st.hold > 0 || st.arm > 0) {
      st.hold = hold_rounds;
      st.arm = 0;
    } else {
      st.arm = arm_window;
    }
  } else {
    if (st.hold > 0) --st.hold;
    if (st.arm > 0) --st.arm;
  }
}
