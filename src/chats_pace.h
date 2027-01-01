// Several chats generating at once (serverz --slots, a drafter loaded): whether they draft, each with verification
// passes of its own or of a pair, or take plain steps, one token of every chat in one pass. Which writes more tokens
// depends on the card, the model and the texts: Qwen3.6 35B-A3B on an A770, three chats, wrote 122 tokens/s of code
// drafting and 98 plain, but 96 and 127 of prose (2026-12-29). So it is measured. The answers are the same either way
// (a batched step's logits equal the chat's alone), so the form may change in the middle of one.
//
// The tokens of all chats are counted over windows of kWindow tokens a chat, in wall time, waits and all:
// - the faster form of the last windows is kept; the other one is tried for one window after kRetry windows, and
//   after twice as many each time it loses again (up to kRetryMax). One that falls behind the other's last figure by
//   kMargin is compared again at once;
// - after a change of form or of the number of chats the first step of each chat is not counted;
// - the drafted form is measured afresh when a chat joins or leaves. Plain steps cost the same whatever the text, so
//   their figure is kept for each number of chats, but not with experts (`experts`): the 35B on a B580, three chats,
//   wrote 104 tokens/s of code and 152 of prose, and with code's figure kept, prose went on drafting at 105;
// - a form not measured yet is tried after one window. With experts two or three chats start with drafts, and while
//   those write kGood tokens a step (code 3.6 to 5, prose 1.9) the first try waits kRetry windows: tried at once, it
//   cost code 2 to 4 % of a 200-token answer;
// - while a prompt runs beside the chats nothing is measured, and the form stays.
// No clock and no server in here: tests/test_chats_pace.cpp.
#pragma once
#include <algorithm>
#include <cstddef>

struct ChatsPace {
  static constexpr int kWindow = 16, kRetry = 16, kRetryMax = 256, kChats = 16, kFew = 3;
  static constexpr double kMargin = 0.03, kGood = 3.0;
  bool experts = false;  // the model routes to experts

  bool draft() const { return draft_; }
  double rate(bool drafted) const { return rate_[drafted]; }  // tokens a ms of all chats; 0: not known

  // A chat is about to take a step: `chats` generate, `tokens` were written by it since its last one, `quiet` no
  // prompt runs. Returns true when the form changes with this step.
  bool step(int chats, bool quiet, double now_ms, size_t tokens) {
    if (chats != chats_) {
      chats_ = chats;
      rate_[1] = 0;
      rate_[0] = !experts && chats < kChats ? plain_[chats] : 0;
      if (experts && chats <= kFew) draft_ = true;
      trial_ = false;
      wait_ = retry_ = kRetry;
      begin(now_ms);
    }
    if (chats < 2) return false;
    if (!quiet) {
      begin(now_ms);
      return false;
    }
    if (skip_ > 0) {
      --skip_;
      t0_ = now_ms;
      tokens_ = steps_ = 0;
      return false;
    }
    tokens_ += tokens;
    ++steps_;
    if (tokens_ < (size_t)(kWindow * chats) || now_ms <= t0_) return false;
    rate_[draft_] = (double)tokens_ / (now_ms - t0_);
    if (!draft_ && chats < kChats) plain_[chats] = rate_[0];
    const bool good = experts && chats <= kFew && draft_ && tokens_ >= kGood * steps_;
    t0_ = now_ms;
    tokens_ = steps_ = 0;
    const double mine = rate_[draft_], other = rate_[!draft_];
    if (trial_) {
      trial_ = false;
      if (mine > other) {  // (it wins: kept, the other one tried again as at first)
        wait_ = retry_ = kRetry;
        return false;
      }
      wait_ = retry_ = std::min(retry_ * 2, kRetryMax);
      return change(now_ms);
    }
    if ((other > 0 ? mine >= other * (1.0 - kMargin) : good) && --wait_ > 0) return false;
    trial_ = true;
    return change(now_ms);
  }

 private:
  void begin(double now_ms) {
    skip_ = chats_;
    t0_ = now_ms;
    tokens_ = steps_ = 0;
  }
  bool change(double now_ms) {
    draft_ = !draft_;
    begin(now_ms);
    return true;
  }
  int chats_ = 0, skip_ = 0, wait_ = kRetry, retry_ = kRetry;
  bool draft_ = true, trial_ = false;
  double t0_ = 0;
  size_t tokens_ = 0, steps_ = 0;
  double rate_[2] = {0, 0};      // [drafted]
  double plain_[kChats] = {};    // the plain steps' rate at each number of chats
};
