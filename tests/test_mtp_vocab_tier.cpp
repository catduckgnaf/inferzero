// Unit tests for ARC_MTP_VOCAB_TIER's pure UTF-8 classifier and per-slot 2-hit hysteresis state machine.
#include "../zero/mtp_vocab_tier.h"
#include <cstdio>
#include <string>
#include <vector>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

int main() {
  // Classifier: ASCII, GPT-2 byte-level BPE space, SPM space, non-ASCII, and malformed UTF-8.
  {
    CHECK(!mtp_vocab_token_non_ascii("hello_123", false));
    CHECK(!mtp_vocab_token_non_ascii("\xC4\xA0world", false));   // GPT-2 BPE space U+0120 (288)
    CHECK(!mtp_vocab_token_non_ascii("\xC4\x80\xC4\xA1", false));  // U+0100 (256), U+0121 (289)
    CHECK(mtp_vocab_token_non_ascii("\xC4\xA2", false));         // U+0122 (290) -> non-ASCII
    CHECK(mtp_vocab_token_non_ascii("\xC3\xA3", false));         // GPT-2 BPE high byte U+00E3
    CHECK(!mtp_vocab_token_non_ascii("\xE2\x96\x81word", true));  // SPM U+2581
    CHECK(mtp_vocab_token_non_ascii("\xE2\x96\x81word", false));  // GPT-2 treats U+2581 as non-ASCII
    CHECK(mtp_vocab_token_non_ascii("\xE6\x97\xA5", false));      // Japanese kanji U+65E5
    CHECK(mtp_vocab_token_non_ascii("\xD0\xBF", false));          // Cyrillic U+043F
    CHECK(mtp_vocab_token_non_ascii("\xE2\x86\x92", false));      // arrow U+2192
    CHECK(mtp_vocab_token_non_ascii(std::string("\xE6\x97"), false));  // truncated UTF-8
    CHECK(mtp_vocab_token_non_ascii(std::string("\xFF"), false));      // invalid lead byte
    CHECK(mtp_vocab_token_non_ascii(std::string("\xC0\x80", 2), false));  // overlong 2-byte
    CHECK(mtp_vocab_token_non_ascii(std::string("\xE0\x80\xAF", 3), false));  // overlong 3-byte
    CHECK(mtp_vocab_token_non_ascii(std::string("\xED\xA0\x80", 3), false));  // UTF-16 surrogate
  }
  // Trigger table: in-subset non-ASCII stays 0; out-of-subset ASCII stays 0; missing/non-ASCII out-of-subset is 1.
  {
    const std::vector<char> in_sub{1, 1, 0, 0, 0};
    const std::vector<std::string> toks{"a", "\xE6\x97\xA5", "\xC4\xA0hi", "\xE6\x97\xA5"};  // id 4 missing
    int count = -1;
    const std::vector<uint8_t> trig = build_mtp_vocab_triggers(5, in_sub, &toks, false, &count);
    CHECK(trig == std::vector<uint8_t>({0, 0, 0, 1, 1}));
    CHECK(count == 2);
  }
  // Hysteresis: isolated 1-token hit arms without engaging full head, then decays after arm_window ASCII steps.
  {
    const std::vector<uint8_t> trig{0, 1};
    const int hit = 1, asc = 0;
    MtpVocabTierState st;
    mtp_vocab_tier_note(&hit, 1, trig, 32, st);
    CHECK(st.hold == 0 && st.arm == 4);
    for (int i = 0; i < 4; ++i) mtp_vocab_tier_note(&asc, 1, trig, 32, st);
    CHECK(st.hold == 0 && st.arm == 0);
  }
  // Second hit within arm_window promotes to hold=32; hold refreshes on 1 hit and decays over 32 ASCII steps.
  {
    const std::vector<uint8_t> trig{0, 1};
    const int hit = 1, asc = 0;
    MtpVocabTierState st;
    mtp_vocab_tier_note(&hit, 1, trig, 32, st);
    for (int i = 0; i < 3; ++i) mtp_vocab_tier_note(&asc, 1, trig, 32, st);
    CHECK(st.hold == 0 && st.arm == 1);
    mtp_vocab_tier_note(&hit, 1, trig, 32, st);
    CHECK(st.hold == 32 && st.arm == 0);
    for (int i = 0; i < 10; ++i) mtp_vocab_tier_note(&asc, 1, trig, 32, st);
    CHECK(st.hold == 22);
    mtp_vocab_tier_note(&hit, 1, trig, 32, st);
    CHECK(st.hold == 32 && st.arm == 0);
    for (int i = 0; i < 31; ++i) mtp_vocab_tier_note(&asc, 1, trig, 32, st);
    CHECK(st.hold == 1);
    mtp_vocab_tier_note(&asc, 1, trig, 32, st);
    CHECK(st.hold == 0 && st.arm == 0);
  }
  // Two or more hits in one batch engage hold immediately; reset() and independent slot states stay isolated.
  {
    const std::vector<uint8_t> trig{0, 1};
    const int two[3]{1, 0, 1};
    MtpVocabTierState s0, s1;
    mtp_vocab_tier_note(two, 3, trig, 32, s1);
    CHECK(s1.hold == 32 && s1.arm == 0);
    CHECK(s0.hold == 0 && s0.arm == 0);
    s1.reset();
    CHECK(s1.hold == 0 && s1.arm == 0);
    CHECK(mtp_vocab_tier_hold(0) == 0);
    CHECK(mtp_vocab_tier_hold(1) == 32);
    CHECK(mtp_vocab_tier_hold(16) == 16);
  }
  printf("test_mtp_vocab_tier: %s\n", fails ? "FAIL" : "all passed");
  return fails ? 1 : 0;
}
