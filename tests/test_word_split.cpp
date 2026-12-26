// A transcript's tokens as words (src/word_split.h), and the subtitles made from them: languages with spaces as they
// were, the ones without a word a token, no spaces put between them. Host only.
// Build: .\build.ps1 tests\test_word_split.cpp   Run: .\bin\test_word_split.exe   (prints ALL OK)
#include "../src/whisper_formats.h"

static int fails = 0;
using Strs = std::vector<std::string>;

// the words, "|" between them, "+" before one that no space stood before
static std::string show(const Strs& p, std::vector<size_t> seg = {}) {
  seg.resize(p.size(), seg.empty() ? 0 : seg.back());
  std::string o;
  int at = 0;
  for (const whisper::WordSpan& w : whisper::split_words(p, seg)) {
    o += (o.empty() ? "" : "|") + std::string(w.glue ? "+" : "") + w.text;
    if (w.t0 != at || w.t1 <= w.t0) o += " (tokens " + std::to_string(w.t0) + "-" + std::to_string(w.t1) + ")";
    at = w.t1;
  }
  if (at != (int)p.size()) o += " (tokens left)";
  return o;
}
static void is(int line, const std::string& got, const std::string& want) {
  if (got == want) return;
  printf("FAIL line %d: %s\n        not %s\n", line, got.c_str(), want.c_str());
  ++fails;
}
#define IS(a, b) is(__LINE__, a, b)

int main() {
  // with spaces, as before: tokens joined to a word, punctuation on the word before
  IS(show({" Hel", "lo", ",", " wor", "ld", "!"}), " Hello,| world!");
  IS(show({"Well", " it", "'s", " 3", ".", "5"}), "Well| it's| 3.5");
  IS(show({" na", "\xC3", "\xAF", "ve"}), " na\xC3\xAFve");
  IS(show({" 한", "국", " 말"}), " 한국| 말");  // (Korean)
  // Chinese: a word a token, the full stop on the word before
  IS(show({"今天", "天", "气", "很好", "。", "我们"}), "+今天|+天|+气|+很好。|+我们");
  // a character over two and three tokens; a segment that ends inside one
  IS(show({"\xE4\xBB", "\x8A", "天", "\xE6", "\xB0", "\x94"}), "+今|+天|+气");
  IS(show({"天", "\xE4\xBB", "天"}, {0, 0, 1}), "+天\xE4\xBB|+天");
  // Japanese: brackets on the word after, the long mark and small letters on the word before
  IS(show({"「", "コ", "ー", "ヒ", "ー", "」", "と", "言", "っ", "た"}), "+「コー|+ヒー」|+と|+言っ|+た");
  // Thai: its marks stay on their letter, its spaces stay
  IS(show({"สวัส", "ดี", "ค", "ร", "ับ", " ผม"}), "+สวัส|+ดี|+ค|+รับ| ผม");
  // mixed: a Latin word and a number between Chinese ones, English with one Chinese word
  IS(show({"用", "Py", "thon", "写", "202", "4", "年"}), "+用|+Python|+写|+2024|+年");
  IS(show({" say", " 你", "好", " now"}), " say| 你|+好| now");
  // the subtitles: no space where the text had none
  whisper::Result r;
  whisper::Segment g;
  g.text = "你好 now";
  g.words = {{0.0, 0.4, "你", 1, true}, {0.4, 0.8, "好", 1, true}, {0.8, 1.2, "now", 1}};
  g.end = 1.2;
  r.segments = {g};
  const auto cues = whisper::make_cues(r, {});
  IS(cues.size() == 1 && cues[0].lines.size() == 1 ? cues[0].lines[0] : "?", "你好 now");
  const auto has = [](const std::string& s, const char* t) { return s.find(t) != std::string::npos ? "yes" : s; };
  IS(has(whisper::to_captions(r), "\"text\": \"好\""), "yes");
  IS(has(whisper::to_captions(r), "\"text\": \" now\""), "yes");
  IS(has(whisper::to_ass(cues), "}你{\\k40}好 {"), "yes");
  IS(has(whisper::to_srv3(cues), ">好</s>"), "yes");
  IS(has(whisper::to_vtt(cues, true), "你<00:00:00.400>好 <"), "yes");
  printf(fails ? "%d FAILED\n" : "ALL OK\n", fails);
  return fails ? 1 : 0;
}
