// A transcript's text tokens as words, for the word timestamps (src/whisper.h add_word_timestamps). Languages written
// with spaces: a token that starts with a space (or the first one) begins a word, punctuation joins the word before.
// Chinese, Japanese, Thai, Lao, Burmese and Khmer have no spaces between words: there every token whose text is whole
// characters begins a word, as openai's timing.py splits them, with closing punctuation on the word before and an
// opening bracket on the word after. By the characters, not the segment's language, so mixed speech works. Text only,
// checked by tests/test_word_split.cpp.
#pragma once
#include <algorithm>
#include <cctype>
#include <cstdint>
#include <string>
#include <vector>

namespace whisper {

// the character at s[i] and its bytes in n; 0xFFFD with n 1 for a byte that starts none, n 0 when s ends inside it
inline uint32_t char_at(const std::string& s, size_t i, size_t& n) {
  const unsigned char c = (unsigned char)s[i];
  n = c < 0x80 ? 1 : c >= 0xF0 && c < 0xF8 ? 4 : c >= 0xE0 && c < 0xF0 ? 3 : c >= 0xC0 && c < 0xE0 ? 2 : 0;
  if (n == 0) { n = 1; return 0xFFFD; }
  if (n == 1) return c;
  uint32_t v = c & (0xFF >> (n + 1));
  for (size_t k = 1; k < n; ++k) {
    if (i + k >= s.size()) { n = 0; return 0xFFFD; }
    const unsigned char d = (unsigned char)s[i + k];
    if ((d & 0xC0) != 0x80) { n = 1; return 0xFFFD; }
    v = v << 6 | (d & 0x3F);
  }
  return v;
}
// a letter of a script written without spaces between words
inline bool unspaced_letter(uint32_t c) {
  return (c >= 0x3400 && c <= 0x9FFF) || (c >= 0xF900 && c <= 0xFAFF) || (c >= 0x20000 && c <= 0x3FFFF) ||  // (Han)
         (c >= 0x3041 && c <= 0x30FF && c != 0x30FB) || (c >= 0x31F0 && c <= 0x31FF) || (c >= 0xFF66 && c <= 0xFF9D) ||
         (c >= 0x3005 && c <= 0x3007) || (c >= 0x0E00 && c <= 0x0EFF) || (c >= 0x1000 && c <= 0x109F) ||
         (c >= 0x1780 && c <= 0x17FF);
}
// one that cannot stand first: a vowel sign, a tone mark, Japanese's long mark and small letters
inline bool joins_before(uint32_t c) {
  static constexpr uint32_t late[] = {0x3041, 0x3043, 0x3045, 0x3047, 0x3049, 0x3063, 0x3083, 0x3085, 0x3087, 0x30A1,
                                       0x30A3, 0x30A5, 0x30A7, 0x30A9, 0x30C3, 0x30E3, 0x30E5, 0x30E7, 0x30FC};
  return std::find(std::begin(late), std::end(late), c) != std::end(late) || c == 0x0E31 ||
         (c >= 0x0E34 && c <= 0x0E3A) || (c >= 0x0E47 && c <= 0x0E4E) || c == 0x0EB1 || (c >= 0x0EB4 && c <= 0x0EBC) ||
         (c >= 0x0EC8 && c <= 0x0ECE) || (c >= 0x102B && c <= 0x103E) || (c >= 0x17B6 && c <= 0x17D3);
}
inline bool opens(uint32_t c) {
  static constexpr uint32_t open[] = {0x3008, 0x300A, 0x300C, 0x300E, 0x3010, 0x3014,
                                      0x3016, 0x3018, 0xFF08, 0xFF3B, 0xFF5B};
  return std::find(std::begin(open), std::end(open), c) != std::end(open);
}

// (t0, t1: the word's tokens. glue: no space stood before it in the text, so whoever joins words again adds none)
struct WordSpan {
  std::string text;
  int t0 = 0, t1 = 0;
  size_t seg = 0;
  bool glue = false;
};

// pieces: each token's text (a token may end inside a character: the ones that complete it belong to it); seg_of:
// each token's segment, which a word never crosses
inline std::vector<WordSpan> split_words(const std::vector<std::string>& pieces, const std::vector<size_t>& seg_of) {
  std::vector<WordSpan> words;
  uint32_t last = 0;  // (the last character of the word before)
  for (int i = 0; i < (int)pieces.size();) {
    std::string text = pieces[i];
    int j = i + 1;
    std::vector<uint32_t> cs;
    for (;; text += pieces[j++]) {
      cs.clear();
      size_t n = 1;
      for (size_t k = 0; k < text.size() && n; k += n) cs.push_back(char_at(text, k, n));
      if (n || j >= (int)pieces.size() || seg_of[j] != seg_of[i]) break;
    }
    const bool space = !text.empty() && text[0] == ' ';
    const bool punct = !text.empty() && !space && std::all_of(text.begin(), text.end(), [](char ch) {
      return ispunct((unsigned char)ch) != 0;
    });
    const uint32_t first = cs.size() > (space ? 1 : 0) ? cs[space ? 1 : 0] : 0;
    const bool fresh = words.empty() || seg_of[i] != words.back().seg;
    // (a word of its own without a space: a letter of such a script, not after an opening bracket; the bracket itself;
    //  a Latin word or a number right after such a letter)
    const bool own = (unspaced_letter(first) && !joins_before(first) && !opens(last)) || opens(first) ||
                     (unspaced_letter(last) && first < 0x80 && isalnum((int)first));
    if (fresh || (space && !punct) || own) {
      words.push_back({text, i, j, seg_of[i], !space && (own || unspaced_letter(first))});
    } else {
      words.back().text += text;
      words.back().t1 = j;
    }
    if (!cs.empty()) last = cs.back();
    i = j;
  }
  return words;
}

}  // namespace whisper
