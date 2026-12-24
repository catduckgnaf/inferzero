// Constrained JSON output (response_format json_object / json_schema): a prefix checker that tells whether a text is
// the beginning of a JSON value matching a schema. The sampler only draws tokens whose text keeps the answer such a
// prefix, and ends the answer once the value is complete, so the result always parses and fits the schema.
//
// Schema subset: type (one or a list), properties / required / additionalProperties, items / prefixItems / minItems /
// maxItems, enum, const, anyOf / oneOf (first branch that fits), allOf, $ref to #/$defs/... or #/definitions/...,
// {} (any value); on strings minLength / maxLength (code points of the decoded string), pattern (tools/json_regex.h)
// and format date / time / date-time / uuid (llama.cpp's grammars); on integers minimum / maximum /
// exclusiveMinimum / exclusiveMaximum (#144). Strings are valid UTF-8.
// With "properties" and no additionalProperties, other keys are not allowed (as OpenAI's strict mode requires).
// unsupported() names the first keyword a schema uses outside this subset: the server answers 400 with it.
#pragma once
#include "../src/json.h"
#include "json_regex.h"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace jcon {

enum Res { FAIL, PARTIAL, DONE };

// whether an object with these properties (any_key: other keys allowed too) can take a key besides the `seen` ones
inline bool more_keys(const Json& props, bool any_key, const std::vector<std::string>& seen) {
  if (any_key) return true;
  for (const auto& [name, v] : props.entries()) {
    (void)v;
    if (std::find(seen.begin(), seen.end(), name) == seen.end()) return true;
  }
  return false;
}
// whether the schema allows type t ("number" includes "integer"; no type: anything)
inline bool has_type(const Json& sc, const char* t) {
  const Json& ty = sc["type"];
  auto is = [&](const std::string& x) { return x == t || (std::string(t) == "number" && x == "integer"); };
  if (ty.is_string()) return is(ty.str());
  if (ty.is_array()) {
    for (const Json& x : ty.items())
      if (is(x.str())) return true;
    return false;
  }
  return true;
}
// whether the schema's numbers must be integers (type "integer", or a list with "integer" and no "number")
inline bool integer_only(const Json& sc) {
  const Json& ty = sc["type"];
  if (ty.is_string()) return ty.str() == "integer";
  if (!ty.is_array()) return false;
  bool num = false, in = false;
  for (const Json& x : ty.items()) { num = num || x.str() == "number"; in = in || x.str() == "integer"; }
  return in && !num;
}
// an integer schema's minimum / maximum / exclusiveMinimum / exclusiveMaximum as one closed range [lo, hi] (on: any of
// them given; lo > hi: no integer fits). Fractional bounds round inward; beyond int64 they are clamped
struct IntBounds {
  bool on = false;
  int64_t lo = INT64_MIN, hi = INT64_MAX;
};
inline IntBounds int_bounds(const Json& sc) {
  IntBounds b;
  auto clamp = [](double x) {
    return x >= 9.2e18 ? INT64_MAX : x <= -9.2e18 ? INT64_MIN : (int64_t)x;
  };
  auto up = [&](int64_t v) { return v == INT64_MAX ? v : v + 1; };
  auto down = [&](int64_t v) { return v == INT64_MIN ? v : v - 1; };
  if (sc["minimum"].is_number()) b.lo = std::max(b.lo, clamp(std::ceil(sc["minimum"].as_number())));
  if (sc["exclusiveMinimum"].is_number()) b.lo = std::max(b.lo, up(clamp(std::floor(sc["exclusiveMinimum"].as_number()))));
  if (sc["maximum"].is_number()) b.hi = std::min(b.hi, clamp(std::floor(sc["maximum"].as_number())));
  if (sc["exclusiveMaximum"].is_number()) b.hi = std::min(b.hi, down(clamp(std::ceil(sc["exclusiveMaximum"].as_number()))));
  b.on = sc.has("minimum") || sc.has("maximum") || sc.has("exclusiveMinimum") || sc.has("exclusiveMaximum");
  // (an exclusive bound at the int64 edge: nothing beyond it to take)
  if (sc["exclusiveMinimum"].is_number() && sc["exclusiveMinimum"].as_number() >= 9.2e18) b.lo = INT64_MAX, b.hi = INT64_MIN;
  if (sc["exclusiveMaximum"].is_number() && sc["exclusiveMaximum"].as_number() <= -9.2e18) b.lo = INT64_MAX, b.hi = INT64_MIN;
  return b;
}
// the string formats enforced, as patterns written from llama.cpp's grammars (common/json-schema-to-grammar.cpp), so
// the same strings pass; nullptr for another format
inline const char* format_pattern(const std::string& f) {
#define JCON_DATE "[0-9]{4}-(0[1-9]|1[0-2])-(0[1-9]|[1-2][0-9]|3[0-1])"
#define JCON_TIME "([01][0-9]|2[0-3]):[0-5][0-9]:[0-5][0-9](\\.[0-9]{3})?(Z|[+-]([01][0-9]|2[0-3]):[0-5][0-9])"
  if (f == "date") return "^" JCON_DATE "$";
  if (f == "time") return "^" JCON_TIME "$";
  if (f == "date-time") return "^" JCON_DATE "T" JCON_TIME "$";
  if (f == "uuid") return "^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$";
#undef JCON_DATE
#undef JCON_TIME
  return nullptr;
}
// code point cp as UTF-8 onto o
inline void put_utf8(std::string& o, uint32_t cp) {
  if (cp < 0x80) {
    o += (char)cp;
  } else if (cp < 0x800) {
    o += (char)(0xC0 | (cp >> 6));
    o += (char)(0x80 | (cp & 0x3F));
  } else if (cp < 0x10000) {
    o += (char)(0xE0 | (cp >> 12));
    o += (char)(0x80 | ((cp >> 6) & 0x3F));
    o += (char)(0x80 | (cp & 0x3F));
  } else {
    o += (char)(0xF0 | (cp >> 18));
    o += (char)(0x80 | ((cp >> 12) & 0x3F));
    o += (char)(0x80 | ((cp >> 6) & 0x3F));
    o += (char)(0x80 | (cp & 0x3F));
  }
}
// the code point at byte p of UTF-8 text t (a broken sequence: its first byte as it is)
inline uint32_t utf8_at(const std::string& t, size_t p) {
  const unsigned char c = (unsigned char)t[p];
  const int n = c >= 0xF0 ? 3 : c >= 0xE0 ? 2 : c >= 0xC0 ? 1 : 0;
  if (n == 0 || p + n >= t.size()) return c;
  uint32_t cp = c & (0x3F >> n);
  for (int k = 1; k <= n; ++k) {
    const unsigned char d = (unsigned char)t[p + k];
    if ((d & 0xC0) != 0x80) return c;
    cp = (cp << 6) | (d & 0x3F);
  }
  return cp;
}
// whether `pend`, an escape not finished yet (from its backslash: "\", "\u00", "\ud83d\ud"), can still become the
// character at byte p of `name`: one of the ways JSON writes it (\uXXXX in either case, a surrogate pair above
// U+FFFF, or its short form such as \n)
// (a printable ASCII character other than " and \: a \u escape of it is refused, see Checker::string)
inline bool plain_ascii(uint32_t cp) { return cp >= 0x20 && cp < 0x7F && cp != '"' && cp != '\\'; }
inline bool escape_can_be(const std::string& pend, const std::string& name, size_t p) {
  if (p >= name.size()) return false;
  const uint32_t cp = utf8_at(name, p);
  std::vector<std::string> forms;
  char b[16];
  if (cp >= 0x10000) {
    const uint32_t v = cp - 0x10000;
    snprintf(b, sizeof b, "\\u%04x\\u%04x", (unsigned)(0xD800 + (v >> 10)), (unsigned)(0xDC00 + (v & 0x3FF)));
  } else {
    snprintf(b, sizeof b, "\\u%04x", (unsigned)cp);
  }
  if (!plain_ascii(cp)) forms.push_back(b);
  const char* sh = cp == '"' ? "\\\"" : cp == '\\' ? "\\\\" : cp == '/' ? "\\/" : cp == '\b' ? "\\b" : cp == '\f' ? "\\f"
                 : cp == '\n' ? "\\n" : cp == '\r' ? "\\r" : cp == '\t' ? "\\t" : nullptr;
  if (sh) forms.push_back(sh);
  for (const std::string& fm : forms) {
    if (pend.size() > fm.size()) continue;
    bool ok = true;
    for (size_t k = 0; k < pend.size() && ok; ++k) ok = tolower((unsigned char)pend[k]) == tolower((unsigned char)fm[k]);
    if (ok) return true;
  }
  return false;
}
// whether a string being written (its decoded text so far `got`, and `pend`, an unfinished escape or "") can still
// become `name`
inline bool can_become(const std::string& got, const std::string& pend, const std::string& name) {
  if (name.compare(0, got.size(), got) != 0) return false;
  return pend.empty() || escape_can_be(pend, name, got.size());
}
// the code point at byte p of UTF-8 text t into cp, and its length in bytes (a broken sequence: its first byte, 1)
inline size_t next_cp(const std::string& t, size_t p, uint32_t& cp) {
  const unsigned char c = (unsigned char)t[p];
  const size_t n = c >= 0xF0 ? 3 : c >= 0xE0 ? 2 : c >= 0xC0 ? 1 : 0;
  cp = c;
  if (n == 0 || p + n >= t.size()) return 1;  // (ASCII, or a sequence cut short)
  uint32_t v = c & (0x3F >> n);
  for (size_t k = 1; k <= n; ++k) {
    const unsigned char d = (unsigned char)t[p + k];
    if ((d & 0xC0) != 0x80) return 1;
    v = (v << 6) | (d & 0x3F);
  }
  cp = v;
  return n + 1;
}
// code points in UTF-8 text (an unfinished sequence at the end counts as its character)
inline int64_t count_cps(const std::string& t) {
  int64_t n = 0;
  for (unsigned char c : t) n += (c & 0xC0) != 0x80;
  return n;
}
// the bytes at the end of t that start a character not finished yet (0 when the last one is whole)
inline size_t unfinished_utf8(const std::string& t) {
  for (size_t k = 1; k <= 3 && k <= t.size(); ++k) {
    const unsigned char c = (unsigned char)t[t.size() - k];
    if ((c & 0xC0) == 0x80) continue;
    const size_t n = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 1;
    return n > k ? k : 0;
  }
  return 0;
}
// the code points an unfinished UTF-8 sequence (its first k bytes, the lead byte first, valid so far: utf8_len) can
// still become: only those its length encodes (an E0 lead byte is U+0800 or above, not 'c'), no surrogates, nothing
// above U+10FFFF
inline jre::Ranges utf8_ranges(const std::string& t, size_t k) {
  const unsigned char c = (unsigned char)t[t.size() - k];
  const int n = c >= 0xF0 ? 3 : c >= 0xE0 ? 2 : 1;  // (continuation bytes needed)
  uint32_t v = c & (0x3F >> n);
  for (size_t j = 1; j < k; ++j) v = (v << 6) | ((unsigned char)t[t.size() - k + j] & 0x3F);
  const int rest = 6 * (n - (int)(k - 1));
  const uint32_t mn = n == 1 ? 0x80 : n == 2 ? 0x800 : 0x10000, mx = n == 1 ? 0x7FF : n == 2 ? 0xFFFF : jre::kMaxCp;
  const uint32_t lo = std::max(v << rest, mn), hi = std::min((v << rest) | ((1u << rest) - 1), mx);
  jre::Ranges r;
  if (lo > hi) return r;
  if (lo < 0xD800) r.push_back({lo, std::min(hi, 0xD7FFu)});
  if (hi > 0xDFFF) r.push_back({std::max(lo, 0xE000u), hi});
  return r;
}
// a UTF-8 sequence at s[i] (its lead byte 0x80 or above): its length when whole and valid (RFC 3629: no overlong
// forms, no surrogates, nothing above U+10FFFF), -1 when valid so far but cut off by the end of s, 0 when invalid.
// (#144: unchecked, a byte token 0xC1 could "become" 'c' and the answer spell a pattern's word in overlong bytes)
inline int utf8_len(const std::string& s, size_t i) {
  const unsigned char c = (unsigned char)s[i];
  int n;
  unsigned char lo = 0x80, hi = 0xBF;  // (the second byte's range)
  if (c >= 0xC2 && c <= 0xDF) {
    n = 2;
  } else if (c >= 0xE0 && c <= 0xEF) {
    n = 3;
    if (c == 0xE0) lo = 0xA0;
    if (c == 0xED) hi = 0x9F;
  } else if (c >= 0xF0 && c <= 0xF4) {
    n = 4;
    if (c == 0xF0) lo = 0x90;
    if (c == 0xF4) hi = 0x8F;
  } else {
    return 0;
  }
  for (int k = 1; k < n; ++k) {
    if (i + k >= s.size()) return -1;
    const unsigned char d = (unsigned char)s[i + k];
    if (d < (k == 1 ? lo : 0x80) || d > (k == 1 ? hi : 0xBF)) return 0;
  }
  return n;
}
// the code points an unfinished escape (from its backslash: "\", "\u0", "\ud83d\udc") can still become, as
// Checker::string decodes them (a printable ASCII character other than " and \ never comes from a \u escape)
inline jre::Ranges escape_ranges(const std::string& pend) {
  auto hexv = [](const std::string& h) {
    uint32_t v = 0;
    for (char c : h) v = v * 16 + (uint32_t)(isdigit((unsigned char)c) ? c - '0' : tolower((unsigned char)c) - 'a' + 10);
    return v;
  };
  auto no_plain = [](jre::Ranges r) {  // (minus [0x20, 0x7E] but " and \)
    return jre::normalize([&] {
      jre::Ranges o;
      for (const jre::Range& x : r) {
        for (const jre::Range& y : {jre::Range{0, 0x1F}, jre::Range{'"', '"'}, jre::Range{'\\', '\\'}, jre::Range{0x7F, jre::kMaxCp}})
          if (x.lo <= y.hi && y.lo <= x.hi) o.push_back({std::max(x.lo, y.lo), std::min(x.hi, y.hi)});
      }
      return o;
    }());
  };
  if (pend == "\\") {
    return jre::normalize({{'"', '"'}, {'\\', '\\'}, {'/', '/'}, {'\b', '\b'}, {'\f', '\f'}, {'\n', '\n'}, {'\r', '\r'},
                           {'\t', '\t'}, {0, 0x1F}, {0x7F, jre::kMaxCp}});
  }
  if (pend.size() >= 2 && pend[1] == 'u' && pend.size() <= 6) {
    const std::string h = pend.substr(2);
    const int rest = 4 * (4 - (int)h.size());
    const uint32_t lo = hexv(h) << rest, hi = lo | ((1u << rest) - 1);
    jre::Ranges r;
    if (lo < 0xD800) r.push_back({lo, std::min(hi, 0xD7FFu)});
    if (hi > 0xDFFF) r.push_back({std::max(lo, 0xE000u), hi});
    if (lo <= 0xDBFF && hi >= 0xD800) {  // (a high surrogate: the pair's code points)
      const uint32_t a = std::max(lo, 0xD800u), b = std::min(hi, 0xDBFFu);
      r.push_back({0x10000 + ((a - 0xD800) << 10), 0x10000 + ((b - 0xD800) << 10) + 0x3FF});
    }
    if (lo <= 0xDFFF && hi >= 0xD800) r.push_back({0xFFFD, 0xFFFD});  // (a lone surrogate decodes to U+FFFD)
    return no_plain(r);
  }
  // after a whole high surrogate: "\ud83d", "\ud83d\", "\ud83d\u", "\ud83d\udc"
  const uint32_t base = 0x10000 + ((hexv(pend.substr(2, 4)) - 0xD800) << 10);
  if (pend.size() < 8) return {{base, base + 0x3FF}, {0xFFFD, 0xFFFD}};
  const std::string h = pend.substr(8);
  const int rest = 4 * (4 - (int)h.size());
  const uint32_t lo = hexv(h) << rest, hi = lo | ((1u << rest) - 1);
  jre::Ranges r;
  if (lo <= 0xDFFF && hi >= 0xDC00) r.push_back({base + (std::max(lo, 0xDC00u) - 0xDC00), base + (std::min(hi, 0xDFFFu) - 0xDC00)});
  if (lo < 0xDC00 || hi > 0xDFFF) r.push_back({0xFFFD, 0xFFFD});
  return jre::normalize(r);
}

// the literal t from i: DONE when all of it is there, PARTIAL when s ends inside it
inline Res literal(const std::string& s, size_t& i, const char* t) {
  for (const char* p = t; *p; ++p, ++i) {
    if (i >= s.size()) return PARTIAL;
    if (s[i] != *p) return FAIL;
  }
  return DONE;
}

// The schema a "$ref" names inside `root`: "#", or a JSON pointer ("#/$defs/Item", "#/properties/a"). One that names
// nothing there gives the empty schema (any value); it gave the root's before 2026-12-24
inline const Json& ref_target(const Json& root, const std::string& ref) {
  static const Json any = Json::object();
  if (ref == "#") return root;
  if (ref.compare(0, 2, "#/") != 0) return any;
  const Json* at = &root;
  for (size_t p = 2; p <= ref.size();) {
    const size_t e = std::min(ref.find('/', p), ref.size());
    std::string key = ref.substr(p, e - p);
    for (size_t k = 0; (k = key.find('~', k)) != std::string::npos; ++k)
      if (k + 1 < key.size() && (key[k + 1] == '0' || key[k + 1] == '1'))
        key.replace(k, 2, key[k + 1] == '1' ? "/" : "~");
    if (at->is_array()) {
      const size_t n = key.empty() || key.size() > 6 || key.find_first_not_of("0123456789") != std::string::npos
                           ? at->items().size() : (size_t)atoi(key.c_str());
      if (n >= at->items().size()) return any;
      at = &at->items()[n];
    } else {
      if (!at->has(key)) return any;
      at = &(*at)[key];
    }
    p = e + 1;
  }
  return *at;
}
// The text at s[i] against the allowed values' own texts (an enum / const): the longest one written there, and PARTIAL
// while the text's end can still become a longer one. In list order, 1 was taken for the start of 10, 11 and 12, which
// could then never be written (2026-12-24)
inline Res one_of(const std::vector<std::string>& opts, const std::string& s, size_t& i) {
  const size_t n = s.size() - i;
  size_t best = 0;
  bool whole = false;
  for (const std::string& o : opts) {
    if (n < o.size()) {
      if (o.compare(0, n, s, i, n) == 0) { i = s.size(); return PARTIAL; }
    } else if (s.compare(i, o.size(), o) == 0) {
      whole = true;
      best = std::max(best, o.size());
    }
  }
  if (!whole) return FAIL;
  i += best;
  return DONE;
}
// The results of the anyOf / oneOf nodes met so far in one check: a chain of $refs with two branches each was read
// 2^depth times for every candidate token (2026-12-24). Used only past the first 256 nodes, so an ordinary check
// does not pay for it
struct AltMemo {
  struct Key {
    const Json* sc;
    size_t i;
    int depth;  // (FAIL at the depth limit holds for that depth only; negative: under an allOf)
    bool operator==(const Key& o) const { return sc == o.sc && i == o.i && depth == o.depth; }
  };
  struct Hash {
    size_t operator()(const Key& k) const {
      return std::hash<const void*>()(k.sc) ^ (k.i * 0x9E3779B97F4A7C15ull) ^ ((size_t)k.depth * 0xC2B2AE3D27D4EB4Full);
    }
  };
  std::unordered_map<Key, std::pair<Res, size_t>, Hash> seen;
  int nodes = 0;
  void start() {
    nodes = 0;
    if (!seen.empty()) seen.clear();
  }
  bool get(const Key& k, Res& r, size_t& i) {
    if (++nodes <= 256) return false;
    const auto it = seen.find(k);
    if (it == seen.end()) return false;
    r = it->second.first;
    i = it->second.second;
    return true;
  }
  void put(const Key& k, Res r, size_t i) {
    if (nodes > 256) seen.emplace(k, std::make_pair(r, i));
  }
};

class Checker {
 public:
  // schema: the JSON schema ({} = any value); object_only: the value must be an object (json_object mode).
  // refs: the schema its $refs are looked up in, when it is a part of a larger one (a tool's parameter); kept by the
  // caller
  Checker(Json schema, bool object_only, const Json* refs = nullptr)
      : root_(std::move(schema)), refs_(refs), object_only_(object_only) {}

  // How `s` (the answer so far) relates to the schema: FAIL (no continuation fits), PARTIAL (it can still grow
  // into a match), DONE (a complete match, with at most trailing whitespace).
  Res check(const std::string& s) const {
    // (the memo below only for a text that starts with the prefix it was made on)
    memo_live_ = base_ > 0 && s.size() >= base_ && s.compare(0, base_, prefix_) == 0;
    alts_.start();
    size_t i = 0;
    if (!ws(s, i)) return FAIL;  // (the whitespace bound before the value too: no endless leading whitespace)
    if (i == s.size()) return PARTIAL;
    if (object_only_ && s[i] != '{') return FAIL;
    const Res r = value(root_, s, i, 0);
    if (r != DONE) return r;
    size_t j = i;
    ws(s, j);
    return j == s.size() && j - i <= 2 ? DONE : FAIL;  // (at most a little whitespace after the value)
  }
  // True when `s` ends inside a string value that no rule limits (#145, 2026-12-08): no minLength / maxLength /
  // pattern / format, not an enum / const, not an object key, under no allOf, with no escape and no UTF-8 character
  // unfinished at its end. Then every text of plain_piece() bytes appended keeps check() PARTIAL: the string goes on,
  // and the values around it (an object's member, an array's item, an anyOf's branch) return its PARTIAL as theirs.
  // The sampler's candidates of such a step then need no parse each (top_k 0 tested most of the vocabulary).
  bool free_string_after(const std::string& s) const { return free_room_after(s) == kNoBound; }
  // The code points a text of plain_piece() bytes may add at the end of `s` and keep check() PARTIAL, or -1 (#145,
  // 2026-12-10). kNoBound: free_string_after(). A string limited only by minLength / maxLength (no pattern / format,
  // under no allOf), ending as free_string_after() asks, takes maxLength's rest: a plain text of that many code points
  // or fewer only lengthens it (minLength is checked at its closing quote, maxLength is not passed). Where several
  // branches end in such strings (an anyOf), the largest room: one branch that goes on keeps the text PARTIAL.
  // Only whole plain pieces: what follows a quote depends on the length, so a piece's rest after a plain start is
  // parsed as before when the string is bounded
  static constexpr int64_t kNoBound = (int64_t)1 << 62;
  int64_t free_room_after(const std::string& s) const {
    watch_ = true;
    free_end_ = false;
    free_room_ = -1;
    and_depth_ = 0;
    const Res r = check(s);
    watch_ = false;
    return r == PARTIAL && free_end_ ? free_room_ : -1;
  }
  // a token's text that free_string_after() covers: printable ASCII (0x20..0x7F) but " and \, and whole valid UTF-8
  // characters
  static bool plain_piece(const std::string& p) { return !p.empty() && plain_prefix(p) == p.size(); }
  // the bytes of p's longest start of plain characters. After free_string_after(s), s + p and s + p[that..] get the
  // same verdict (FAIL or not): the plain start only lengthens a string no rule measures, and the string's state after
  // it (inside, no escape, a whole character) is the same, so the rest is read the same way (#145; tests/test_json.cpp
  // checks it on every free state)
  static size_t plain_prefix(const std::string& p) {
    size_t i = 0;
    while (i < p.size()) {
      const unsigned char c = (unsigned char)p[i];
      if (c < 0x80) {
        if (c < 0x20 || c == '"' || c == '\\') break;
        ++i;
        continue;
      }
      const int n = utf8_len(p, i);
      if (n <= 0) break;
      i += (size_t)n;
    }
    return i;
  }
  // The text every check until the next call starts with: the answer so far (#80, 2026-11-22). A value of the schema
  // that the parser completed inside it, at a position and a schema node, ends where it ended for every text that
  // starts with it, so it is kept (memo_) and a later check skips it: a check then costs the member being written,
  // not the whole answer, and nothing it decides changes. The answer only grows from step to step, so the memo stays;
  // a prefix that does not extend the last one (another answer) clears it
  void set_prefix(const std::string& p) {
    if (p.size() < prefix_.size() || p.compare(0, prefix_.size(), prefix_) != 0) memo_.clear();
    prefix_ = p;
    base_ = p.size();
  }

 private:
  Json root_;
  const Json* refs_ = nullptr;  // (where $refs are looked up; null: root_)
  mutable AltMemo alts_;
  bool object_only_;
  mutable bool watch_ = false, free_end_ = false;  // (free_string_after)
  mutable int64_t free_room_ = -1;                 // (free_room_after)
  mutable int and_depth_ = 0;                      // (allOf components being checked)
  struct MemoKey {
    const Json* sc;
    size_t i;
    bool operator==(const MemoKey& o) const { return sc == o.sc && i == o.i; }
  };
  struct MemoHash {
    size_t operator()(const MemoKey& k) const { return std::hash<const void*>()(k.sc) ^ (k.i * 0x9E3779B97F4A7C15ull); }
  };
  mutable std::unordered_map<MemoKey, size_t, MemoHash> memo_;  // (schema node, start) -> end of a completed value
  struct EnumOpts {
    std::vector<std::string> opts, strs;
    bool made = false;
  };
  mutable std::unordered_map<const Json*, EnumOpts> enum_opts_;  // (an enum / const node's options, made once)
  // a string node's minLength / maxLength / pattern, made once (#144); a pattern that does not compile is left out
  // here: the server refuses it first (unsupported()), a tool's schema keeps it unchecked as before
  struct StrRule {
    bool on = false;
    int64_t mn = 0, mx = -1;  // (mx -1: no limit)
    std::unique_ptr<jre::Nfa> re;
    // (the last text the pattern ran on and its states every 16 bytes: the next check, the same answer one token
    //  longer, starts from the last mark both texts share instead of the string's start, so a check of a long string
    //  costs its last bytes, not all of them. The states depend on the bytes only, so a mark is right for any text
    //  that starts with the same bytes)
    mutable std::string seen;
    mutable std::vector<std::pair<size_t, std::vector<int>>> marks;
  };
  mutable std::unordered_map<const Json*, StrRule> str_rules_;
  const StrRule& str_rule(const Json& sc) const {
    auto it = str_rules_.find(&sc);
    if (it != str_rules_.end()) return it->second;
    StrRule r;
    if (sc["minLength"].is_number()) r.mn = sc["minLength"].as_clamped(0, 0, (int64_t)1 << 40);
    if (sc["maxLength"].is_number()) r.mx = sc["maxLength"].as_clamped(0, 0, (int64_t)1 << 40);
    // (a pattern, or one of the formats as its pattern; both together are refused by unsupported())
    const char* fp = sc["format"].is_string() ? format_pattern(sc["format"].str()) : nullptr;
    if (sc["pattern"].is_string() || fp) {
      auto n = std::make_unique<jre::Nfa>();
      if (jre::Compiler::compile(sc["pattern"].is_string() ? sc["pattern"].str() : fp, *n).empty()) r.re = std::move(n);
    }
    r.on = r.mn > 0 || r.mx >= 0 || r.re;
    return str_rules_.emplace(&sc, std::move(r)).first->second;
  }
  // the pattern's states after the first `upto` bytes of t (whole characters), from the rule's last mark that t
  // shares with the text it ran on before
  static std::vector<int> run(const StrRule& r, const std::string& t, size_t upto) {
    size_t same = 0;
    const size_t lim = std::min(upto, r.seen.size());
    while (same < lim && r.seen[same] == t[same]) ++same;
    while (!r.marks.empty() && r.marks.back().first > same) r.marks.pop_back();
    size_t p = r.marks.empty() ? 0 : r.marks.back().first;
    std::vector<int> st = r.marks.empty() ? r.re->begin() : r.marks.back().second;
    while (p < upto && !st.empty()) {
      uint32_t cp;
      p += next_cp(t, p, cp);
      st = r.re->step(st, cp);
      if (p - (r.marks.empty() ? 0 : r.marks.back().first) >= 16 && p <= upto) r.marks.emplace_back(p, st);
    }
    r.seen.assign(t, 0, std::min(p, upto));
    return st;
  }
  // a string value under its node's minLength / maxLength / pattern: at maxLength only the closing quote may come,
  // before minLength it may not, and a text the pattern can no longer match (within maxLength) is refused at once
  Res str_value(const Json& sc, const std::string& s, size_t& i) const {
    const StrRule& r = str_rule(sc);
    if (!r.on) {
      if (!watch_ || and_depth_) return string(s, i, nullptr);
      std::string pend;  // (free_string_after: is this string where the text ends, at a whole character?)
      const Res res = string(s, i, nullptr, &pend);
      if (res == PARTIAL && pend.empty() && unfinished_utf8(s) == 0) free_end_ = true, free_room_ = kNoBound;
      return res;
    }
    std::string got, pend;
    size_t j = i;
    const Res res = string(s, j, &got, &pend);
    if (res == FAIL) return FAIL;
    const int64_t n = count_cps(got);
    if (r.mx >= 0 && n > r.mx) return FAIL;
    // (free_room_after: a string under minLength / maxLength alone, ending at a whole character with no escape open)
    if (watch_ && !and_depth_ && !r.re && res == PARTIAL && pend.empty() && unfinished_utf8(s) == 0) {
      free_end_ = true;
      // (minLength alone: no room limit, but below kNoBound, so not free_string_after's: its closing quote is length-bound)
      free_room_ = std::max(free_room_, r.mx >= 0 ? r.mx - n : kNoBound - 1);
    }
    if (res == DONE) {
      if (n < r.mn) return FAIL;
      if (r.re && !r.re->accepts(run(r, got, got.size()))) return FAIL;
      i = j;
      return DONE;
    }
    if (!pend.empty() && r.mx >= 0 && n >= r.mx) return FAIL;  // (an escape adds a character past maxLength)
    if (r.re) {
      const size_t k = pend.empty() ? unfinished_utf8(got) : 0;  // (a character's first bytes, still unfinished)
      const std::vector<int> st = run(r, got, got.size() - k);
      if (st.empty()) return FAIL;
      // code points still allowed after this text: maxLength's rest (the unfinished character counted in n)
      const int64_t room = r.mx >= 0 ? r.mx - n : (int64_t)1 << 40;
      if (k || !pend.empty()) {
        // (the character being written: one it can still become must keep a match within the room left)
        if (!r.re->can_take(st, k ? utf8_ranges(got, k) : escape_ranges(pend), k ? room : room - 1)) return FAIL;
      } else if (r.re->need(st) > room) {
        return FAIL;
      }
    }
    i = s.size();
    return PARTIAL;
  }
  // an integer under its node's bounds (int_bounds): the digits so far must still be able to end inside [lo, hi]
  mutable std::unordered_map<const Json*, IntBounds> int_rules_;
  Res int_value(const Json& sc, const std::string& s, size_t& i) const {
    auto it = int_rules_.find(&sc);
    if (it == int_rules_.end()) it = int_rules_.emplace(&sc, int_bounds(sc)).first;
    const IntBounds& b = it->second;
    if (!b.on) return number(s, i, true);
    size_t j = i;
    const Res res = number(s, j, true);
    if (res == FAIL) return FAIL;
    const bool neg = s[i] == '-';
    const size_t d0 = i + (neg ? 1 : 0), d1 = res == DONE ? j : s.size();
    // the magnitudes allowed with this sign ("-0" is not taken under bounds)
    auto mag = [](int64_t v) { return (uint64_t)(-(v + 1)) + 1; };  // (|v| of a negative v, INT64_MIN included)
    uint64_t mlo, mhi;
    if (!neg) {
      if (b.hi < 0 || b.lo > b.hi) return FAIL;
      mlo = b.lo > 0 ? (uint64_t)b.lo : 0;
      mhi = (uint64_t)b.hi;
    } else {
      if (b.lo > -1 || b.lo > b.hi) return FAIL;
      mlo = b.hi <= -1 ? mag(b.hi) : 1;
      mhi = mag(b.lo);
    }
    const size_t nd = d1 - d0;
    if (nd == 0) { i = s.size(); return PARTIAL; }  // (only "-": a magnitude in [mlo, mhi], all >= 1, is there)
    if (nd > 19) return FAIL;  // (beyond int64)
    uint64_t p = 0;
    for (size_t k = d0; k < d1; ++k) p = p * 10 + (uint64_t)(s[k] - '0');
    if (neg && p == 0) return FAIL;
    if (res == DONE) {
      if (p < mlo || p > mhi) return FAIL;
      i = j;
      return DONE;
    }
    // more digits may come: p itself, or p * 10^k + [0, 10^k) for some k
    if (p == 0) return mlo == 0 ? (i = s.size(), PARTIAL) : FAIL;  // ("0": no digit may follow)
    for (uint64_t a = p, w = 1;; a *= 10, w *= 10) {
      if (a > mhi) return FAIL;
      const uint64_t z = a + (w - 1 > UINT64_MAX - a ? UINT64_MAX - a : w - 1);
      if (z >= mlo) { i = s.size(); return PARTIAL; }
      if (a > UINT64_MAX / 10) return FAIL;
    }
  }
  // allOf: components that only describe an object's members merge into one object schema (their properties and
  // required lists joined, a name in two of them taking both: {"allOf": [a, b]}), as llama.cpp builds one object rule
  // from them; checked one by one, strict mode's closed properties would refuse each other's keys. Other components
  // are checked together: the value must fit every one (the node's own keywords besides allOf are one of them)
  struct AllOf {
    std::unique_ptr<Json> merged;
    std::vector<std::unique_ptr<Json>> own;
    std::vector<const Json*> parts;
  };
  mutable std::unordered_map<const Json*, AllOf> all_of_;
  const AllOf& all_of(const Json& sc) const {
    auto it = all_of_.find(&sc);
    if (it != all_of_.end()) return it->second;
    AllOf a;
    Json rest = Json::object();
    for (const auto& [k, v] : sc.entries())
      if (k != "allOf") rest.set(k, v);
    a.own.push_back(std::make_unique<Json>(std::move(rest)));
    std::vector<const Json*> comps{a.own.back().get()};
    for (const Json& c : sc["allOf"].items()) comps.push_back(&norm(c));
    static const char* member_keys[] = {"type", "properties", "required", "additionalProperties", "$defs",
                                        "definitions", "title", "description", "default", "examples", "$schema",
                                        "$id", "$comment", "deprecated", "readOnly", "writeOnly"};
    bool objects = true;
    for (const Json* c : comps) {
      if (!c->is_object()) { objects = false; break; }
      for (const auto& [k, v] : c->entries()) {
        if (std::find_if(std::begin(member_keys), std::end(member_keys), [&](const char* m) { return k == m; }) == std::end(member_keys) ||
            (k == "type" && v.str() != "object"))
          objects = false;
      }
    }
    if (objects) {
      Json props = Json::object(), req = Json::array();
      Json addl;  // (null: not given)
      for (const Json* c : comps) {
        for (const auto& [pk, pv] : (*c)["properties"].entries()) {
          if (props.has(pk)) {
            Json both = Json::object();
            Json list = Json::array();
            list.push(props[pk]);
            list.push(pv);
            both.set("allOf", std::move(list));
            props.set(pk, std::move(both));
          } else {
            props.set(pk, pv);
          }
        }
        for (const Json& r : (*c)["required"].items()) {
          bool dup = false;
          for (const Json& x : req.items()) dup = dup || x.str() == r.str();
          if (!dup) req.push(r);
        }
        const Json& ap = (*c)["additionalProperties"];
        if (ap.is_bool() && !ap.as_bool()) addl = false;
        else if (!ap.is_null() && !(addl.is_bool() && !addl.as_bool())) addl = ap;
      }
      Json m = Json::object();
      m.set("type", "object");
      m.set("properties", std::move(props));
      if (req.size()) m.set("required", std::move(req));
      if (!addl.is_null()) m.set("additionalProperties", std::move(addl));
      a.merged = std::make_unique<Json>(std::move(m));
    } else {
      a.parts = comps;
    }
    return all_of_.emplace(&sc, std::move(a)).first->second;
  }
  std::string prefix_;
  size_t base_ = 0;
  mutable bool memo_live_ = false;

  const Json& resolve(const Json& sc) const {
    const std::string ref = sc["$ref"].str();
    return ref.empty() ? sc : ref_target(refs_ ? *refs_ : root_, ref);
  }
  // The node a value is checked against: a $ref followed, and keywords beside a $ref or an anyOf / oneOf kept as one
  // more allOf part ({"$ref": ..., "maxLength": 2} -> {"allOf": [{"$ref": ...}, {"maxLength": 2}]}), so they are
  // enforced; until the review of #144 the $ref's target or the first fitting branch was all that was checked.
  // Annotations and $defs beside them are not parts. Made once per node
  mutable std::unordered_map<const Json*, std::unique_ptr<Json>> norm_;
  const Json& norm(const Json& sc0) const {
    const Json* sc = &sc0;
    for (int hop = 0; hop < 8; ++hop) {
      const bool ref = sc->has("$ref");
      const char* alts = (*sc)["anyOf"].is_array() ? "anyOf" : (*sc)["oneOf"].is_array() ? "oneOf" : nullptr;
      if (!ref && !alts) return *sc;
      auto it = norm_.find(sc);
      if (it != norm_.end()) {
        if (it->second) return *it->second;
        if (!ref) return *sc;
        sc = &resolve(*sc);
        continue;
      }
      static const char* aside[] = {"title", "description", "default", "examples", "$schema", "$id", "$comment",
                                    "deprecated", "readOnly", "writeOnly", "contentMediaType", "contentEncoding",
                                    "$defs", "definitions"};
      const std::string key = ref ? "$ref" : alts;
      Json own = Json::object(), rest = Json::object();
      bool siblings = false;
      for (const auto& [k, v] : sc->entries()) {
        if (k == key) {
          own.set(k, v);
        } else if (std::find_if(std::begin(aside), std::end(aside), [&](const char* a) { return k == a; }) == std::end(aside)) {
          rest.set(k, v);
          siblings = true;
        }
      }
      if (siblings) {
        Json parts = Json::array();
        parts.push(std::move(own));
        parts.push(std::move(rest));
        Json m = Json::object();
        m.set("allOf", std::move(parts));
        return *norm_.emplace(sc, std::make_unique<Json>(std::move(m))).first->second;
      }
      norm_.emplace(sc, nullptr);
      if (!ref) return *sc;
      sc = &resolve(*sc);  // (a $ref alone: its target, which may have its own)
    }
    return *sc;
  }
  // whitespace, bounded so a model can't pad forever: at most 2 line breaks in a run (\r\n one) and 32 spaces or tabs
  // on a line. Until 2026-12-03 at most 8 characters in all, the line break included: pretty-printed JSON at depth 4
  // ("\n" and 8 spaces) was refused its indent, wrote 7 spaces and, in a free-form object, a key '": "' (#132)
  static bool ws(const std::string& s, size_t& i) {
    int lines = 0, run = 0;
    while (i < s.size()) {
      const char c = s[i];
      if (c == ' ' || c == '\t') {
        if (++run > 32) return false;
      } else if (c == '\n' || c == '\r') {
        if (c == '\r' && i + 1 < s.size() && s[i + 1] == '\n') ++i;  // (\r\n: one line break)
        if (++lines > 2) return false;
        run = 0;
      } else {
        break;
      }
      ++i;
    }
    return true;
  }

  // value_at with the memo: a value completed before the prefix's end (its last character read, a number's end
  // included, inside the prefix) is the same for every text with that prefix
  Res value(const Json& sc0, const std::string& s, size_t& i, int depth) const {
    if (!memo_live_ || i >= base_) return value_at(sc0, s, i, depth);
    const auto it = memo_.find({&sc0, i});
    if (it != memo_.end()) {
      i = it->second;
      return DONE;
    }
    const size_t i0 = i;
    const Res r = value_at(sc0, s, i, depth);
    if (r == DONE && i < base_) memo_.emplace(MemoKey{&sc0, i0}, i);
    return r;
  }
  Res value_at(const Json& sc0, const std::string& s, size_t& i, int depth) const {
    if (depth > 32) return FAIL;
    const Json& sc = norm(sc0);
    if (sc["allOf"].is_array()) {
      const AllOf& a = all_of(sc);
      if (a.merged) return value(*a.merged, s, i, depth + 1);
      bool done = true;
      size_t end = std::string::npos;
      for (const Json* p : a.parts) {
        size_t j = i;
        ++and_depth_;  // (a string in a component is limited by the others too: not free_string_after's)
        const Res r = value(*p, s, j, depth + 1);
        --and_depth_;
        if (r == FAIL) return FAIL;
        if (r == PARTIAL) done = false;
        else if (end == std::string::npos) end = j;
        else if (end != j) return FAIL;  // (the components disagree on where the value ends)
      }
      if (done) { i = end; return DONE; }
      i = s.size();
      return PARTIAL;
    }
    // anyOf / oneOf: the first branch that is not FAIL from here
    for (const char* k : {"anyOf", "oneOf"}) {
      if (!sc[k].is_array()) continue;
      const AltMemo::Key key{&sc, i, and_depth_ > 0 ? -1 - depth : depth};
      Res best = FAIL;
      if (alts_.get(key, best, i)) return best;
      size_t bi = i;
      for (const Json& br : sc[k].items()) {
        size_t j = i;
        const Res r = value(br, s, j, depth + 1);
        if (r == DONE) { best = DONE; bi = j; break; }
        if (r == PARTIAL && best == FAIL) { best = PARTIAL; bi = j; }
      }
      i = bi;
      alts_.put(key, best, i);
      return best;
    }
    if (i >= s.size()) return PARTIAL;
    const char c = s[i];
    // enum / const: the value's text must be (a prefix of) one of the allowed values' JSON text
    if (sc["enum"].is_array() || sc.has("const")) {
      // (strs: the string options' own text, compared decoded, #80; both lists made once per schema node, not for
      //  every check: a 600-value enum was 600 strings built for each candidate token)
      EnumOpts& eo = enum_opts_[&sc];
      if (!eo.made) {
        auto add = [&](const Json& e) {
          if (e.is_string()) eo.strs.push_back(e.str());
          else eo.opts.push_back(e.dump());
        };
        if (sc.has("const")) add(sc["const"]);
        for (const Json& e : sc["enum"].items()) add(e);
        eo.made = true;
      }
      const std::vector<std::string>& opts = eo.opts;
      const std::vector<std::string>& strs = eo.strs;
      if (c == '"' && !strs.empty()) {
        size_t j = i;
        std::string got, pend;
        const Res r = string(s, j, &got, &pend);
        if (r == FAIL) return FAIL;
        if (r == DONE) {
          if (std::find(strs.begin(), strs.end(), got) == strs.end()) return FAIL;
          i = j;
          return DONE;
        }
        for (const std::string& o : strs)
          if (can_become(got, pend, o)) { i = s.size(); return PARTIAL; }
        return FAIL;
      }
      return one_of(opts, s, i);
    }
    if (c == '{') return has_type(sc, "object") ? object(sc, s, i, depth) : FAIL;
    if (c == '[') return has_type(sc, "array") ? array(sc, s, i, depth) : FAIL;
    if (c == '"') return has_type(sc, "string") ? str_value(sc, s, i) : FAIL;
    if (c == '-' || (c >= '0' && c <= '9')) {
      if (!has_type(sc, "number")) return FAIL;
      return integer_only(sc) ? int_value(sc, s, i) : number(s, i, false);
    }
    if (c == 't') return has_type(sc, "boolean") ? literal(s, i, "true") : FAIL;
    if (c == 'f') return has_type(sc, "boolean") ? literal(s, i, "false") : FAIL;
    if (c == 'n') return has_type(sc, "null") ? literal(s, i, "null") : FAIL;
    return FAIL;
  }

  static Res number(const std::string& s, size_t& i, bool integer) {
    if (i < s.size() && s[i] == '-') ++i;
    if (i >= s.size()) return PARTIAL;
    if (s[i] == '0') ++i;
    else if (s[i] >= '1' && s[i] <= '9') { while (i < s.size() && isdigit((unsigned char)s[i])) ++i; }
    else return FAIL;
    if (i >= s.size()) return PARTIAL;
    if (s[i] == '.') {
      if (integer) return FAIL;
      ++i;
      if (i >= s.size()) return PARTIAL;
      if (!isdigit((unsigned char)s[i])) return FAIL;
      while (i < s.size() && isdigit((unsigned char)s[i])) ++i;
      if (i >= s.size()) return PARTIAL;
    }
    if (s[i] == 'e' || s[i] == 'E') {
      if (integer) return FAIL;
      ++i;
      if (i < s.size() && (s[i] == '+' || s[i] == '-')) ++i;
      if (i >= s.size()) return PARTIAL;
      if (!isdigit((unsigned char)s[i])) return FAIL;
      while (i < s.size() && isdigit((unsigned char)s[i])) ++i;
      if (i >= s.size()) return PARTIAL;
    }
    return DONE;
  }
  // the 4 hex digits of a \u escape at s[p..]: their value, -1 when s ends first, -2 when one is not a hex digit
  static long hex4(const std::string& s, size_t p) {
    long v = 0;
    for (size_t k = 0; k < 4; ++k) {
      if (p + k >= s.size()) return -1;
      const int c = tolower((unsigned char)s[p + k]);
      if (!isxdigit(c)) return -2;
      v = v * 16 + (c <= '9' ? c - '0' : c - 'a' + 10);
    }
    return v;
  }
  // a string; its decoded text (UTF-8, \u escapes and surrogate pairs decoded: #80, 2026-11-22) goes to `out` when
  // given, and on PARTIAL inside an escape, the escape's text so far to `pend` (else it is left empty)
  static Res string(const std::string& s, size_t& i, std::string* out, std::string* pend = nullptr) {
    if (pend) pend->clear();
    if (s[i] != '"') return FAIL;
    ++i;
    auto partial = [&](size_t from) {
      if (pend) *pend = s.substr(from);
      i = s.size();
      return PARTIAL;
    };
    while (i < s.size()) {
      const unsigned char c = (unsigned char)s[i];
      if (c == '"') { ++i; return DONE; }
      if (c < 0x20) return FAIL;
      if (c == '\\') {
        if (i + 1 >= s.size()) return partial(i);
        const char e = s[i + 1];
        if (e == 'u') {
          const long v = hex4(s, i + 2);
          if (v == -2) return FAIL;
          if (v == -1) return partial(i);
          uint32_t cp = (uint32_t)v;
          size_t len = 6;
          if (cp >= 0xD800 && cp <= 0xDBFF) {  // (a high surrogate: its low one follows as \uDC00..\uDFFF)
            if (i + 6 >= s.size()) return partial(i);
            if (s[i + 6] == '\\') {
              if (i + 7 >= s.size()) return partial(i);
              if (s[i + 7] == 'u') {
                const long lo = hex4(s, i + 8);
                if (lo == -2) return FAIL;
                if (lo == -1) return partial(i);
                if (lo >= 0xDC00 && lo <= 0xDFFF) {
                  cp = 0x10000 + ((cp - 0xD800) << 10) + ((uint32_t)lo - 0xDC00);
                  len = 12;
                } else {
                  cp = 0xFFFD;
                }
              } else {
                cp = 0xFFFD;
              }
            } else {
              cp = 0xFFFD;  // (a lone surrogate: the replacement character, as a decoder gives)
            }
          } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
            cp = 0xFFFD;
          } else if (plain_ascii(cp)) {
            // (a printable ASCII character needs no escape: refused, so that a model whose next word does not fit
            //  writes the letter itself, not \u0074 after \u0074 (the 4B on #80's schema did))
            return FAIL;
          }
          if (out) put_utf8(*out, cp);
          i += len;
          continue;
        }
        if (!strchr("\"\\/bfnrt", e)) return FAIL;
        if (out) *out += e == 'n' ? '\n' : e == 't' ? '\t' : e == 'r' ? '\r' : e == 'b' ? '\b' : e == 'f' ? '\f' : e;
        i += 2;
        continue;
      }
      if (c >= 0x80) {  // (valid UTF-8 only, as JSON text must be: utf8_len)
        const int n = utf8_len(s, i);
        if (n == 0) return FAIL;
        if (n < 0) {
          if (out) out->append(s, i, std::string::npos);
          i = s.size();
          return PARTIAL;
        }
        if (out) out->append(s, i, (size_t)n);
        i += (size_t)n;
        continue;
      }
      if (out) *out += (char)c;
      ++i;
    }
    return PARTIAL;
  }
  Res object(const Json& sc, const std::string& s, size_t& i, int depth) const {
    ++i;  // '{'
    const Json& props = sc["properties"];
    const Json& addl = sc["additionalProperties"];
    // other keys: allowed with additionalProperties true or a schema, or when no properties are listed
    const bool any_key = addl.is_object() || addl.as_bool(false) || (!props.is_object() && !addl.is_bool());
    std::vector<std::string> seen;
    bool first = true;
    while (true) {
      if (!ws(s, i)) return FAIL;
      if (i >= s.size()) return PARTIAL;
      if (s[i] == '}') {
        for (const Json& r : sc["required"].items())
          if (std::find(seen.begin(), seen.end(), r.str()) == seen.end()) return FAIL;
        ++i;
        return DONE;
      }
      if (!first) {
        if (s[i] != ',') return FAIL;
        if (!more_keys(props, any_key, seen)) return FAIL;  // (a comma only where another key can follow)
        ++i;
        if (!ws(s, i)) return FAIL;
        if (i >= s.size()) return PARTIAL;
      }
      first = false;
      if (s[i] != '"') return FAIL;
      std::string key, pend;
      const Res kr = string(s, i, &key, &pend);
      if (kr == FAIL) return FAIL;
      // the key: one of the listed properties not used yet (one it can still become while it is being written, an
      // unfinished escape included: "message_\u00" is not on its way to "message_kind", #80)
      auto allowed = [&](const std::string& k, bool prefix) {
        if (std::find(seen.begin(), seen.end(), k) != seen.end() && !prefix) return false;
        if (any_key) return true;
        for (const auto& [name, v] : props.entries()) {
          (void)v;
          if (std::find(seen.begin(), seen.end(), name) != seen.end()) continue;
          if (prefix ? can_become(k, pend, name) : name == k) return true;
        }
        return false;
      };
      if (kr == PARTIAL) return allowed(key, true) ? PARTIAL : FAIL;
      if (!allowed(key, false)) return FAIL;
      seen.push_back(key);
      if (!ws(s, i)) return FAIL;
      if (i >= s.size()) return PARTIAL;
      if (s[i] != ':') return FAIL;
      ++i;
      if (!ws(s, i)) return FAIL;
      if (i >= s.size()) return PARTIAL;
      static const Json any = Json::object();
      const Json& vs = props[key].is_null() ? (addl.is_object() ? addl : any) : props[key];
      const Res vr = value(vs, s, i, depth + 1);
      if (vr != DONE) return vr;
    }
  }
  Res array(const Json& sc, const std::string& s, size_t& i, int depth) const {
    ++i;  // '['
    static const Json any = Json::object();
    const Json& items = sc["items"].is_object() ? sc["items"] : any;
    // (prefixItems: item n's own schema, then items; items false: none past them)
    const Json& pre = sc["prefixItems"];
    const int64_t np = pre.is_array() ? (int64_t)pre.size() : 0;
    const int64_t mn = sc["minItems"].as_int(0);
    int64_t mx = sc["maxItems"].as_int(1 << 30);
    if (np && sc["items"].is_bool() && !sc["items"].as_bool()) mx = std::min(mx, np);
    int64_t n = 0;
    while (true) {
      if (!ws(s, i)) return FAIL;
      if (i >= s.size()) return PARTIAL;
      if (s[i] == ']') {
        if (n < mn) return FAIL;
        ++i;
        return DONE;
      }
      // (maxItems reached: only ']' may follow. The comma was taken first until 2026-12-03, so the text ended PARTIAL
      //  on "...}," and no token could follow it: the reply stopped there, #132)
      if (n >= mx) return FAIL;
      if (n > 0) {
        if (s[i] != ',') return FAIL;
        ++i;
        if (!ws(s, i)) return FAIL;
        if (i >= s.size()) return PARTIAL;
      }
      const Res r = value(n < np ? pre[(size_t)n] : items, s, i, depth + 1);
      if (r != DONE) return r;
      ++n;
    }
  }
};

// The first thing in a response_format schema the checker cannot enforce, as a message naming the keyword and its
// JSON path ("" when everything can be): the server answers 400 with it rather than pass the keyword over without a
// word (#144). Annotations are accepted. Tool schemas are not refused (harnesses put format "uri" and the like there):
// the checker enforces what it can in them, and with `all` given every such message is collected for the log.
inline std::string unsupported(const Json& root, std::vector<std::string>* all = nullptr) {
  static const char* annotations[] = {"title", "description", "default", "examples", "$schema", "$id", "$comment",
                                      "deprecated", "readOnly", "writeOnly", "contentMediaType", "contentEncoding"};
  static const char* types[] = {"string", "number", "integer", "boolean", "object", "array", "null"};
  std::string why;
  // (a message: the first one is the answer; collecting, the walk goes on)
  auto bad = [&](const std::string& m) {
    if (why.empty()) why = m;
    if (all) all->push_back(m);
    return all != nullptr;
  };
  auto count_ok = [](const Json& v) { return v.is_number() && v.as_number() >= 0 && v.as_number() == (double)(int64_t)v.as_number(); };
  std::function<bool(const Json&, const std::string&, int)> walk = [&](const Json& sc, const std::string& at, int depth) {
    if (depth > 32) return bad("the schema is nested more than 32 levels deep at " + at);
    if (sc.is_bool()) return sc.as_bool() ? true : bad("the schema false (no value allowed) at " + at + " is not supported");
    if (!sc.is_object()) return bad("a schema at " + at + " is not an object");
    for (const auto& [k, v] : sc.entries()) {
      const std::string here = at + "/" + k;
      if (std::find_if(std::begin(annotations), std::end(annotations), [&](const char* a) { return k == a; }) !=
          std::end(annotations))
        continue;
      bool ok = true;
      if (k == "type") {
        auto known = [&](const Json& t) {
          return t.is_string() && std::find_if(std::begin(types), std::end(types), [&](const char* x) { return t.str() == x; }) != std::end(types);
        };
        ok = known(v) || (v.is_array() && v.size() > 0);
        if (v.is_array())
          for (const Json& t : v.items()) ok = ok && known(t);
        if (!ok) ok = bad("\"type\" at " + here + " is not a JSON type or a list of them");
      } else if (k == "properties" || k == "$defs" || k == "definitions") {
        if (!v.is_object()) {
          ok = bad("\"" + k + "\" at " + here + " is not an object");
        } else {
          for (const auto& [pk, pv] : v.entries()) ok = ok && walk(pv, here + "/" + pk, depth + 1);
        }
      } else if (k == "required") {
        ok = v.is_array();
        for (const Json& r : v.items()) ok = ok && r.is_string();
        if (!ok) ok = bad("\"required\" at " + here + " is not a list of names");
      } else if (k == "additionalProperties") {
        ok = v.is_bool() || walk(v, here, depth + 1);
      } else if (k == "items") {
        // (false: no items past prefixItems)
        if (v.is_array()) ok = bad("\"items\" as a list (a tuple) at " + here + " is not supported: use \"prefixItems\"");
        else if (!(v.is_bool() && !v.as_bool() && sc.has("prefixItems"))) ok = walk(v, here, depth + 1);
      } else if (k == "prefixItems") {
        if (!v.is_array() || v.size() == 0) {
          ok = bad("\"prefixItems\" at " + here + " is not a non-empty list");
        } else {
          for (size_t b = 0; b < v.size() && ok; ++b) ok = walk(v[b], here + "/" + std::to_string(b), depth + 1);
        }
      } else if (k == "minItems" || k == "maxItems" || k == "minLength" || k == "maxLength") {
        if (!count_ok(v)) ok = bad("\"" + k + "\" at " + here + " is not a non-negative integer");
      } else if (k == "minimum" || k == "maximum" || k == "exclusiveMinimum" || k == "exclusiveMaximum") {
        // (on integers only, as llama.cpp: a number's bound has no exact prefix test here)
        if (!v.is_number()) ok = bad("\"" + k + "\" at " + here + " is not a number");
        else if (!integer_only(sc))
          ok = bad("\"" + k + "\" at " + here + " is supported on \"type\": \"integer\" only, not on numbers");
      } else if (k == "format") {
        if (!v.is_string() || !format_pattern(v.str()))
          ok = bad("\"format\" " + v.dump() + " at " + here + " is not supported (date, time, date-time and uuid are)");
        else if (sc.has("pattern"))
          ok = bad("\"format\" with \"pattern\" at " + at + " is not supported");
        else if (sc.has("minLength"))
          ok = bad("\"format\" with \"minLength\" at " + at + " is not supported");
      } else if (k == "enum") {
        if (!v.is_array() || v.size() == 0) ok = bad("\"enum\" at " + here + " is not a non-empty list");
      } else if (k == "const") {
      } else if (k == "anyOf" || k == "oneOf" || k == "allOf") {
        if (!v.is_array() || v.size() == 0) {
          ok = bad("\"" + k + "\" at " + here + " is not a non-empty list");
        } else {
          for (size_t b = 0; b < v.size() && ok; ++b) ok = walk(v[b], here + "/" + std::to_string(b), depth + 1);
        }
      } else if (k == "$ref") {
        const std::string ref = v.str();
        ok = ref == "#";
        for (const char* pre : {"#/$defs/", "#/definitions/"}) {
          const std::string p = pre;
          if (ref.compare(0, p.size(), p) == 0) ok = root[p.substr(2, p.size() - 3)].has(ref.substr(p.size()));
        }
        if (!ok) ok = bad("\"$ref\" " + ref + " at " + here + " does not point into #/$defs or #/definitions of this schema");
      } else if (k == "pattern") {
        if (!v.is_string()) {
          ok = bad("\"pattern\" at " + here + " is not a string");
        } else {
          jre::Nfa n;
          const std::string e = jre::Compiler::compile(v.str(), n);
          if (!e.empty()) ok = bad("\"pattern\" at " + here + " cannot be enforced: " + e);
          else if (sc.has("minLength"))
            ok = bad("\"pattern\" with \"minLength\" at " + at + " is not supported (put the length into the pattern)");
        }
      } else {
        ok = bad("the keyword \"" + k + "\" at " + here + " is not supported: the output could not be held to it");
      }
      if (!ok) return false;
    }
    // (integer bounds no integer meets: no answer could be written)
    if (integer_only(sc)) {
      const IntBounds b = int_bounds(sc);
      if (b.on && b.lo > b.hi && !bad("no integer meets the bounds at " + at)) return false;
    }
    return true;
  };
  walk(root, "#", 0);
  return why;
}

}  // namespace jcon
