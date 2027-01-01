// An OpenCL C source with the kernels a build does not ask for taken out (ARC_KERNEL_TRIM, Engine::kernel_source): the
// compiler makes machine code for every kernel of a program, and an engine kernel's program is its whole file with the
// parts in front of it, up to 170 kernels of which one is used.
// What stays: everything outside those kernels (helper functions, macros, types), and inside them every preprocessor
// line but the loop pragmas, so an #if keeps its #endif and a #define made in a kernel's body reaches the code behind
// it. The line breaks stay too, so a build error names the line of the file it always named.
// A kernel is taken out only where its bounds are certain; it stays when an #if crosses them, when its braces differ
// between an #if's branches, when something other than attributes stands in front of it, or when its name is used
// anywhere else (a kernel may call another). The kernel asked for missing: the source as it is.
// Host only (tests/test_kernel_trim.cpp).
#pragma once
#include "kernel_names.h"
#include <algorithm>
#include <cctype>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ktrim {

struct Def {
  size_t a = 0, b = 0;  // (its text, attributes in front included: [a, b))
  std::string name;
};
struct Scan {
  std::string code;                                 // the source with comments and strings blanked, the same length
  std::vector<Def> defs;                            // the kernels whose bounds are certain
  std::unordered_map<std::string, int> kernels;     // every kernel's name -> its definitions
  std::unordered_map<std::string, int> seen;        // ... and how often the code has that word (more: it is used)
};

inline bool word_char(char c) { return isalnum((unsigned char)c) || c == '_'; }

// comments and the insides of strings and character constants as spaces; the line breaks stay
inline std::string blank_comments(const std::string& s) {
  std::string o = s;
  const size_t n = s.size();
  for (size_t i = 0; i < n;) {
    if (s[i] == '/' && i + 1 < n && s[i + 1] == '/') {
      while (i < n && s[i] != '\n') o[i++] = ' ';
    } else if (s[i] == '/' && i + 1 < n && s[i + 1] == '*') {
      size_t e = s.find("*/", i + 2);
      e = e == std::string::npos ? n : e + 2;
      for (; i < e; ++i)
        if (s[i] != '\n') o[i] = ' ';
    } else if (s[i] == '"' || s[i] == '\'') {
      const char q = s[i++];
      while (i < n && s[i] != q && s[i] != '\n') {
        if (s[i] == '\\' && i + 1 < n && s[i + 1] != '\n') o[i++] = ' ';
        o[i++] = ' ';
      }
      if (i < n && s[i] == q) ++i;
    } else {
      ++i;
    }
  }
  return o;
}

// the end of the preprocessor line at i, its continued lines included (behind its line break)
inline size_t directive_end(const std::string& c, size_t i) {
  for (;;) {
    const size_t e = c.find('\n', i);
    if (e == std::string::npos) return c.size();
    size_t k = e;
    while (k > i && (c[k - 1] == '\r' || c[k - 1] == ' ' || c[k - 1] == '\t')) --k;
    if (k == i || c[k - 1] != '\\') return e + 1;
    i = e + 1;
  }
}
// its word ("if", "define", ...)
inline std::string directive_word(const std::string& c, size_t i) {
  ++i;  // (the #)
  while (i < c.size() && (c[i] == ' ' || c[i] == '\t')) ++i;
  return knames::word(c, i);
}

// a #define's line: NAME among attrs when it stands for an attribute, NAME(...) among blocks when its text has braces
inline void note_macro(const std::string& line, std::set<std::string>& attrs, std::set<std::string>& blocks) {
  size_t i = line.find("define") + 6;
  knames::skip_space(line, i);
  const std::string name = knames::word(line, i);
  if (name.empty()) return;
  if (i < line.size() && line[i] == '(') {
    if (line.find('{', i) != std::string::npos) blocks.insert(name);
    return;
  }
  knames::skip_space(line, i);
  if (line.compare(i, 13, "__attribute__") == 0) attrs.insert(name);
}

inline Scan scan(const std::string& src) {
  Scan r;
  r.code = blank_comments(src);
  const std::string& c = r.code;
  for (const std::string& name : knames::find(c)) ++r.kernels[name];
  // One item of the file at a time: from its first word to the '}' or ';' that ends it. A branch of an #if inside it
  // starts from the depths in front of the #if, and every branch must end at the same ones
  struct At {
    int paren = 0, brace = 0;
    bool body = false;
    bool operator==(const At& o) const { return paren == o.paren && brace == o.brace && body == o.body; }
  };
  using Owed = std::unordered_map<std::string, int>;
  struct If {
    At in, out;
    std::string cond;
    Owed outer;  // (what was owed in front of it)
    bool have_out = false, has_else = false, many = false;
  };
  At at;
  std::vector<If> ifs;      // (the ones opened inside the item)
  bool open = false;        // (an item has begun)
  bool sure = true;         // (its bounds are certain)
  bool kernel = false;      // (it holds __kernel)
  bool other = false;       // (a word that is no attribute in front of __kernel)
  size_t begin = 0;
  std::string name, lead;   // (its kernel; its first word)
  // (braces an #if without an #else left open, by its condition's text; an #if's own branches have their own)
  Owed owed;
  std::set<std::string> attrs, blocks;        // (macros that stand for attributes; macros that make whole functions)
  auto close = [&](size_t end) {
    if (kernel && sure && !other && ifs.empty() && owed.empty() && r.kernels.count(name))
      r.defs.push_back({begin, end, name});
    at = At{};
    ifs.clear();
    owed.clear();
    open = kernel = other = false;
    sure = true;
    name.clear(), lead.clear();
  };
  bool line_start = true;
  for (size_t i = 0; i < c.size();) {
    const char ch = c[i];
    if (ch == '\n') {
      line_start = true;
      ++i;
      continue;
    }
    if (isspace((unsigned char)ch)) {
      ++i;
      continue;
    }
    if (ch == '#' && line_start) {
      const std::string w = directive_word(c, i);
      const size_t end = directive_end(c, i);
      if (w == "define") note_macro(c.substr(i, end - i), attrs, blocks);
      if (open) {
        if (w == "if" || w == "ifdef" || w == "ifndef") {
          ifs.push_back({at, at, c.substr(i, end - i), {}});
          std::swap(ifs.back().outer, owed);
        } else if (w == "else" || w == "elif" || w == "endif") {
          if (ifs.empty()) {
            sure = false;  // (an #if from in front of the item)
          } else {
            If& f = ifs.back();
            if (!owed.empty()) sure = false, owed.clear();
            if (f.have_out && !(f.out == at)) sure = false;
            if (!f.have_out) f.out = at, f.have_out = true;
            if (w == "endif") {
              std::swap(f.outer, owed);
              // (no branch taken: the item goes on from the #if. Braces its one branch opened are closed under the
              //  same condition further on, or the bounds are not certain: "} else {" in one #ifdef A, its "}" in
              //  another)
              if (!f.has_else) {
                if (!(f.out == f.in)) {
                  const int d = f.out.brace - f.in.brace;
                  if (f.many || !f.in.brace || f.out.paren != f.in.paren) sure = false;
                  int& o = owed[f.cond];
                  o += d;
                  if (o < 0) sure = false;
                  if (!o) owed.erase(f.cond);
                }
                f.out = f.in;
              }
              at = f.out;
              ifs.pop_back();
            } else {
              if (w == "else") f.has_else = true;
              f.many = true;
              at = f.in;
            }
          }
        }
      }
      i = end;
      continue;  // (the next line: line_start stays)
    }
    if (ch == '}' && line_start && (!i || c[i - 1] == '\n') && open && !(at.brace == 1 && !at.paren)) {
      // (a brace at the start of a line ends its function in these files, whatever the count says: this item's bounds
      //  are not certain, but the next one's are again)
      sure = false;
      close(++i);
      line_start = false;
      continue;
    }
    line_start = false;
    if (!open) open = true, begin = i;
    if (word_char(ch)) {
      const size_t wa = i;
      const std::string w = knames::word(c, i);
      if (lead.empty()) lead = w;
      if (at.paren || at.brace) continue;
      if (w == "__kernel") {
        if (kernel) sure = false;  // (two in one item)
        kernel = true;
        const std::vector<std::string> one = knames::find(c.substr(wa, std::min<size_t>(c.size() - wa, 1024)));
        if (!one.empty()) name = one[0];
      } else if (!kernel && w != "__attribute__" && !attrs.count(w)) {
        other = true;
      }
      continue;
    }
    ++i;
    if (ch == '(') ++at.paren;
    else if (ch == ')') --at.paren;
    else if (ch == '{') ++at.brace, at.body = true;
    else if (ch == '}') --at.brace;
    if (at.paren < 0 || at.brace < 0) sure = false;
    if (at.paren > 0 || at.brace > 0) continue;
    if (ch == ')' && !kernel && !at.body && blocks.count(lead)) close(i);  // (NAME(...) alone: the functions it makes)
    if (ch == '}' && at.body) {
      // (closed inside an #if of its own: another branch may close it too, or go on)
      if (!ifs.empty()) sure = false;
      close(i);
    } else if (ch == ';') {
      sure = false;  // (a declaration, no body)
      close(i);
    }
  }
  for (size_t i = 0; i < c.size();) {
    if (!word_char(c[i])) {
      ++i;
      continue;
    }
    const std::string w = knames::word(c, i);
    if (r.kernels.count(w)) ++r.seen[w];
  }
  return r;
}

// src with every kernel but `name` taken out, as the header says; `cut` (if given): how many were
inline std::string keep_one(const std::string& src, const Scan& sc, const std::string& name, int* cut = nullptr) {
  if (cut) *cut = 0;
  if (!sc.kernels.count(name)) return src;
  std::string out;
  out.reserve(src.size());
  size_t at = 0;
  for (const Def& d : sc.defs) {
    if (d.name == name || sc.seen.at(d.name) != sc.kernels.at(d.name)) continue;
    out.append(src, at, d.a - at);
    for (size_t i = d.a; i < d.b;) {  // (line by line: its preprocessor lines and the line breaks)
      size_t w = i;
      while (w < d.b && (sc.code[w] == ' ' || sc.code[w] == '\t')) ++w;
      const bool first = i == d.a || src[i - 1] == '\n';
      size_t e;
      if (first && w < d.b && sc.code[w] == '#') {
        e = directive_end(sc.code, w);
        const std::string word = directive_word(sc.code, w);
        const bool loop = word == "pragma" && sc.code.substr(w, e - w).find("OPENCL") == std::string::npos;
        if (loop) out.append((size_t)std::count(src.begin() + i, src.begin() + e, '\n'), '\n');
        else out.append(src, i, e - i);
      } else {
        const size_t nl = src.find('\n', i);
        e = nl == std::string::npos || nl >= d.b ? d.b : nl + 1;
        if (src[e - 1] == '\n') out += '\n';
      }
      i = e;
    }
    at = d.b;
    if (cut) ++*cut;
  }
  out.append(src, at, std::string::npos);
  return out;
}
inline std::string keep_one(const std::string& src, const std::string& name, int* cut = nullptr) {
  return keep_one(src, scan(src), name, cut);
}

// The scans of the sources an engine builds from, each made once: a warm start asks for a few hundred kernels of about
// twenty sources, and a scan of the longest takes a few milliseconds
class Trimmer {
 public:
  std::string keep(const std::string& src, const std::string& name) {
    const std::pair<size_t, size_t> key{src.size(), std::hash<std::string>{}(src)};
    auto it = scans_.find(key);
    if (it == scans_.end()) it = scans_.emplace(key, scan(src)).first;
    return keep_one(src, it->second, name);
  }

 private:
  std::map<std::pair<size_t, size_t>, Scan> scans_;
};

}  // namespace ktrim
