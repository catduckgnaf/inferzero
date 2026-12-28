// The names of the kernels an OpenCL C source defines, in its order: "__kernel void NAME(", with any attributes
// between the words ("__kernel __attribute__((reqd_work_group_size(256, 1, 1)))\nvoid lg_max("). KernelParts
// (zero/clrt.h) picks a kernel's part by them: a name not found builds from the whole set of files. Host only
// (tests/test_kernel_names.cpp).
#pragma once
#include <cctype>
#include <string>
#include <vector>

namespace knames {

inline void skip_space(const std::string& s, size_t& i) {
  while (i < s.size() && isspace((unsigned char)s[i])) ++i;
}
// the identifier at i ("": none), i past it
inline std::string word(const std::string& s, size_t& i) {
  const size_t a = i;
  while (i < s.size() && (isalnum((unsigned char)s[i]) || s[i] == '_')) ++i;
  return s.substr(a, i - a);
}

inline std::vector<std::string> find(const std::string& src) {
  static const std::string key = "__kernel";
  std::vector<std::string> out;
  for (size_t at = src.find(key); at != std::string::npos; at = src.find(key, at + key.size())) {
    size_t i = at + key.size();
    skip_space(src, i);
    std::string w = word(src, i);
    while (w == "__attribute__") {
      skip_space(src, i);
      if (i >= src.size() || src[i] != '(') break;
      int depth = 0;
      do {
        if (src[i] == '(') ++depth;
        else if (src[i] == ')') --depth;
        ++i;
      } while (i < src.size() && depth > 0);
      skip_space(src, i);
      w = word(src, i);
    }
    if (w != "void") continue;  // (the word in a comment)
    skip_space(src, i);
    w = word(src, i);
    if (!w.empty()) out.push_back(w);
  }
  return out;
}

}  // namespace knames
