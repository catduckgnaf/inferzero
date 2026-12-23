// Where serverz looks for the folders it ships with (zero/kernels, webui), host only (tools/server.cpp;
// tests/test_find_dir.cpp). The program's own come first: next to the program (bin/../name, as in the packages and the
// build), then beside it (bin/name); the current folder last, so a dev build run from a checkout's root still finds
// them. The current folder first made a program read the kernels of whatever release it was started in (the
// container's working directory), which crashed on a kernel its own release needs.
#pragma once
#include <filesystem>
#include <string>
#include <system_error>
#ifdef _WIN32
#include <windows.h>
#endif

namespace finddir {

// this program's folder (runz, serverz and the other tools next to it); empty when it cannot be read
inline std::filesystem::path exe_dir() {
#ifdef _WIN32
  wchar_t b[MAX_PATH * 2];
  const DWORD n = GetModuleFileNameW(nullptr, b, (DWORD)(sizeof b / sizeof b[0]));
  if (n == 0 || n >= sizeof b / sizeof b[0]) return {};
  return std::filesystem::path(std::wstring(b, n)).parent_path();
#else
  std::error_code ec;
  const std::filesystem::path p = std::filesystem::read_symlink("/proc/self/exe", ec);
  return ec ? std::filesystem::path() : p.parent_path();
#endif
}

// the first of exe_dir/../name, exe_dir/name and cwd/name that is a folder; none: name as given. An empty exe_dir
// (the program's place unknown) leaves its two out, as they would be the current folder's under another name.
inline std::string find_dir(const std::filesystem::path& exe_dir, const std::filesystem::path& cwd,
                            const std::string& name) {
  namespace fs = std::filesystem;
  std::error_code ec;
  if (!exe_dir.empty())
    for (const fs::path& p : {exe_dir.parent_path() / name, exe_dir / name})
      if (fs::is_directory(p, ec)) return p.string();
  if (fs::is_directory(cwd / name, ec)) return (cwd / name).string();
  return name;
}

// the kernel folder to use: --kernels as given, except the default's names ("zero/kernels", "kernels"), which are
// looked for as above
inline std::string kernel_dir(const std::string& given, const std::filesystem::path& exe_dir,
                              const std::filesystem::path& cwd) {
  if (given != "kernels" && given != "zero/kernels") return given;
  return find_dir(exe_dir, cwd, given);
}

}  // namespace finddir
