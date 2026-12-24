// A file id a model copied with a slip (files::near_id, tools/server_files.h).
//   .\build.ps1 tests\test_file_id.cpp; bin\test_file_id.exe
#include "../tools/server_files.h"
#include <cstdio>

int main() {
  const std::vector<std::string> ids = {"1192de2c13c0c9e6", "a0b1c2d3e4f50617", "a0b1c2d3e4f50618"};
  const struct { const char *id, *want; } rows[] = {
      {"192de2c13c0c9e6", "1192de2c13c0c9e6"},    // one dropped (#239)
      {"1192de2c13c0c9e60", "1192de2c13c0c9e6"},  // one added
      {"1192DE2C13C0C9F7", "1192de2c13c0c9e6"},   // two changed, upper case
      {"1192de2c13c0c000", ""},                   // three changed
      {"a0b1c2d3e4f5061", ""},                    // two files as near
      {"192de2c1", ""},                           // too short to tell
      {"192de2c13c0c9.pdf", ""},                  // a name
      {"", ""}};
  int fails = 0;
  for (const auto& r : rows)
    if (files::near_id(r.id, ids) != r.want) {
      std::printf("FAIL %s: %s, expected %s\n", r.id, files::near_id(r.id, ids).c_str(), r.want);
      ++fails;
    }
  if (!files::near_id("192de2c13c0c9e6", {}).empty()) ++fails;
  std::printf(fails ? "test_file_id: %d failure(s)\n" : "test_file_id: all passed\n", fails);
  return fails ? 1 : 0;
}
