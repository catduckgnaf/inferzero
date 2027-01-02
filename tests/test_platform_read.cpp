// Linux read fallback without a GPU: emulate a valid, CPU-writable USM range which O_DIRECT cannot pin.
#ifndef _WIN32
#include <unistd.h>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <cstdlib>
static char* usm = nullptr;
static size_t usm_bytes = 0;
static int faults = 0;
static ssize_t test_pread(int fd, void* dst, size_t n, off_t off) {
  const uintptr_t p = reinterpret_cast<uintptr_t>(dst), base = reinterpret_cast<uintptr_t>(usm);
  if (usm && p >= base && p - base < usm_bytes) { ++faults; errno = EFAULT; return -1; }
  return ::pread(fd, dst, n, off);
}
#define pread test_pread
#include "../src/platform.h"
#undef pread
int main() {
  char path[] = "/tmp/inferzero-read-XXXXXX";
  int fd = mkstemp(path);
  if (fd < 0) return 1;
  char expected[16384];
  for (size_t i = 0; i < sizeof expected; ++i) expected[i] = (char)(i * 7 + i / 4096);
  if (write(fd, expected, sizeof expected) != sizeof expected) return 2;
  ::close(fd);
  if (posix_memalign(reinterpret_cast<void**>(&usm), 4096, sizeof expected)) return 3;
  usm_bytes = sizeof expected;
  plat::AsyncFile file;
  if (file.open(path, 2)) return 4;
  unlink(path);
  {  // (the disk's flag: a disk's own, a partition's from the folder above, none)
    struct stat st;
    char root[] = "/tmp/inferzero-disk-XXXXXX";
    if (stat("/tmp", &st) || !mkdtemp(root)) return 12;
    const std::string r = root, id = std::to_string(major(st.st_dev)) + ":" + std::to_string(minor(st.st_dev));
    auto put = [](const std::string& dir, char c) {
      std::filesystem::create_directories(dir + "/queue");
      if (FILE* f = fopen((dir + "/queue/rotational").c_str(), "w")) fputc(c, f), fputc('\n', f), fclose(f);
    };
    const bool none = file.on_hard_disk(root);
    std::filesystem::create_directories(r + "/" + id);
    put(r, '1');
    const bool above = file.on_hard_disk(root);
    put(r + "/" + id, '0');
    const bool ssd = file.on_hard_disk(root);
    put(r + "/" + id, '1');
    const bool disk = file.on_hard_disk(root);
    std::filesystem::remove_all(r);
    if (none || !above || ssd || !disk) return 13;
  }
  if (!file.start(0, usm, 4096, 4096) || !file.finish(0) || memcmp(usm, expected + 4096, 4096)) return 5;
  if (faults != 1) return 6;
  if (!file.start(0, usm, 4096, 0) || !file.finish(0) || memcmp(usm, expected, 4096)) return 7;
  if (faults != 1) return 8;
  if (!file.start(0, usm, 8192, 4096) || !file.finish(0) || memcmp(usm, expected + 4096, 8192)) return 9;
  if (!file.start(1, usm, 4096, 8192) || !file.finish(1) || memcmp(usm, expected + 8192, 4096)) return 10;
  if (!file.start(0, usm, 4096, sizeof expected) || file.finish(0) || file.error(0) != EIO) return 11;
  file.close();
  free(usm);
  puts("test_platform_read: all passed");
}
#else
// Windows: a read that the file's end cuts short is a failure, as on Linux (the expert file, zero/expert_store.h)
#include "../src/platform.h"
#include <cstdio>
#include <cstring>
int main() {
  char dir[MAX_PATH], path[MAX_PATH];
  if (!GetTempPathA(MAX_PATH, dir) || !GetTempFileNameA(dir, "izr", 0, path)) return 1;
  static char expected[16384];
  for (size_t i = 0; i < sizeof expected; ++i) expected[i] = (char)(i * 7 + i / 4096);
  FILE* f = fopen(path, "wb");
  if (!f || fwrite(expected, 1, sizeof expected, f) != sizeof expected) return 2;
  fclose(f);
  char* buf = (char*)VirtualAlloc(nullptr, 16384, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
  int rc = 0;
  {
    plat::AsyncFile file;
    const auto read = [&](uint32_t n, uint64_t off) {
      const int s = 0;
      return file.start(s, buf, n, off) && file.wait_any(&s, 1) == 0 && file.finish(s);
    };
    if (file.open(path, 2)) rc = 4;
    else if (!read(8192, 4096) || memcmp(buf, expected + 4096, 8192)) rc = 5;
    else if (read(8192, 12288)) rc = 6;  // (4 KB there, 8 asked for)
    else if (!read(4096, 12288) || memcmp(buf, expected + 12288, 4096)) rc = 7;
  }
  DeleteFileA(path);
  puts(rc ? "test_platform_read: FAILED" : "test_platform_read: all passed");
  return rc;
}
#endif
