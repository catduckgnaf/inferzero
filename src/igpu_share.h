// An integrated GPU's share of system RAM, as the memory plans count it (--ctx auto, the --ctx check, the expert
// cache, resident weights): the arithmetic only, so tests/test_igpu_share.cpp checks it on any machine. The engine
// (Engine::igpu_share, zero/engine_slots.h) and the server's catalog (device_global_mem, tools/server_catalog.h) both
// call share() with the same figures, so the catalog plans what the engine will count.
#pragma once
#include <algorithm>
#include <cstdint>

namespace igpu {

constexpr uint64_t kGiB = 1ull << 30;

// The RAM kept for the system out of the total: max(4 GiB, 1/8 of it), the floor the host-weight plans keep too
// (engine_sessions.h). 2026-12-04, #127 (f68c42fe).
inline uint64_t total_cap(uint64_t ram_total) {
  const uint64_t keep = std::max<uint64_t>(4 * kGiB, ram_total / 8);
  return ram_total > keep ? ram_total - keep : 0;  // (0: no cap, RAM unknown or tiny)
}

// The floor kept out of the RAM available at load: max(4 GiB, 1/8 of the total). (Until 2026-12-07: max(2 GiB, 1/16).
// tof06's 140T (#127, 30.8 GiB, xe driver) lost the GPU with 2 GiB kept: Qwen4 with f32 mixers, 19.1 GiB allocated by
// the engine, and the kernel's Mem-Info at the reset showed 0.27 GB free in the Normal zone and 21.06 GB gpu_active:
// the driver's own memory and the process's host side, beyond what the engine counts.)
inline uint64_t avail_floor(uint64_t ram_total) { return std::max<uint64_t>(4 * kGiB, ram_total / 8); }

// The share the RAM available at load allows: available less the floor, rounded down to 0.5 GiB (MemAvailable moves
// by megabytes from one start to the next; rounded, the --ctx auto cache, whose key holds the share, is reused while
// it stays in the same half GiB). At least 0.5 GiB: a system with less than the floor free gets plans that say so,
// not "no cap". 0 when the available RAM is unknown (0): no cap.
inline uint64_t avail_cap(uint64_t ram_total, uint64_t ram_avail) {
  if (ram_avail == 0) return 0;
  const uint64_t fl = avail_floor(ram_total), half = kGiB / 2;
  const uint64_t v = ram_avail > fl ? (ram_avail - fl) / half * half : 0;
  return std::max(v, half);
}

// The most an expert cache may take on a Linux iGPU when it is allocated, from the RAM available then (avail_now) and
// at load (avail_load). It is what is still available, less:
// - the floor;
// - what comes beside the cache (beside);
// - the part of the engine's buffers (engine_bytes, allocated since load) the RAM has not given yet (a buffer may get
//   its pages when first written).
// With nothing else changing it equals the load's plan. It is less where other programs took RAM since the load, or
// where the driver kept freed pages on a kernel that does not list them (tof06's run after a run: 19 GB "used" until
// drop_caches, #127; plat::ram_available_gpu counts them where it does). Both figures are that function's: counted in
// one of them only, the buffers made from such pages would be taken off twice.
// 0 when the RAM is unknown: no limit. 1 when nothing fits.
inline uint64_t cache_room(uint64_t ram_total, uint64_t avail_load, uint64_t avail_now, uint64_t engine_bytes,
                           uint64_t beside) {
  if (ram_total == 0 || avail_now == 0 || avail_load == 0) return 0;
  const uint64_t taken = avail_load > avail_now ? avail_load - avail_now : 0;
  const uint64_t unbacked = engine_bytes > taken ? engine_bytes - taken : 0;
  const uint64_t need = avail_floor(ram_total) + beside + unbacked;
  return avail_now > need ? avail_now - need : 1;
}

// What an integrated GPU's share v counts as: at most the total-based cap, and with use_avail (Linux, where the
// driver offers nearly all the RAM and other programs' use is not counted) at most the available-based cap too.
// Windows' share is about half the RAM and pageable, so it stays out of what else is open (use_avail false).
inline uint64_t share(uint64_t v, uint64_t ram_total, uint64_t ram_avail, bool use_avail) {
  const uint64_t t = total_cap(ram_total);
  if (t > 0) v = std::min(v, t);
  const uint64_t a = use_avail ? avail_cap(ram_total, ram_avail) : 0;
  if (a > 0) v = std::min(v, a);
  return v;
}

}  // namespace igpu
