// chip.h - the SM count of the GPU this build is for, the one number the kernels' launch grids are sized by. Another
// GPU sets it here or with -DNIBBLER_SMS=<n> for every CUDA and C++ file (README "SM count", PORTING.md "Another GPU").
// Host and device code; standard language only.
#pragma once

#ifndef NIBBLER_SMS
#define NIBBLER_SMS 48   // NVIDIA N1X and GB10
#endif

namespace fp4::gpu {

// A grid written with kSMs decides only which CTA does which part of the work, never the order of a float sum: another
// value changes the speed, not a bit. Grids whose result or barriers depend on their size have their own constants
// (hc::kCtas). A build for more than 48 SMs does not start on a GPU with fewer than it was built for: the routed experts'
// prompt kernel needs its whole grid resident.
inline constexpr int kSMs = NIBBLER_SMS;
static_assert(kSMs > 0);

}  // namespace fp4::gpu
