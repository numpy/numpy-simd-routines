// Template for one op's foreach_target TU; meson.build fills it per op.
// clang-format off
#define NPSR_OP @OP@
#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "@SELF@"  // NOLINT
#include "hwy/foreach_target.h"  // IWYU pragma: keep
// clang-format on

#include "python/_numpy_sr/operation-inl.h"
