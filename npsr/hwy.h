#ifndef NPSR_HWY_H_
#define NPSR_HWY_H_

#include <hwy/highway.h>
// This macro is used to define intrinsics that are:
// NOTE: equals to HWY_API.
// - always inlined
// - flattened (no separate stack frame)
// - marked maybe unused to suppress warnings when they are not used
// NOTE: we do not need to use HWY_ATTR because we wrap Highway intrinsics in
// HWY_BEFORE_NAMESPACE()/HWY_AFTER_NAMESPACE()
// which implies the nessessary target attributes via #pargma.
#define NPSR_INTRIN static HWY_INLINE HWY_FLATTEN HWY_MAYBE_UNUSED
#endif  // NPSR_HWY_H_

#if defined(NPSR_HWY_FOREACH_H_) == defined(HWY_TARGET_TOGGLE)  // NOLINT
#ifdef NPSR_HWY_FOREACH_H_
#undef NPSR_HWY_FOREACH_H_
#else
#define NPSR_HWY_FOREACH_H_
#endif

HWY_BEFORE_NAMESPACE();
namespace npsr::HWY_NAMESPACE {
namespace hn = hwy::HWY_NAMESPACE;
using hn::DFromV;
using hn::MFromD;
using hn::Rebind;
using hn::RebindToUnsigned;
using hn::TFromD;
using hn::TFromV;
using hn::VFromD;
constexpr bool kNativeFMA = HWY_NATIVE_FMA != 0;

// Dekker split product for targets without native FMA, where the
// `MulSub(a, b, a*b)` error idiom degenerates to zero. Masking to 26-bit heads
// makes `head` exact, so a*b == head + rest (rest off by <= ~2^-77*|a*b|).
template <typename V, HWY_IF_F64(TFromV<V>)>
NPSR_INTRIN void SplitMul(V a, V b, V& head, V& rest) {
  using namespace hn;
  const DFromV<V> d;
  const RebindToUnsigned<decltype(d)> du;
  const V mask = BitCast(d, Set(du, 0xFFFFFFFFF8000000u));
  const V a_hi = And(a, mask);
  const V a_lo = Sub(a, a_hi);
  const V b_hi = And(b, mask);
  const V b_lo = Sub(b, b_hi);
  head = Mul(a_hi, b_hi);
  rest = MulAdd(a_hi, b_lo, Mul(a_lo, b));
}

// True for ±inf and sNaN: exponent all ones, quiet bit clear.
// TODO: upstream to Highway; AVX-512DQ does it in one vfpclassps/pd.
template <typename V, HWY_IF_FLOAT3264_V(V)>
NPSR_INTRIN MFromD<DFromV<V>> IsInfOrSNaN(V v) {
  using namespace hn;
  using T = TFromV<V>;
  const DFromV<V> d;
  const RebindToUnsigned<decltype(d)> du;
  using TU = TFromD<decltype(du)>;
  const TU exp = hwy::ExponentMask<T>();
  const TU quiet = TU{1} << (hwy::MantissaBits<T>() - 1);
  return RebindMask(d,
                    Eq(And(BitCast(du, v), Set(du, exp | quiet)), Set(du, exp)));
}

}  // namespace npsr::HWY_NAMESPACE
HWY_AFTER_NAMESPACE();

#endif  // NPSR_HWY_FOREACH_H_
