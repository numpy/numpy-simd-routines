#ifndef NPSR_HWY_H_
#define NPSR_HWY_H_

#include <utility>

#include <hwy/highway.h>
// This macro is used to define intrinsics that are:
// NOTE: HWY_API plus HWY_MAYBE_UNUSED.
// - always inlined when optimising
// - flattened (their callees are inlined into them; not on MSVC)
// - marked maybe unused to suppress warnings when they are not used
// NOTE: we do not need to use HWY_ATTR because we wrap Highway intrinsics in
// HWY_BEFORE_NAMESPACE()/HWY_AFTER_NAMESPACE()
// which implies the necessary target attributes via #pragma.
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
// On SVE and RVV one CountTrue is cheaper than AllFalse + AllTrue
constexpr bool kNativeMaskCount = HWY_TARGET_IS_SVE || HWY_TARGET == HWY_RVV;

// Dekker split product for targets without native FMA, where the
// `MulSub(a, b, a*b)` error idiom degenerates to zero. Masking to half-width
// heads (26 of 53 bits, 12 of 24) makes `head` exact, so a*b == head + rest,
// with rest off by <= 2^-76*|a*b| for double and 2^-33*|a*b| for float.
template <typename V, HWY_IF_FLOAT3264_V(V)>
NPSR_INTRIN void SplitMul(V a, V b, V& head, V& rest) {
  using namespace hn;
  using T = TFromV<V>;
  const DFromV<V> d;
  const RebindToUnsigned<decltype(d)> du;
  using TU = TFromD<decltype(du)>;
  const TU keep = static_cast<TU>(sizeof(T) == 8 ? 0xFFFFFFFFF8000000u
                                                 : 0xFFFFF000u);
  const V mask = BitCast(d, Set(du, keep));
  const V a_hi = And(a, mask);
  const V a_lo = Sub(a, a_hi);
  const V b_hi = And(b, mask);
  const V b_lo = Sub(b, b_hi);
  head = Mul(a_hi, b_hi);
  rest = MulAdd(a_hi, b_lo, Mul(a_lo, b));
}

// c[0] + c[1]*x + ... + c[N-1]*x^(N-1) by Horner's rule
template <typename V, typename T, size_t N, size_t... I>
NPSR_INTRIN V Horner(V x, const T (&c)[N], std::index_sequence<I...>) {
  using namespace hn;
  const DFromV<V> d;
  V p = Set(d, c[N - 1]);
  (void)x;  // unused when N is 1
  ((p = MulAdd(p, x, Set(d, c[N - 2 - I]))), ...);
  return p;
}
template <typename V, typename T, size_t N>
NPSR_INTRIN V Horner(V x, const T (&c)[N]) {
  return Horner(x, c, std::make_index_sequence<N - 1>{});
}

// True for ±inf and sNaN: exponent all ones, quiet bit clear.
// TODO: upstream to Highway; AVX-512DQ does it in one vfpclassps/pd.
template <typename V, HWY_IF_FLOAT_V(V)>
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

// What Trig asks of its argument outside the kernels. Plain Highway here; a
// type without float lanes can answer on the bits.
// |v| <= c, false for a NaN
template <typename V, HWY_IF_FLOAT_V(V)>
NPSR_INTRIN MFromD<DFromV<V>> AbsLe(V v, V c) {
  return hn::Le(hn::Abs(v), c);
}
template <typename V, HWY_IF_FLOAT_V(V)>
NPSR_INTRIN MFromD<DFromV<V>> Finite(V v) {
  return hn::IsFinite(v);
}
template <typename V, HWY_IF_FLOAT_V(V)>
NPSR_INTRIN MFromD<DFromV<V>> IsZero(V v) {
  return hn::Eq(v, hn::Zero(DFromV<V>()));
}
// v - v: zero, or NaN where v is an infinity or a NaN
template <typename V, HWY_IF_FLOAT_V(V)>
NPSR_INTRIN V ZeroOrNaN(V v) {
  return hn::Sub(v, v);
}

}  // namespace npsr::HWY_NAMESPACE
HWY_AFTER_NAMESPACE();

#endif  // NPSR_HWY_FOREACH_H_
