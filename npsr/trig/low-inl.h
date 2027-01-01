#if defined(NPSR_TRIG_LOW_INL_H_) == defined(HWY_TARGET_TOGGLE)  // NOLINT
#ifdef NPSR_TRIG_LOW_INL_H_
#undef NPSR_TRIG_LOW_INL_H_
#else
#define NPSR_TRIG_LOW_INL_H_
#endif

#include "npsr/hwy.h"
#include "npsr/trig/data/data.h"

HWY_BEFORE_NAMESPACE();

namespace npsr::HWY_NAMESPACE::trig {

enum class Operation { kSin = 0, kCos = 1 };

template <Operation OP, typename V, HWY_IF_F32(TFromV<V>)>
NPSR_INTRIN V PolyLow(V r, V r2) {
  using namespace hn;
  namespace data = ::npsr::trig::data;

  constexpr bool kCos = OP == Operation::kCos;
  // cos reduces around (N - 0.5)·π, so both ops evaluate sin(r) here; the
  // per-op/per-mode sets differ only in pinning (see data/polyf32.h.sol).
  constexpr auto &kSet = (kCos ? data::kPolyLowF32Cos<kNativeFMA>
                               : data::kPolyLowF32Sin<kNativeFMA>);
  V poly = Horner(r2, kSet);
  // r + r³·poly in three ops; r·poly first measures 0.03 to 0.07 ULP better
  // than r³ first. With FMA r2 is the square of the argument one word of π
  // short: on every float32 up to the cutover no result differs.
  poly = Mul(r, poly);
  return MulAdd(poly, r2, r);
}

// r is the fully reduced argument; r2 may be the square of a shorter one
template <Operation OP, typename V, HWY_IF_F64(TFromV<V>)>
NPSR_INTRIN V PolyLow(V r, V r2) {
  using namespace hn;
  namespace data = ::npsr::trig::data;

  constexpr bool kCos = OP == Operation::kCos;
  // as for f32, both ops evaluate sin(r); the sets differ only in the c3 pin
  // (see data/polyf64.h.sol)
  constexpr auto &kSet = (kCos ? data::kPolyLowF64Cos<kNativeFMA>
                               : data::kPolyLowF64Sin<kNativeFMA>);
  V poly = Horner(r2, kSet);
  // r + r³·poly. With FMA r2 comes from the argument one word of π short:
  // n·π[2] is below 2^-84, so both are the same double from |r| >= 2^-27
  // on, and below that r³·poly does not reach the result.
  V r3 = Mul(r2, r);
  return MulAdd(r3, poly, r);
}

// The shared opening of Low and the float32 High. Cosine runs as
// sin(x + π/2): x_trans is |x|, shifted by π/2 for cosine. Returns n, the
// multiple of π to subtract from |x|; the low mantissa bit of n_biased is the
// parity of the rounded quotient.
template <Operation OP, typename V>
NPSR_INTRIN V RoundToPi(V x_abs, V &x_trans, V &n_biased) {
  using namespace hn;
  namespace data = ::npsr::trig::data;
  using T = TFromV<V>;
  const DFromV<V> d;

  x_trans = x_abs;
  if constexpr (OP == Operation::kCos) {
    x_trans = Add(x_abs, Set(d, data::kHalfPi<T>));
  }
  // Adding the magic number, 1.5 * 2^(mantissa bits), rounds x_trans/π to an
  // integer in the mantissa
  const V magic_round =
      Set(d, static_cast<T>(3ull << (hwy::MantissaBits<T>() - 1)));
  n_biased = MulAdd(x_trans, Set(d, data::kInvPi<T>), magic_round);
  V n = Sub(n_biased, magic_round);
  if constexpr (OP == Operation::kCos) {
    // N = round((x + π/2)/π) = round(x/π + 0.5); the multiple of π that x
    // itself is near is N - 0.5
    n = Sub(n, Set(d, static_cast<T>(0.5)));
  }
  return n;
}

// The shared closing: the sign from the parity of the rounded quotient
// (n_biased), then the sign of x for sine, or the exact 1 for cosine near
// zero.
template <Operation OP, typename V, class M>
NPSR_INTRIN V ApplySign(V res, V n_biased, V x, M is_cos_one) {
  using namespace hn;
  using T = TFromV<V>;
  const DFromV<V> d;
  const RebindToUnsigned<decltype(d)> du;
  // The lowest bit of n_biased flips the sign: one half period
  res = Xor(res,
            BitCast(d, ShiftLeft<sizeof(T) * 8 - 1>(BitCast(du, n_biased))));
  if constexpr (OP == Operation::kCos) {
    return IfThenElse(is_cos_one, Set(d, static_cast<T>(1.0)), res);
  } else {
    (void)is_cos_one;
    return Xor(res, And(SignBit(d), x));  // sine is odd
  }
}

// cos(x) rounds to exactly 1 up to these (largest such value per type).
// Answering 1 directly instead of catching only x_trans == half_pi matters
// for correctness: tiny x reduces to r hugging pi/2, where the poly's per-op
// rounding cannot land on 1.0 for every such r.
// The primary has no value, so a type without one does not compile.
template <typename T>
inline constexpr T kCosOneMax;
template <>
inline constexpr float kCosOneMax<float> = 0x1p-12f;
template <>
inline constexpr double kCosOneMax<double> = 0x1.6a09e667f3bccp-27;

template <Operation OP, typename V>
NPSR_INTRIN V Low(V x) {
  using namespace hn;
  namespace data = ::npsr::trig::data;

  const DFromV<V> d;
  using T = TFromV<V>;
  using M = MFromD<DFromV<V>>;
  const V x_abs = Abs(x);
  const M is_cos_one = Le(x_abs, Set(d, kCosOneMax<T>));

  V x_trans, n_biased;
  V n = RoundToPi<OP>(x_abs, x_trans, n_biased);

  // Cody-Waite reduction with multi-word π (3 words with FMA, 4 without)
  constexpr auto kPi = data::kPi<T, kNativeFMA>;
  V r = NegMulAdd(n, Set(d, kPi[0]), x_abs);
  r = NegMulAdd(n, Set(d, kPi[1]), r);
  V r_full;
  if constexpr (kNativeFMA) {
    r_full = NegMulAdd(n, Set(d, kPi[2]), r);
  } else {
    // n·π[2] is exact, so Fast2Sum recovers the π[2] rounding error into the
    // π[3] step.
    const V p2 = Mul(n, Set(d, kPi[2]));
    const V ra = Sub(r, p2);
    const V sub_err = Sub(Sub(r, ra), p2);
    r_full = Sub(ra, Sub(Mul(n, Set(d, kPi[3])), sub_err));
    // Without FMA the polynomial needs the fully reduced value: r still owes
    // the last two π words.
    r = r_full;
  }

  V r2 = Mul(r, r);
  V res = PolyLow<OP>(r_full, r2);
  return ApplySign<OP>(res, n_biased, x, is_cos_one);
}
// NOLINTNEXTLINE(google-readability-namespace-comments)
}  // namespace npsr::HWY_NAMESPACE::trig

HWY_AFTER_NAMESPACE();

#endif  // NPSR_TRIG_LOW_INL_H_
