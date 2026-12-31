#if defined(NPSR_TRIG_HIGH_INL_H_) == defined(HWY_TARGET_TOGGLE)  // NOLINT
#ifdef NPSR_TRIG_HIGH_INL_H_
#undef NPSR_TRIG_HIGH_INL_H_
#else
#define NPSR_TRIG_HIGH_INL_H_
#endif

#include "npsr/hwy.h"
#include "npsr/lut-inl.h"
#include "npsr/trig/data/data.h"
#include "npsr/trig/low-inl.h"  // Operation, RoundToPi, ApplySign

HWY_BEFORE_NAMESPACE();

namespace npsr::HWY_NAMESPACE::trig {

// sin(x - n·π) for the High of T, computed in lanes of the next wider type:
// nh and xh_abs are n and |x| of one half of the vector, promoted
template <typename T, typename VW>
NPSR_INTRIN VW SinInWide(VW nh, VW xh_abs) {
  using namespace hn;
  namespace data = ::npsr::trig::data;
  const DFromV<VW> dw;
  // Cody-Waite r = x - n*π, one word per NegMulAdd. Without FMA the product
  // rounds, so that split has a shorter first word to keep n*π₀ exact; see
  // constants.h.sol.
  constexpr auto &kPiHigh = data::kPiHigh<T, kNativeFMA>;
  VW r = NegMulAdd(nh, Set(dw, kPiHigh[0]), xh_abs);
  r = NegMulAdd(nh, Set(dw, kPiHigh[1]), r);
  VW r2 = Mul(r, r);

  // float32: degree-9 odd minimax for sin(r); the fit is this path's whole
  // error budget (0.5 + 0.0903 ULP). c1 is fitted, not pinned to 1 -- same two
  // closing ops as r + r^3*P(r^2), one more free parameter. Within 2^-27.4
  // of 1, so sin(x) still returns x for |x| < 0x1.b7c166p-12. See
  // data/polyf32.h.sol.
  return Mul(Horner(r2, data::kPolyHigh<T>), r);
}

template <Operation OP, typename V, HWY_IF_NOT_T_SIZE_V(V, 8)>
NPSR_INTRIN V High(V x) {
  using namespace hn;
  namespace data = ::npsr::trig::data;

  using T = TFromV<V>;
  using D = DFromV<V>;
  using M = MFromD<D>;
  using DH = Half<D>;
  using DW = RepartitionToWide<D>;
  using VW = Vec<DW>;

  const D d;
  const DH dh;
  const DW dw;
  const V x_abs = Abs(x);
  V x_trans, n_biased;
  V n = RoundToPi<OP>(x_abs, x_trans, n_biased);
  // cos of a zero or tiny x: x + π/2 rounds to π/2, and the answer is 1
  const M is_cos_one = Eq(x_trans, Set(d, data::kHalfPi<T>));

  VW res_lower = SinInWide<T>(PromoteLowerTo(dw, n), PromoteLowerTo(dw, x_abs));
  VW res_upper = SinInWide<T>(PromoteUpperTo(dw, n), PromoteUpperTo(dw, x_abs));

  V res = Combine(d, DemoteTo(dh, res_upper), DemoteTo(dh, res_lower));
  return ApplySign<OP>(res, n_biased, x, is_cos_one);
}
// The float64 reduction to the π/16 grid: x = n·(π/16) + r + r_lo with
// |r| < π/32 + 2^-26 (16/π is rounded, and without FMA so is the product
// that gives n), valid for |x| up to 2^25 with FMA and 2^24 without.
// The low mantissa bits of n_biased are n.
template <typename V, HWY_IF_F64(TFromV<V>)>
NPSR_INTRIN void ReducePi16(V x, V &n_biased, V &r, V &r_lo) {
  using namespace hn;
  namespace data = ::npsr::trig::data;
  using T = TFromV<V>;
  const DFromV<V> d;

  V magic_round = Set(d, 0x1.8p52);
  n_biased = MulAdd(x, Set(d, data::k16DivPi<T>), magic_round);
  V n = Sub(n_biased, magic_round);

  // r0, r1 and r are x less one, two and three pieces of n*(π/16)
  // Without native FMA the non-tail parts carry 27/25/29 bits, so the two
  // leading products n*part are exact for |n| < ceil(2^24*16/π) = 85445660.
  // The part2 and tail products round; the idioms below capture only the
  // subtraction errors. At the op's zeros n is a multiple of 8 (<= 24 bits),
  // so n*part2 is exact there.
  constexpr auto kPiDiv16 = data::kPiDiv16<kNativeFMA>;
  V r0 = NegMulAdd(n, Set(d, kPiDiv16[0]), x);
  const V pi16_1 = Set(d, kPiDiv16[1]);
  const V pi16_2 = Set(d, kPiDiv16[2]);
  V r1 = NegMulAdd(n, pi16_1, r0);
  r = NegMulAdd(n, pi16_2, r1);

  // r_lo is what the last two subtractions rounded away
  V r1_err = NegMulAdd(pi16_1, n, Sub(r0, r1));
  r_lo = MulAdd(pi16_2, n, Sub(r, r1));
  r_lo = Sub(r1_err, r_lo);
  if constexpr (!kNativeFMA) {
    // Fourth piece (48 bits at 2^-91). Reusing the one rounded product in both
    // the subtraction and its error capture keeps the error of the tail
    // subtraction consistent with r, even when r is tiny near k*π/2.
    const V tail_prod = Mul(n, Set(d, kPiDiv16[3]));
    const V r_prev = r;
    r = Sub(r_prev, tail_prod);
    r_lo = Add(r_lo, Sub(Sub(r_prev, r), tail_prod));
  }
}

// A term of the float64 High that carries f': plus for sine, minus for cosine
template <Operation OP, typename V>
NPSR_INTRIN V AddDeriv(V c, V p) {
  using namespace hn;
  return OP == Operation::kCos ? Sub(c, p) : Add(c, p);
}
template <Operation OP, typename V>
NPSR_INTRIN V MulAddDeriv(V a, V b, V c) {
  using namespace hn;
  return OP == Operation::kCos ? NegMulAdd(a, b, c) : MulAdd(a, b, c);
}

/**
 * This function computes sin(x) or cos(x) for |x| up to 2^25 with FMA and 2^24
 * without, using the Cody-Waite reduction algorithm combined with table lookup
 * and polynomial approximation. The error there is proved below 0.54 ULP with
 * FMA and below 0.58 without (measured worst case about 0.53 ULP).
 *
 * Algorithm Overview:
 * 1. Range Reduction: Reduces input x to r where |r| < π/32 + 2^-26
 *    - Computes n = round(x * 16/π) and r = x - n*π/16
 *    - Uses multi-word π/16 (3 words with FMA, 4 without) for accuracy
 *
 * 2. Table Lookup: Retrieves precomputed sin(n*π/16) and cos(n*π/16)
 *    - Stores high and low parts for both sin and cos (lows packed 32:32)
 *
 * 3. Polynomial Approximation: Computes sin(r) and cos(r)
 *    - sin(r) ≈ r * (1 + r²*P_sin(r²)) where P_sin is a minimax polynomial
 *    - cos(r) ≈ 1 + r²*P_cos(r²) where P_cos is near-minimax (its first
 *      coefficient is pinned, see data/polyhigh.h.sol)
 *
 * 4. Reconstruction: Applies angle addition formulas
 *    - sin(x) = sin(n*π/16 + r) = sin(n*π/16)*cos(r) + cos(n*π/16)*sin(r)
 *    - cos(x) = cos(n*π/16 + r) = cos(n*π/16)*cos(r) - sin(n*π/16)*sin(r)
 *
 */
template <Operation OP, typename V, HWY_IF_F64(TFromV<V>)>
NPSR_INTRIN V High(V x) {
  using namespace hn;
  using D = DFromV<V>;
  using DU = RebindToUnsigned<D>;
  using VU = Vec<DU>;

  const D d;
  const DU du;

  // Step 1: Range reduction
  V n_biased, r, r_lo;
  ReducePi16(x, n_biased, r, r_lo);

  // The low mantissa bits of n_biased are n: index the table with n mod 16
  VU n_bits = BitCast(du, n_biased);
  VU table_idx = And(n_bits, Set(du, 0xF));

  // Step 2: Load precomputed sine/cosine values for n mod 16
  V sin_hi, cos_hi, cos_lo;
  kKPi16Table.Load(table_idx, sin_hi, cos_hi, cos_lo);
  // Note: cos_lo and sin_lo are packed together (32 bits each) to save memory.
  // cos_lo can be used as-is since it's in the upper bits, sin_lo needs
  // extraction. The precision loss is negligible for the final result.
  // see data/kpi16-inl.h.sol for the table generation code.
  V sin_lo = BitCast(d, ShiftLeft<32>(BitCast(du, cos_lo)));

  // Step 3: Polynomial approximation
  V r2 = Mul(r, r);

  // Minimax polynomial for (sin(r)/r - 1)/r²
  // sin(r)/r = 1 - r²/3! + r⁴/5! - r⁶/7! + ...
  V sin_poly = Horner(r2, ::npsr::trig::data::kSinPolyHighF64);

  // Near-minimax polynomial for (cos(r) - 1)/r², first coefficient pinned
  // cos(r) = 1 - r²/2! + r⁴/4! - r⁶/6! + ...
  V cos_poly = Horner(r2, ::npsr::trig::data::kCosPolyHighF64);

  // Step 4: Reconstruction, one path for both:
  //   f(a + r) = f(a)*cos(r) + f'(a)*sin(r)
  //            = f(a) + f'(a)*r + f(a)*(cos(r) - 1) + f'(a)*(sin(r) - r)
  // with f = sin, f' = cos for sine and f = cos, f' = -sin for cosine. The
  // minus is folded into the operations below, so `other` is f' for sine and
  // -f' for cosine.
  constexpr bool kCos = OP == Operation::kCos;
  const V func_hi = kCos ? cos_hi : sin_hi;
  const V func_lo = kCos ? cos_lo : sin_lo;
  const V other_hi = kCos ? sin_hi : cos_hi;
  const V other_lo = kCos ? sin_lo : cos_lo;

  V res_hi, r_other_low;
  if constexpr (kNativeFMA) {
    res_hi = MulAddDeriv<OP>(r, other_hi, func_hi);
    // the part of r*other_hi that res_hi took, then what it left behind
    V taken = kCos ? Sub(func_hi, res_hi) : Sub(res_hi, func_hi);
    r_other_low = MulSub(r, other_hi, taken);
  } else {
    // Dekker split stands in for the FMA idiom
    V r_other, r_other_rest;
    SplitMul(r, other_hi, r_other, r_other_rest);
    res_hi = AddDeriv<OP>(func_hi, r_other);
    V taken = kCos ? Sub(func_hi, res_hi) : Sub(res_hi, func_hi);
    r_other_low = Add(Sub(r_other, taken), r_other_rest);
  }
  V other_low_corr = MulAdd(r, other_lo, r_other_low);
  // `other` at a + r, to first order, for the effect of r_lo
  V other_at_r =
      kCos ? MulAdd(r, func_hi, other_hi) : NegMulAdd(r, func_hi, other_hi);
  V low_corr = MulAddDeriv<OP>(r_lo, other_at_r, func_lo);
  // f(a)*(cos(r) - 1)/r² + f'(a)*r*(sin(r)/r - 1)/r²
  V poly_corr =
      MulAddDeriv<OP>(Mul(r, other_hi), sin_poly, Mul(func_hi, cos_poly));
  V total_low = AddDeriv<OP>(low_corr, other_low_corr);
  V result = Add(res_hi, MulAdd(r2, poly_corr, total_low));

  // Both functions change sign every π radians: bit 4 of n. A negative n (or
  // r, when n = 0) carries x's sign; -0.0 comes out +0.0 and Trig restores it.
  VU sign = ShiftLeft<63>(ShiftRight<4>(n_bits));
  result = Xor(result, BitCast(d, sign));
  return result;
}
// NOLINTNEXTLINE(google-readability-namespace-comments)
}  // namespace npsr::HWY_NAMESPACE::trig

HWY_AFTER_NAMESPACE();

#endif  // NPSR_TRIG_HIGH_INL_H_
