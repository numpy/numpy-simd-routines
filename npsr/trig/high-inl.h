#if defined(NPSR_TRIG_HIGH_INL_H_) == defined(HWY_TARGET_TOGGLE)  // NOLINT
#ifdef NPSR_TRIG_HIGH_INL_H_
#undef NPSR_TRIG_HIGH_INL_H_
#else
#define NPSR_TRIG_HIGH_INL_H_
#endif

#include "npsr/hwy.h"
#include "npsr/lut-inl.h"
#include "npsr/trig/data/data.h"
#include "npsr/trig/low-inl.h"  // Operation

HWY_BEFORE_NAMESPACE();

namespace npsr::HWY_NAMESPACE::trig {

template <Operation OP, typename V, HWY_IF_F32(TFromV<V>)>
NPSR_INTRIN V High(V x) {
  using namespace hn;
  namespace data = ::npsr::trig::data;

  using T = TFromV<V>;
  using D = DFromV<V>;
  using DU = RebindToUnsigned<D>;
  using DH = Half<D>;
  using DW = RepartitionToWide<D>;
  using VW = Vec<DW>;

  const D d;
  const DU du;
  const DH dh;
  const DW dw;
  // Load frequently used constants as vector registers
  const V abs_mask = BitCast(d, Set(du, 0x7FFFFFFF));
  const V x_abs = And(abs_mask, x);
  const V x_sign = AndNot(x_abs, x);

  // Transform cosine to sine using identity: cos(x) = sin(x + π/2)
  const V half_pi = Set(d, data::kHalfPi<T>);
  V x_trans = x_abs;
  if constexpr (OP == Operation::kCos) {
    x_trans = Add(x_abs, half_pi);
  }
  // check zero input/subnormal for cosine (cos(~0) = 1)
  const auto is_cos_near_zero = Eq(x_trans, half_pi);

  // Compute N = round(input/π)
  const V magic_round = Set(d, 0x1.8p23f);
  V n_biased = MulAdd(x_trans, Set(d, data::kInvPi<T>), magic_round);
  V n = Sub(n_biased, magic_round);

  // Adjust quotient for cosine (accounts for π/2 phase shift)
  if constexpr (OP == Operation::kCos) {
    // For cosine, we computed N = round((x + π/2)/π) but need N' for x:
    //   N = round((x + π/2)/π) = round(x/π + 0.5)
    // This is often 1 more than round(x/π), so we subtract 0.5:
    //   N' = N - 0.5
    n = Sub(n, Set(d, 0.5f));
  }
  auto WideCal = [](const VW &nh, const VW &xh_abs) -> VW {
    const DFromV<VW> dw;
    // Cody-Waite r = x - n*π, one word per NegMulAdd. Without FMA the product
    // rounds, so that split spends a third word on 31-bit heads to keep n*πᵢ
    // exact; see constants.h.sol.
    constexpr auto kPiPrec35 = data::kPiPrec35<kNativeFMA>;
    VW r = NegMulAdd(nh, Set(dw, kPiPrec35[0]), xh_abs);
    r = NegMulAdd(nh, Set(dw, kPiPrec35[1]), r);
    if constexpr (!kNativeFMA) {
      r = NegMulAdd(nh, Set(dw, kPiPrec35[2]), r);
    }
    VW r2 = Mul(r, r);

    // Degree-9 odd minimax for sin(r); the fit is this path's whole error
    // budget (0.5 + 0.0903 ULP). c1 is fitted, not pinned to 1 -- same two
    // closing ops as r + r^3*P(r^2), one more free parameter. Within 2^-27.4
    // of 1, so sin(x) still returns x for |x| < 0x1.b7c166p-12. See
    // data/polyf32.h.sol.
    constexpr auto kPoly = data::kSinPolyHighF32;
    VW poly = MulAdd(Set(dw, kPoly[4]), r2, Set(dw, kPoly[3]));
    poly = MulAdd(r2, poly, Set(dw, kPoly[2]));
    poly = MulAdd(r2, poly, Set(dw, kPoly[1]));
    poly = MulAdd(r2, poly, Set(dw, kPoly[0]));
    poly = Mul(poly, r);
    return poly;
  };

  VW poly_lo = WideCal(PromoteLowerTo(dw, n), PromoteLowerTo(dw, x_abs));
  VW poly_up = WideCal(PromoteUpperTo(dw, n), PromoteUpperTo(dw, x_abs));

  V poly = Combine(d, DemoteTo(dh, poly_up), DemoteTo(dh, poly_lo));
  // Extract octant sign information from quotient and flip the sign bit
  poly = Xor(poly,
             BitCast(d, ShiftLeft<sizeof(T) * 8 - 1>(BitCast(du, n_biased))));
  if constexpr (OP == Operation::kCos) {
    poly = IfThenElse(is_cos_near_zero, Set(d, 1.0f), poly);
  } else {
    // Restore original sign for sine (odd function)
    poly = Xor(poly, x_sign);
  }
  return poly;
}
/**
 * This function computes sin(x) or cos(x) for |x| < 2^24 using the Cody-Waite
 * reduction algorithm combined with table lookup and polynomial approximation,
 * achieves <= 1 ULP error for |x| < 2^24 (measured worst case about 0.51 ULP).
 *
 * Algorithm Overview:
 * 1. Range Reduction: Reduces input x to r where |r| < π/16
 *    - Computes n = round(x * 16/π) and r = x - n*π/16
 *    - Uses multi-word π/16 (3 words with FMA, 4 without) for accuracy
 *
 * 2. Table Lookup: Retrieves precomputed sin(n*π/16) and cos(n*π/16)
 *    - Stores high and low parts for both sin and cos (lows packed 32:32)
 *
 * 3. Polynomial Approximation: Computes sin(r) and cos(r)
 *    - sin(r) ≈ r * (1 + r²*P_sin(r²)) where P_sin is a minimax polynomial
 *    - cos(r) ≈ 1 + r²*P_cos(r²) where P_cos is a minimax polynomial
 *
 * 4. Reconstruction: Applies angle addition formulas
 *    - sin(x) = sin(n*π/16 + r) = sin(n*π/16)*cos(r) + cos(n*π/16)*sin(r)
 *    - cos(x) = cos(n*π/16 + r) = cos(n*π/16)*cos(r) - sin(n*π/16)*sin(r)
 *
 */
template <Operation OP, typename V, HWY_IF_F64(TFromV<V>)>
NPSR_INTRIN V High(V x) {
  using namespace hn;
  namespace data = ::npsr::trig::data;
  using T = TFromV<V>;
  using D = DFromV<V>;
  using DU = RebindToUnsigned<D>;
  using VU = Vec<DU>;

  const D d;
  const DU du;

  // Step 1: Range reduction - find n such that x = n*(π/16) + r, where |r| <
  // π/16
  V magic = Set(d, 0x1.8p52);
  V n_biased = MulAdd(x, Set(d, data::k16DivPi<T>), magic);
  V n = Sub(n_biased, magic);

  // Extract integer index for table lookup (n mod 16)
  VU n_int = BitCast(du, n_biased);
  VU table_idx = And(n_int, Set(du, 0xF));  // Mask to get n mod 16

  // Step 2: Load precomputed sine/cosine values for n mod 16
  V sin_hi, cos_hi, cos_lo;
  kKPi16Table.Load(table_idx, sin_hi, cos_hi, cos_lo);
  // Note: cos_lo and sin_lo are packed together (32 bits each) to save memory.
  // cos_lo can be used as-is since it's in the upper bits, sin_lo needs
  // extraction. The precision loss is negligible for the final result.
  // see data/kpi16-inl.h.sol for the table generation code.
  V sin_lo = BitCast(d, ShiftLeft<32>(BitCast(du, cos_lo)));

  // Step 3: Multi-precision computation of remainder r
  // r = x - n*(π/16)_high
  // Without native FMA the non-tail parts carry 27/25/29 bits, so the two
  // leading products n*part are exact for |n| < ceil(2^24*16/π) = 85445660.
  // The part2 and tail products round; the idioms below capture only the
  // subtraction errors. At the op's zeros n is a multiple of 8 (<= 24 bits),
  // so n*part2 is exact there.
  constexpr auto kPiDiv16Prec29 = data::kPiDiv16Prec29<kNativeFMA>;
  V r_hi = NegMulAdd(n, Set(d, kPiDiv16Prec29[0]), x);
  const V pi16_med = Set(d, kPiDiv16Prec29[1]);
  const V pi16_lo = Set(d, kPiDiv16Prec29[2]);
  V r_med = NegMulAdd(n, pi16_med, r_hi);
  V r = NegMulAdd(n, pi16_lo, r_med);

  // Compute low precision part of r for extra accuracy
  V term = NegMulAdd(pi16_med, n, Sub(r_hi, r_med));
  V r_lo = MulAdd(pi16_lo, n, Sub(r, r_med));
  r_lo = Sub(term, r_lo);
  if constexpr (!kNativeFMA) {
    // Fourth piece (48 bits at 2^-91). Reusing the one rounded product in both
    // the subtraction and its error capture keeps (r, r_lo) an exact
    // double-double even when r is tiny near k*π/2.
    const V tail_prod = Mul(n, Set(d, kPiDiv16Prec29[3]));
    const V r_prev = r;
    r = Sub(r_prev, tail_prod);
    r_lo = Add(r_lo, Sub(Sub(r_prev, r), tail_prod));
  }

  // Step 4: Polynomial approximation
  V r2 = Mul(r, r);

  // Minimax polynomial for (sin(r)/r - 1)
  // sin(r)/r = 1 - r²/3! + r⁴/5! - r⁶/7! + ...
  // This polynomial computes the terms after 1
  V sin_poly = Set(d, 0x1.71c97d22a73ddp-19);
  sin_poly = MulAdd(sin_poly, r2, Set(d, -0x1.a01a00ed01edep-13));
  sin_poly = MulAdd(sin_poly, r2, Set(d, 0x1.111111110e99dp-7));
  sin_poly = MulAdd(sin_poly, r2, Set(d, -0x1.5555555555555p-3));

  // Minimax polynomial for (cos(r) - 1)/r²
  // cos(r) = 1 - r²/2! + r⁴/4! - r⁶/6! + ...
  // This polynomial computes (cos(r) - 1)/r²
  V cos_poly = Set(d, 0x1.9ffd7d9d749bcp-16);
  cos_poly = MulAdd(cos_poly, r2, Set(d, -0x1.6c16c075d73f8p-10));
  cos_poly = MulAdd(cos_poly, r2, Set(d, 0x1.555555554e8d6p-5));
  cos_poly = MulAdd(cos_poly, r2, Set(d, -0x1.ffffffffffffcp-2));

  // Step 5: Reconstruction using angle addition formulas
  //
  // Mathematical equivalence between traditional and SVML approaches:
  //
  // Traditional angle addition:
  // sin(a+r) = sin(a)*cos(r) + cos(a)*sin(r)
  // cos(a+r) = cos(a)*cos(r) - sin(a)*sin(r)
  //
  // Where for small r (|r| < π/16):
  // cos(r) ≈ 1 + r²*cos_poly
  // sin(r) ≈ r*(1 + sin_poly) ≈ r + r*sin_poly
  //
  // SVML's efficient linear approximation:
  // sin(a+r) ≈ sin(a) + cos(a)*r + polynomial_corrections
  // cos(a+r) ≈ cos(a) - sin(a)*r + polynomial_corrections
  //
  // This is mathematically equivalent but computationally more efficient:
  // - Uses first-order linear terms directly: Sh + Ch*R, Ch - R*Sh
  // - Applies higher-order polynomial corrections separately
  // - Fewer multiplications and better numerical stability
  //
  // Implementation follows SVML structure:
  // sin(n*π/16 + r) = sin_table + cos_table*remainder (+ corrections)
  // cos(n*π/16 + r) = cos_table - sin_table*remainder (+ corrections)
  V result;
  if constexpr (OP == Operation::kCos) {
    // Cosine reconstruction: cos_table - sin_table*remainder
    // Equivalent to: cos(a)*cos(r) - sin(a)*sin(r) but more efficient
    V res_hi, r_sin_low;
    if constexpr (kNativeFMA) {
      res_hi = NegMulAdd(r, sin_hi, cos_hi);  // cos_hi - r*sin_hi

      // This captures the precision lost in the main computation
      V r_sin_hi = Sub(cos_hi, res_hi);  // Extract high part of multiplication

      // Handles rounding errors and adds the low-part contribution
      r_sin_low = MulSub(r, sin_hi, r_sin_hi);  // Compute multiplication error
    } else {
      // Dekker split stands in for the FMA idiom
      V r_sin, r_sin_rest;
      SplitMul(r, sin_hi, r_sin, r_sin_rest);
      res_hi = Sub(cos_hi, r_sin);
      V r_sin_hi = Sub(cos_hi, res_hi);
      r_sin_low = Add(Sub(r_sin, r_sin_hi), r_sin_rest);
    }
    V sin_low_corr = MulAdd(r, sin_lo, r_sin_low);  // Add sin_low term

    // This is used to apply the low-precision remainder correction
    V sin_cos_r = MulAdd(r, cos_hi, sin_hi);

    // Main low precision correction: cos_low - r_low*(sin_table + cos_table*r)
    // Applies the effect of the low-precision remainder on the final result
    V low_corr = NegMulAdd(r_lo, sin_cos_r, cos_lo);

    // Polynomial corrections using the remainder
    V r_sin = Mul(r, sin_hi);  // For polynomial application

    // Apply polynomial corrections: cos_table*cos_poly - r*sin_table*sin_poly
    // This handles the higher-order terms from cos(r) and sin(r) expansions
    V poly_corr = Mul(cos_hi, cos_poly);  // cos(a) * (cos(r)-1)/r²
    // - sin(a)*r * (sin(r)/r-1)
    poly_corr = NegMulAdd(r_sin, sin_poly, poly_corr);

    // Combine all low precision corrections
    V total_low = Sub(low_corr, sin_low_corr);

    // Final assembly: main_term + r²*polynomial_corrections + low_corrections
    result = MulAdd(r2, poly_corr, total_low);
    result = Add(res_hi, result);

  } else {
    // Sine reconstruction: sin_table + cos_table*remainder
    // Equivalent to: sin(a)*cos(r) + cos(a)*sin(r) but more efficient
    V res_hi, r_cos_low;
    if constexpr (kNativeFMA) {
      res_hi = MulAdd(r, cos_hi, sin_hi);  // sin_hi + r*cos_hi

      // This captures the precision lost in the main computation
      V r_cos_hi = Sub(res_hi, sin_hi);  // Extract high part of multiplication

      // Handles rounding errors and adds the low-part contribution
      r_cos_low = MulSub(r, cos_hi, r_cos_hi);  // Compute multiplication error
    } else {
      // Dekker split stands in for the FMA idiom
      V r_cos, r_cos_rest;
      SplitMul(r, cos_hi, r_cos, r_cos_rest);
      res_hi = Add(sin_hi, r_cos);
      V r_cos_hi = Sub(res_hi, sin_hi);
      r_cos_low = Add(Sub(r_cos, r_cos_hi), r_cos_rest);
    }
    V cos_low_corr = MulAdd(r, cos_lo, r_cos_low);  // Add cos_low term

    // Intermediate term for r_low correction: cos_table - sin_table*r
    // This is used to apply the low-precision remainder correction
    V cos_r_sin = NegMulAdd(r, sin_hi, cos_hi);

    // Main low precision correction: sin_low - r_low*(cos_table - sin_table*r)
    // Applies the effect of the low-precision remainder on the final result
    V low_corr = MulAdd(r_lo, cos_r_sin, sin_lo);
    // Polynomial corrections using the remainder
    V r_cos = Mul(r, cos_hi);  // For polynomial application

    // Apply polynomial corrections: sin_table*cos_poly + r*cos_table*sin_poly
    // This handles the higher-order terms from cos(r) and sin(r) expansions
    V poly_corr = Mul(sin_hi, cos_poly);  // sin(a) * (cos(r)-1)/r²
    poly_corr =
        MulAdd(r_cos, sin_poly, poly_corr);  // + cos(a)*r * (sin(r)/r-1)

    // Combine all low precision corrections
    V total_low = Add(low_corr, cos_low_corr);
    // Final assembly: main_term + r²*polynomial_corrections + low_corrections
    result = MulAdd(r2, poly_corr, total_low);
    result = Add(res_hi, result);
  }

  // Apply final sign correction same for both sine and cosine
  // Both functions change sign every π radians, corresponding to bit 4 of n_int
  // This unified approach works because:
  // - sin(x + π) = -sin(x)
  // - cos(x + π) = -cos(x)
  VU x_sign_int = ShiftLeft<63>(BitCast(du, x));
  // XOR with quadrant info in n_biased
  VU combined = Xor(BitCast(du, n_biased), ShiftLeft<4>(x_sign_int));
  // Extract final sign
  VU sign = ShiftRight<4>(combined);
  sign = ShiftLeft<63>(sign);
  result = Xor(result, BitCast(d, sign));  // Apply sign flip
  return result;
}
// NOLINTNEXTLINE(google-readability-namespace-comments)
}  // namespace npsr::HWY_NAMESPACE::trig

HWY_AFTER_NAMESPACE();

#endif  // NPSR_TRIG_HIGH_INL_H_
