#if defined(NPSR_TRIG_INL_H_) == defined(HWY_TARGET_TOGGLE)  // NOLINT
#ifdef NPSR_TRIG_INL_H_
#undef NPSR_TRIG_INL_H_
#else
#define NPSR_TRIG_INL_H_
#endif

#include "npsr/hwy.h"
#include "npsr/precise.h"
#include "npsr/trig/extended-inl.h"  // Payne-Hanek reduction for huge arguments
#include "npsr/trig/high-inl.h"      // High precision implementation
#include "npsr/trig/low-inl.h"       // Fast low precision implementation

HWY_BEFORE_NAMESPACE();

namespace npsr::HWY_NAMESPACE::trig {
// The float32 High reduces in double; without float64 vectors Extended
// stands in for it, for every input
template <typename Prec, typename T>
constexpr bool kHighIsExtended =
    !Prec::kLowAccuracy && std::is_same_v<T, float> && !HWY_HAVE_FLOAT64;

// The base kernel for the accuracy asked for
template <Operation OP, typename Prec, typename V>
NPSR_INTRIN V Kernel(V x) {
  if constexpr (Prec::kLowAccuracy) {
    return Low<OP>(x);
  } else if constexpr (kHighIsExtended<Prec, TFromV<V>>) {
    return Extended<OP>(x);
  } else {
    return High<OP>(x);
  }
}

// The kernel for the arguments past the threshold
template <Operation OP, typename V>
NPSR_INTRIN V LargeKernel(V x) {
  return Extended<OP>(x);
}

// The thresholds of the extended path; the comment of Trig gives the reasons.
// The primary has no value, so a type without a threshold does not compile.
template <Operation OP, typename Prec, typename T>
inline constexpr T kExtendedAbove;
template <Operation OP, typename Prec>
inline constexpr float kExtendedAbove<OP, Prec, float> =
    kNativeFMA ? 37500.0f : 12500.0f;
template <Operation OP, typename Prec>
inline constexpr double kExtendedAbove<OP, Prec, double> =
    kNativeFMA
        ? 0x1p25
        : (Prec::kLowAccuracy && OP == Operation::kCos ? 0x1p23 : 0x1p24);

/**
 * @brief sin(x) or cos(x), with the accuracy, the special cases and the
 * exceptions that Prec configures
 *
 * @tparam OP       Operation type: kSin or kCos
 * @tparam Prec     Precise configuration class with accuracy/feature flags
 * @tparam V        Highway vector type
 *
 * @param prec      Precise object managing the FP exception flags
 * @param x         Input vector
 * @return          sin(x) or cos(x) depending on OP
 *
 * The kernels, with their largest error in ULP:
 * 1. Low<>, with kLowAccuracy: Cody-Waite reduction and one polynomial.
 *    f32: < 2, every float32 was run. f64: the largest found are 1.99 (sin)
 *    and 2.02 (cos) with FMA, 2.04 and 2.09 without; proved are sin < 2
 *    with FMA, and all of f64 < 2.06 with FMA and < 2.39 without.
 * 2. High<>, otherwise. f32 reduces by π in double: < 0.6, every float32
 *    was run. f64 reduces by π/16 with a table lookup: proved < 0.54 with
 *    FMA and < 0.58 without. Without float64 vectors Extended<> stands in
 *    for the f32 one.
 * 3. Extended<>, with kLargeArgument, for |x| above the threshold:
 *    Payne-Hanek reduction, a slow path. < 0.51: every float32 was run, and
 *    f64 is proved.
 *
 * The thresholds, each below the first input where a base kernel leaves its
 * accuracy:
 * - Float with FMA: 37,500. High's reduced argument leaves the interval
 *   its polynomial is fitted on at 37,900.
 * - Float without FMA: 12,500. Low's n·kPi[1] stops being exact at
 *   |x| = 4134π ≈ 12,987.
 * - Double with FMA: 2^25. At High's zeros n·kPiDiv16[1] stops being
 *   exact; the first wrong result is at 0x1.6c8d43d980e7p+25 (47,782,535.7).
 * - Double without FMA: 2^24. High's n·kPiDiv16[0] stops being exact at
 *   16,777,216.2; Low sin shares the cutover.
 * - Double low-accuracy cos without FMA: 2^23. The 4-word reduction is
 *   3.98 ULP off at the zero 0x1.b951f1572eba5p+23 (x/π = 4603135.5).
 */
template <Operation OP, typename Prec, typename V>
NPSR_INTRIN V Trig(Prec &prec, V x) {
  using namespace hwy::HWY_NAMESPACE;
  using T = TFromV<V>;
  using M = MFromD<DFromV<V>>;
  const DFromV<V> d;
  V ret;
  constexpr bool kOverride = Prec::kLargeArgument && !kHighIsExtended<Prec, T>;
  constexpr bool kHandlesRare =
      kOverride || Prec::kSpecialCases || Prec::kExceptions;
  if constexpr (kHandlesRare) {
    // Step 1: The ordinary lanes: up to the threshold, or every finite one
    // when Extended does not override. A large argument, an infinity and a
    // NaN are the rare ones: all three fail `<=`.
    const T limit =
        kOverride ? kExtendedAbove<OP, Prec, T> : hwy::HighestValue<T>();
    const M is_ordinary = AbsLe(x, Set(d, limit));
    // Whether no lane is ordinary, and whether some lane is rare: from one
    // count on SVE and RVV, from the two cheaper tests elsewhere
    bool no_ordinary, has_rare;
    if constexpr (kNativeMaskCount) {
      const size_t ordinary = CountTrue(d, is_ordinary);
      no_ordinary = ordinary == 0;
      has_rare = ordinary != Lanes(d);
    } else {
      no_ordinary = AllFalse(d, is_ordinary);
      has_rare = !AllTrue(d, is_ordinary);
    }
    // Step 2: Select base algorithm based on accuracy requirements. With no
    // ordinary lane it is skipped: Step 3 fills the finite lanes, and x - x
    // is the NaN of an infinity or a NaN.
    if (HWY_UNLIKELY(no_ordinary)) {
      ret = ZeroOrNaN(x);
    } else {
      ret = Kernel<OP, Prec>(x);
    }
    // Step 3: All the rare lanes need sits behind one unlikely branch: for
    // them an ordinary vector pays one compare.
    if (HWY_UNLIKELY(has_rare)) {
      const M is_finite = kOverride ? Finite(x) : is_ordinary;
      if constexpr (kOverride) {
        // Far enough past the threshold the standard algorithms lose precision
        // to cancellation in x - n*π; the float64 High without FMA does so at
        // once.
        const M has_large_arg = AndNot(is_ordinary, is_finite);
        if (!AllFalse(d, has_large_arg)) {
          ret = IfThenElse(has_large_arg, LargeKernel<OP>(x), ret);
        }
      }
      if constexpr (Prec::kSpecialCases) {
        // IEEE 754 requires: sin(±∞) = NaN, cos(±∞) = NaN
        ret = IfThenElse(is_finite, ret, NaN(d));
      }
      if constexpr (Prec::kExceptions) {
        // Invalid for ±inf and sNaN
        prec.Raise(AllFalse(d, IsInfOrSNaN(x)) ? 0 : FPExceptions::kInvalid);
      }
    }
  } else {
    // No option asks for more than the kernel
    ret = Kernel<OP, Prec>(x);
  }
  // Step 4: -0.0 should return -0.0 for sine
  if constexpr (Prec::kSpecialCases && OP == Operation::kSin) {
    ret = IfThenElse(IsZero(x), x, ret);
  }
  return ret;
}

}  // namespace npsr::HWY_NAMESPACE::trig

// Public API in the main npsr namespace
namespace npsr::HWY_NAMESPACE {

/**
 * @brief Compute sine of vector elements with configurable precision
 *
 * @tparam Prec  Precise configuration (e.g., Precise{kLowAccuracy})
 * @tparam V     Highway vector type
 * @param prec   Precise object managing the FP exception flags
 * @param x      Input vector
 * @return       sin(x) for each element
 *
 * @example
 * ```cpp
 * Precise prec{
 *  kLowAccuracy, kNoLargeArgument, kNoExceptions, kNoSpecialCases
 * };
 * auto result = Sin(prec, input_vector);
 * ```
 */
template <typename Prec, typename V>
NPSR_INTRIN V Sin(Prec &prec, V x) {
  return trig::Trig<trig::Operation::kSin>(prec, x);
}

/**
 * @brief Compute cosine of vector elements with configurable precision
 *
 * @tparam Prec  Precise configuration (e.g., Precise{kLowAccuracy})
 * @tparam V     Highway vector type
 * @param prec   Precise object managing the FP exception flags
 * @param x      Input vector
 * @return       cos(x) for each element
 *
 * @example
 * ```cpp
 * Precise prec{
 *  kLowAccuracy, kNoLargeArgument, kNoExceptions, kNoSpecialCases
 * };
 * auto result = Cos(prec, input_vector);
 * ```
 */
template <typename Prec, typename V>
NPSR_INTRIN V Cos(Prec &prec, V x) {
  return trig::Trig<trig::Operation::kCos>(prec, x);
}

}  // namespace npsr::HWY_NAMESPACE

HWY_AFTER_NAMESPACE();

#endif  // NPSR_TRIG_INL_H_
