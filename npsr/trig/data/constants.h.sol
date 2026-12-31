suppressmessage(185, 186);  // round() reports each rounding up or down

// A constant split into pieces as a C array: the type, the constant, then
// [|mode, bits, ...|] lists for core.sol's Constants
procedure KArray_(pArgs = ...) {
  var vT;
  vT = head(pArgs);
  return CArrayT(vT, Constants @ tail(pArgs), 4) @ ";";
};

// Generate C++ header with various π-related constants for Cody-Waite reduction
// These constants enable accurate computation of r = x - n*π with extended precision
//
// The Cody-Waite method splits π into multiple parts:
//   r = x - n*π₁ - n*π₂ - n*π₃ ...
// where, without FMA, the leading πᵢ have limited precision to keep n*πᵢ exact
//
// Different versions are provided for:
// - FMA (Fused Multiply-Add) vs non-FMA architectures
// - float vs double precision
// - Various precision requirements
Append(
  // Generic template declaration
  "template <typename T, bool FMA> inline constexpr char kPi[] = {};",
  
  // Float π constants for Low precision implementation
  "template <> inline constexpr float kPi<float, true>[] = " @
  KArray_(Float32, pi, [|RN, 24, 24, 24|]),  // FMA: 3x24-bit pieces (full precision each)
  
  "template <> inline constexpr float kPi<float, false>[] = " @
  KArray_(Float32, pi, [|RD, 11, 11, 11|], [|RN, 24|]), // no FMA: 3x11-bit + 1x24-bit
  // The 11-bit pieces ensure n*πᵢ is exact (no rounding) for integer
  // |n| < 2^13 and half-integer (cosine) |n| < 2^12
  
  // Double π constants for Low precision implementation
  "template <> inline constexpr double kPi<double, true>[] = " @
  KArray_(Float64, pi, [|RN, 53, 53, 53|]), // FMA: 3x53-bit pieces
  
  "template <> inline constexpr double kPi<double, false>[] = " @
  KArray_(Float64, pi, [|RN, 24, 24, 24|], [|RN, 53|]), // no FMA: 3x24-bit + 1x53-bit
  // The 24-bit pieces ensure n*πᵢ is exact (no rounding) for the low path's
  // largest quotient; the 53-bit tail sits at 2^-76 so its inexact product
  // rounds ~2^-105, harmless even for tiny reduced arguments near k*π/2
  "",
  
  // π for the f32 High path, which reduces in double.
  // FMA: the fused subtractions never need n*πᵢ to be representable, so two
  // full words do.
  //
  // non-FMA: NegMulAdd decays to `x - fl(n*πᵢ)`, so n*π₀ has to be exact. The
  // quotient is bounded by the f32 magic-round in RoundToPi(), |n| < 2^22,
  // hence a 53-22 = 31-bit head (cos's n = N - 1/2 takes one bit more: exact
  // only for |x| < 2^23). The tail's product rounds by at most 2^-74 up to the
  // 12,500 cutover, 2^-23 of a result ULP at the closest approach to a
  // multiple of π.
  "template <typename T, bool FMA> inline constexpr char kPiHigh[] = {};",
  "template <> inline constexpr double kPiHigh<float, true>[] = " @
  KArray_(Float64, pi, [|RN, 53, 53|]),

  "template <> inline constexpr double kPiHigh<float, false>[] = " @
  KArray_(Float64, pi, [|RN, 31|], [|RN, 53|]),
  "",
  
  // 2π in two pieces, for the Extended kernel's r = 2π·t, t the rest in turns
  "template <typename T> inline constexpr char kPiMul2[] = {};",
  "template <> inline constexpr float kPiMul2<float>[] = " @
  KArray_(Float32, pi*2, [|RN, 24, 24|]),  // 2x24-bit pieces
  
  "template <> inline constexpr double kPiMul2<double>[] = " @
  KArray_(Float64, pi*2, [|RN, 53, 53|]),  // 2x53-bit pieces
  "" 
);

// π/16 for the f64 High path: 53/29/53-bit pieces with FMA. The pieces are
// applied in this natural (descending) order; each subtraction's rounding
// error is captured into r_lo by the reduction DAG. Without FMA the two heads
// (27 and 25 bits) keep n*πᵢ/16 exact for |n| < 85445660 (= ceil(2^24 * 16/π),
// above every quotient on the high path). The 29-bit piece and the 53-bit tail
// round; the tail sits at 2^-91, so its product rounds ~2^-117, harmless
// even for tiny reduced arguments
Append(
  "template <bool FMA> inline constexpr double kPiDiv16[] = " @
  KArray_(Float64, pi/16, [|RN, 53|], [|RN, 29|], [|RN, 53|]),

  "template <> inline constexpr double kPiDiv16<false>[] = " @
  KArray_(Float64, pi/16, [|RN, 27, 27|], [|RN, 29|], [|RN, 53|]),
  "",
  
  // Simple scalar constants
  "// The primaries have no value: a type without one does not compile",
  "template <typename T> inline constexpr T kInvPi;",
  "template <> inline constexpr float kInvPi<float> = " @ single(1/pi) @ "f;",  
  "template <> inline constexpr double kInvPi<double> = " @ double(1/pi) @ ";",
  "",
  
  "template <typename T> inline constexpr T kHalfPi;",
  "template <> inline constexpr float kHalfPi<float> = " @ single(pi/2) @ "f;",
  "template <> inline constexpr double kHalfPi<double> = " @ double(pi/2) @ ";",
  "",
  
  "template <typename T> inline constexpr T k16DivPi;",
  "template <> inline constexpr double k16DivPi<double> = " @ double(16/pi) @ ";",
  ""
);

WriteCPPHeader("npsr::trig::data");

