// Polynomial coefficients of the Extended kernel (extended-inl.h, PHASE 9),
// for |r| <= pi/N (1 + 2^-14) with N = 256 (float) and pi/N (1 + 2^-42) with
// N = 512 (double):
//   sin(r) - r ~ r^3 (s1 + s2 r^2)
//   cos(r) - 1 ~ r^2 (-1/2 + c1 r^2 + c2 r^4)    (no c2 for float)
// The kernel computes f(a) cos(r) + f'(a) sin(r). Where f(a) = 0 the result
// is sin(r) alone, so sin is fitted by relative error. cos(r) - 1 is scaled
// by f(a) and added to a result about as large as f(a), so it is fitted by
// absolute error.

// 346: the Remez step of fpminimax falls back to a slower algorithm
suppressmessage(346);

// pSin, pCos: the powers of r to fit, beyond the fixed r and 1 - r^2/2
procedure Fit_(pT, pN, pSin, pCos) {
  var vI;
  // The relative fit cannot start at 0, where sin(r) is 0. It stops at pi/N:
  // over the overshoot beyond, the error is the same
  vI = [pi/pN * 2^-30; pi/pN];
  return [|
    Coeffs(PolyFit(pT, sin(x), pSin, vI, relative, x, [||]), pSin),
    Coeffs(PolyFit(pT, cos(x), pCos, vI, absolute, 1 - x^2/2, [||]), pCos)
  |];
};

vF32 = Fit_(Float32, 256, [|3, 5|], [|4|]);
vF64 = Fit_(Float64, 512, [|3, 5|], [|4, 6|]);

Append(
  "// sin(r) - r ~ r^3 (k[0] + k[1] r^2), for the Extended kernel",
  "template <typename T> inline constexpr char kSinPolyExt[] = {};",
  "template <> inline constexpr float kSinPolyExt<float>[] = " @
  CArrayT(Float32, vF32[0], 4) @ ";",
  "template <> inline constexpr double kSinPolyExt<double>[] = " @
  CArrayT(Float64, vF64[0], 4) @ ";",
  "",
  "// cos(r) - 1 + r^2/2 ~ r^4 (k[0] + k[1] r^2); float has k[0] only",
  "template <typename T> inline constexpr char kCosPolyExt[] = {};",
  "template <> inline constexpr float kCosPolyExt<float>[] = " @
  CArrayT(Float32, vF32[1], 4) @ ";",
  "template <> inline constexpr double kCosPolyExt<double>[] = " @
  CArrayT(Float64, vF64[1], 4) @ ";",
  ""
);

WriteCPPHeader("npsr::trig::data");
