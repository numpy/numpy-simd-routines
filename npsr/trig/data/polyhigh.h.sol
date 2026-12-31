// Polynomial coefficients of the float64 High kernel (high-inl.h, Step 3),
// for |r| <= pi/32 + 2^-26:
//   sin(r) - r ~ r^3 (s1 + s2 r^2 + s3 r^4 + s4 r^6)
//   cos(r) - 1 ~ r^2 (c1 + c2 r^2 + c3 r^4 + c4 r^6)
// The kernel computes f(a) cos(r) + f'(a) sin(r). Where f(a) = 0 the result
// is sin(r) alone, so sin is fitted by relative error. cos(r) - 1 is scaled
// by f(a) and added to a result about as large as f(a), so it is fitted by
// absolute error.

// 346: the Remez step of fpminimax falls back to a slower algorithm
// 368: the Remez step fails on the pinned cos refit; fpminimax recovers
suppressmessage(346, 368);

// The relative fit cannot start at 0, where sin(r) is 0. It stops at pi/32:
// over the 2^-26 beyond, the error is the same
vI = [pi/32 * 2^-30; pi/32];
vSin = PolyFit(Float64, sin(x), [|3, 5, 7, 9|], vI, relative, x, [||]);

// The first cos coefficient is pinned 1 ULP below the free fit and the rest
// refitted. About 0.12% of the results are above 0.5 ULP; measured on 1e9
// inputs per range, the pin leaves 1.2-1.4% fewer of them on [0, 2*pi] and
// [-100, 100], and 0.7% (sin) to 1.9% (cos) fewer on [0, pi/4], with and
// without FMA alike. The largest error found is 0.53 either way.
vCos = PolyFit(Float64, cos(x), [|2, 4, 6, 8|], vI, absolute, 1, [|-1|]);

Append(
  "// sin(r) - r ~ r^3 (k[0] + k[1] r^2 + k[2] r^4 + k[3] r^6)",
  "inline constexpr double kSinPolyHighF64[] = " @
  CArrayT(Float64, Coeffs(vSin, [|3, 5, 7, 9|]), 4) @ ";",
  "",
  "// cos(r) - 1 ~ r^2 (k[0] + k[1] r^2 + k[2] r^4 + k[3] r^6)",
  "inline constexpr double kCosPolyHighF64[] = " @
  CArrayT(Float64, Coeffs(vCos, [|2, 4, 6, 8|]), 4) @ ";",
  ""
);

WriteCPPHeader("npsr::trig::data");
