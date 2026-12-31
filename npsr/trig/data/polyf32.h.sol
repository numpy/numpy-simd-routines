// f32 sin/cos polynomial coefficients: the Low sets, then the High set.
// 333/346/368 are recoverable Remez warnings the fits below trip; the driver
// would treat them as errors.
suppressmessage(346, 333, 368);

vI = [0x1p-20; pi/2];
vPowers = [|3, 5, 7, 9|];

// Relative error in units of 2^-24; guards regeneration against a worse fit.
procedure ErrULP_(pP) { return dirtyinfnorm(pP(x)/sin(x) - 1, vI) * 0x1p24; };

// Each pin moves a coefficient an integer number of ULPs off its fit and
// holds it while the rest is refitted: c3 off the free fit, then c5, and
// optionally c7, off the latest refit (PolyFit). The pins come from exhaustive
// measurement of the compiled kernel over [0, 1e4]; no analytic criterion sees
// the eval DAG's per-operation rounding. A third pin is used for FMA sin only.
procedure Pinned_(pPins) {
  var vP;
  vP = PolyFit(Float32, sin(x), vPowers, vI, relative, x, pPins);
  Assert(ErrULP_(vP) < 0.25, "pinned set analytic error drifted");
  return Coeffs(vP, vPowers);
};

// Exhaustive [0, 1e4] worst case, pinned vs free fit, in ulp(exact):
//   FMA:     sin 1.725 (free 2.088)   cos 1.781 (free 2.127)
//   non-FMA: sin 1.912 (free 1.939)   cos 1.948 (free 1.966)
// The free FMA maxima are results past |1| (88 sin, 86 cos inputs); the
// pinned sets never leave [-1, 1]. Non-FMA is eval-rounding bound: on the
// grid of c3 pins 0..4 and c5 pins 0..6, pins trim at most 0.03 off the free
// fit and a c3 pin >= 2 costs up to 0.25. Larger pins, [|3, 9, 19|] for sin
// and [|5, 22, 30|] for cos, reach 1.870 and 1.933 but leave 8% and 4% more
// results above 1 ulp. The pinned maxima stay the largest up to the cutovers
// in npsr/trig/inl.h (37,500 with FMA, 12,500 without).
vFmaSin = Pinned_([|3, 1, 6|]);
vFmaCos = Pinned_([|1, -6|]);
vNoFmaSin = Pinned_([|1, 1|]);
vNoFmaCos = Pinned_([|1, 5|]);

Append(
  "// Degree-9 odd sin(x) = x + x^3*P(x^2) on [2^-20, pi/2], pinned off the",
  "// minimax fit.",
  "// Coefficients {c3, c5, c7, c9} for the f32 PolyLow in npsr/trig/low-inl.h:",
  "// one set tuned for the sin path and one for the cos path, per FMA mode.",
  "// See polyf32.h.sol for the recipe, pins and measured worst cases.",
  "template <bool FMA> inline constexpr float kPolyLowF32Sin[] = " @ CArrayT(Float32, vFmaSin, 4) @ ";",
  "template <bool FMA> inline constexpr float kPolyLowF32Cos[] = " @ CArrayT(Float32, vFmaCos, 4) @ ";",
  "template <> inline constexpr float kPolyLowF32Sin<false>[] = " @ CArrayT(Float32, vNoFmaSin, 4) @ ";",
  "template <> inline constexpr float kPolyLowF32Cos<false>[] = " @ CArrayT(Float32, vNoFmaCos, 4) @ ";",
  ""
);

// f32 High coefficients, held and evaluated in double by npsr/trig/high-inl.h.
//
// c1 is fitted, not pinned to 1: MulAdd(r2, poly, c1) + Mul(poly, r) closes in
// the same two ops as the pinned x + x^3*P(x^2), so the free parameter is free
// -- 0.1029 -> 0.0903 ulp. No pinning stage either: eval is in double (~2^-52),
// so unlike the single Low sets above there is no rounding for pins to steer.
//
// The interval tracks the cutover in npsr/trig/inl.h and must move with it: n
// comes from a f32 magic-round, so |r| overshoots pi/2 by up to |x|*1.5e-7:
// 0.00198 below the 37,500 cutover with FMA, 0.00135 below the 12,500 one
// without. Widening costs accuracy fast: 0.0892 ulp at pi/2, 0.0903 here,
// 0.0965 at 0.012, 0.107 at 0.028.
vIHigh = [0x1p-30; pi/2 + 0.002];
vHigh = PolyFit(Float64, sin(x), [|1, 3, 5, 7, 9|], vIHigh, relative, 0, [||]);

// Leaves High<> at 0.5 (final f32 rounding) + 0.0903, the f32 ceiling: the
// Extended kernel above the cutover measures 0.503 (FMA) / 0.504 (non-FMA),
// so this fit -- not the Payne-Hanek reduction -- is what keeps sin/cos off
// correct rounding.
vErrHigh = dirtyinfnorm(vHigh(x)/sin(x) - 1, vIHigh) * 0x1p24;
Assert(vErrHigh < 0.0910, "f32 High fit error regressed: " @ vErrHigh);
// The display is hexadecimal (core.sol), which is unreadable for an error.
SetDisplay(decimal);
vErrHighStr = "" @ (ceil(vErrHigh * 10^4) / 10^4);
RestoreDisplay();

Append(
  "// Degree-9 odd minimax sin(r) on [2^-30, pi/2 + 0.002] for the f32 High path",
  "// in trig/high-inl.h; c1 is fitted, not pinned to 1. See polyf32.h.sol.",
  "// Relative error < " @ vErrHighStr @ " ulp(f32). Coefficients {c1, c3, c5, c7, c9}.",
  "template <typename T> inline constexpr char kPolyHigh[] = {};",
  "template <> inline constexpr double kPolyHigh<float>[] = " @
  CArrayT(Float64, Coeffs(vHigh, [|1, 3, 5, 7, 9|]), 3) @ ";",
  ""
);

WriteCPPHeader("npsr::trig::data");
