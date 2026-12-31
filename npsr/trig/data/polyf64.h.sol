// f64 Low sin/cos polynomial coefficients, one set per op and FMA mode.
// 346: the Remez step of fpminimax falls back to a slower algorithm
suppressmessage(346);

vI = [0x1p-20; pi/2];
vPowers = [|3, 5, 7, 9, 11, 13, 15, 17|];

// Degree-17 odd sin(x) = x + x^3*P(x^2), by relative error. Not the minimax
// fit: with FMA that one rounds past 1 near pi/2, so c3 is moved pK3 ULPs
// off it and held while the rest is refit (PolyFit). pK3 was picked by
// measuring the compiled kernel.
procedure Pinned_(pK3) {
  var vP;
  vP = PolyFit(Float64, sin(x), vPowers, vI, relative, x, [|pK3|]);
  // guards regeneration against a fit that did not converge
  Assert(dirtyinfnorm(vP / sin(x) - 1, vI) < 2^-53,
         "f64 Low set (" @ pK3 @ ") error regressed");
  return Coeffs(vP, vPowers);
};

// Largest error found, in ULP against MPFR, with its input. Searched: up to
// 1e11 inputs per set, every reduced argument from 1.5703125 up, and inputs
// whose reduced argument rounds by nearly half an ulp. No result passes 1:
//   FMA:     sin 1.9931 at 0x1.921f6cbbfc79ep+0 (proved < 2)
//            cos 2.0239 at 0x1.011bfff265ffcp-3
//   non-FMA: sin 2.0426 at 0x1.8a5264ec9f0bap+13
//            cos 2.0901 at 0x1.2aa28da623cccp-3
vFmaSin = Pinned_(30);
vFmaCos = Pinned_(31);
vNoFmaSin = Pinned_(-1);
vNoFmaCos = Pinned_(2);

Append(
  "// Degree-17 odd sin(x) = x + x^3*P(x^2) on [2^-20, pi/2], c3 pinned off",
  "// the minimax fit.",
  "// Coefficients {c3, c5, ..., c17} for the f64 PolyLow in",
  "// npsr/trig/low-inl.h: one set tuned for the sin path and one for the cos",
  "// path, per FMA mode. See polyf64.h.sol for the pins and measured errors.",
  "template <bool FMA> inline constexpr double kPolyLowF64Sin[] = " @
  CArrayT(Float64, vFmaSin, 3) @ ";",
  "template <bool FMA> inline constexpr double kPolyLowF64Cos[] = " @
  CArrayT(Float64, vFmaCos, 3) @ ";",
  "template <> inline constexpr double kPolyLowF64Sin<false>[] = " @
  CArrayT(Float64, vNoFmaSin, 3) @ ";",
  "template <> inline constexpr double kPolyLowF64Cos<false>[] = " @
  CArrayT(Float64, vNoFmaCos, 3) @ ";",
  ""
);

WriteCPPHeader("npsr::trig::data");
