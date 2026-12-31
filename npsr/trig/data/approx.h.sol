// Breakpoint tables for the sin/cos kernels (extended-inl.h, PHASE 8/9).
// Row i is [deriv_lo, sigma, high, low] for f = sin or cos at a = 2*pi*i/N;
// the kernel builds f(a + z) = f(a) cos z + f'(a) sin z from it:
//   high + low       = f(a)   low is f(a) - high truncated to 24 bits
//   sigma + deriv_lo = f'(a)  sigma is 0 or +-2^k, so sigma*z is exact
// The 24 bits of low hold f(a) to 2^-24 of an ULP, for either type.
// N is a power of two, so off the axes sin and cos are irrational (Niven's
// theorem) and no rounding below lands on a boundary.

suppressmessage(184, 185, 186);  // round() reports each rounding of low

// pQuad: 0 for sin, 1 for cos(a) = sin(a + pi/2)
procedure ApproxLut4_(pT, pQuad) {
  var r, q, m, $;
  $.N = match pT.kSize with 64: (512) default: (256);  // kernel index mask + 1
  r = [||];
  for q from pQuad to pQuad + 3 do {
    for m from 0 to $.N / 4 - 1 do {
      // f = sin(q*pi/2 + x) and s[j] = sin(x + j*pi/2). On the axes x is the
      // integer 0, so the 0 and +-1 there are exact.
      $.x = 2 * pi * m / $.N;
      $.s = [| sin($.x), cos($.x), -sin($.x), -cos($.x) |];
      $.f = $.s[mod(q, 4)];
      $.df = $.s[mod(q + 1, 4)];

      $.high = pT.kRound($.f);
      $.low = round($.f - $.high, 24, RZ);

      // sigma is the power of two nearest |f'|, so |deriv_lo| is smallest: the
      // upper one from 3/4 of it up.
      if (m == 0) then {
        $.sigma = $.df;  // 0 or +-1
      } else {
        $.sigma = 2^floor(log2(abs($.df) / (3/4)));
        if ($.df < 0) then $.sigma = -$.sigma;
      };
      $.deriv_lo = pT.kRound($.df - $.sigma);

      r = r @ [| $.deriv_lo, $.sigma, $.high, $.low |];
    };
  };
  return CArrayT(pT, r, 4) @ ";";
};

// The primary templates are placeholders; only float and double exist
Append(
  "template <typename T> inline constexpr char kSinApproxTable[] = {};",
  "template <> inline constexpr float kSinApproxTable<float>[] = ",
  ApproxLut4_(Float32, 0),
  "",
  "template <> inline constexpr double kSinApproxTable<double>[] = ",
  ApproxLut4_(Float64, 0),
  "",
  "template <typename T> inline constexpr char kCosApproxTable[] = {};",
  "template <> inline constexpr float kCosApproxTable<float>[] = ",
  ApproxLut4_(Float32, 1),
  "",
  "template <> inline constexpr double kCosApproxTable<double>[] = ",
  ApproxLut4_(Float64, 1),
  ""
);

WriteCPPHeader("npsr::trig::data");
