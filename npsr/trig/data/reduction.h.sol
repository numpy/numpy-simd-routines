// Payne-Hanek table for the Extended kernel (extended-inl.h, PHASE 1).
// Row e, the biased exponent of x, is 2^(e - bias - mantissa bits) / (2*pi)
// scaled by 2^(3*bits) and truncated, its low 3*bits bits as three words, the
// high one first. So mantissa * row / 2^(3*bits) is x/(2*pi) up to a whole
// number of turns: in mantissa * row the bits just below 2^(3*bits) are the
// fraction of a turn x points at.
procedure ReductionTable_(pT) {
  var r, e, j, $;
  SetDisplay(decimal);
  $.word = 2^pT.kSize;
  r = [||];
  // One row more than the finite exponents: an infinity or a NaN indexes it
  for e from 0 to pT.kMaxExpBiased + 1 do {
    $.row = floor(2^(e - pT.kBias - pT.kMantBits + 3 * pT.kSize) / (2 * pi));
    for j in [|2, 1, 0|] do {
      r = r :. mod(floor($.row / $.word^j), $.word);
    };
  };
  r = CArrayTU(pT, r, 3) @ ";";  // formatted while the display is decimal
  RestoreDisplay();
  return r;
};

Append(
  "template <typename T> inline constexpr T kLargeReductionTable[] = {};",
  "template <> inline constexpr uint32_t kLargeReductionTable<float>[] = " @
  ReductionTable_(Float32),
  "",
  "template <> inline constexpr uint64_t kLargeReductionTable<double>[] = " @
  ReductionTable_(Float64),
  ""
);

WriteCPPHeader("npsr::trig::data");
