// sin and cos at a = k*pi/16, k = 0..15, for the float64 High kernel
// (high-inl.h), which reduces x to a + r with |r| <= pi/32 + 2^-26. Three rows:
// the sin values, the cos values, and their low parts packed into one word.

procedure Values_(pFunc) {
  var r, k;
  r = [||];
  for k from 0 to 15 do {
    r = r :. double(pFunc(k * (pi / 16)));
  };
  return r;
};

// The low part of each value, f(a) - double(f(a)), to nearest
procedure Lows_(pFunc) {
  var r, k;
  r = [||];
  for k from 0 to 15 do {
    r = r :. double(pFunc(k * (pi / 16)) - double(pFunc(k * (pi / 16))));
  };
  return r;
};

// One word per k: the upper 32 bits of the cos low part, then the upper 32
// bits of the sin low part. The kernel reads the word as it is for the cos
// low part, and shifts it left by 32 for the sin one; the bits each loses
// are below what the result needs.
procedure PackedLows_() {
  var r, k, $;
  $.sin_low = ToDigits(Float64, Lows_(sin(x)));
  $.cos_low = ToDigits(Float64, Lows_(cos(x)));
  r = [||];
  for k from 0 to 15 do {
    $.cos_top = $.cos_low[k] - mod($.cos_low[k], 2^32);
    r = r :. ($.cos_top + floor($.sin_low[k] / 2^32));
  };
  return FromDigits(Float64, r);
};

Append(
  "inline constexpr auto kKPi16Table = MakeLut<double>(",
  "// High parts of sin(k·π/16) where k = 0, 1, ..., 15",
  CArrayT(Float64, Values_(sin(x)), 4) @ ",",
  "// High parts of cos(k·π/16) where k = 0, 1, ..., 15",
  CArrayT(Float64, Values_(cos(x)), 4) @ ",",
  "// Lower parts of sin(k·π/16) and cos(k·π/16) packed together",
  "// Format: bits [63:32] = upper half of cos_low, [31:0] = upper half of sin_low",
  "// This packing saves a row (more where Lut also keeps a transposed copy)",
  CArrayT(Float64, PackedLows_(), 4),
  "",
  ");"
);

WriteHighwayHeader("npsr::HWY_NAMESPACE::trig");
