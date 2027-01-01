// Sollya utility functions for generating C++ header files with mathematical constants and lookup tables

// Initial Sollya configuration
prec = 1024;           // High precision for accurate constant computation
display = hexadecimal; // Hex display for exact bit representation
verbosity = 4;        // Verbose output to detect NaN values
showmessagenumbers = on;

// Global state management
THE_OUTPUT_LINES = [||];   // Accumulates generated C++ code lines
THE_DISPLAY_STACK = [||];  // Stack for display mode changes

// Type descriptors for IEEE 754 floating-point formats
// These objects encapsulate all properties needed for type-specific code generation
Float32 = {
  .kSize = 32,              // Bits in representation
  .kMantBits = 23,          // Mantissa bits (excluding implicit bit)
  .kBias = 127,             // Exponent bias
  .kMaxExpBiased = 254,     // Maximum biased exponent
  .kCSFX = "f",             // C suffix for literals
  .kCUintSFX = "u",         // Suffix for unsigned literals
  .kRound = single(x),      // Rounding function
  .kRoundStr = "single",    // String representation of rounding
  .kPrintDigits = "printsingle" // Print function for exact hex output
};

Float64 = {
  .kSize = 64,
  .kMantBits = 52,
  .kBias = 1023,
  .kMaxExpBiased = 2046,
  .kCSFX = "",
  .kCUintSFX = "ull",
  .kRound = double(x),
  .kRoundStr = "double",
  .kPrintDigits = "printdouble"
};

// String manipulation procedures

// Join list elements, each followed by the separator (the last one too)
procedure Join(pList, pSep) {
  var r, i, v;
  r = "";
  for i in pList do {
    v = i @ pSep;
    r = r @ v;
  };
  return r;
};

// Join with automatic line breaks for readability
procedure PrettyJoin(pList, pSfx, pSep, pLineEvery) {
  var r, i, v, l;
  r = "";
  l = 0;
  for i in pList do {
    // Callers that may emit a bare float zero run their lists through FixZero
    // first (0 -> "0.0"), so no "0f" reaches here.
    v = i @ pSfx;
    v = v @ pSep;
    r = r @ v;
    if (pLineEvery > 0) then {
      l = l + 1;
      if (l >= pLineEvery) then {
        r = r @ "\n";
        l = 0;
      };
    };
  };
  return r;
};

// Zeros as 0.0: with the float suffix a bare 0 would become 0f, not a literal
procedure FixZero(pList) {
  var r, i;
  r = [||];
  for i in pList do {
    if (i == 0) then {
      r = r :. "0.0"; // Ensure zero is represented as 0.0
    } else {
      r = r :. i;
    };
  };
  return r;
};

// C array formatting procedures
// Generate C array with type-specific suffix (e.g., "f" for float)
procedure CArrayT(pT, pList, pLineEvery) {
  return "{\n" @ PrettyJoin(FixZero(pList), pT.kCSFX, ", ", pLineEvery) @ "}";
};

// Generate C array with unsigned integer suffix
procedure CArrayTU(pT, pList, pLineEvery) {
  return "{\n" @ PrettyJoin(pList, pT.kCUintSFX, ", ", pLineEvery) @ "}";
};

// Python array formatting
procedure PyArray(pList, pLineEvery) {
  return "[\n" @ PrettyJoin(pList, "", ", ", pLineEvery) @ "]";
};

// External tool integration
// These procedures allow Sollya to leverage Python for complex operations

// Execute Python code and return output
// Uses temporary file to pass code to Python interpreter
procedure PyEval(pCode = ...) {
  write(Join(pCode, "\n")) > PYTEMP_FILE_PATH;
  return bashevaluate("python3 " @ PYTEMP_FILE_PATH);
};

// Execute Sollya code in a subprocess
// Useful for operations that need isolated evaluation
procedure SolEval(pCode = ...) {
  write(Join(pCode, "\n") @ "quit;") > PYTEMP_FILE_PATH;
  return bashevaluate("sollya " @ PYTEMP_FILE_PATH);
};

// Floating-point to integer bit representation conversion

// Convert array of floats to their integer bit representations
// Uses Sollya's print functions to get exact hex, then Python to convert to decimal
procedure ToDigits(pT, pA) {
  var i, code, prfunc, $;
  code = "";
  prfunc = pT.kPrintDigits @ "(";
  
  // Generate Sollya code to print each value in hex
  for i in pA do {
    code = code @ (prfunc @ i @ ");");
  };
  
  // Execute Sollya to get hex representations
  $.hex = SolEval(code); 
  
  // Use Python to convert hex to decimal integers
  $.ints = PyEval(
    "x = '''",
    $.hex,
    "'''",
    "x = [str(int(l, base=0x10)) for l in x.splitlines() if l.strip()]",
    "print('[|', ', '.join(x), '|];')"
  );
  return parse($.ints);
};

// Convert array of integer bit representations back to floats
procedure FromDigits(pT, pA) {
  var $;
  SetDisplay(decimal);
  // Use Python to format integers as hex strings with Sollya rounding function
  $.hex = PyEval(
    "x = (",
    PyArray(pA, 8),
    ")",
    "rstr = '" @ pT.kRoundStr @ "'",
    "pad = '0" @ pT.kSize / 4 @ "x'",  // Pad to full hex width
    "x = [f'{rstr}(0x{format(l, pad)})' for l in x]",
    "print('[|', ', '.join(x), '|];')"
  );
  RestoreDisplay();
  return parse($.hex);
};

// Multi-precision constant generation
// Splits a constant into multiple floating-point pieces for extended precision
// See usage in the trigonometric constant generation scripts
procedure Constants(pArgs = ...) {
  var r, i, j, $;
  r = [||];
  $.exact = head(pArgs);
  $.sum = 0;
  for i in tail(pArgs) do {
    $.r_mod = head(i);      // Rounding mode
    for j in tail(i) do {   // Precision bits
      $.val = round($.exact - $.sum, j, $.r_mod);
      $.sum = $.sum + $.val;
      r = r :. $.val;
    };
  };
  return r;
};

// Polynomial fitting

// The coefficients of pP at pPowers, as a list
procedure Coeffs(pP, pPowers) {
  var r, i;
  r = [||];
  for i in pPowers do r = r :. coeff(pP, i);
  return r;
};

// fpminimax fit of pF on pI as pFixed + sum of c_i * x^pPowers[i], the c_i in
// pT's format and the error taken by pMode (relative or absolute). Each entry
// of pPins moves the next coefficient that many ULPs (of the binade it was
// fitted in) off its fit and holds it while the later ones are fitted again.
// Returns the whole polynomial.
procedure PolyFit(pT, pF, pPowers, pI, pMode, pFixed, pPins) {
  var vFmt, vP, vC, vRest, k;
  vFmt = match pT.kSize with 64: ([|double...|]) default: ([|single...|]);
  vP = pFixed;
  vRest = pPowers;
  for k in pPins do {
    vC = coeff(fpminimax(pF, vRest, vFmt, pI, pMode, floating, vP), head(vRest));
    vC = pT.kRound(vC + k * 2^(floor(log2(abs(vC))) - pT.kMantBits));
    vP = vP + vC * x^head(vRest);
    vRest = tail(vRest);
  };
  return fpminimax(pF, vRest, vFmt, pI, pMode, floating, vP);
};

// Output accumulation procedures

// Append lines to the output buffer
procedure Append(pLines = ...) {
  suppressmessage(56);  // Suppress assignment warnings
  THE_OUTPUT_LINES = THE_OUTPUT_LINES @ pLines;
  unsuppressmessage(56);
};

// Prepend lines to the output buffer
procedure Prepend(pLines = ...) {
  suppressmessage(56);
  THE_OUTPUT_LINES = pLines @ THE_OUTPUT_LINES;
  unsuppressmessage(56);
};

// Display mode management with stack

// Push current display mode and set new one
procedure SetDisplay(pMod) {
  suppressmessage(56);
  THE_DISPLAY_STACK =  display .: THE_DISPLAY_STACK;
  unsuppressmessage(56);
  display = pMod;
}; 
 
// Pop and restore previous display mode
procedure RestoreDisplay() {
  Assert(
    length(THE_DISPLAY_STACK) > 0,
    "Display stack is empty, cannot restore display."
  );
  display = head(THE_DISPLAY_STACK);
  suppressmessage(56);
  THE_DISPLAY_STACK = tail(THE_DISPLAY_STACK);
  unsuppressmessage(56);
};

// Error handling

// Assert condition with error message
// On failure, deletes output file and kills parent process
procedure Assert(pCondition, pMessage) {
  if (!pCondition) then {
    "Assertion failed: " @ pMessage;
    PyEval(
      "import os, signal; from pathlib import Path;",
      "Path('" @OUTPUT_FILE_PATH@ "').unlink(missing_ok=True)",
      "os.kill(os.getppid(), signal.SIGKILL)"
    );
  };
};

// File writing procedures

// Write accumulated output to file and clear buffer
procedure Write() {
  write(Join(THE_OUTPUT_LINES, "\n")) > OUTPUT_FILE_PATH;
  suppressmessage(56);
  THE_OUTPUT_LINES = [||];
  unsuppressmessage(56);
};

// Generate standard C++ header with namespace and include guards
// Example: WriteCPPHeader("npsr::trig::data"). Several names nest too, but
// their closing comments then come out in opening order
procedure WriteCPPHeader(pNamespace = ...) { 
  var i, vNamespace, $;
  $.pre = [|
    "// Auto-generated by " @ SOURCE_FILE_PATH,
    "// Use `spin sollya -f` to force regeneration",
    "#ifndef " @ SOURCE_GUARD_NAME,
    "#define " @ SOURCE_GUARD_NAME,
    ""
  |];
  $.post = [||];
  
  // Create nested namespace declarations
  for i in pNamespace do {
    vNamespace = "namespace " @ i;
    $.pre = $.pre :. (vNamespace @ " {");
    $.post = $.post :. ("} // " @ vNamespace);
  };
  
  $.post = $.post @ [|
    "",
    "#endif // " @ SOURCE_GUARD_NAME
  |];
  
  Prepend @ $.pre;
  Append @ $.post;
  Write();
};

// Generate Highway SIMD library header with special include guard pattern
// Highway uses a toggle pattern for target-specific includes
procedure WriteHighwayHeader(pNamespace = ...) { 
  var i, vNamespace, $;
  $.pre = [|
    "// Auto-generated by " @ SOURCE_FILE_PATH,
    "// Use `spin sollya -f` to force regeneration",
    "#if defined("@ SOURCE_GUARD_NAME @") == defined(HWY_TARGET_TOGGLE)  // NOLINT",
    "#ifdef " @ SOURCE_GUARD_NAME,
    "#undef " @ SOURCE_GUARD_NAME,
    "#else",
    "#define " @ SOURCE_GUARD_NAME,
    "#endif",
    "",
    "HWY_BEFORE_NAMESPACE();"
  |];
  $.post = [||];
  
  // Create nested namespace declarations
  for i in pNamespace do {
    vNamespace = "namespace " @ i;
    $.pre = $.pre :. (vNamespace @ " {");
    $.post = $.post :. ("} // " @ vNamespace);
  };
  
  $.post = $.post @ [|
    "HWY_AFTER_NAMESPACE();",
    "#endif // " @ SOURCE_GUARD_NAME
  |];
  
  Prepend @ $.pre;
  // to suppress the unused 'target' attribute warning from '#pragma clang attribute push'
  Append @ [|"inline HWY_ATTR void _dummy_suppress_unused_target(){}"|]; 
  Append @ $.post;
  Write();
};
