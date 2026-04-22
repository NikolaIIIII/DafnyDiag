// DafnyDiag Synthetic Benchmark
// category: complex_bitvector
// difficulty: medium

// Gray code: G(n) = n XOR (n >> 1)
function GrayCode(n: bv32): bv32 {
  n ^ (n >> 1)
}

// Verify that consecutive Gray codes differ in exactly 1 bit
lemma GrayCodeConsecutive(n: bv32)
  requires n < 0xFFFFFFFF
  ensures PopCount((GrayCode(n) ^ GrayCode(n+1))) == 1
{
  // Complex BV: XOR of consecutive Gray codes = single bit
}

function PopCount(x: bv32): bv32 {
  if x == 0 then 0
  else (x & 1) + PopCount(x >> 1)
}
