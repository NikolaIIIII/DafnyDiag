// DafnyDiag Synthetic Benchmark
// category: complex_bitvector
// difficulty: hard

// Hamming weight (popcount) via bit tricks
// Verification requires careful BV intermediate assertions
function PopCount(x: bv32): bv32 {
  var x1 := x - ((x >> 1) & 0x55555555);
  var x2 := (x1 & 0x33333333) + ((x1 >> 2) & 0x33333333);
  var x3 := (x2 + (x2 >> 4)) & 0x0F0F0F0F;
  (x3 * 0x01010101) >> 24
}
lemma PopCountRange(x: bv32)
  ensures PopCount(x) <= 32
{
  // Complex BV arithmetic — needs many intermediate steps
}
