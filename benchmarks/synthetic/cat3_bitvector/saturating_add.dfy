// DafnyDiag Synthetic Benchmark
// category: complex_bitvector
// difficulty: medium

method SaturatingAdd(a: bv16, b: bv16) returns (r: bv16)
  ensures (a as int) + (b as int) > 65535 ==> r == 65535
  ensures (a as int) + (b as int) <= 65535 ==> r == a + b
{
  if a > 65535 as bv16 - b {
    r := 65535;
  } else {
    r := a + b;
  }
  // BV reasoning: overflow check requires careful intermediate assertions
}
