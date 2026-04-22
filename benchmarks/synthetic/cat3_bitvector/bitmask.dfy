// DafnyDiag Synthetic Benchmark
// category: complex_bitvector
// difficulty: easy

method ExtractBits(x: bv32, lo: bv32, hi: bv32) returns (r: bv32)
  requires lo < hi <= 32
  ensures r == (x >> lo) & ((1 << (hi - lo)) - 1)
{
  var mask := (1 as bv32 << (hi - lo)) - 1;
  r := (x >> lo) & mask;
  // Z3 struggles to verify this without intermediate asserts
}
