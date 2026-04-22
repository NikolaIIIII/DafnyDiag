// DafnyDiag Synthetic Benchmark
// category: complex_bitvector
// difficulty: medium

method ByteSwap32(x: bv32) returns (r: bv32)
  ensures r == ((x & 0xFF) << 24) | ((x & 0xFF00) << 8) |
               ((x & 0xFF0000) >> 8) | ((x & 0xFF000000) >> 24)
{
  r := ((x & 0xFF) << 24) | ((x & 0xFF00) << 8) |
       ((x & 0xFF0000) >> 8) | ((x & 0xFF000000) >> 24);
  // needs intermediate asserts to help Z3 verify BV identity
}
