// DafnyDiag Synthetic Benchmark
// category: complex_bitvector
// difficulty: hard

// Reverse bits in a 32-bit word
method BitReverse32(x: bv32) returns (r: bv32)
  ensures r & 1 == (x >> 31) & 1
  ensures (r >> 31) & 1 == x & 1
{
  r := 0;
  var i : bv32 := 0;
  while i < 32
    invariant 0 <= i as int <= 32
    // MISSING: BV frame invariant for reconstructed bits
    decreases (32 - i) as int
  {
    r := (r << 1) | (x & 1);
    // missing assert to link loop body to invariant
    i := i + 1;
  }
}
