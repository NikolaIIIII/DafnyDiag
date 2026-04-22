// DafnyDiag Synthetic Benchmark
// category: complex_bitvector
// difficulty: medium

// Ring buffer pointer wrapping using bitmask (power-of-2 size)
method Advance(ptr: bv32, mask: bv32) returns (next: bv32)
  requires mask & (mask + 1) == 0  // mask is 2^k - 1
  ensures next == (ptr + 1) & mask
  ensures next <= mask
{
  next := (ptr + 1) & mask;
  // BV: proving next <= mask requires: (ptr+1) & mask = (ptr+1) mod (mask+1)
}
