// DafnyDiag Synthetic Benchmark
// category: complex_bitvector
// difficulty: medium

// Sign-extend 8-bit to 32-bit
method SignExtend8to32(b: bv8) returns (r: bv32)
  ensures (b & 0x80) != 0 ==> r == (b as bv32) | 0xFFFFFF00
  ensures (b & 0x80) == 0 ==> r == b as bv32
{
  if (b & 0x80) != 0 {
    r := (b as bv32) | 0xFFFFFF00;
  } else {
    r := b as bv32;
  }
}
