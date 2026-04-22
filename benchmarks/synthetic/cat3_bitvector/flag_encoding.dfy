// DafnyDiag Synthetic Benchmark
// category: complex_bitvector
// difficulty: medium

// Permission flags encoded in a bitmask
const READ   : bv32 := 0x4
const WRITE  : bv32 := 0x2
const EXECUTE: bv32 := 0x1

method CheckPermission(flags: bv32, perm: bv32) returns (ok: bool)
  ensures ok <==> (flags & perm) == perm
{
  ok := (flags & perm) == perm;
}

method SetPermission(flags: bv32, perm: bv32) returns (r: bv32)
  ensures r == flags | perm
  ensures (r & perm) == perm
{
  r := flags | perm;
  // MISSING assert to bridge between (flags | perm) & perm == perm
}
