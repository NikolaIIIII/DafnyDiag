// DafnyDiag Synthetic Benchmark
// category: missing_loop_invariant
// difficulty: easy

method GCD(a: nat, b: nat) returns (g: nat)
  requires a > 0 || b > 0
  ensures g > 0 && a % g == 0 && b % g == 0
{
  var x := a; var y := b;
  while y != 0
    // MISSING: invariant x > 0 || y > 0
    // MISSING: invariant GCDSpec(a,b) == GCDSpec(x,y)
    decreases y
  { var t := y; y := x % y; x := t; }
  g := x;
}
function GCDSpec(a: nat, b: nat): nat
  requires a > 0 || b > 0
  decreases b
{ if b == 0 then a else GCDSpec(b, a % b) }
