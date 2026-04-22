// DafnyDiag Synthetic Benchmark
// category: missing_lemma
// difficulty: medium

function Fib(n: nat): nat {
  if n <= 1 then n else Fib(n-1) + Fib(n-2)
}
lemma FibMonotone(m: nat, n: nat)
  requires m <= n
  ensures Fib(m) <= Fib(n)
{
  // MISSING: double induction proof
}
method ComputeFib(n: nat) returns (f: nat)
  ensures f == Fib(n)
{
  if n == 0 { f := 0; return; }
  var a, b := 0, 1;
  var i := 1;
  while i < n
    invariant 1 <= i <= n
    invariant a == Fib(i-1) && b == Fib(i)
    decreases n - i
  {
    var c := a + b;
    a := b;
    b := c;
    i := i + 1;
  }
  f := b;
}
