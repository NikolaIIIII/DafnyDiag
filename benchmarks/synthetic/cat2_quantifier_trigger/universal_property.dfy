// DafnyDiag Synthetic Benchmark
// category: missing_trigger
// difficulty: medium

predicate IsMonotone(f: int -> int) {
  forall x, y :: x <= y ==> f(x) <= f(y)
  // MISSING: {:trigger f(x), f(y)}
}

lemma MonotoneCompose(f: int -> int, g: int -> int)
  requires IsMonotone(f)
  requires IsMonotone(g)
  ensures IsMonotone(x => g(f(x)))
{
}
