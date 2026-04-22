// DafnyDiag Synthetic Benchmark
// category: missing_trigger
// difficulty: medium

// Missing trigger on higher-order quantifier
lemma FuncExt<T>(f: T -> int, g: T -> int)
  requires forall x :: f(x) == g(x)
  // MISSING {:trigger f(x)} or {:trigger g(x)}
  ensures forall x :: f(x) + 1 == g(x) + 1
{
}
