// DafnyDiag Synthetic Benchmark
// category: missing_trigger
// difficulty: easy

// Set quantifier without trigger
lemma SetUnionComm<T>(s: set<T>, t: set<T>)
  ensures s + t == t + s
{
  // Needs proof; relies on forall x :: x in s+t <==> x in t+s
  // but no trigger specified for the extensionality argument
}
