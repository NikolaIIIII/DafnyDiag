// DafnyDiag Synthetic Benchmark
// category: nonlinear_arithmetic
// difficulty: hard

// Divisibility by 9 via digit sum — requires nonlinear arithmetic reasoning
function DigitSum(n: nat): nat
  decreases n
{
  if n < 10 then n else (n % 10) + DigitSum(n / 10)
}
lemma DivisibleBy9(n: nat)
  ensures n % 9 == DigitSum(n) % 9
{
  // Uses: n = 10 * (n/10) + (n%10) and 10 ≡ 1 (mod 9) — nonlinear
}
