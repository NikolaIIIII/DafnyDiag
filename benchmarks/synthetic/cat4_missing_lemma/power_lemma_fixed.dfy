// DafnyDiag Synthetic Benchmark [FIXED]
// category: missing_lemma
function Power(b: nat, e: nat): nat {
  if e == 0 then 1 else b * Power(b, e-1)
}
lemma PowerAdd(b: nat, m: nat, n: nat)
  ensures Power(b, m + n) == Power(b, m) * Power(b, n)
{
  if n == 0 { }
  else {
    calc {
      Power(b, m + n);
      == b * Power(b, m + n - 1);
      == { PowerAdd(b, m, n-1); }
         b * (Power(b, m) * Power(b, n-1));
      == Power(b, m) * (b * Power(b, n-1));
      == Power(b, m) * Power(b, n);
    }
  }
}
lemma PowerMono(b: nat, m: nat, n: nat)
  requires b >= 1 && m <= n
  ensures Power(b, m) <= Power(b, n)
{
  if m == n { }
  else {
    PowerMono(b, m, n-1);
    calc {
      Power(b, m);
      <= Power(b, n-1);
      <= b * Power(b, n-1);
      == Power(b, n);
    }
  }
}
