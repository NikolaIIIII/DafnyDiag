// DafnyDiag Synthetic Benchmark
// category: nonlinear_arithmetic
// difficulty: easy

method RectangleArea(w: int, h: int) returns (area: int, perim: int)
  requires w > 0 && h > 0
  ensures area == w * h
  ensures perim == 2 * (w + h)
  ensures area * 4 <= perim * perim  // AM-GM: area <= ((w+h)/2)^2
{
  area  := w * h;
  perim := 2 * (w + h);
  // The last ensures involves nonlinear: area * 4 <= perim * perim
}
