// Numbers for the paper. Every result in paper.typ comes from numbers.json, which `python -m polarity.paper_numbers`
// writes from the files in results/. Nothing is typed by hand; `make paper-lint` fails if it is.
#let N = json("numbers.json")

#let _entry(k) = {
  assert(k in N.values, message: "unknown number key: " + k)
  N.values.at(k)
}
// the number as text, e.g. "0.527"
#let num(k) = _entry(k).s
// mean ± sd over seeds, e.g. "0.527 ± 0.008" (a single run shows the value alone)
#let numsd(k) = _entry(k).at("s_sd", default: _entry(k).s)
// min–max over seeds
#let numrange(k) = _entry(k).at("s_range", default: _entry(k).s)
// two numbers as a range, e.g. "0.662–0.787"
#let numto(a, b) = num(a) + "\u{2013}" + num(b)
// value with its 95% interval, e.g. "0.638 [0.621, 0.654]"
#let numci(k) = _entry(k).at("s_ci", default: _entry(k).s)

// a whole table from numbers.json
#let jtable(name) = {
  assert(name in N.tables, message: "unknown table: " + name)
  let t = N.tables.at(name)
  align(center, table(
    columns: t.header.len(),
    align: t.align.map(a => if a == "left" { left } else { center }),
    stroke: (x, y) => if y == 0 { (bottom: 0.6pt) },
    inset: (x: 5pt, y: 3.5pt),
    ..t.header.map(h => [*#h*]),
    ..t.rows.flatten(),
  ))
}
