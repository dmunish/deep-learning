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
  let width(w) = if w == "auto" { auto } else { float(w.trim("fr")) * 1fr }
  set par(justify: false)
  set text(size: 8.5pt)
  align(center, table(
    columns: t.widths.map(width),
    align: t.align.map(a => if a == "left" { left } else { center }),
    stroke: (x, y) => if y == 0 { (bottom: 0.6pt) },
    inset: (x: 5pt, y: 3.5pt),
    ..t.header.map(h => [*#h*]),
    ..t.rows.flatten(),
  ))
}

// ---- layout helpers -------------------------------------------------------------------------------------------
#let blue = rgb("#3b6ea5")
#let orange = rgb("#d9822b")
#let green = rgb("#4e9a6d")
#let _colors = (model: blue, rule: orange, llm: green)

// the one-paragraph version at the top of a section
#let short(body) = block(width: 100%, inset: (x: 9pt, y: 7pt), radius: 3pt, fill: rgb("#eef3f8"), stroke: (left: 2.5pt + blue), breakable: false)[*In short.* #body]
// a word or two to keep in mind
#let terms(body) = block(width: 100%, inset: (x: 9pt, y: 7pt), radius: 3pt, fill: rgb("#f6f6f6"), stroke: 0.5pt + luma(200), breakable: false)[#body]

// a bar chart from numbers.json: bars are the values of the keys, the dashed line is chance
#let jchart(name) = {
  assert(name in N.charts, message: "unknown chart: " + name)
  let c = N.charts.at(name)
  block(width: 100%, breakable: false, layout(size => {
    let lw = 5.4cm
    let vw = 1.3cm
    let pw = size.width - lw - vw
    let rh = 0.5cm
    let chance-x = if c.chance == none { none } else { c.chance * pw }
    let rows = c.rows.map(r => {
      let bar = box(width: pw + vw, height: rh, {
        place(dy: 0.1 * rh, rect(width: r.frac * pw, height: 0.8 * rh, fill: _colors.at(r.group), stroke: none))
        place(dx: r.frac * pw + 3pt, box(height: rh, align(horizon, text(size: 8pt)[#r.s])))
        if chance-x != none { place(dx: chance-x, line(angle: 90deg, length: rh, stroke: (paint: luma(90), thickness: 0.7pt, dash: "dashed"))) }
      })
      (if r.gap { v(0.25cm) } else { none }, grid(columns: (lw, pw + vw), align(right + horizon, pad(right: 7pt, text(size: 8.5pt)[#r.label])), bar))
    }).flatten()
    let axis = box(width: lw + pw + vw, height: 0.5cm, {
      for t in c.ticks { place(dx: lw + t.frac * pw, dy: 0.12cm, move(dx: -0.7em, text(size: 7.5pt, fill: luma(80))[#t.label])) }
    })
    let legend = c.legend.map(l => box(inset: (right: 1.2em), [#box(rect(width: 0.28cm, height: 0.28cm, fill: _colors.at(l.group), stroke: none), baseline: 0.5pt) #h(0.2em) #text(size: 8pt)[#l.label]]))
    stack(dir: ttb, spacing: 0pt, ..rows, axis, align(center, text(size: 8pt, fill: luma(80))[dashed line: coin flip]), v(0.1cm), align(center, stack(dir: ltr, ..legend)))
  }))
}
