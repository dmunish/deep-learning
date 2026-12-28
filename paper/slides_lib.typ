// Helpers for paper/slides.typ. Only drawings and number-driven charts live here; the slides themselves are plain Typst.
// All geometry is here so that slides.typ stays free of typed numbers (`python -m polarity.paper_numbers --lint paper/slides.typ`).
// No text below 18pt (tests/test_slides.py checks).
#import "lib.typ": N

#let MIN = 18pt
#let ink = rgb("#111111")
#let muted = rgb("#555555")
#let faint = rgb("#d4d4d4")
#let c-model = rgb("#2f6fba")
#let c-rule = rgb("#e8871e")
#let c-llm = rgb("#7c5cbf")
#let good = rgb("#1d7a46")
#let bad = rgb("#c62828")
#let helps(body) = text(fill: good, weight: "bold")[#body]
#let harms(body) = text(fill: bad, weight: "bold")[#body]
// did a pre-registered check pass? reads a boolean from numbers.json
#let chk(key) = {
  assert(key in N.values, message: "unknown number key: " + key)
  if N.values.at(key).v { helps("pass") } else { harms("fail") }
}

// ------------------------------------------------------------------------------------------------ drawing
// coordinates in centimetres from the top left of the canvas
#let cm(x) = x * 1cm
#let canvas(w, h, body) = block(width: cm(w), height: cm(h), breakable: false, body)
#let at(x, y, body) = place(top + left, dx: cm(x) - 40cm, dy: cm(y) - 3cm, box(width: 80cm, height: 6cm, align(center + horizon, body)))
#let ln(a, b, c: muted, t: 1.8pt, dash: none) = place(top + left, line(start: (cm(a.at(0)), cm(a.at(1))), end: (cm(b.at(0)), cm(b.at(1))), stroke: (paint: c, thickness: t, dash: dash, cap: "round")))
#let arrow(a, b, c: ink, t: 2.2pt) = {
  let dx = b.at(0) - a.at(0)
  let dy = b.at(1) - a.at(1)
  let len = calc.sqrt(dx * dx + dy * dy)
  let ux = dx / len
  let uy = dy / len
  ln(a, (b.at(0) - 0.3 * ux, b.at(1) - 0.3 * uy), c: c, t: t)
  at(b.at(0) - 0.2 * ux, b.at(1) - 0.2 * uy, rotate(calc.atan2(dx, -dy), polygon(fill: c, stroke: none, (0.2cm, 0cm), (-0.2cm, 0.15cm), (-0.2cm, -0.15cm))))
}
// a label on a drawing; the white background hides a line behind it
#let tag(x, y, body, color: ink, size: 22pt) = at(x, y, box(fill: white, inset: (x: 0.15cm, y: 0.05cm), text(size: size, fill: color, weight: "bold")[#body]))
// a drug is a rounded outline, a gene a thin square outline, a disease a heavy square outline
#let node(kind, label, size: 22pt, color: none) = {
  let (rad, thick, col) = if kind == "drug" { (100%, 1.5pt, ink) } else if kind == "gene" { (0.15cm, 1.2pt, muted) } else { (0pt, 2.6pt, ink) }
  if color != none { col = color }
  box(fill: white, stroke: thick + col, radius: rad, inset: (x: 0.45cm, y: 0.2cm), text(size: size, fill: col)[#label])
}

// ------------------------------------------------------------------------------------------------ bar charts
#let group-color = (model: c-model, rule: c-rule, llm: c-llm, plain: rgb("#8a8a8a"))
#let group-name = (model: "trained model", rule: "rule that ignores the disease", llm: "language model", plain: "control")
// the slides use shorter row labels than the paper
#let short-label(s) = s.replace("harmful-drug negatives", "harmful negatives").replace("our new loss", "new loss").replace("indications only", "indications").replace("Rule: counts the drug's known uses", "Rule: counts known uses")

// rows: dictionaries with label, v (value), s (text), group; lo and hi: the axis; the dashed line is a coin flip (0.5)
#let draw-bars(rows, lo: 0.4, hi: 1.0, label-w: 10.6cm, bar-w: 10.6cm, height: 0.9cm, gutter: 0.3cm, size: 20pt, hide-groups: (), legend: false, by-flag: false) = {
  assert(size >= MIN, message: "text below the minimum size")
  let f(v) = (v - lo) / (hi - lo)
  let top-pad = 0.9cm
  let ys = ()
  let y = top-pad
  let prev = none
  for r in rows {
    if prev != none and (if by-flag { r.at("gap", default: false) } else { r.group != prev }) { y += gutter }
    ys.push(y)
    y += height
    prev = r.group
  }
  let groups = rows.map(r => r.group).dedup()
  block(width: label-w + bar-w + 3cm, height: y + 1cm + if legend { 1cm } else { 0cm }, breakable: false, {
    for t10 in range(int(calc.round(lo * 10)), int(calc.round(hi * 10)) + 1) {
      let x = label-w + f(t10 / 10) * bar-w
      place(top + left, dx: x, dy: top-pad - 0.1cm, line(angle: 90deg, length: y - top-pad + 0.1cm, stroke: 0.7pt + faint))
      place(top + left, dx: x - 0.7cm, dy: y + 0.1cm, box(width: 1.4cm, align(center, text(size: MIN, fill: muted)[#str(calc.quo(t10, 10)).#str(calc.rem(t10, 10))])))
    }
    let x0 = label-w + f(0.5) * bar-w
    place(top + left, dx: x0, dy: top-pad - 0.1cm, line(angle: 90deg, length: y - top-pad + 0.1cm, stroke: (paint: ink, thickness: 1.4pt, dash: "dashed")))
    place(top + left, dx: x0 - 2.5cm, dy: 0cm, box(width: 5cm, align(center, text(size: MIN)[coin flip])))
    for (i, r) in rows.enumerate() {
      if r.group in hide-groups { continue }
      place(top + left, dx: 0cm, dy: ys.at(i), box(width: label-w - 0.3cm, height: height, align(right + horizon, text(size: size)[#short-label(r.label)])))
      place(top + left, dx: label-w, dy: ys.at(i) + 0.08cm, rect(width: calc.max(f(r.v), 0) * bar-w, height: height - 0.16cm, fill: group-color.at(r.group), stroke: none))
      place(top + left, dx: label-w + f(r.v) * bar-w + 0.2cm, dy: ys.at(i), box(height: height, align(horizon, text(size: size, weight: "bold")[#r.s])))
    }
    if legend {
      let items = groups.filter(g => g in group-name).map(g => box(inset: (right: 0.9cm), [#box(rect(width: 0.4cm, height: 0.4cm, fill: group-color.at(g), stroke: none), baseline: 0.05cm) #h(0.15cm) #text(size: MIN)[#group-name.at(g)]]))
      place(top + left, dx: label-w, dy: y + 0.8cm, stack(dir: ltr, ..items))
    }
  })
}

// one of the charts in numbers.json (the paper's), trained models first, then rules, then language models; order: none keeps the paper's order
#let bars(name, order: ("model", "rule", "llm"), drop: (), ..args) = {
  assert(name in N.charts, message: "unknown chart: " + name)
  let c = N.charts.at(name)
  c.rows = c.rows.filter(r => r.group not in drop)
  if order == none {
    draw-bars(c.rows, lo: c.lo, hi: c.hi, by-flag: true, ..args)
  } else {
    draw-bars(c.rows.sorted(key: r => if r.group in order { order.position(g => g == r.group) } else { order.len() }), lo: c.lo, hi: c.hi, ..args)
  }
}

// bars from number keys: rows are (label, key, group) triples
#let kbars(rows, lo: 0.4, hi: 1.0, ..args) = {
  let rs = rows.map(((label, key, group)) => {
    assert(key in N.values, message: "unknown number key: " + key)
    (label: label, key: key, group: group, v: N.values.at(key).v, s: N.values.at(key).s)
  })
  draw-bars(rs, lo: lo, hi: hi, ..args)
}

// several panels of bars that share one set of row labels: rows are (label, group, keys) with one key per panel, titles are the panel headings.
// The dashed line in every panel is a coin flip (0.5).
#let panels(rows, titles, lo: 0.4, hi: 1.0, ticks: (0.4, 0.6, 0.8, 1.0), label-w: 9.4cm, bar-w: 5.2cm, pad: 1.7cm, height: 0.78cm, gutter: 0.3cm, size: 20pt, head: 1.5cm, legend: false) = {
  assert(size >= MIN, message: "text below the minimum size")
  let f(v) = (v - lo) / (hi - lo)
  let pitch = bar-w + pad
  let ys = ()
  let y = head
  let prev = none
  for r in rows {
    if prev != none and r.group != prev { y += gutter }
    ys.push(y)
    y += height
    prev = r.group
  }
  let groups = rows.map(r => r.group).dedup()
  block(width: label-w + pitch * titles.len(), height: y + 0.9cm + if legend { 0.9cm } else { 0cm }, breakable: false, {
    for (p, t) in titles.enumerate() {
      let x0 = label-w + p * pitch
      place(top + left, dx: x0, dy: 0cm, box(width: pitch - 0.2cm, height: head - 0.15cm, align(left + bottom, text(size: size, weight: "bold")[#t])))
      for tk in ticks {
        let t10 = int(calc.round(tk * 10))
        place(top + left, dx: x0 + f(tk) * bar-w, dy: head - 0.1cm, line(angle: 90deg, length: y - head + 0.1cm, stroke: 0.7pt + faint))
        place(top + left, dx: x0 + f(tk) * bar-w - 0.7cm, dy: y + 0.05cm, box(width: 1.4cm, align(center, text(size: MIN, fill: muted)[#str(calc.quo(t10, 10)).#str(calc.rem(t10, 10))])))
      }
      place(top + left, dx: x0 + f(0.5) * bar-w, dy: head - 0.1cm, line(angle: 90deg, length: y - head + 0.1cm, stroke: (paint: ink, thickness: 1.4pt, dash: "dashed")))
      for (i, r) in rows.enumerate() {
        let key = r.keys.at(p)
        assert(key in N.values, message: "unknown number key: " + key)
        let e = N.values.at(key)
        place(top + left, dx: x0, dy: ys.at(i) + 0.08cm, rect(width: calc.max(f(e.v), 0) * bar-w, height: height - 0.16cm, fill: group-color.at(r.group), stroke: none))
        place(top + left, dx: x0 + f(e.v) * bar-w + 0.2cm, dy: ys.at(i), box(height: height, align(horizon, text(size: size, weight: "bold")[#e.s])))
      }
    }
    for (i, r) in rows.enumerate() {
      place(top + left, dx: 0cm, dy: ys.at(i), box(width: label-w - 0.3cm, height: height, align(right + horizon, text(size: size)[#short-label(r.label)])))
    }
    if legend {
      let items = groups.filter(g => g in group-name).map(g => box(inset: (right: 0.9cm), [#box(rect(width: 0.4cm, height: 0.4cm, fill: group-color.at(g), stroke: none), baseline: 0.05cm) #h(0.15cm) #text(size: MIN)[#group-name.at(g)]]))
      place(top + left, dx: label-w, dy: y + 0.8cm, stack(dir: ltr, ..items, box(inset: (right: 0.9cm), text(size: MIN)[dashed line: coin flip])))
    }
  })
}

// a table from numbers.json at slide size
#let jtable(name, size: 18pt) = {
  assert(size >= MIN, message: "text below the minimum size")
  assert(name in N.tables, message: "unknown table: " + name)
  let t = N.tables.at(name)
  let width(w) = if w == "auto" { auto } else { float(w.trim("fr")) * 1fr }
  table(
    columns: t.widths.map(width),
    align: t.align.map(a => if a == "left" { left } else { center }),
    stroke: (x, y) => if y == 0 { (bottom: 1pt + ink) } else { (bottom: 0.5pt + faint) },
    inset: (x: 6pt, y: 4pt),
    ..t.header.map(h => text(size: size, weight: "bold")[#h]),
    ..t.rows.flatten().map(c => text(size: size)[#c]),
  )
}

// ------------------------------------------------------------------------------------------------ diagrams
// the shared scale: 0.5 is a coin flip, 1 is perfect
#let scale-strip(width: 24cm) = {
  let w = width / 1cm
  canvas(w, 2.4, {
    place(top + left, dx: cm(0.1), dy: cm(1.5), line(length: cm(w - 0.2), stroke: 3pt + ink))
    for x in (0.1, w / 2, w - 0.1) { place(top + left, dx: cm(x), dy: cm(1.2), line(angle: 90deg, length: cm(0.6), stroke: 3pt + ink)) }
    place(top + left, dx: 0cm, dy: cm(0.1), text(size: 22pt)[0: always wrong])
    place(top + center, dy: cm(0.1), text(size: 22pt)[0.5: coin flip])
    place(top + right, dy: cm(0.1), text(size: 22pt)[1: always right])
  })
}

// the opening example: one drug, two diseases
#let hook-diagram() = canvas(24, 6.4, {
  at(3.2, 3.2, node("drug", "timolol", size: 28pt))
  at(19, 1.1, node("dis", "open-angle glaucoma", size: 26pt))
  at(19, 5.3, node("dis", "emphysema", size: 26pt))
  arrow((6.2, 2.8), (13.6, 1.4), c: good, t: 3.4pt)
  arrow((6.2, 3.6), (13.6, 4.9), c: bad, t: 3.4pt)
  tag(9.9, 1.4, helps[helps], size: 26pt)
  tag(9.9, 4.9, harms[harms], size: 26pt)
})

// a small knowledge graph with the three kinds of line; missing: hide one treats-line and ask for it
#let kg-graph(missing: false) = canvas(15, 9.2, {
  let P = (A: (1.8, 1.9), B: (1.8, 7.2), G1: (6.6, 1.1), G2: (6.6, 4.5), G3: (6.6, 8.1), X: (12.7, 2.7), Y: (12.7, 7.0))
  for (a, b) in (("A", "G1"), ("A", "G2"), ("B", "G2"), ("B", "G3")) { ln(P.at(a), P.at(b), c: muted, t: 1.6pt) }
  for (a, b) in (("G1", "X"), ("G2", "X"), ("G3", "Y")) { ln(P.at(a), P.at(b), c: muted, t: 1.6pt, dash: "dashed") }
  ln(P.A, P.X, c: ink, t: 4pt)
  tag(3.7, 3.4, "targets", color: muted, size: 20pt)
  tag(9.7, 3.7, "linked to", color: muted, size: 20pt)
  tag(8.8, 2.35, "treats", size: 20pt)
  if missing {
    ln(P.B, P.Y, c: c-rule, t: 4pt, dash: "dashed")
    tag(9.7, 6.5, "?", color: c-rule, size: 34pt)
  }
  for n in ("A", "B") { at(..P.at(n), node("drug", "Drug " + n, size: 20pt)) }
  for n in ("G1", "G2", "G3") { at(..P.at(n), node("gene", "Gene " + n.last(), size: 20pt)) }
  for n in ("X", "Y") { at(..P.at(n), node("dis", "Disease " + n, size: 20pt)) }
})

// a real piece of OptimusKG: timolol blocks the genes of two receptors; glaucoma is linked to both, emphysema to one of them.
// The helps/harms verdicts are labels, not lines of the map, so they are only marked by colour.
#let real-snippet() = canvas(22, 6.4, {
  let T = (2.2, 3.2)
  let G1 = (11.6, 1.4)
  let G2 = (11.6, 5.0)
  let D1 = (19.6, 1.9)
  let D2 = (19.6, 5.0)
  ln((4.5, 3.0), (9.4, 1.6), c: ink, t: 2.4pt)
  ln((4.5, 3.4), (9.4, 4.8), c: ink, t: 2.4pt)
  ln((13.9, 1.5), (17.8, 1.8), c: muted, t: 1.8pt, dash: "dashed")
  ln((13.9, 4.8), (17.8, 2.1), c: muted, t: 1.8pt, dash: "dashed")
  ln((13.9, 5.0), (17.6, 5.0), c: muted, t: 1.8pt, dash: "dashed")
  tag(6.9, 1.9, "antagonist", size: 20pt)
  tag(6.9, 4.5, "antagonist", size: 20pt)
  tag(15.8, 3.5, "linked to", color: muted, size: 20pt)
  at(..T, node("drug", "timolol", size: 24pt))
  at(..G1, node("gene", "beta-1 (ADRB1)", size: 20pt))
  at(..G2, node("gene", "beta-2 (ADRB2)", size: 20pt))
  at(..D1, node("dis", "glaucoma", size: 22pt, color: good))
  at(..D2, node("dis", "emphysema", size: 22pt, color: bad))
  tag(D1.at(0), D1.at(1) - 1.1, helps[helps], size: 22pt)
  tag(D2.at(0), D2.at(1) + 1.1, harms[harms], size: 22pt)
})

// one test item: a disease and two drugs, one that helps and one that harms
#let pair-demo() = canvas(24, 5.6, {
  at(3.4, 2.8, node("dis", "Disease X", size: 24pt))
  at(13.6, 0.9, node("drug", "Drug A", size: 24pt, color: good))
  at(13.6, 4.7, node("drug", "Drug B", size: 24pt, color: bad))
  ln((6.8, 2.5), (11.3, 1.1), c: muted, t: 2pt, dash: "dashed")
  ln((6.8, 3.1), (11.3, 4.5), c: muted, t: 2pt, dash: "dashed")
  tag(19.3, 0.9, helps[helps], size: 26pt)
  tag(19.3, 4.7, harms[harms], size: 26pt)
})

// known uses as little squares
#let uses(n) = stack(dir: ltr, spacing: 0.15cm, ..range(n).map(_ => rect(width: 0.6cm, height: 0.6cm, fill: muted, stroke: none)))
#let uses-demo() = grid(columns: (auto, auto), column-gutter: 0.8cm, row-gutter: 0.6cm, align: horizon,
  node("drug", "Drug A", color: good), [#uses(9) #h(0.3cm) many known uses],
  node("drug", "Drug B", color: bad), [#uses(2) #h(0.3cm) few known uses])

// rows of look-alike drugs; new: the last family is hidden from the model
#let shelf(new: false) = canvas(11, 5.6, {
  let fam = (rgb("#333333"), rgb("#808080"), rgb("#bdbdbd"))
  for (r, col) in fam.enumerate() {
    for k in range(3) {
      let hidden = new and r == 2
      at(1.5 + k * 3.9, 0.9 + r * 1.9, circle(radius: 0.7cm, fill: if hidden { white } else { col }, stroke: if hidden { (paint: ink, thickness: 1.5pt, dash: "dashed") } else { none },
        align(center + horizon, if hidden { text(size: 24pt)[?] } else { none })))
    }
  }
})

// the embedding idea: true facts are pulled together, false ones pushed apart
#let embedding-map() = canvas(15, 7.4, {
  at(11.4, 3.4, node("dis", "Disease X"))
  at(11.4, 4.9, text(size: 20pt, fill: muted)[[0.3, −1.2, 0.7, …]])
  at(3.2, 1.3, node("drug", "Drug A", color: good))
  arrow((5.4, 1.8), (9.0, 3.0), c: good)
  tag(8.1, 0.7, "pulled together", color: good)
  at(7.8, 6.2, node("drug", "Drug C", color: bad))
  arrow((5.6, 6.4), (1.4, 6.9), c: bad)
  tag(3.2, 5.5, "pushed apart", color: bad)
})

// two towers: one reads the drug, one reads the disease, then compare
#let two-tower() = canvas(24, 7.2, {
  let vec() = box(stack(dir: ltr, spacing: 0.1cm, ..range(7).map(i => rect(width: 0.55cm, height: 0.55cm, fill: muted, stroke: none))))
  let tower(label) = box(width: 6.6cm, height: 1.5cm, stroke: 2pt + c-model, align(center + horizon, text(size: 24pt, fill: c-model)[#label]))
  at(3.9, 0.4, text(size: 22pt)[chemical structure])
  at(3.9, 1.2, text(size: 22pt)[known target proteins])
  arrow((3.9, 1.8), (3.9, 2.9))
  at(3.9, 3.7, tower("drug tower"))
  arrow((3.9, 4.5), (3.9, 5.7))
  at(3.9, 6.4, vec())
  at(20.1, 0.8, text(size: 22pt)[genes linked to the disease])
  arrow((20.1, 1.4), (20.1, 2.9))
  at(20.1, 3.7, tower("disease tower"))
  arrow((20.1, 4.5), (20.1, 5.7))
  at(20.1, 6.4, vec())
  arrow((7.0, 6.4), (10.3, 6.4))
  arrow((17.0, 6.4), (13.7, 6.4))
  at(12, 6.4, text(size: 24pt, weight: "bold")[compare])
  arrow((12, 5.8), (12, 4.4))
  at(12, 3.6, text(size: 26pt, weight: "bold")[score])
})
