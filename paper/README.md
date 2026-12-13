# Paper (Typst)

Build from the repository root (the paper reads `results/` directly, so numbers cannot drift from the CSV):

```
python -c "import typst; typst.compile('paper/paper.typ', output='paper/paper.pdf', root='.')"
```

or, with the Typst CLI installed: `typst compile --root . paper/paper.typ paper/paper.pdf`.
(`pip install typst` gives the Python build.)

- `paper.typ`: the paper. The results table is generated from `results/eval_all_tier1.csv`.
- `refs.bib`: references. The Lam et al. entry is marked VERIFY (details taken from the project plan).
- Sections with no results yet (LLM probe, conformal filter) are inside `/* ... */` comments. Do not write `/*` inside a comment (it opens a nested comment).
