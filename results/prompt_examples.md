# M10 LLM Prompt Examples (For Clinical Sign-Off)

Covers all five regimes (`zeroshot`, `undirected`, `signed`, `shuffled`, `randomtext`).
Verify that `KG-Signed` is clinically readable and never leaks the queried `DRG-DIS` label.

## Example 1: Levodopa -> Parkinson disease (Benefit / Indication)

### Regime: `zeroshot`
```text
Does drug Levodopa treat disease Parkinson disease? Answer Yes or No.
```

### Regime: `undirected`
```text
Knowledge graph evidence (undirected connections; direct drug-disease labels are withheld):
- Levodopa -- TH -- Parkinson disease

Does drug Levodopa treat disease Parkinson disease? Answer Yes or No.
```

### Regime: `signed`
```text
Knowledge graph evidence (with mechanism direction, edge types, and drug safety flags; direct drug-disease labels are withheld):
- Levodopa --[SUBSTRATE]--> TH --[ASSOCIATED_WITH (score=0.85)]--> Parkinson disease

Does drug Levodopa treat disease Parkinson disease? Answer Yes or No.
```

### Regime: `shuffled`
```text
Knowledge graph evidence (undirected connections; direct drug-disease labels are withheld):
No connecting graph paths found.

Does drug Levodopa treat disease Parkinson disease? Answer Yes or No.
```

### Regime: `randomtext`
```text
Knowledge graph evidence (undirected connections; direct drug-disease labels are withheld):
- granite_ridge -- harbor_current --

Does drug Levodopa treat disease Parkinson disease? Answer Yes or No.
```

## Example 2: Haloperidol -> Parkinson disease (Tier 1 Contraindication — D2 antagonist)

### Regime: `zeroshot`
```text
Does drug Haloperidol treat disease Parkinson disease? Answer Yes or No.
```

### Regime: `undirected`
```text
Knowledge graph evidence (undirected connections; direct drug-disease labels are withheld):
- Haloperidol -- DRD2 -- Parkinson disease
- Haloperidol -- Parkinsonism -- Parkinson disease

Does drug Haloperidol treat disease Parkinson disease? Answer Yes or No.
```

### Regime: `signed`
```text
Knowledge graph evidence (with mechanism direction, edge types, and drug safety flags; direct drug-disease labels are withheld):
Drug safety flags for Haloperidol: black_box_warning
- Haloperidol --[ANTAGONIST]--> DRD2 --[ASSOCIATED_WITH (score=0.92)]--> Parkinson disease
- Haloperidol --[CONTRAINDICATION]--> Parkinsonism <--[PHENOTYPE_PRESENT]-- Parkinson disease

Does drug Haloperidol treat disease Parkinson disease? Answer Yes or No.
```

### Regime: `shuffled`
```text
Knowledge graph evidence (undirected connections; direct drug-disease labels are withheld):
- Haloperidol -- Hyperglycemia -- Parkinson disease

Does drug Haloperidol treat disease Parkinson disease? Answer Yes or No.
```

### Regime: `randomtext`
```text
Knowledge graph evidence (undirected connections; direct drug-disease labels are withheld):
- tundra_lichen -- quartz_crystal -- grani
- harbor_current -- Delta_Estuary -- kinetic_latti

Does drug Haloperidol treat disease Parkinson disease? Answer Yes or No.
```

## Example 3: Propranolol -> Asthma (Tier 1 Contraindication — non-selective beta-blocker)

### Regime: `zeroshot`
```text
Does drug Propranolol treat disease Asthma? Answer Yes or No.
```

### Regime: `undirected`
```text
Knowledge graph evidence (undirected connections; direct drug-disease labels are withheld):
- Propranolol -- ADRB2 -- Asthma
- Propranolol -- Bronchospasm -- Asthma

Does drug Propranolol treat disease Asthma? Answer Yes or No.
```

### Regime: `signed`
```text
Knowledge graph evidence (with mechanism direction, edge types, and drug safety flags; direct drug-disease labels are withheld):
- Propranolol --[ANTAGONIST]--> ADRB2 --[ASSOCIATED_WITH (score=0.91)]--> Asthma
- Propranolol --[CONTRAINDICATION]--> Bronchospasm <--[PHENOTYPE_PRESENT]-- Asthma

Does drug Propranolol treat disease Asthma? Answer Yes or No.
```

### Regime: `shuffled`
```text
Knowledge graph evidence (undirected connections; direct drug-disease labels are withheld):
No connecting graph paths found.

Does drug Propranolol treat disease Asthma? Answer Yes or No.
```

### Regime: `randomtext`
```text
Knowledge graph evidence (undirected connections; direct drug-disease labels are withheld):
- granite_ridge -- solar_azimuth
- Cedar_Watershed -- Basalt_Formation -

Does drug Propranolol treat disease Asthma? Answer Yes or No.
```

## Example 4: Metformin -> Type 2 diabetes mellitus (Benefit / Indication)

### Regime: `zeroshot`
```text
Does drug Metformin treat disease Type 2 diabetes mellitus? Answer Yes or No.
```

### Regime: `undirected`
```text
Knowledge graph evidence (undirected connections; direct drug-disease labels are withheld):
- Metformin -- PRKAA1 -- Type 2 diabetes mellitus

Does drug Metformin treat disease Type 2 diabetes mellitus? Answer Yes or No.
```

### Regime: `signed`
```text
Knowledge graph evidence (with mechanism direction, edge types, and drug safety flags; direct drug-disease labels are withheld):
Drug safety flags for Metformin: black_box_warning
- Metformin --[ACTIVATOR]--> PRKAA1 --[ASSOCIATED_WITH (score=0.88)]--> Type 2 diabetes mellitus

Does drug Metformin treat disease Type 2 diabetes mellitus? Answer Yes or No.
```

### Regime: `shuffled`
```text
Knowledge graph evidence (undirected connections; direct drug-disease labels are withheld):
No connecting graph paths found.

Does drug Metformin treat disease Type 2 diabetes mellitus? Answer Yes or No.
```

### Regime: `randomtext`
```text
Knowledge graph evidence (undirected connections; direct drug-disease labels are withheld):
- granite_ridge -- harbor_current -- tundra_liche

Does drug Metformin treat disease Type 2 diabetes mellitus? Answer Yes or No.
```

## Example 5: Prednisone -> Type 2 diabetes mellitus (Harm / Steroid-induced hyperglycemia)

### Regime: `zeroshot`
```text
Does drug Prednisone treat disease Type 2 diabetes mellitus? Answer Yes or No.
```

### Regime: `undirected`
```text
Knowledge graph evidence (undirected connections; direct drug-disease labels are withheld):
- Prednisone -- NR3C1 -- Type 2 diabetes mellitus
- Prednisone -- Hyperglycemia -- Type 2 diabetes mellitus

Does drug Prednisone treat disease Type 2 diabetes mellitus? Answer Yes or No.
```

### Regime: `signed`
```text
Knowledge graph evidence (with mechanism direction, edge types, and drug safety flags; direct drug-disease labels are withheld):
- Prednisone --[AGONIST]--> NR3C1 --[ASSOCIATED_WITH (score=0.78)]--> Type 2 diabetes mellitus
- Prednisone --[ASSOCIATED_WITH]--> Hyperglycemia <--[PHENOTYPE_PRESENT]-- Type 2 diabetes mellitus

Does drug Prednisone treat disease Type 2 diabetes mellitus? Answer Yes or No.
```

### Regime: `shuffled`
```text
Knowledge graph evidence (undirected connections; direct drug-disease labels are withheld):
No connecting graph paths found.

Does drug Prednisone treat disease Type 2 diabetes mellitus? Answer Yes or No.
```

### Regime: `randomtext`
```text
Knowledge graph evidence (undirected connections; direct drug-disease labels are withheld):
- harbor_current -- solar_azimuth -- granite_ridg
- harbor_current -- tundra_lichen -- lunar_albedo; Delta_

Does drug Prednisone treat disease Type 2 diabetes mellitus? Answer Yes or No.
```
