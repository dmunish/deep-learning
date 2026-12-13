# M10 LLM Prompt Examples (For Clinical Sign-Off)

Covers all five regimes (`zeroshot`, `undirected`, `signed`, `shuffled`, `randomtext`).
Verify that `KG-Signed` is clinically readable and never leaks the queried `DRG-DIS` label.

## Example 1: MOSAPRIDE -> gastritis (matched tier 1 benefit)

### Regime: `zeroshot`
```text
Does drug MOSAPRIDE treat disease gastritis? Answer Yes or No.
```

### Regime: `undirected`
```text
Knowledge graph evidence (undirected connections; direct drug-disease labels are withheld):
- MOSAPRIDE -- PHENOBARBITAL -- gastritis
- MOSAPRIDE -- METHYLENE BLUE ANHYDROUS -- gastritis

Does drug MOSAPRIDE treat disease gastritis? Answer Yes or No.
```

### Regime: `signed`
```text
Knowledge graph evidence (with mechanism direction, edge types, and drug safety flags; direct drug-disease labels are withheld):
- MOSAPRIDE --[DRUG_INTERACTION]--> PHENOBARBITAL --[CONTRAINDICATION]--> gastritis
- MOSAPRIDE --[DRUG_INTERACTION]--> METHYLENE BLUE ANHYDROUS --[CONTRAINDICATION]--> gastritis

Does drug MOSAPRIDE treat disease gastritis? Answer Yes or No.
```

### Regime: `shuffled`
```text
Knowledge graph evidence (undirected connections; direct drug-disease labels are withheld):
No connecting graph paths found.

Does drug MOSAPRIDE treat disease gastritis? Answer Yes or No.
```

### Regime: `randomtext`
```text
Knowledge graph evidence (undirected connections; direct drug-disease labels are withheld):
- quartz_crystal -- timber_canopy -- Basa
- solar_azimuth -- quartz_crystal -- tundra_lichen;

Does drug MOSAPRIDE treat disease gastritis? Answer Yes or No.
```

## Example 2: METHYL SALICYLATE -> gastritis (matched tier 1 harm)

### Regime: `zeroshot`
```text
Does drug METHYL SALICYLATE treat disease gastritis? Answer Yes or No.
```

### Regime: `undirected`
```text
Knowledge graph evidence (undirected connections; direct drug-disease labels are withheld):
- METHYL SALICYLATE -- MAGNESIUM SALICYLATE -- gastritis
- METHYL SALICYLATE -- MELOXICAM -- gastritis
- METHYL SALICYLATE -- Choline magnesium trisalicylate -- gastritis

Does drug METHYL SALICYLATE treat disease gastritis? Answer Yes or No.
```

### Regime: `signed`
```text
Knowledge graph evidence (with mechanism direction, edge types, and drug safety flags; direct drug-disease labels are withheld):
- METHYL SALICYLATE --[DRUG_INTERACTION]--> MAGNESIUM SALICYLATE --[CONTRAINDICATION]--> gastritis
- METHYL SALICYLATE --[DRUG_INTERACTION]--> MELOXICAM --[CONTRAINDICATION]--> gastritis
- METHYL SALICYLATE --[DRUG_INTERACTION]--> Choline magnesium trisalicylate --[CONTRAINDICATION]--> gastritis

Does drug METHYL SALICYLATE treat disease gastritis? Answer Yes or No.
```

### Regime: `shuffled`
```text
Knowledge graph evidence (undirected connections; direct drug-disease labels are withheld):
No connecting graph paths found.

Does drug METHYL SALICYLATE treat disease gastritis? Answer Yes or No.
```

### Regime: `randomtext`
```text
Knowledge graph evidence (undirected connections; direct drug-disease labels are withheld):
- lunar_albedo -- Cedar_Watershed -- quartz_crystal; lun
- Cedar_Watershed -- quartz_crystal -- solar_
- tundra_lichen -- Delta_Estuary -- granite_ridge; granite_ridge --

Does drug METHYL SALICYLATE treat disease gastritis? Answer Yes or No.
```

## Example 3: MOSAPRIDE -> gastritis (matched tier 1 benefit)

### Regime: `zeroshot`
```text
Does drug MOSAPRIDE treat disease gastritis? Answer Yes or No.
```

### Regime: `undirected`
```text
Knowledge graph evidence (undirected connections; direct drug-disease labels are withheld):
- MOSAPRIDE -- PHENOBARBITAL -- gastritis
- MOSAPRIDE -- METHYLENE BLUE ANHYDROUS -- gastritis

Does drug MOSAPRIDE treat disease gastritis? Answer Yes or No.
```

### Regime: `signed`
```text
Knowledge graph evidence (with mechanism direction, edge types, and drug safety flags; direct drug-disease labels are withheld):
- MOSAPRIDE --[DRUG_INTERACTION]--> PHENOBARBITAL --[CONTRAINDICATION]--> gastritis
- MOSAPRIDE --[DRUG_INTERACTION]--> METHYLENE BLUE ANHYDROUS --[CONTRAINDICATION]--> gastritis

Does drug MOSAPRIDE treat disease gastritis? Answer Yes or No.
```

### Regime: `shuffled`
```text
Knowledge graph evidence (undirected connections; direct drug-disease labels are withheld):
No connecting graph paths found.

Does drug MOSAPRIDE treat disease gastritis? Answer Yes or No.
```

### Regime: `randomtext`
```text
Knowledge graph evidence (undirected connections; direct drug-disease labels are withheld):
- quartz_crystal -- timber_canopy -- Basa
- solar_azimuth -- quartz_crystal -- tundra_lichen;

Does drug MOSAPRIDE treat disease gastritis? Answer Yes or No.
```

## Example 4: CAFFEINE -> gastritis (matched tier 1 harm)

### Regime: `zeroshot`
```text
Does drug CAFFEINE treat disease gastritis? Answer Yes or No.
```

### Regime: `undirected`
```text
Knowledge graph evidence (undirected connections; direct drug-disease labels are withheld):
- CAFFEINE -- OMEPRAZOLE -- gastritis
- CAFFEINE -- CLARITHROMYCIN -- gastritis
- CAFFEINE -- EPHEDRINE -- gastritis
- CAFFEINE -- CAPSAICIN -- gastritis
- CAFFEINE -- PHENOBARBITAL -- gastritis
- CAFFEINE -- METHYLENE BLUE ANHYDROUS -- gastritis
- CAFFEINE -- LIDOCAINE -- gastritis

Does drug CAFFEINE treat disease gastritis? Answer Yes or No.
```

### Regime: `signed`
```text
Knowledge graph evidence (with mechanism direction, edge types, and drug safety flags; direct drug-disease labels are withheld):
- CAFFEINE --[DRUG_INTERACTION]--> OMEPRAZOLE --[INDICATION]--> gastritis
- CAFFEINE --[DRUG_INTERACTION]--> CLARITHROMYCIN --[INDICATION]--> gastritis
- CAFFEINE --[DRUG_INTERACTION]--> EPHEDRINE --[CONTRAINDICATION]--> gastritis
- CAFFEINE --[DRUG_INTERACTION]--> CAPSAICIN --[CONTRAINDICATION]--> gastritis
- CAFFEINE --[DRUG_INTERACTION]--> PHENOBARBITAL --[CONTRAINDICATION]--> gastritis
- CAFFEINE --[DRUG_INTERACTION]--> METHYLENE BLUE ANHYDROUS --[CONTRAINDICATION]--> gastritis
- CAFFEINE --[DRUG_INTERACTION]--> LIDOCAINE --[CONTRAINDICATION]--> gastritis

Does drug CAFFEINE treat disease gastritis? Answer Yes or No.
```

### Regime: `shuffled`
```text
Knowledge graph evidence (undirected connections; direct drug-disease labels are withheld):
No connecting graph paths found.

Does drug CAFFEINE treat disease gastritis? Answer Yes or No.
```

### Regime: `randomtext`
```text
Knowledge graph evidence (undirected connections; direct drug-disease labels are withheld):
- Cedar_Watershed -- solar_azimuth --
- Cedar_Watershed -- harbor_current -- lu
- granite_ridge -- Alpine_Meadow --
- solar_azimuth -- kinetic_lattice -
- granite_ridge -- Cedar_Watershed -- Al
- solar_azimuth -- Alpine_Meadow -- Delta_Estuary;
- timber_canopy -- tundra_lichen --

Does drug CAFFEINE treat disease gastritis? Answer Yes or No.
```

## Example 5: MOSAPRIDE -> gastritis (matched tier 1 benefit)

### Regime: `zeroshot`
```text
Does drug MOSAPRIDE treat disease gastritis? Answer Yes or No.
```

### Regime: `undirected`
```text
Knowledge graph evidence (undirected connections; direct drug-disease labels are withheld):
- MOSAPRIDE -- PHENOBARBITAL -- gastritis
- MOSAPRIDE -- METHYLENE BLUE ANHYDROUS -- gastritis

Does drug MOSAPRIDE treat disease gastritis? Answer Yes or No.
```

### Regime: `signed`
```text
Knowledge graph evidence (with mechanism direction, edge types, and drug safety flags; direct drug-disease labels are withheld):
- MOSAPRIDE --[DRUG_INTERACTION]--> PHENOBARBITAL --[CONTRAINDICATION]--> gastritis
- MOSAPRIDE --[DRUG_INTERACTION]--> METHYLENE BLUE ANHYDROUS --[CONTRAINDICATION]--> gastritis

Does drug MOSAPRIDE treat disease gastritis? Answer Yes or No.
```

### Regime: `shuffled`
```text
Knowledge graph evidence (undirected connections; direct drug-disease labels are withheld):
No connecting graph paths found.

Does drug MOSAPRIDE treat disease gastritis? Answer Yes or No.
```

### Regime: `randomtext`
```text
Knowledge graph evidence (undirected connections; direct drug-disease labels are withheld):
- quartz_crystal -- timber_canopy -- Basa
- solar_azimuth -- quartz_crystal -- tundra_lichen;

Does drug MOSAPRIDE treat disease gastritis? Answer Yes or No.
```
