"""Drug-name masking for the LLM anti-memorisation control (M3.4).

Replaces the drug's name, brand names, salt forms, registry codes and direct synonyms with a neutral
placeholder (``DRUG_X42``) while **preserving target genes and mechanisms**. If an alias is
identical to a protected string (a target gene symbol, the disease name) it is *not* masked, because
masking it would destroy the mechanism text; such collisions are reported, never silently dropped.
"""

from __future__ import annotations

import json
import re
from typing import Iterable, Mapping, Sequence

PLACEHOLDER = "DRUG_X42"
SALT_WORDS = (
    "hydrochloride", "hcl", "sodium", "potassium", "calcium", "sulfate", "sulphate", "phosphate", "acetate",
    "maleate", "mesylate", "besylate", "tartrate", "citrate", "succinate", "fumarate", "bromide", "chloride",
    "nitrate", "oxide", "disodium", "dihydrate", "monohydrate", "hydrobromide", "tosylate", "lactate",
)
_CODE_RE = re.compile(r"\bCHEMBL\d+\b", re.IGNORECASE)
_MIN_LEN = 3


def desalted(name: str) -> str:
    """Strip trailing salt words: ``"metformin hydrochloride"`` -> ``"metformin"``."""
    parts = name.strip().split()
    while len(parts) > 1 and parts[-1].lower().strip(",.") in SALT_WORDS:
        parts.pop()
    return " ".join(parts)


def variants(names: Iterable[str]) -> list[str]:
    """All surface forms to mask, longest first, de-duplicated case-insensitively."""
    out: dict[str, str] = {}
    for n in names:
        if not isinstance(n, str):
            continue
        n = n.strip()
        for v in (n, desalted(n)):
            if len(v) >= _MIN_LEN:
                out.setdefault(v.lower(), v)
    return sorted(out.values(), key=lambda s: (-len(s), s.lower()))


class DrugNameMasker:
    def __init__(self, names_by_drug: Mapping[str, Sequence[str]]) -> None:
        self._variants = {d: variants(n) for d, n in names_by_drug.items()}
        self._regex: dict[str, re.Pattern[str] | None] = {}

    def _pattern(self, drug_id: str, protected: frozenset[str]) -> re.Pattern[str] | None:
        key = drug_id + "|" + "|".join(sorted(protected))
        if key not in self._regex:
            vs = [v for v in self._variants.get(drug_id, []) if v.lower() not in protected]
            self._regex[key] = (
                re.compile(r"(?<![A-Za-z0-9])(?:" + "|".join(re.escape(v) for v in vs) + r")(?![A-Za-z0-9])", re.IGNORECASE)
                if vs else None
            )
        return self._regex[key]

    def mask(self, text: str, drug_id: str, protected: Iterable[str] = ()) -> str:
        prot = frozenset(p.lower() for p in protected)
        pat = self._pattern(drug_id, prot)
        if pat is not None:
            text = pat.sub(PLACEHOLDER, text)
        return _CODE_RE.sub(PLACEHOLDER, text)

    def leaks(self, text: str, drug_id: str, protected: Iterable[str] = ()) -> list[str]:
        """Surface forms of the drug still present in ``text`` (empty list = clean)."""
        prot = {p.lower() for p in protected}
        left = [v for v in self._variants.get(drug_id, []) if v.lower() not in prot
                and re.search(r"(?<![A-Za-z0-9])" + re.escape(v) + r"(?![A-Za-z0-9])", text, re.IGNORECASE)]
        left += _CODE_RE.findall(text)
        return left

    def collisions(self, drug_id: str, protected: Iterable[str]) -> list[str]:
        """Aliases that equal a protected string (kept unmasked on purpose)."""
        prot = {p.lower() for p in protected}
        return [v for v in self._variants.get(drug_id, []) if v.lower() in prot]


def names_from_features(drug_rows: Iterable[tuple[str, str, str]]) -> dict[str, list[str]]:
    """``(drug_id, drug_name, aliases_json)`` rows -> ``{drug_id: [name, *aliases, drug_id]}``."""
    out: dict[str, list[str]] = {}
    for drug_id, name, aliases in drug_rows:
        try:
            al = json.loads(aliases) if aliases else []
        except json.JSONDecodeError:
            al = []
        out[drug_id] = [name, *al, drug_id]
    return out
