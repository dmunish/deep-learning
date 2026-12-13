"""Prompt templates for all five LLM regimes in M10 / M11 (S4 & S5)."""

from __future__ import annotations

from typing import Literal

RegimeName = Literal["zeroshot", "undirected", "signed", "shuffled", "randomtext"]

VALID_REGIMES: tuple[RegimeName, ...] = ("zeroshot", "undirected", "signed", "shuffled", "randomtext")

SYSTEM_PROMPT = "You are a biomedical pharmacology assistant. Respond with a single word: Yes or No."
YES_NO_QUESTION = "Does drug {drug_name} treat disease {disease_name}? Answer Yes or No."


def format_regime_prompt(
    regime: RegimeName,
    drug_name: str,
    disease_name: str,
    kg_context: str = "",
) -> str:
    """Build the user prompt for one of the five M10/M11 evaluation regimes.

    Args:
        regime: One of `'zeroshot'`, `'undirected'`, `'signed'`, `'shuffled'`, `'randomtext'`.
        drug_name: Human-readable drug name.
        disease_name: Human-readable disease name.
        kg_context: Serialized 1-2 hop KG context (ignored for `'zeroshot'`).
    """
    drug = drug_name.strip()
    disease = disease_name.strip()
    if not drug or not disease:
        raise ValueError("drug_name and disease_name must be non-empty.")

    question = YES_NO_QUESTION.format(drug_name=drug, disease_name=disease)
    if regime == "zeroshot":
        return question

    if regime not in ("undirected", "signed", "shuffled", "randomtext"):
        raise ValueError(f"Unsupported regime {regime!r}; expected one of {VALID_REGIMES}.")

    context_block = kg_context.strip() if kg_context.strip() else "No connecting graph paths found."
    if regime == "signed":
        header = (
            "Knowledge graph evidence (with mechanism direction, edge types, and drug safety flags; "
            "direct drug-disease labels are withheld):"
        )
    else:
        # Undirected, Shuffled, and RandomText share the exact same wrapper so token
        # differences are strictly controlled by the context lines.
        header = "Knowledge graph evidence (undirected connections; direct drug-disease labels are withheld):"

    return f"{header}\n{context_block}\n\n{question}"
