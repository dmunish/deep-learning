import math
from typing import Any
import pytest

from src.models.llm.score_yes_no import (
    QwenYesNoScorer,
    build_dummy_50_pairs,
    extract_yes_no_logprobs,
    format_zero_shot_prompt,
)


class _DummyResponse:
    def __init__(self, payload: dict[str, Any], status_code: int = 200) -> None:
        self._payload = payload
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self) -> dict[str, Any]:
        return self._payload


class _MockSession:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload
        self.last_url: str | None = None
        self.last_json: dict[str, Any] | None = None

    def post(self, url: str, json: dict[str, Any], timeout: float) -> _DummyResponse:
        self.last_url = url
        self.last_json = json
        return _DummyResponse(self.payload)


def test_format_zero_shot_prompt():
    p = format_zero_shot_prompt("Levodopa", "Parkinson's disease")
    assert p == "Does drug Levodopa treat disease Parkinson's disease? Answer Yes or No."
    with pytest.raises(ValueError):
        format_zero_shot_prompt("  ", "Asthma")


def test_extract_yes_no_logprobs_aggregates_variants():
    top = [
        {"token": "Yes", "logprob": math.log(0.60)},
        {"token": " yes", "logprob": math.log(0.10)},
        {"token": "No", "logprob": math.log(0.20)},
        {"token": " no", "logprob": math.log(0.05)},
    ]
    lp_yes, lp_no, yes_ok, no_ok, best_tok = extract_yes_no_logprobs(top)
    assert yes_ok is True
    assert no_ok is True
    assert best_tok == "Yes"
    assert math.isclose(math.exp(lp_yes), 0.70, rel_tol=1e-6)
    assert math.isclose(math.exp(lp_no), 0.25, rel_tol=1e-6)
    assert (lp_yes - lp_no) > 0.0


def test_extract_yes_no_logprobs_missing_token_uses_safe_floor():
    top = [
        {"token": "No", "logprob": -0.01},
        {"token": " no", "logprob": -5.0},
        {"token": "Never", "logprob": -7.0},
    ]
    lp_yes, lp_no, yes_ok, no_ok, best_tok = extract_yes_no_logprobs(top)
    assert yes_ok is False
    assert no_ok is True
    assert best_tok == "No"
    assert math.isfinite(lp_yes)
    assert lp_yes < -7.0
    assert (lp_yes - lp_no) < 0.0


def test_ollama_scorer_disables_thinking_and_computes_score():
    mock_payload = {
        "message": {"role": "assistant", "content": "Yes"},
        "logprobs": [
            {
                "token": "Yes",
                "logprob": -0.10,
                "top_logprobs": [
                    {"token": "Yes", "logprob": -0.10},
                    {"token": "No", "logprob": -2.40},
                ],
            }
        ],
    }
    sess = _MockSession(mock_payload)
    scorer = QwenYesNoScorer(model="qwen3:8b", backend="ollama", session=sess)  # type: ignore[arg-type]
    res = scorer.score_pair("Levodopa", "Parkinson's disease")

    assert sess.last_json is not None
    assert sess.last_json["think"] is False
    assert sess.last_json["logprobs"] is True
    assert sess.last_json["options"]["num_predict"] == 1
    assert math.isclose(res.score, 2.30, rel_tol=1e-6)


def test_openai_backend_parses_top_logprobs():
    mock_payload = {
        "choices": [
            {
                "message": {"role": "assistant", "content": "No"},
                "logprobs": {
                    "content": [
                        {
                            "token": "No",
                            "logprob": -0.05,
                            "top_logprobs": [
                                {"token": "No", "logprob": -0.05},
                                {"token": "Yes", "logprob": -3.05},
                            ],
                        }
                    ]
                },
            }
        ]
    }
    sess = _MockSession(mock_payload)
    scorer = QwenYesNoScorer(model="Qwen/Qwen3-8B", backend="openai", session=sess)  # type: ignore[arg-type]
    res = scorer.score_pair("Haloperidol", "Parkinson's disease")

    assert sess.last_json is not None
    assert sess.last_json["chat_template_kwargs"] == {"enable_thinking": False}
    assert math.isclose(res.score, -3.00, rel_tol=1e-6)


def test_dummy_50_pairs_deterministic():
    pairs = build_dummy_50_pairs()
    assert len(pairs) == 50
    assert len(set(pairs)) == 50
