"""Tests for the low-memory TxGNN pickle reader (`src/models/txgnn/stream_pickle.py`).

The reader must return exactly what a normal `pickle.load` would for the wanted diseases, for every
pickle protocol, and must never return wrong data when the layout is not what it expects.
"""

from __future__ import annotations

import json
import pickle
import random
from pathlib import Path

import pytest

from src.models.txgnn import stream_pickle as sp
from src.models.txgnn.stream_pickle import (
    _TAIL,
    _decode_key_before,
    decode_block,
    describe_head,
    load_prediction_subset,
)


def _fresh(text: str) -> str:
    """Return an equal string that is a different object, like the real pickle's unshared keys."""
    return "".join(list(text))


def _make_payload(n_diseases: int, n_drugs: int, seed: int = 0, *, shared_keys: bool = False) -> dict:
    rng = random.Random(seed)
    drug_ids = [f"DB{i:05d}" for i in range(n_drugs)]
    prediction = {}
    for d in range(n_diseases):
        key = _fresh(f"{100 + d}.0") if d % 3 else _fresh(f"{100 + d}_{900 + d}")
        keys = drug_ids if shared_keys else [_fresh(x) for x in drug_ids]
        prediction[key] = {k: rng.uniform(-20.0, 6.0) for k in keys}
    return {"prediction": prediction}


def _dump(tmp_path: Path, payload: object, protocol: int) -> Path:
    path = tmp_path / f"eval_p{protocol}.pkl"
    with path.open("wb") as fh:
        pickle.dump(payload, fh, protocol=protocol)
    return path


@pytest.mark.parametrize("protocol", [2, 3, 4, 5])
def test_subset_matches_a_normal_pickle_load(tmp_path: Path, protocol: int):
    payload = _make_payload(n_diseases=12, n_drugs=2400)
    path = _dump(tmp_path, payload, protocol)
    truth = pickle.loads(path.read_bytes())["prediction"]
    wanted = [list(truth)[1], list(truth)[4], list(truth)[11], "999.0"]  # last one is not in the file

    preds, stats = load_prediction_subset(path, wanted)

    assert set(preds) == set(wanted[:3])
    for key, scores in preds.items():
        assert scores == truth[key]  # exact float equality, same insertion order
        assert list(scores) == list(truth[key])
    assert stats["disease_blocks"] == 12
    assert stats["wanted_found"] == 3 and stats["wanted_missing"] == 1
    assert stats["drugs_per_disease"] == 2400


@pytest.mark.parametrize("protocol", [2, 4])
def test_tiny_chunks_do_not_lose_or_duplicate_blocks(tmp_path: Path, protocol: int):
    payload = _make_payload(n_diseases=9, n_drugs=1500, seed=3)
    path = _dump(tmp_path, payload, protocol)
    truth = pickle.loads(path.read_bytes())["prediction"]

    preds, stats = load_prediction_subset(path, list(truth), chunk_bytes=7_001)

    assert preds == truth
    assert stats["disease_blocks"] == 9
    assert stats["duplicate_disease_keys"] == 0


def test_a_chunk_boundary_inside_a_signature_is_still_found(tmp_path: Path):
    payload = _make_payload(n_diseases=3, n_drugs=1200, seed=2)
    path = _dump(tmp_path, payload, 2)
    truth = pickle.loads(path.read_bytes())["prediction"]
    first_hit = _TAIL.search(path.read_bytes()).start()

    for shift in (1, 2, 4, 7, 10, 13):
        preds, stats = load_prediction_subset(path, list(truth), chunk_bytes=first_hit + shift)
        assert preds == truth, shift
        assert stats["disease_blocks"] == 3 and stats["duplicate_disease_keys"] == 0, shift


def test_read_buffer_grows_when_a_block_is_bigger_than_the_first_read(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(sp, "_PARSE_SIZES", (5_000, 40_000, 10_000_000))
    payload = _make_payload(n_diseases=2, n_drugs=2400, seed=4)  # each block is about 60 KB
    path = _dump(tmp_path, payload, 2)
    truth = pickle.loads(path.read_bytes())["prediction"]

    preds, _ = load_prediction_subset(path, list(truth))

    assert preds == truth


def test_a_disease_with_fewer_drugs_than_the_rest_raises(tmp_path: Path):
    payload = _make_payload(n_diseases=4, n_drugs=1100, seed=8)
    short_key = list(payload["prediction"])[2]
    for drug in list(payload["prediction"][short_key])[:150]:
        del payload["prediction"][short_key][drug]
    path = _dump(tmp_path, payload, 2)

    with pytest.raises(RuntimeError, match="different drug count"):
        load_prediction_subset(path, list(payload["prediction"]))
    preds, _ = load_prediction_subset(path, list(payload["prediction"]), strict=False)
    assert len(preds[short_key]) == 950


def test_first_occurrence_wins_and_duplicates_are_counted(tmp_path: Path):
    payload = _make_payload(n_diseases=3, n_drugs=1100, seed=9)
    first_key = list(payload["prediction"])[0]
    decoy = {_fresh(k): -999.0 for k in payload["prediction"][first_key]}
    payload["other"] = {_fresh(first_key): decoy}
    path = _dump(tmp_path, payload, 2)
    truth = pickle.loads(path.read_bytes())["prediction"]

    preds, stats = load_prediction_subset(path, [first_key])

    assert preds[first_key] == truth[first_key]
    assert stats["duplicate_disease_keys"] == 1


@pytest.mark.parametrize("protocol", [2, 4])
def test_very_long_grouped_disease_ids_are_found(tmp_path: Path, protocol: int):
    """PrimeKG groups many MONDO codes into one id; some are hundreds of characters long."""
    payload = _make_payload(n_diseases=3, n_drugs=1100, seed=6)
    prediction = payload["prediction"]
    for length in (126, 127, 128, 255, 256, 300, 1500):  # around the 1-byte and 2-byte length edges
        key = "_".join(str(10000 + i) for i in range(400))[:length]
        prediction[_fresh(key)] = {_fresh(k): float(length) for k in list(prediction[next(iter(prediction))])}
    path = _dump(tmp_path, payload, protocol)
    truth = pickle.loads(path.read_bytes())["prediction"]

    preds, stats = load_prediction_subset(path, list(truth))

    assert preds == truth
    assert stats["disease_blocks"] == len(truth) == 10


def test_numpy_float32_values_are_decoded(tmp_path: Path):
    np = pytest.importorskip("numpy")
    rng = random.Random(5)
    drug_ids = [f"DB{i:05d}" for i in range(300)]
    prediction = {
        _fresh(f"{500 + d}.0"): {_fresh(k): np.float32(rng.uniform(-9, 5)) for k in drug_ids} for d in range(4)
    }
    path = _dump(tmp_path, {"prediction": prediction}, 4)
    truth = pickle.loads(path.read_bytes())["prediction"]

    preds, _ = load_prediction_subset(path, list(truth))

    for key, scores in preds.items():
        assert scores == {k: float(v) for k, v in truth[key].items()}


@pytest.mark.parametrize("protocol", [2, 3, 4, 5])
def test_shared_drug_keys_are_resolved_through_the_memo(tmp_path: Path, protocol: int):
    """Later diseases refer back to the first disease's drug-name strings (BINGET / LONG_BINGET)."""
    payload = _make_payload(n_diseases=6, n_drugs=1200, shared_keys=True)
    path = _dump(tmp_path, payload, protocol)
    truth = pickle.loads(path.read_bytes())["prediction"]

    preds, stats = load_prediction_subset(path, list(truth))

    assert preds == truth
    assert stats["wanted_missing"] == 0 and stats["drug_names_resolved"] == 1200


@pytest.mark.parametrize("protocol", [4, 5])
def test_real_file_layout_numpy_float32_scores_with_shared_drug_names(tmp_path: Path, protocol: int):
    """The layout of the real TxGNN file: protocol 4, numpy.float32 scores, drug names shared across diseases."""
    np = pytest.importorskip("numpy")
    rng = random.Random(21)
    drug_ids = [f"DB{i:05d}" for i in range(2500)]  # one list, so every disease reuses the same string objects
    prediction = {
        f"{d + 1}.0": {k: np.float32(rng.uniform(-20, 5.4)) for k in drug_ids} for d in range(7)
    }
    prediction["10632_" + "_".join(str(30000 + i) for i in range(60))] = {k: np.float32(1.5) for k in drug_ids}
    path = _dump(tmp_path, {"prediction": prediction}, protocol)
    truth = {k: {d: float(v) for d, v in inner.items()} for k, inner in prediction.items()}
    wanted = [list(truth)[0], list(truth)[3], list(truth)[6], list(truth)[7]]

    preds, stats = load_prediction_subset(path, wanted)

    assert preds == {k: truth[k] for k in wanted}
    assert stats["disease_blocks"] == 8 and stats["drugs_per_disease"] == 2500


def test_back_references_to_strings_outside_the_first_disease_raise(tmp_path: Path):
    """If the drug names live in an earlier object, the first disease is not self-contained: fail, don't guess."""
    drugs = [f"DB{i:05d}" for i in range(1200)]
    rng = random.Random(3)
    payload = {
        "drug_ids": drugs,
        "prediction": {f"{d + 1}.0": {k: rng.random() for k in drugs} for d in range(4)},
    }
    path = _dump(tmp_path, payload, 4)

    with pytest.raises(RuntimeError, match="no scores|different drug count"):
        load_prediction_subset(path, ["1.0", "2.0"])


def test_asking_only_for_diseases_that_are_not_in_the_file_raises(tmp_path: Path):
    path = _dump(tmp_path, _make_payload(n_diseases=3, n_drugs=1100), 2)
    with pytest.raises(RuntimeError, match="None of the 2 wanted diseases"):
        load_prediction_subset(path, ["nope.0", "also_not_there"])


def test_unexpected_layout_raises_with_an_opcode_dump(tmp_path: Path):
    path = _dump(tmp_path, {"prediction": {"1.0": [1, 2, 3]}}, 2)
    with pytest.raises(RuntimeError, match="First opcodes"):
        load_prediction_subset(path, ["1.0"])
    assert "EMPTY_DICT" in describe_head(path)


def test_truncated_block_is_reported_incomplete():
    payload = _make_payload(n_diseases=1, n_drugs=1500)
    blob = pickle.dumps(payload, protocol=2)
    key_pos = blob.index(b"100_900") - 5  # start of the BINUNICODE header for the first disease key
    disease, scores, complete = decode_block(blob[key_pos:])
    assert complete and len(scores) == 1500 and disease == "100_900"

    cut_disease, cut_scores, cut_complete = decode_block(blob[key_pos : key_pos + 9000])
    assert cut_disease == "100_900"
    assert not cut_complete
    assert 0 < len(cut_scores) < 1500


def test_key_decoder_handles_memo_and_frame_variants():
    frame = b"\x95" + (123).to_bytes(8, "little")
    assert _decode_key_before(b"junk" + b"X\x03\x00\x00\x001.0" + b"q\x05") == ("1.0", 4)
    assert _decode_key_before(b"X\x03\x00\x00\x001.0" + b"r\x01\x02\x03\x04")[0] == "1.0"
    assert _decode_key_before(b"\x8c\x07100_900" + b"\x94") == ("100_900", 0)
    assert _decode_key_before(b"\x8c\x03" + b"1.0" + frame + b"\x94")[0] == "1.0"
    assert _decode_key_before(b"\x8c\x03" + b"1.0")[0] == "1.0"  # no memo write at all
    # A length byte that does not match the text must be rejected, not guessed.
    assert _decode_key_before(b"X\x05\x00\x00\x001.0q\x05") is None
    assert _decode_key_before(b"X\x09\x00\x00\x00ab") is None  # header claims 9 characters, only 2 follow
    long_key = "9" * 300
    assert _decode_key_before(b"X" + (300).to_bytes(4, "little") + long_key.encode() + b"r\x01\x00\x00\x00")[0] == long_key


def test_tail_pattern_matches_frame_and_memo_variants():
    first = b"X\x07\x00\x00\x00DB00001"
    frame = b"\x95" + (77).to_bytes(8, "little")
    for blob in (
        b"}" + b"q\x05" + b"(" + first,
        b"}" + b"r\x00\x01\x00\x00" + b"(" + first,
        b"}" + b"\x94" + b"(" + first,
        b"}" + frame + b"\x94" + b"(" + first,
        b"}" + b"\x94" + frame + b"(" + frame + first,
        b"}" + b"(" + b"\x8c\x07DB00001",
    ):
        assert _TAIL.search(blob) is not None, blob
    assert _TAIL.search(b"}q\x05(X\x07\x00\x00\x00XX00001") is None  # first key must start with DB
    # later diseases start with a back-reference to a drug name instead of the string itself
    assert _TAIL.search(b"}\x94(h\x2a") is not None
    assert _TAIL.search(b"}\x94(j\x10\x27\x00\x00") is not None
    assert _TAIL.search(b"}\x94" + frame + b"(" + frame + b"j\x10\x27\x00\x00") is not None
    assert _TAIL.search(b"}\x94(\x8c\x07XX00001") is None


def test_export_with_stream_matches_the_normal_export(tmp_path: Path):
    import csv

    from src.models.txgnn.infer import export_and_report_coverage

    payload = _make_payload(n_diseases=8, n_drugs=1300, seed=11)
    path = _dump(tmp_path, payload, 2)
    prime_diseases = list(payload["prediction"])[:5]
    drug_ids = [f"DB{i:05d}" for i in range(0, 1300, 7)]

    fieldnames = ["entity_type", "optimuskg_id", "optimuskg_name", "primekg_id", "primekg_name", "match_type"]
    rows = [
        {"entity_type": "disease", "optimuskg_id": f"MONDO_{i}", "optimuskg_name": f"D{i}", "primekg_id": p,
         "primekg_name": f"D{i}", "match_type": "exact_id"}
        for i, p in enumerate(prime_diseases)
    ] + [
        {"entity_type": "drug", "optimuskg_id": f"CHEMBL{i}", "optimuskg_name": f"G{i}", "primekg_id": d,
         "primekg_name": f"G{i}", "match_type": "exact_id"}
        for i, d in enumerate(drug_ids)
    ]
    id_map = tmp_path / "id_map.csv"
    with id_map.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    diseases = [f"MONDO_{i}" for i in range(5)] + ["MONDO_UNMAPPED"]
    pool = [f"CHEMBL{i}" for i in range(len(drug_ids))] + ["CHEMBL_UNMAPPED"]
    common = dict(eval_pkl_path=path, id_map_csv=id_map, diseases=diseases, candidate_drugs=pool, split_id="toy")

    normal = export_and_report_coverage(out_jsonl=tmp_path / "a.jsonl", out_coverage_json=tmp_path / "a.json", **common)
    streamed = export_and_report_coverage(
        out_jsonl=tmp_path / "b.jsonl", out_coverage_json=tmp_path / "b.json", stream=True, **common
    )

    assert (tmp_path / "a.jsonl").read_text() == (tmp_path / "b.jsonl").read_text()
    for key in ("rows_written", "covered_diseases", "covered_drugs", "total_diseases"):
        assert normal[key] == streamed[key]
    assert streamed["stream"]["wanted_found"] == 5
    assert "stream" not in normal
    first = json.loads((tmp_path / "b.jsonl").read_text().splitlines()[0])
    assert set(first) >= {"disease_id", "drug_id", "score", "model_name", "split_id"}


def test_module_exports_are_stable():
    assert set(sp.__all__) == {"count_memoize_before", "decode_block", "describe_head", "find_disease_offsets", "load_prediction_subset", "read_disease"}
