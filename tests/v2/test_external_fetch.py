import gzip
import io

import polars as pl

from src.v2.benchmark import external_fetch as X

KGML = """<pathway><entry id="1" name="hsa:1" type="gene"/><entry id="2" name="hsa:2 hsa:3" type="gene"/>
<entry id="3" name="path:hsa1" type="map"/>
<relation entry1="1" entry2="2" type="PPrel"><subtype name="activation" value="--&gt;"/></relation>
<relation entry1="2" entry2="1" type="PPrel"><subtype name="inhibition" value="--|"/></relation>
<relation entry1="1" entry2="2" type="PPrel"><subtype name="binding/association" value="---"/></relation></pathway>"""


def test_sider_keeps_preferred_terms_and_maps_names():
    se = "\n".join(["CID1\tCID2\tC1\tPT\tC100\tNausea", "CID1\tCID2\tC1\tLLT\tC101\tFeeling sick", "CID9\tCID9\tC1\tPT\tC102\tRash"]) + "\n"
    names = "CID1\taspirin\nCID5\tother\n"
    df = X.sider_to_adr(gzip.compress(se.encode()), names.encode())
    assert df.to_dicts() == [{"drug_name": "aspirin", "disease_cui": "C100", "disease_name": "Nausea"}]


def test_kegg_symbols_and_edges(tmp_path):
    lst = "hsa:1\tCDS\t1:1..2\tAAA, alias; first gene\nhsa:2\tCDS\t1:1..2\tBBB; second\nhsa:3\tCDS\t1:1..2\tCCC, x; third\nhsa:4\tncRNA\t1:1\tMIR\n"
    assert X.kegg_symbol_map(lst) == {"hsa:1": ["AAA"], "hsa:2": ["BBB"], "hsa:3": ["CCC"]}
    pw = "path:hsa04010\tMAPK - Homo sapiens\nmap01100\tmetabolic\n"
    assert X.kegg_pathway_ids(pw) == ["hsa04010"]

    def fetch(url):
        return {"https://rest.kegg.jp/list/hsa": lst, "https://rest.kegg.jp/list/pathway/hsa": pw,
                "https://rest.kegg.jp/get/hsa04010/kgml": KGML}[url].encode()

    st = X.fetch_kegg_edges(tmp_path / "e.csv", fetch, sleep=0)
    rows = pl.read_csv(tmp_path / "e.csv").rows()
    assert ("AAA", "BBB", 1) in rows and ("BBB", "AAA", -1) in rows and ("AAA", "CCC", 1) in rows
    assert st["failed"] == 0 and st["edges"] == len(rows)  # binding relation contributes nothing


DUMP = """--
COPY public.id_type (id, type, description, url) FROM stdin;
1\tCHEMBL_ID\tx\t\\N
2\tDRUGBANK_ID\ty\t\\N
\\.

COPY public.identifier (id, identifier, id_type, struct_id, parent_match) FROM stdin;
10\tCHEMBL25\tChEMBL_ID\t100\t\\N
11\tDB00945\tDRUGBANK_ID\t100\t\\N
12\tCHEMBL1\tChEMBL_ID\t200\t\\N
\\.

COPY public.omop_relationship (id, struct_id, concept_id, relationship_name, concept_name, umls_cui, snomed_full_name, cui_semantic_type, snomed_conceptid) FROM stdin;
1\t100\t5\tcontraindication\tPeptic ulcer\tC0030920\t\\N\t\\N\t\\N
2\t100\t6\tindication\tPain\tC0030193\t\\N\t\\N\t\\N
3\t300\t7\tcontraindication\tAsthma\tC0004096\t\\N\t\\N\t\\N
\\.

COPY public.struct2atc (id, atc_code, struct_id) FROM stdin;
1\tN02BA01\t100
\\.

COPY public.unrelated (a) FROM stdin;
x
\\.
"""


def test_drugcentral_parse_and_outputs(tmp_path):
    f = tmp_path / "dump.sql.gz"
    f.write_bytes(gzip.compress(DUMP.encode()))
    st = X.write_drugcentral(f, tmp_path)
    assert st["contra"] == 1 and st["indication"] == 1 and st["atc"] == 1  # struct 300 has no ChEMBL id -> dropped
    assert pl.read_csv(tmp_path / "drugcentral_contraindications.csv").to_dicts()[0]["drug_chembl"] == "CHEMBL25"
    assert pl.read_csv(tmp_path / "atc.csv").to_dicts()[0] == {"drug_chembl": "CHEMBL25", "atc_code": "N02BA01"}


def test_truncated_dump_never_yields_half_a_table(tmp_path):
    f = tmp_path / "cut.sql"
    f.write_text("COPY public.atc (id, code) FROM stdin;\n1\tA\n2\tB\n")
    assert list(X.iter_pg_copy(f, ["atc"])) == []


def test_ot_delta_excludes_known_and_old():
    mk = lambda rows: pl.DataFrame({"chemblIds": [r[0] for r in rows], "warningType": [r[1] for r in rows]})
    old = mk([(["C1"], "Withdrawn"), (["C2"], "Black Box Warning")])
    new = mk([(["C1"], "Withdrawn"), (["C2"], "Black Box Warning"), (["C3"], "Withdrawn"), (["C4", "C5"], "Black Box Warning"), (["C6"], "Other")])
    d = X.ot_delta(old, new, exclude_drugs={"C4"})
    assert d == {"withdrawn": {"C3"}, "warning_boxed": {"C5"}}


# ----------------------------------------------------------------------------- ChEMBL withdrawn / SIDEKICK

import json

import pytest


def _page(items, nxt=None):
    return {"page_meta": {"next": nxt}, "drug_warnings": items}


def test_withdrawn_rows_filter_type_and_emit_molecule_and_parent():
    page = _page([
        {"warning_type": "Withdrawn", "molecule_chembl_id": "CHEMBL1", "parent_molecule_chembl_id": "CHEMBL9",
         "warning_country": "France", "warning_year": 1999, "warning_class": "hepatotoxicity"},
        {"warning_type": "Black Box Warning", "molecule_chembl_id": "CHEMBL2", "parent_molecule_chembl_id": "CHEMBL2"},
        {"warning_type": "Withdrawn", "molecule_chembl_id": "CHEMBL3", "parent_molecule_chembl_id": None},
    ])
    ids = {r[0] for r in X.withdrawn_rows([page])}
    assert ids == {"CHEMBL1", "CHEMBL9", "CHEMBL3"}


def test_fetch_chembl_withdrawn_paginates(tmp_path):
    calls = []

    def fetch(url):
        calls.append(url)
        if "offset=0" in url:
            return json.dumps(_page([{"warning_type": "Withdrawn", "molecule_chembl_id": "CHEMBL1"}], nxt="more")).encode()
        return json.dumps(_page([{"warning_type": "Withdrawn", "molecule_chembl_id": "CHEMBL2"}])).encode()

    rep = X.fetch_chembl_withdrawn(tmp_path / "withdrawn.csv", fetch, page_size=1)
    assert rep == {"rows": 2, "distinct_ids": 2, "pages": 2} and len(calls) == 2
    assert pl.read_csv(tmp_path / "withdrawn.csv")["drug_chembl"].to_list() == ["CHEMBL1", "CHEMBL2"]


def test_drug_flags_loaded_and_propagated_with_own_source(tmp_path):
    from src.v2 import mock
    from src.v2.benchmark import inputs
    from src.data.build_sets import classify_drg_dis

    raw = mock.make_mock_raw(0)
    (tmp_path / "withdrawn.csv").write_text("drug_chembl\nCHEMBL1000\nNOT_IN_GRAPH\n", encoding="utf-8")
    flags, rep = inputs.load_external_drug_flags(tmp_path, raw.nodes)
    assert flags == {"withdrawn": {"CHEMBL1000"}} and rep == {"input_ids": 2, "in_graph": 1}

    benefit, _t1, _c = classify_drg_dis(raw.edges)
    (disease, benefit_drug) = next(iter(benefit))
    flagged = "CHEMBL1000" if benefit_drug != "CHEMBL1000" else "CHEMBL1001"
    targets = {flagged: {"G1": 1}, benefit_drug: {"G1": 1}}
    rows = inputs.kg_label_rows(raw.nodes, raw.edges, drug_targets=targets, extra_drug_flags={"withdrawn": [flagged]})
    got = rows.filter((pl.col("source") == "EXTERNAL_DRUG_FLAG") & (pl.col("drug_id") == flagged))
    assert got.height >= 1 and set(got["tier"]) == {"withdrawn"} and disease in set(got["disease_id"])
    with pytest.raises(ValueError):
        inputs.kg_label_rows(raw.nodes, raw.edges, drug_targets=targets, extra_drug_flags={"indication": [flagged]})


TTL = """@prefix sk: <http://sidekick.bio2vec.net/> .
@prefix obo: <http://purl.obolibrary.org/obo/> .
@prefix rx: <http://purl.bioontology.org/ontology/RXNORM/> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
sk:coll1 rdfs:label "aspirin" ; sk:hasIngredient rx:1191 .
rx:1191 rdfs:label "aspirin" .
sk:coll2 rdfs:label "a + b" ; sk:hasIngredient rx:1 , rx:2 .
obo:MONDO_0005002 rdfs:label "COPD" .
sk:a1 a sk:DiseaseContraindication ; sk:refersToDrug sk:coll1 ; sk:isContraindicatedInDisease obo:MONDO_0005002 .
sk:a2 a sk:DiseaseContraindication ; sk:refersToDrug sk:coll1 ; sk:isContraindicatedInDisease obo:MONDO_0000001 .
sk:a3 a sk:DiseaseContraindication ; sk:refersToDrug sk:coll2 ; sk:isContraindicatedInDisease obo:MONDO_0005002 .
sk:a4 a sk:PhenotypeContraindication ; sk:refersToDrug sk:coll1 ; sk:isContraindicatedInPhenotype obo:HP_0000001 .
sk:a5 a sk:DiseaseIndication ; sk:refersToDrug sk:coll1 ; sk:isIndicatedForDisease obo:MONDO_0005002 .
"""


def test_sidekick_extracts_only_disease_contraindications(tmp_path):
    rdflib = pytest.importorskip("rdflib")
    g = rdflib.Graph()
    g.parse(data=TTL, format="turtle")
    df, st = X.sidekick_contraindications(g)
    assert df.to_dicts() == [{"drug_name": "aspirin", "drug_rxcui": "1191", "disease_xref": "MONDO_0005002", "disease_name": "COPD"}]
    assert st["associations"] == 3 and st["unmapped_disease_root"] == 1 and st["skipped_multi_ingredient"] == 2
    insp = X.sidekick_inspect(g)
    assert ("DiseaseContraindication", 3) in insp["classes"]
