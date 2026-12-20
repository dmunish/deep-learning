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
