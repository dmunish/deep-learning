# data/

Nothing in this folder is committed except `releases/<version>/manifest.json`. Everything else is rebuilt or
downloaded by `python -m polarity.data.hub` (see `make help`). Locations come from `config/project.yaml`; set
`POLARITY_DATA_DIR` to point at Drive, a Modal volume or another disk.

```
external/            normalized external tables (+ external/raw/ downloads, external/ot/ Open Targets snapshots)
processed/subgraph/  drug-centric subgraph built from OptimusKG (nodes.parquet, edges.parquet, stats.json)
releases/<version>/  one benchmark release: 7 files + target_vocab.json + manifest.json
ckpt/                model checkpoints
mock/                200-node synthetic fixture
```

## Getting a release
Pick one; both end with the same files, verified against the committed manifest.

```
python -m polarity.data.hub pull                       # download the hosted copy (needs `gh auth login`)
python -m polarity.data.hub pull --subgraph            # ...and the subgraph it was built from (113 MB), to rebuild or extend it
# or build it yourself:
python -m polarity.data.hub subgraph                   # OptimusKG -> processed/subgraph
python -m polarity.data.hub fetch all                  # only the sources enabled in config/benchmark.yaml are used
python -m polarity.data.hub build
python -m polarity.data.hub verify
```

## Rules
* **A build is a function of the config.** Which label sources enter a release is the allow-list in
  `config/benchmark.yaml` (`label_sources`); files that merely sit in `external/` are ignored. The manifest records
  the enabled sources and the sha256 of every input.
* **Releases are immutable.** `build` refuses to overwrite one; change the config, bump `benchmark_version` in
  `config/project.yaml`, and build a new release.
* **Results are keyed by release.** Outputs go to `results/<release>/`, so a number can never be mistaken for one
  computed on another build.
* **The subgraph is hosted too.** Its upstream (Harvard Dataverse) can be offline for weeks, so `publish` uploads the
  subgraph next to the release and `pull --subgraph` fetches it. Expected hashes come from the release manifest
  (`inputs`) or, for older releases, from `config/sources.lock.json`; a download that does not match is discarded and
  never replaces a good local copy, and a local subgraph that differs from what the release recorded is never uploaded.
* **Licences.** SIDER is non-commercial share-alike, DrugCentral is share-alike, KEGG is academic-only (see
  `config/sources.yaml`). The hub never uploads raw sources; `publish` uploads derived release files only, and only
  with `--yes`. Keep the repository private until the licences are checked.
