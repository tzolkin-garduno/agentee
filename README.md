# agentee — agentic extraction of economic ecosystem graphs (v0.2)

agentee reads French regulatory and financial publications and builds a two-layer knowledge graph (actors and
technical primitives, ontology 0.9.3). Language-model agents extract, resolve and verify; code checks every relation
against a verbatim quote; PostgreSQL is the system of record and Neo4j a projection of it. Koeema (the sibling
repository `../koeema/`) analyses the graphs.

This repository is `agentee` (GitHub `tzolkin-garduno/agentee`). It lives in `Agentic_Code_EE/agentee/` and uses
files of its parent folder, so clone it there:

```
Agentic_Code_EE/                 project folder (not a repository)
  agentee/                       this repository
    agentee.yaml                 configuration: models, ontologies, profiles (= runs), corpora, sampling, stages; no secrets
    agentee/                     the package: cli, pipeline (stage workers), extract, resolve, verify, graph, sample, …
    agentee/queries.json         every PostgreSQL and Cypher query (DDL included), called by id
    models/                      triage classifier (JSON; off by default)
    tests/                       pytest tests, plus the bench / spike / check scripts of the build
    results/                     reference outputs of the build (large wave-1 snapshot and dumps: on disk only)
    logs/                        logs and pid files of the model server and of runs (not in git)
    .authentications_mock/.env   names and meaning of every connection parameter, with example values
  .authentications/.env          the real connections and secrets (in no repository)
  project_description/           ontology (read through agentee.yaml), sampling criteria, proposals
  Data_sources/car_manufacture/  PDFs and their docling output (not in git)
  docs/                          work plan, decisions A1–A19, diagrams, benches, Koeema dependency log
  useful_tools/                  personal run scripts: restart.sh, reset.sh, wipe_all.sh (not in git)
  legacy/                        agentee v0.1 and the old backend, with their exports (two bench scripts read them)
  README.md                      the full guide: running qwen_full by hand, corpus waves, deleting data
  .venv/                         Python environment shared with Koeema
```

## Install

From `Agentic_Code_EE/`, once (the environment is shared with Koeema):

```bash
uv venv --python 3.13 --prompt Agentic_Code_EE .venv
```

```bash
uv pip install --python .venv/bin/python -e "agentee[local,dev]" -e "koeema[dev]"
```

Secrets: copy `.authentications_mock/.env` to `../.authentications/.env` (if it is not there yet) and fill in the
values. `agentee.yaml` points to it with `env_file: ../.authentications/.env`.

Servers: PostgreSQL 18, Neo4j 2026.10; for runs with the local model, the Qwen weights in the Hugging Face cache (see
`../project_description/Koeema_User_Manual_v1_3.md` §1–§3).

## Use

Run the commands from this folder (`Agentic_Code_EE/agentee/`): from the parent folder, the folder `agentee/` would hide
the package.

```bash
../.venv/bin/python -m agentee.cli --profile qwen_test status
```

Every command: `../.venv/bin/python -m agentee.cli --profile <p> --help`. Starting a run, adding a corpus wave and
deleting data are described step by step in `../README.md`; `../useful_tools/restart.sh` starts or continues a run.

## Tests

```bash
AGENTEE_E2E=1 HF_HUB_OFFLINE=1 ../.venv/bin/python -m pytest tests -q
```

Without `AGENTEE_E2E=1` the end-to-end tests (throwaway profiles on the live PostgreSQL and Neo4j, scripted model) are
skipped; without the env file, every test that needs a database is skipped. No test calls a real model. After a change
of the DDL, regenerate the schema diagram (`../.venv/bin/python tests/gen_schema_diagram.py`); a test fails while it is
out of date.

## Not in git

The env file (outside the repository), `logs/`, caches, database dumps and the wave-1 snapshot
(`results/waves/w0/pg/`, `results/waves/w0/wave1_snapshot.json.gz`; `tests/wave_invariant.py` reads it). See
`.gitignore`.
