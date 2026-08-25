# AetherMed 3.0

A locally-runnable AI system for in silico clinical trial simulation:
synthetic cohort generation → digital-twin PK/PD (physics-informed Neural
ODE) → heterogeneous organ-interaction GNN → offline-RL dosing policy →
RAG-grounded clinical reporting → conformal uncertainty/OOD flags →
Streamlit dashboard.

Designed to run entirely on a MacBook Air (Apple Silicon, 16-24GB unified
memory, no discrete GPU) using PyTorch `mps`, small/quantized models, and
Apple MLX for local LLM inference.

**Status:** Phase 1 (data pipeline) scaffolded. See `docs/EXPERIMENTS.md`
for the real, up-to-date status per phase — don't trust this README's
prose over that log.

## Setup

```bash
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Install incrementally per phase if RAM is tight — you don't need
`d3rlpy`/`torch-geometric`/`mlx` until Phases 4-6.

## Phase 1 — Data Pipeline

```bash
# Pull raw data (requires network; not run yet in this scaffold)
python -m src.data_pipeline.download_mimic_demo
python -m src.data_pipeline.download_synthea
python -m src.data_pipeline.fetch_chembl

# Join into a validated processed cohort
python -m src.data_pipeline.build_cohort

# Run the test suite
pytest tests/ -v
```

Data provenance and licensing for every source: `docs/DATA_PROVENANCE.md`.

## Repository structure

```
aethermed/
  data/                  # raw + processed data, gitignored except small demo samples
  src/
    data_pipeline/        # Phase 1-2: download, schema validation, cohort building
    pk_model/              # Phase 3: physics-informed PK/PD Neural ODE
    graph_model/           # Phase 4: heterogeneous organ-interaction GNN
    rl_policy/              # Phase 5: offline RL (CQL / Decision Transformer)
    rag/                     # Phase 6: retrieval-augmented clinical reporting
    uncertainty/             # Phase 7: conformal prediction + OOD detection
    dashboard/                # Phase 8: Streamlit app
  tests/
  notebooks/              # exploratory only, not production logic
  experiments/            # MLflow local store
  docs/
    EXPERIMENTS.md         # running log of what was tried and results
    DATA_PROVENANCE.md      # licensing/source documentation
  requirements.txt
  README.md
  .gitignore
```

## Design decisions worth knowing before an interview

- **Offline RL, not online RL.** The dosing policy (Phase 5) is trained
  via Conservative Q-Learning on a *logged* trajectory dataset, never by
  exploring dosing decisions on live/simulated patients during training.
  Online exploration in a dosing context means an untrained policy tries
  out doses — acceptable in a game, not in medicine, even simulated
  medicine, because the whole point is that this approach should
  generalize to a setting where "exploration" has real consequences. CQL
  explicitly penalizes actions far from the behavior-policy distribution,
  which is the mechanism (not just a naming choice) that makes this safe
  to claim.
- **"Physics-informed" is a specific, checkable claim**, not marketing:
  the Neural ODE's base dynamics are the real compartmental PK equations
  (see `src/pk_model/` once Phase 3 lands), and the learned component is
  a bounded correction term, not a black-box replacement for the ODE.
- **Every RAG-generated clinical claim must cite a retrieved chunk.**
  Phase 6 will report retrieval precision@k and citation-coverage rate on
  a held-out QA set — not just anecdotal chat outputs.

## Next steps
See `docs/EXPERIMENTS.md`, Phase 1 section, for the concrete unfinished
items (running the download scripts for real, running pytest for real,
writing the EDA notebook) before moving to Phase 2.
