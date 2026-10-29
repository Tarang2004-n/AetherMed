# 🏥 AetherMed 4.0 — Clinical Digital Twin & Precision TDM Platform

[![CI Test Suite](https://github.com/Tarang2004-n/AetherMed/actions/workflows/ci.yml/badge.svg)](https://github.com/Tarang2004-n/AetherMed/actions/workflows/ci.yml)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.150-009688.svg?logo=fastapi)](https://fastapi.tiangolo.com)
[![Next.js](https://img.shields.io/badge/Next.js-14.2-black.svg?logo=next.js)](https://nextjs.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.13-EE4C2C.svg?logo=pytorch)](https://pytorch.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**AetherMed 4.0** is an enterprise-grade Clinical Decision Support and In-Silico Clinical Trial Optimization platform for **Narrow Therapeutic Index (NTI)** drugs (**Warfarin**, **Vancomycin**, **Digoxin**).

It pairs a high-performance **FastAPI backend** (running Physics-Informed Neural ODEs, Heterogeneous Graph Neural Networks, Offline RL Conservative Q-Learning, and Grounded Clinical RAG) with a modern **Next.js 14 App Router** medical glassmorphism cockpit.

---

## 🏛️ System Architecture

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                                   AETHERMED 4.0                                        │
│               Futuristic Hospital Clinical Cockpit (Next.js 14 + Tailwind)             │
│  [Header: Live Telemetry | PyTorch Device (MPS/CPU) | ChromaDB Chunks | OOD Safety]    │
└───────────────────────────┬────────────────────────────────────────────────────────────┘
                            │ REST / CORS (:8000)
┌───────────────────────────▼────────────────────────────────────────────────────────────┐
│                             UNIFIED FASTAPI BACKEND                                     │
│   GET /api/health  |  GET /api/cohort  |  POST /api/simulate  |  POST /api/trial/simulate│
└─────┬───────────────────┬──────────────────────┬───────────────────────┬───────────────┘
      │                   │                      │                       │
      ▼                   ▼                      ▼                       ▼
┌──────────────┐   ┌───────────────┐      ┌───────────────┐       ┌───────────────┐
│ Physics-ODE  │   │  Hetero GNN   │      │ Offline RL    │       │ Grounded RAG  │
│ + Neural PK  │   │ (6 Nodes /    │      │ (CQL Continuous│      │ (5-Section    │
│ (Multi-Dose, │   │  16 Edges,    │      │  Dosing + OPE │       │  Consult +    │
│  Bayesian    │   │  Adaptive CQR │      │  Evaluation   │       │  ChromaDB     │
│  MAP TDM)    │   │  Conformal)   │      │  Guards)      │       │  Citations)   │
└──────────────┘   └───────────────┘      └───────────────┘       └───────────────┘
```

---

## ✨ Key Capabilities

1. **Deterministic 2021 CKD-EPI Creatinine Equation**:
   - Exact physiological coupling computing $eGFR$ from serum creatinine, age, and gender with biological variability ($\mathcal{N}(0, 3.5)$) bounded to $[5, 140]\text{ mL/min/1.73m}^2$.
   - Pharmacogenomic covariates (`CYP2C9`, `VKORC1`), serum potassium, and albumin.
   - Non-degenerate 1,000-patient virtual cohort (`data/processed/cohort.parquet`).

2. **Literature-Grounded PopPK Drug Library & Superposition Simulation**:
   - Drug profiles for **Warfarin** (hepatic-cleared, target INR $2.0-3.0$), **Vancomycin** ($AUC_{24}$ $400-600\text{ mg}\cdot\text{h/L}$), and **Digoxin** ($0.5-2.0\text{ ng/mL}$).
   - Multi-dose repeated regimen solver ($q8h, q12h, q24h$ across $24-168h$) with exact mass conservation ($\Delta M < 10^{-5}$).
   - **Bayesian TDM (MAP Estimation)**: Personalizes clearance ($\eta_{\text{CL}}$) and volume ($\eta_{V_1}$) given observed blood draw concentrations.

3. **Drug-Aware Conservative Q-Learning (CQL) Dosing Policy**:
   - Maps continuous normalized actions strictly to therapeutic dosing boundaries.
   - Critical organ toxicity dampening if organ risk exceeds $0.80$.
   - Off-Policy Evaluation (OPE) metrics: Doubly Robust (DR), WIS, FQE, and Effective Sample Size (ESS).

4. **Adaptive Conformal Uncertainty (CQR) & Covariance-Aware OOD**:
   - Covariate-adaptive 90% conformal intervals scaling with organ stress and Mahalanobis distance.
   - Mahalanobis distance with per-feature $z$-score attributions and FDA single/daily dose safety guards.

5. **5-Section Literature-Grounded Clinical RAG with Citations**:
   - Ingests FDA prescribing info, DailyMed, and PubMed literature in ChromaDB.
   - Automatic lexical claim verification score ($>95\%$ coverage) and interactive citation cards.

6. **Interactive Digital Twin Cockpit (Next.js 14)**:
   - High-density concentration-time curve (Recharts) with target window envelopes.
   - 6-node, 16-edge heterogeneous graph topology visualizer with dynamic attention weights.
   - In-Silico Population Trial simulator benchmarking Physician Standard Dosing vs. CQL-guided Dosing.

---

## 🚀 Quickstart

### 1. Unified Launcher (Recommended)

```bash
git clone https://github.com/Tarang2004-n/AetherMed.git
cd AetherMed
chmod +x run_platform.sh
./run_platform.sh
```

### 2. Manual Startup

**Backend (FastAPI on Port 8000):**
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

**Frontend (Next.js 14 on Port 3000):**
```bash
cd frontend
npm install
npm run dev
```

### 3. Docker Deployment

```bash
docker compose up --build
```

---

## 🌐 Endpoints

- **Clinical Twin Cockpit UI**: [http://localhost:3000](http://localhost:3000)
- **FastAPI Interactive Swagger Docs**: [http://localhost:8000/docs](http://localhost:8000/docs)
- **FastAPI Telemetry & Health**: [http://localhost:8000/api/health](http://localhost:8000/api/health)
- **Streamlit Dashboard (Fallback)**: `streamlit run src/dashboard/app.py`

---

## 🧪 Testing

Run the full automated test suite:

```bash
pytest tests/ -v
```

All 88 tests pass across unit and integration suites (`test_schema.py`, `test_rag.py`, `test_rl_policy.py`, `test_aethermed4.py`).

---

## 📄 License

MIT License. See [LICENSE](LICENSE) for details.
