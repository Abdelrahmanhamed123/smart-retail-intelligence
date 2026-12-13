# Smart Retail & Customer Intelligence System
AIE323 Data Mining, Project 1 (UCI Online Retail II).

**Live app:** [_https://smart-retail-intelligence-jhappreeyn95oxuloqnngq7.streamlit.app/_]

## Features
Sales analytics · RFM segmentation (K-Means vs Hierarchical) · Apriori vs FP-Growth · recommender · churn risk · What-If simulator · assistant (English/Arabic)

## Structure
| Path | Content |
|---|---|
| `notebooks/Data_Mining_Project.ipynb` | full workflow and experiments |
| `app.py`, `core.py`, `assistant.py` | web app |
| `artifacts/` | models, rules and results created by the notebook |
| `report/`, `presentation/`, `docs/` | deliverables |
| `tests/` | verifies assistant answers, what-if and app pages |

## Run (Python 3.12)
    pip install -r requirements.txt
    streamlit run app.py

## Reproduce
1. Download the dataset (see `data/README.md`).
2. `pip install -r requirements-dev.txt`
3. Run the notebook top to bottom, then `pytest tests`.

## Deploy (Streamlit Community Cloud)
Push to a public GitHub repo → share.streamlit.io → Create app → main file `app.py` → Advanced settings: Python 3.12.
Optional secrets (enables the language model): `GEMINI_API_KEY = "AIzaSyCN4SZxHCBugD2J678tC_PF3mVtCB__IKI"`

## Team
Mohamed Ayman 23101454 · Omar Abdou 23101430 · Abdelrahman Hamed 23101420 · Mohamed Sedeek 23101463 · Loay Mohamed 23101442 · Mazen Essam 23101447
