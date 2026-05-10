# ReadMe- AI Skill Demand and the Wage Premium

Replication code for:

> Yu-Lung Chen (2026). "AI Skill Demand and the Wage Premium: Evidence from
> Online Job Postings." M.A. Thesis, New York University.

## Files

- `ai_premium.py` — full replication pipeline. Reproduces every table in the
  paper, from raw LinkUp postings and ACS microdata through the final
  regression results.
- `data/` — placeholder for raw inputs (not committed; see "Data" below).
- `results/tables/` — CSV outputs of all paper tables.
- `archive/` — earlier versions of the analysis code, kept for transparency.

## Data

The paper combines four data sources, none of which can be redistributed.
Place each under `data/raw/`:

| Source | Provider | Access |
|---|---|---|
| LinkUp job postings, 2020-2025 | Dewey Data | Institutional license |
| ACS microdata, 2021-2024 | IPUMS USA | Free with account |
| O*NET 30.1 (Skills, Abilities, Work Activities) | O*NET Resource Center | Free |
| AIOE benchmark | Felten, Raj, and Seamans (2021) replication | Free |

The expected directory layout under `data/raw/` is documented in the comments
at the top of `ai_premium.py` (Section 1).

## How to run

```bash
pip install -r requirements.txt
python ai_premium.py
```

The full pipeline writes intermediate parquet files under `data/interim/` and
`data/processed/`, and final tables under `results/tables/`. Total runtime is
approximately 8-12 hours, dominated by the sentence-level cosine computation
in Section 4c.

To re-run a single section (e.g. just the regressions), import the relevant
function from a Python session:

```python
from ai_premium import run_main_wage_premium
run_main_wage_premium()
```

## Paper-to-code mapping

| Paper | Code section in `ai_premium.py` |
|---|---|
| §2.1 Job postings | Section 2 |
| §2.2 ACS sample | Section 7 |
| §2.3 O*NET task indices | Section 7 (`build_onet_task_indices`) |
| §3.1 Keyword rate | Section 4a |
| §3.2 TF-IDF cosine v3 | Section 4b |
| §3.3 Sentence-level max | Section 4c |
| §3.4 / Tables 1, 2 | Section 5 |
| §4.1 / Table 3 | Section 8 |
| §5.1 / Table 4 | Section 9a |
| §5.2 / Tables 5-7 | Section 9b |
| §5.3 / Table 8 | Section 9c |
| §5.4 / Table 9 | Section 9d |
| §5.5 / Table 10 | Section 9e |
| Appendix D / Table 12 | Section 10a |
| Appendix E / Table 13 | Section 10b |
| Appendix F / Table 14 | Section 10c |
| Appendix G / Tables 15-20 | Section 10d |

## Author

Yu-Lung Chen, M.A. in Economics, New York University.