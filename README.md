# Tata Play Subscriber Retention & Support Copilot

## Overview

This project uses data analysis, machine learning and language-model tools to study subscriber churn and support activity in a Direct-to-Home (DTH) service scenario. It includes data cleaning and SQL analysis, churn prediction, subscriber segmentation, spend estimation, support-ticket processing and policy-based retention briefs.

The project uses synthetic data created for academic work. It does not use Tata Play production data and is not a live Tata Play service.

### Project information

| Item | Details |
|---|---|
| Project type | University project |
| Academic year | 2026–2027 |
| Project area | Data analysis, machine learning, NLP and retrieval-augmented generation (RAG) |
| Subject / course | [Enter the official subject or course name] |
| Faculty guide | [Enter the guide's name] |
| Team members | [Enter the names of all contributors] |

### Objectives

1. Check and clean subscriber and recharge data, then store the cleaned data in SQLite.
2. Build a churn prediction model using information available by the observation cutoff.
3. Group subscribers by usage and spending patterns and estimate spend.
4. Classify support tickets and extract their key fields into validated records.
5. Retrieve relevant policy information and use it to prepare retention briefs.

### Main features

- Raw data checks, data cleaning and SQL queries.
- Six-month recharge features and leakage checks for churn prediction.
- Model comparison, cross-validation and cost-based threshold selection.
- K-means subscriber segmentation.
- Ridge and Lasso regression for spend estimation.
- Revenue-at-risk ranking for test subscribers.
- Support-ticket classification and structured extraction using Pydantic.
- Policy retrieval using sentence embeddings and ChromaDB.
- Retention briefs based on subscriber features, model scores and retrieved policy information.

### Dataset

All input data is synthetic and generated for this project. The raw files are created by `generate_data.py` using a fixed random seed (`42`).

| File | Raw records | Purpose |
|---|---:|---|
| `subscribers.csv` | 2,415 | Subscriber details, viewing activity, support calls and the April 2026 churn label |
| `recharges.csv` | 13,055 | Recharge history from October 2025 to March 2026 |
| `plans.csv` | 6 | DTH plan information |
| `tickets.csv` | 150 | Sample customer support tickets |
| `few_shot_examples.csv` | 13 | Labelled examples for few-shot ticket classification |
| `policy_eval.csv` | 16 | Questions used to evaluate policy retrieval |
| `data/policies/*.txt` | 5 files | Sample cancellation, plan-change, recharge/refund, retention and technical-support policies |

After cleaning, the subscriber table contains **2,400** rows and the recharge table contains **12,985** rows. The cleaned subscriber, recharge and plan tables are loaded into `data/tataplay.db`.

### Technologies used

- **Language:** Python 3.12
- **Data handling:** Pandas, NumPy
- **Machine learning:** scikit-learn
- **Database:** SQLite
- **Model storage:** Joblib
- **Ticket processing:** LangChain prompt and output-parser components, Pydantic
- **Policy retrieval:** ChromaDB and Sentence Transformers (`all-MiniLM-L6-v2`)
- **LLM testing:** `mock_llm.py` for offline demonstrations; optional API mode through `llm_client.py`

### Project structure

```text
Tata-Play-Copilot/
├── data/
│   ├── raw/              # Synthetic input CSV files
│   ├── clean/            # Cleaned CSV files
│   ├── policies/         # Sample policy documents
│   └── tataplay.db       # SQLite database
├── outputs/              # CSV, JSONL, model and metadata outputs
├── reports/              # Text reports for each project task
├── sql/
│   └── queries.sql       # Analytical SQL queries
├── audit_raw_data.py
├── clean_subscribers.py
├── clean_recharges.py
├── run_sql_queries.py
├── build_churn_table.py
├── train_evaluate_tune.py
├── threshold_cost_analysis.py
├── segment_and_spend_analysis.py
├── build_retention_priority.py
├── features.py
├── llm_client.py
├── mock_llm.py
├── demo_llm_client.py
├── ticket_classifier.py
├── ticket_extractor.py
├── policy_assistant.py
├── copilot.py
├── generate_data.py
├── verify_part_c.py
├── final_project_audit.py
├── requirements.txt
└── README.md
```

## Reproduce

The project was developed for **Python 3.12**. The commands below use Windows PowerShell.

1. Clone the repository and open its folder:

   ```powershell
   git clone <repository-url>
   cd Tata-Play-Copilot
   ```

2. Create and activate a virtual environment:

   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. Install the dependencies:

   ```powershell
   python -m pip install -r requirements.txt
   ```

On Linux or macOS, create the environment with `python3.12 -m venv .venv` and activate it with `source .venv/bin/activate`.

**First-run note:** `policy_assistant.py` and `copilot.py` use the `all-MiniLM-L6-v2` sentence-transformer model. It is downloaded the first time it is needed, unless it is already available in the local cache. An internet connection may be needed for the first run.

Run the scripts from the project root, with the virtual environment activated. Follow this order so that each part has the files it needs.

```powershell
# Part A — Data preparation
# Run this only when you need to recreate the synthetic raw data:
# python generate_data.py
python audit_raw_data.py
python clean_subscribers.py
python clean_recharges.py
python run_sql_queries.py

# Part B — Churn prediction
python build_churn_table.py
python train_evaluate_tune.py
python threshold_cost_analysis.py

# Part C — Segmentation, spend estimation and revenue at risk
python segment_and_spend_analysis.py
python build_retention_priority.py

# Part D — LLM client, tickets, policy retrieval and retention copilot
python demo_llm_client.py
python ticket_classifier.py
python ticket_extractor.py
python policy_assistant.py
python copilot.py
```

The default LLM demonstration uses `mock_llm.py`, so the project can be tested without a paid API key. The optional live mode uses the environment variables `LLM_MODE=live`, `LLM_API_KEY` and `LLM_API_URL`. Do not place API keys directly in source files or commit them to the repository.

Additional checks can be run after the pipeline:

```powershell
python verify_part_c.py
python final_project_audit.py
```

## Part A

### Data preparation and SQL analysis

The raw subscriber and recharge files are checked before cleaning. Exact duplicate rows are removed, city and status values are standardised, invalid ages are treated as missing, and recharge amounts that cannot be parsed are rebuilt using the subscriber's monthly recharge amount. Missing subscriber values are left for the modelling pipeline to handle later; they are not filled using the full dataset before the train/test split.

| Check | Result |
|---|---:|
| Subscriber records | 2,415 raw → 2,400 cleaned |
| Recharge records | 13,055 raw → 12,985 cleaned |
| Duplicate subscriber rows removed | 15 |
| Duplicate recharge rows removed | 60 |
| Recharge rows with unknown subscriber IDs removed | 10 |
| Plans loaded | 6 |

The cleaned subscriber, recharge and plan tables are loaded into `data/tataplay.db`. The SQL queries cover revenue by plan, subscribers without a successful recharge, city-level spend ranking and running recharge totals. The database integrity check completed successfully.

## Part B

### Churn prediction

The target column is `churned`: `1` means the subscriber cancelled in April 2026 and `0` means the subscriber stayed. The dataset contains **514 churned** and **1,886 retained** subscribers out of 2,400.

The modelling table uses 16 approved predictors. Two fields, `closure_request_logged` and `next_cycle_recharge_inr`, are excluded because they reveal information that would not be available by the 31 March 2026 cutoff.

The data is split using stratified sampling:

| Split | Rows | Use |
|---|---:|---|
| Training | 1,440 | Fit preprocessing and models |
| Validation | 480 | Compare models and select the threshold |
| Test | 480 | Final evaluation |

The tuned Random Forest was selected using the business-cost calculation `FN × 1200 + FP × 300`. The selected threshold was **0.30**.

| Test threshold | Accuracy | Precision | Recall | Churn F1 | Business cost |
|---|---:|---:|---:|---:|---:|
| 0.30 (selected) | 80.00% | 52.48% | 71.84% | 60.66% | INR 54,900 |
| 0.50 | 83.75% | 72.73% | 38.83% | 50.63% | INR 80,100 |

The 0.30 threshold gives higher churn recall and reduces the test-set business cost by **INR 25,200** compared with the default 0.50 threshold. Logistic Regression had a higher mean cross-validation F1 than the tuned Random Forest, but the final threshold decision was based on the stated business-cost calculation rather than F1 alone.

## Part C

### Segmentation, spend estimation and revenue at risk

K-means was tested with values of K from 2 to 8. **K = 4** was selected based on the inertia elbow and the usefulness of the resulting groups for retention analysis. The churn label was not used as an input to clustering.

| Segment | Subscribers | Churn rate |
|---|---:|---:|
| Premium | 480 | 10.62% |
| Loyal Mid-Tier | 543 | 13.44% |
| At-Risk | 784 | 32.78% |
| Low-Engagement Budget | 593 | 22.43% |

Viewing metrics were strongly correlated, so Linear Regression, Ridge and Lasso were compared for spend estimation among retained subscribers. The Lasso model achieved a test **R² of 0.9930** and **RMSE of 24.6488**. The Ridge model was also used in a coefficient-stability experiment to examine the effect of regularisation.

The revenue-at-risk calculation for the 480 Part B test subscribers produced a total of **INR 63,005.20**. The top 15 subscribers accounted for **INR 8,716.53**. Twelve of those 15 subscribers were known to have churned in April 2026.

This top-15 list is an illustration using a held-out test set whose April 2026 outcomes are already known. It should not be treated as a forward-looking retention evaluation.

## Part D

### Support and retention copilot

**LLM client:** The client supports response parsing, usage metadata, token-limit warnings and retries for HTTP 429 responses. The offline demonstration also checks handling of missing authorisation, invalid URLs and multi-turn conversations.

**Ticket classification:** Three prompt strategies were compared on the 146 readable tickets. The few-shot prompt classified **142 of 146 tickets correctly (97.26%)**. Four unreadable tickets were excluded from this comparison.

**Structured extraction:** Pydantic validates the extracted ticket fields. Of the 150 tickets, 118 were valid on the first attempt, 28 became valid after a retry, and 4 were sent for manual review because the ticket text was unreadable.

**Policy retrieval:** Five policy documents are split into chunks of 400 characters with an overlap of 60 characters. Semantic retrieval achieved Top-1 and Top-3 file accuracy of **12/12** on the answerable evaluation questions, compared with **9/12** for the keyword baseline. The assistant also abstained on all 4 unanswerable questions in the evaluation set.

**Retention copilot:** The copilot scores the 15 priority subscribers, retrieves relevant policy text and validates the resulting `RetentionBrief` records. All 15 briefs passed the validation checks. The saved churn model is loaded for scoring and is not retrained by the copilot.

## Limitations and Next Steps

### Limitations

1. The data and policy documents are synthetic and do not represent actual Tata Play subscribers or internal policies.
2. The churn model uses one six-month observation window and predicts April 2026 churn. It has not been tested across multiple future months.
3. The default LLM demonstrations use a deterministic mock rather than a live language model.
4. The revenue-at-risk priority list is based on a test set with known outcomes, so it is illustrative rather than a real-time prediction.
5. The RAG evaluation uses five short policy documents and a small set of 16 questions. Its similarity threshold may be sensitive to changes in wording or documents.
6. The retention rules are examples and are not connected to a live CRM or customer-offer history.

### Next steps

- Test the churn and spend models across multiple rolling time periods.
- Evaluate the ticket and policy components against a live LLM endpoint and record latency, token use and validation rates.
- Expand the policy collection and evaluation questions.
- Add CRM eligibility checks, including checks for previous retention offers, before using recommendations in a live setting.
- Test the retention workflow with authorised, real-world data before considering any operational use.
