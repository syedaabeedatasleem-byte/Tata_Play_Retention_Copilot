# Tata Play Subscriber Retention & Support Copilot

## Overview

This project builds a subscriber retention and customer-support analytics workflow using synthetic Tata Play data.

The project covers:
- Data cleaning and SQLite database creation.
- Churn prediction and cost-sensitive model evaluation.
- Subscriber segmentation and revenue-at-risk estimation.
- Ticket classification, information extraction, policy question answering, and retention briefs using an offline mock LLM.

The target variable for churn prediction is `churned`.

## Reproduce

The project was developed and executed in Google Colab. The following commands set up a local Python environment and generate the source data.

1. Create a virtual environment:

   ```bash
   python -m venv .venv
   ```

2. Activate it on Linux or macOS:

   ```bash
   source .venv/bin/activate
   ```

   On Windows:

   ```bash
   .venv\Scripts\activate
   ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Generate the source data:

   ```bash
   python generate_data.py
   ```

5. Execute the project workflow cells in the Google Colab notebook in this order:
   - Part A: cleaning, database creation, and SQL queries.
   - Part B: feature engineering, churn modelling, and evaluation.
   - Part C: clustering, revenue prediction, and retention prioritisation.
   - Part D: LLM client tests, ticket processing, policy evaluation, and retention briefs.

**Reproducibility note:** The Part A–D notebook workflows have not yet been consolidated into standalone Python scripts. Therefore, the terminal commands above do not independently recreate every output file. The remaining steps require executing the corresponding notebook cells.

## Part A — Data Cleaning and SQL

The raw data was cleaned and saved in `data/clean/`.

| Dataset | Final rows |
|---|---:|
| Subscribers | 2,400 |
| Recharges | 12,985 |
| Plans | 6 |

Cleaning results:
- Removed 15 duplicate subscriber records and 60 duplicate recharge records.
- Rebuilt 364 recharge amount values.
- Standardised city, auto-renewal, and recharge-status values.
- Identified 104 missing ages and 114 missing payment modes.
- Did not fill missing age or payment-mode values during cleaning.

The SQLite database `data/tataplay.db` contains the subscribers, recharges, and plans tables.

SQL analysis included:
- Successful recharge totals by plan.
- Subscribers without successful recharges.
- RANK, DENSE_RANK, and ROW_NUMBER comparisons by city.
- Running successful recharge totals.

Key results:
- Total successful recharge amount: INR 6,457,573.
- Subscribers with no successful recharge: 76.
- Of those 76 subscribers, 68 had zero months of tenure.
- Subscriber TP00010 had five successful recharge records, totalling INR 2,490.

SQL queries are saved in `sql/queries.sql`.

## Part B — Churn Prediction

The churn dataset contains 2,400 subscribers, with 514 churners (21.42%).

The modelling workflow used:
- A stratified train/validation/test split.
- Training-only preprocessing with median and most-frequent imputation.
- Standard scaling for numerical features.
- One-hot encoding for categorical features.
- Logistic Regression and Random Forest models.
- Cross-validation and validation-based threshold selection.

The columns `closure_request_logged` and `next_cycle_recharge_inr` were excluded from the deployable model because they can reveal information from after the churn outcome.

The selected Random Forest model used a probability threshold of 0.30.

### Test results

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Accuracy | 0.752 | 0.800 |
| Precision | 0.457 | 0.525 |
| Recall | 0.835 | 0.718 |
| F1 score | 0.591 | 0.607 |
| Test cost (INR) | 51,000 | 54,900 |

The Random Forest was selected using validation cost, not test performance. Its validation cost was INR 53,100, compared with INR 56,400 for Logistic Regression.

The cost model assigned:
- INR 1,200 to a missed churner.
- INR 300 to an unnecessary retention offer.

The selected model is saved in `outputs/churn_model.joblib`. Test predictions are saved in `outputs/test_scores.csv`.

The Random Forest's most important features included support calls, recharge recency, tenure, and successful recharge count.

## Part C — Segmentation and Revenue Analysis

### Subscriber segmentation

K-Means clustering was tested for K values from 2 to 8. Four clusters were selected to provide useful business segments.

| Segment | Subscribers | Average tenure | Average weekly viewing hours | Average monthly recharge (INR) | Churn rate |
|---|---:|---:|---:|---:|---:|
| Budget_Moderate_Risk | 593 | 23.58 | 7.08 | 301.33 | 22.43% |
| Established_Stable | 543 | 34.16 | 22.24 | 559.73 | 13.44% |
| Premium | 480 | 34.20 | 33.64 | 942.32 | 10.62% |
| At-Risk | 784 | 6.32 | 14.85 | 513.51 | 32.78% |

Business actions:
- At-Risk: prioritise proactive support and suitable retention interventions.
- Premium: focus on service quality and loyalty.
- Established_Stable: maintain engagement.
- Budget_Moderate_Risk: offer relevant, affordable plan options.

The segment assignments are saved in `outputs/segments.csv`.

### Revenue prediction

Linear Regression, Ridge, and Lasso were evaluated for predicting monthly recharge revenue among active subscribers.

| Model | Test R² | MAE | RMSE |
|---|---:|---:|---:|
| Linear Regression | 0.993 | 20.1567 | 24.7015 |
| Ridge | 0.993 | 20.1564 | 24.7010 |
| Lasso | 0.993 | 20.1135 | 24.6488 |

Ridge and Lasso were tuned using cross-validation. Ridge was preferred for coefficient regularisation and stability.

### Retention prioritisation

Revenue at risk was estimated by multiplying predicted next recharge by churn probability.

- Estimated revenue at risk among the top 15 subscribers: INR 8,716.53.
- Actual churners among these 15 subscribers: 12 (80%).

The prioritised subscriber list is saved in `outputs/retention_priority.csv`.

## Part D — LLM Support Copilot

An LLM client was implemented to support an offline mock endpoint and an optional live API configuration.

The client includes:
- HTTP error handling.
- Retry handling for rate limits.
- Response parsing.
- Token-limit warning handling.

The offline mock was used for the project tests. No paid API was required.

### Ticket classification

The ticket classification workflow processed 150 records.

- Readable ticket records: 146.
- Unreadable records: 4.
- Classification accuracy on readable records: 70.55%.

The supported categories are:
- billing
- signal
- plan_change
- cancellation

Output: `outputs/ticket_classification.csv`.

### Ticket information extraction

The extraction workflow processed 150 tickets and saved structured JSONL records.

Output: `outputs/ticket_extractions.jsonl`.

### Policy question answering

Five policy files were loaded into the policy assistant.

The evaluation dataset contained 16 questions. The generated answers were generic rather than policy-specific.

| Evaluation metric | Result |
|---|---:|
| Questions evaluated | 16 |
| Expected facts found | 0 |
| Grounding rate | 0% |

Output: `outputs/rag_eval.csv`.

This result indicates that the current mock assistant did not successfully retrieve and use the expected policy facts.

### Retention briefs

Five prioritised subscribers were processed to generate retention briefs.

- High risk: 3 subscribers.
- Medium risk: 2 subscribers.

Output: `outputs/retention_briefs.jsonl`.

The generated briefs are generic and should not be treated as verified policy-based recommendations.

## Limitations and Next Steps

1. The datasets are synthetic and may not represent actual subscriber behaviour.
2. The offline mock LLM is a reconstructed stand-in because the original supplied `mock_llm.py` was unavailable in the working environment. It should not be represented as the original unchanged file.
3. The reconstructed mock uses simplified keyword-based logic and does not reproduce all intended behaviours of the original mock.
4. Ticket classification accuracy is limited and should be improved with a stronger classifier.
5. Policy question answering achieved 0% expected-fact grounding. A proper retrieval and generation implementation with source-aware evaluation is needed.
6. Retention briefs are generic and require stronger policy grounding before business use.
7. The Part A–D notebook cells should be consolidated into standalone scripts to support complete command-line reproduction.
8. The churn and revenue models were trained on synthetic data and require validation on real-world data before deployment.
9. A live LLM integration should be tested securely using environment variables for API credentials.
