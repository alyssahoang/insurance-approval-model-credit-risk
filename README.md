# Insurance Claims – Which policies are most likely to claim?

> [!IMPORTANT]
> **Start with one agent and its products before building a model.**
> - **One of 16 agents** sells 13% of policies and brings 59% of claims.
> - **Sorting policies by product** finds 67% of claims in the first 20% of policies. The best model finds 70%.
> - **Correction:** earlier versions reported a score of 0.83. On policies the model has not seen, it is 0.82 in my test and 0.80 in the report's test.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/claims-found-dark.svg">
  <img alt="Share of claims found by reviewing 20% of policies: random 20%, claim rate of the product 67%, logistic regression 70%, gradient boosting 70%." src="assets/claims-found-light.svg">
</picture>

**[Evaluation](evaluate.py)** · [Training script](train_model.py) · [Results](outputs/evaluation.csv) · [Original notebook](model/final_model_classification.ipynb)

## Goal

A travel insurer can review only some of its policies. **Which policies should it review first, and is a model worth building?**

## Context

- **Data:** 56,993 travel insurance policies from a machine learning course, with 13 fields on agent, product, destination, trip, customer and revenue.
- **Claims:** 834 policies (1.5%) are marked 1 in `claim_status`.
- **Meaning of the target:** the course called it "claim approved". I read it as "this policy had a claim", because the fields describe the sale of a policy. The data does not say which is correct.

| Term | What it means here |
|---|---|
| **Claim rate** | Share of policies with a claim |
| **Claims found** | Of all claims, the share inside the 20% of policies reviewed |
| **AUC** | Chance that a policy with a claim gets a higher score than one without. 0.5 is guessing, 1.0 is perfect |
| **Resampling (SMOTE)** | Adding artificial claims to the training data, because real ones are rare |
| **Weight of Evidence** | Replacing a category or a range with a number that reflects its claim rate |

## Skills

- **Risk analysis:** finding where claims concentrate
- **Machine learning:** testing a model against a simple rule
- **Evaluation:** keeping information about the answer out of the training step
- **Critical review:** checking my own earlier report

## Tech Stack

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)

## Results

### Where claims concentrate

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/agent-dark.svg">
  <img alt="Agent agt_0005 sells 13% of policies and brings 59% of claims." src="assets/agent-light.svg">
</picture>

- **Agent agt_0005** has a claim rate of 6.6%, against 0.7% for all other agents together.
- **It sells only five products,** and all five have high claim rates (5–11%).
- **Policies for Singapore** are 21% of policies and 61% of claims.

### What a model adds

| Method | AUC | Claims found in 20% of policies | Claim rate in that 20% |
|---|---|---|---|
| At random | 0.50 | 20% | 1.5% |
| **Claim rate of the product (no model)** | 0.80 | **67%** | 4.9% |
| Logistic regression | 0.82 | 70% | 5.1% |
| Elastic Net with resampling (first version) | 0.82 | 70% | 5.1% |
| Gradient boosting | 0.82 | 70% | 5.1% |

Logistic regression finds about 2 to 3 more claims in every 100 than the product rule (95% range: 0 to 4). Even in the best 20%, about 95 of 100 policies have no claim.

### What the cost rule says

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/cost-rule-dark.svg">
  <img alt="Total cost under the report's cost rule: threshold 0.50 costs 454K, 0.58 costs 400K, 0.93 costs 256K, and flagging nobody costs 237K." src="assets/cost-rule-light.svg">
</picture>

## Recommendation

| Area | Recommended action | Business reason | Next step |
|---|---|---|---|
| **Agent agt_0005** | Review its price, cover and sales process first | It brings 59% of claims from 13% of policies | Compare claims with revenue, once claim amounts are known |
| **Its five products** | Check whether the price covers the claims | Their claim rate is 5–11%, against 1.5% on average | Ask for claim amounts by product |
| **Review list** | Use the product rule now | It finds 67% of claims and needs no model | Move to logistic regression if 2 to 3 more claims in 100 justify the upkeep |
| **Automatic decisions** | Do not approve or refuse with this score | About 95 of 100 flagged policies have no claim | Use it only to choose what a person reviews |

---

## Approach

```mermaid
flowchart LR
    A["<b>56,993</b> policies<br/><b>834</b> claims"] --> B["Claim rate by<br/>agent, product,<br/>destination"]
    A --> C["Split into 5 parts"]
    C --> D["Learn on 4:<br/>rule and models"]
    D --> E["Score the 5th"]
    E --> F["Claims found in<br/><b>20%</b> of policies"]
```

### 1. Business understanding

**Goal:** give the insurer an order in which to review policies, and tell it whether a model is worth the effort.

- Claims are rare, so accuracy misleads: predicting "no claim" for everyone is 98.5% accurate.
- A reviewer has limited time, so I count the claims found in the first 20% of policies.

### 2. Data understanding

- Found no blanks and no duplicated policies.
- Found that `agent_id` and `entity_a` carry the same information under two codes.
- Found 600 policies with negative revenue and 1,309 trips longer than a year. I kept both.

### 3. Data preparation

- Replaced categories and ranges with their Weight of Evidence.
- Removed three fields, as in the first version (`channel`, `support_interactions`, `person_age`).
- Repeated every step that uses the claim result inside each training part.

### 4. Modelling

- Compared a product rule, logistic regression, Elastic Net with resampling, and gradient boosting.
- Split the policies into five parts, three times, and scored each policy with a model that had not seen it.

### 5. Evaluation

- **Is the published 0.83 real? Partly.** The bins were built on all policies, including the tested ones. Built on training policies only, the same model scores 0.82. The report's own separate test gave 0.80.
- **Does the model beat a simple rule? Slightly.** It finds 70% of claims, against 67%.
- **Does resampling help? No.** The score is the same, but the average predicted chance of a claim becomes 34%, when the real rate is 1.5%.
- **Are the predicted chances usable? Yes, without resampling.** In the riskiest tenth, logistic regression predicts 7.9%, and 7.5% really claim.
- **Does the cost rule support the chosen threshold? No.** In my test, flagging nobody costs 237K. The report's two thresholds cost 256K and 400K.

### 6. Key decisions and trade-offs

| Stage | Decision | Why | Trade-off |
|---|---|---|---|
| Business understanding | **Judge by claims found in 20% of policies** | It matches a reviewer's limited time | The result changes with another share |
| Data preparation | **Learn the bins inside each training part** | Otherwise the test already contains the answer | Slower |
| Modelling | **Compare with a rule that needs no model** | It shows what the model really adds | The model looks less impressive |
| Modelling | **Drop resampling** | It distorts the predicted chance and finds no more claims | A cutoff of 0.50 no longer works |
| Evaluation | **Report the cost rule, but do not use it** | Its weights (3 and 0.5) are assumptions, and revenue is not the size of a claim | No money figure |

### 7. What changed my mind

- **I said the threshold lowered cost.** The report's own table shows the opposite: cost rises from 37.7K at a threshold of 0.93 to 59.8K at 0.58. I also wrote that the cost-based threshold was about 0.58, and it was 0.93.
- **I trusted the validation score.** The bins had used the tested policies, so the scores were too high for every model.
- **I started with the model.** The claim rate by agent, a five-line query, was the most useful finding.

### 8. Limitations

> [!WARNING]
> **The meaning of the target is uncertain,** and claim amounts are not in the data. The results show where claims are frequent, not where they are expensive.

- **The course report is not published here.** The figures quoted from it cannot be checked in this repo.
- **The test file has no answers,** so all results come from splits of the training file.
- **The data has no dates.** I cannot test whether the pattern lasts.
- **Agent, product and destination overlap.** The data cannot show which of them causes claims.
- **Gender is one of the fields.** EU rules do not allow insurers to price by gender, so a real model must leave it out of pricing.
- **The saved threshold (0.5146)** belongs to another model in the report. Do not use it.

## Run it

<details>
<summary>Show the commands</summary>

```bash
# Python 3.11
pip install -r requirements.txt
python evaluate.py       # results used in this README
python make_charts.py
python train_model.py    # first version of the model
```

</details>

## Structure

<details>
<summary>Show the folders</summary>

```text
insurance-approval-model-credit-risk/
├── evaluate.py                # corrected evaluation
├── make_charts.py
├── train_model.py             # first version of the model
├── data/
├── outputs/                   # results used in this README
├── assets/                    # charts
├── model/                     # first notebook, kept for reference
└── configuration/             # first model and its settings
```

</details>

Two-person course project for *Machine Learning 1*. The corrected evaluation was added later.
