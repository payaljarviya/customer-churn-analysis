# Telco Customer Churn Analysis

**IBM Watson Dataset** · EDA + Logistic Regression + Random Forest · Python

---

I did this project to get comfortable with the full analyst workflow — from messy raw data through to a model I could actually hand to a business team with a straight face. Churn analysis felt like the right problem because the business question is obvious (who's leaving and why?) but the data always has interesting wrinkles.

The dataset is IBM's Telco churn dataset: 7,043 customers, 21 features, binary churn label. Freely available on Kaggle.

---

## What's in the notebook

The analysis runs in three parts:

**Part 1 — EDA.** Before touching any model, I wanted to understand the shape of the problem. Who actually churns? When? What do they have in common? Most of the useful findings came from this phase.

**Part 2 — Logistic regression.** A first pass, interpretable enough that you can explain a prediction to a non-technical stakeholder, which matters in practice. AUC came out at **0.8398** without any hyperparameter tuning.

**Part 3 — Random Forest.** A check on whether the linear model was leaving anything on the table. On the same split and seed, a depth-constrained forest reaches **0.8449**. A real but small win, and the two models agree on which features matter.

---

## The findings that actually stood out

**The contract type gap is enormous.**

| Contract | Churn Rate | Avg Tenure |
|---|---|---|
| Month-to-month | **42.7%** | 18 months |
| One year | 11.3% | 42 months |
| Two year | **2.8%** | 57 months |

That's not a marginal difference — month-to-month customers churn at 15x the rate of two-year customers. Getting someone to commit to an annual plan is probably the single highest-leverage retention move available.

**The first 6 months are make-or-break.**

47% of eventual churners leave within the first 6 months. By the time a customer hits 3 years, churn rate drops below 5%. Whatever retention effort you're going to make, front-load it heavily.

**Fiber optic customers churn at 42% — same as month-to-month.**

This one surprised me. Faster internet should mean happier customers. But fiber customers also pay significantly more per month (~$20 more on average than DSL), and my read is that the price-to-value perception is off somewhere. A targeted NPS survey for this segment would tell you more than any model could.

**Add-on services roughly halve churn rate.**

Across online security, tech support, device protection, and online backup — customers *without* these add-ons churn at roughly twice the rate of customers who have them. I don't think the services themselves are the cause. I think customers who set up multiple services have made a real commitment. The act of buying them is the signal, not the feature itself.

---

## Model results

Logistic regression with balanced class weights (the dataset is 74/26 split, so without balancing the model just predicts "retained" for everyone and looks misleadingly accurate).
```
              precision    recall    f1
Retained          0.91      0.72    0.80
Churned           0.51      0.80    0.62

ROC-AUC: 0.84
```

Recall of 0.80 on churners means the model catches 4 in 5 actual churners — which is what matters if you're using this to prioritize a retention team's outreach list.

**Random Forest comparison.** 300 trees, balanced class weights, `max_depth=8`, `min_samples_leaf=20`, fitted on the identical train/test split (`random_state=42`, stratified):

| | Logistic Regression | Random Forest |
|---|---|---|
| ROC-AUC (test) | 0.8398 | **0.8449** |
| ROC-AUC (5-fold CV) | 0.8439 ± 0.0146 | **0.8469 ± 0.0125** |
| Recall, churn | 0.80 | 0.80 |
| Precision, churn | 0.51 | 0.52 |
| High-risk tier capture | 266 / 374 (71.1%) | 260 / 374 (69.5%) |

Three things worth saying plainly about that table. The forest wins by 0.005 AUC, which is small enough that I would not claim it as a meaningful improvement. Left unconstrained, the forest is actually *worse* (0.8228) because it memorizes the training set, so the constraints are doing the work, not the algorithm. And the forest's high-risk tier catches fewer churners than the logistic model's, because it is a smaller tier.

My read: ship the logistic model. A 0.005 gain does not pay for losing the ability to tell a retention team why a specific customer was flagged. The forest earns its place as a check that confirms there is no large non-linear structure the simpler model is missing.

**Top features by coefficient magnitude:**
1. Tenure (↓ churn risk — strongest predictor)
2. Monthly charges (↑ churn risk)
3. Contract type (↓ churn risk)
4. Total charges (↑ churn risk)
5. Online security (↓ churn risk)

**Revenue impact scenario** (from the notebook):
- Average revenue lost per churner: ~$1,269
- High-risk tier (top 20% by predicted probability) catches 71% of actual churners (266 of 374)
- *If* a retention campaign saved 20% of that high-risk tier, that is ≈ $67,000 in the test set

The $67,000 is a scenario built on an assumed save rate, not realised revenue. No campaign was run. The 20% save rate is a planning assumption and the figure moves proportionally with it.

Note that the tier capture (71%, or 266 of 374) and the classifier recall (0.80) are different numbers answering different questions. The first is a targeting statement about the top 20% by predicted probability. The second is a property of the classification threshold.

---

## What I'd do next

The Random Forest answered my first question, which was whether the linear assumption was costing me much. It isn't. That makes gradient boosting (XGBoost or LightGBM) less interesting than I expected, though still worth trying, since boosting and bagging fail differently.

What I would actually reach for next is SHAP values, to explain individual predictions rather than average feature importance. Mean decrease in impurity, which is what the forest's importances use, is biased toward high-cardinality features and tells you nothing about direction. Permutation importance would be a cheaper first fix.

I'd also want to build segment-level models — fiber vs. DSL customers probably have very different churn dynamics and a single model averaging over both might be missing something.

---

## Files
```
├── Telco_Customer_Churn_Analysis.ipynb   # Full analysis with outputs
├── WA_Fn-UseC_-Telco-Customer-Churn.csv  # Source data (IBM Watson / Kaggle)
├── model_comparison.png                  # ROC curves and RF feature importances
└── README.md
```

**Dataset source:** [IBM Telco Customer Churn — Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

**Tools:** Python · Pandas · Matplotlib · Seaborn · Scikit-learn

---

*Part of my analytics portfolio — [github.com/payaljarviya](https://github.com/payaljarviya)*
