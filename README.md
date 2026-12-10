# Loan Default Prediction

<!-- Uncomment and paste your Streamlit URL once deployed:
**[Live demo](https://YOUR-APP-NAME.streamlit.app)** — check a loan, see how the model performs, and read about the data leak I found.
-->

## About the Project
This project predicts whether a loan is likely to default using machine learning, and wraps the final model in a small Streamlit app.

I worked on the dataset by first checking the data, finding missing values and duplicates, and understanding the target variable. After that, I cleaned the data, handled missing values, encoded categorical columns, and prepared the data for machine learning.

## Dataset
The dataset contains information about loans, borrowers, credit scores, income, loan amount, property value, LTV, and other loan-related features.

The target variable is `Status`:
- `0` = Loan not defaulted
- `1` = Loan defaulted

**Source:** [Loan Default Dataset on Kaggle](https://www.kaggle.com/datasets/yasserh/loan-default-dataset)

The raw CSV isn't included in this repo (see `.gitignore`) — download it from the link above and place it as `data/Loan_Default.csv` if you want to re-run the notebook or retrain the model from scratch.

## Project Steps
- Loaded and checked the dataset
- Checked duplicates and missing values
- Analyzed the target variable
- Validated the LTV formula and checked LTV outliers
- Checked how missing values relate to the target
- Encoded categorical variables (binary + one-hot)
- Engineered new features (loan-to-income, property-to-income, property-to-loan ratios)
- Identified and removed data leakage (see below)
- Split the data into training and testing sets
- Trained 5 classification models and compared them
- Tuned the best model's hyperparameters
- Evaluated the final model using classification metrics
- Used feature importance / SHAP to understand important features

## Data Leakage
**First leak.** `rate_of_interest`, `Interest_rate_spread` and `Upfront_charges` were missing almost exclusively for defaulted loans. A model trained on them can "cheat" by learning the missingness, so I dropped the columns entirely. Accuracy fell from a suspicious 99.99% to about 89%.

**Second leak, found later.** The same pattern is still there in the application fields. `property_value` (and `LTV`, which is blank for the same loans) is missing for 15,098 loans, and 99.99% of them defaulted. In the original notebook the two missing-value flags for these columns held about two thirds of the model's feature importance, so the ~89% score was still inflated. `dtir1` (debt-to-income) is missing for 24,121 loans that default 67.6% of the time against 16.3% when it is recorded. Filling blanks with the median makes it worse, because every blank loan lands on one exact value that a tree model can pick out.

**Fix used by the app.** `train_model.py` trains only on loans where every application field is recorded, so no blank is ever filled in. The app's *The data leak* page shows the numbers side by side.

## Models Used
- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting
- K-Nearest Neighbors

## Evaluation
Models are compared on accuracy, precision, recall, F1 and ROC-AUC. About one loan in four defaults in the raw data, so accuracy alone says little and recall on the default class is the number to watch. The best model by ROC-AUC is the one deployed; Gradient Boosting uses the settings found by `RandomizedSearchCV` in the notebook.

Current scores are on the app's *How it performs* page and come from `train_model.py`.

<!-- Paste the results table printed at the end of train_model.py here -->

## Feature Selection Note
I also tried LASSO (L1-regularized Logistic Regression) as a feature selection method, but used it only as a diagnostic, not to filter which features the other models could see. LASSO can only detect straight-line relationships between a feature and the target, so it isn't a fair judge of what a Random Forest or Gradient Boosting model can actually use. Each model instead does its own feature selection implicitly (tree models through their own splits, shown via feature importance and SHAP).

## Run it yourself
```bash
pip install -r requirements.txt

# Run the Streamlit app directly (uses the saved model in models/):
streamlit run app.py

# Optional — to retrain from scratch, put Loan_Default.csv at data/Loan_Default.csv and run:
python train_model.py        # takes a few minutes; writes models/model.joblib and models/report.json

# Optional — to run the exploration notebook:
pip install -r requirements-notebook.txt