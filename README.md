# Loan Approval Prediction

**Can an applicant's details predict whether a loan will be approved?** This project compares five machine learning models on 614 loan applications, and looks closely at what the accuracy scores hide.

Group project, Applied AI Solutions Development, George Brown Polytechnic, 2026.

![Accuracy of five models with and without credit history and loan term. All reach 85.4% with every feature, and 68% to 71% without the two features](images/feature-removal.png)

## Key findings

- **All five models reached 85.4% accuracy on the test set,** against 69.1% for always predicting "approved".
- **Four of the five made exactly the same test predictions as one simple rule:** approve everyone except applicants with a poor credit history. The Decision Tree differed on only two applicants. Credit history is by far the strongest signal in this data.
- **Accuracy hides a weakness.** The models caught only 21 of the 38 denied applications in the test set.
- **Random Forest gave the best balance** in repeated nested cross-validation, with the highest accuracy (0.788) and macro F1 (0.712).
- **Logistic Regression ranked applicants slightly better** (ROC-AUC 0.756, against 0.742 for Random Forest), but at the default cutoff it rarely predicted a denial.

## My role

- **Preprocessing:** worked with a teammate to clean, encode and prepare the data.
- **Random Forest:** implemented the model.
- **Review:** the whole team checked and analyzed each other's work.

## Results

Average over 15 test folds (repeated nested cross-validation), with settings chosen by ROC-AUC:

| Model | ROC-AUC | Macro F1 | F1, denied | Accuracy |
|---|---:|---:|---:|---:|
| Logistic Regression | **0.756** | 0.450 | 0.077 | 0.704 |
| SGD | 0.755 | 0.549 | 0.258 | 0.740 |
| Random Forest | 0.742 | **0.712** | **0.565** | **0.788** |
| SVM | 0.718 | 0.630 | 0.407 | 0.768 |
| Decision Tree | 0.713 | 0.694 | 0.547 | 0.765 |

The ROC-AUC differences between the top three models are smaller than the variation between folds, so they are close to a tie. The larger difference is in F1 for denied applications, where Random Forest is clearly stronger than the two linear models.

## How it works

1. **Prepare:** convert text to numbers, drop the applicant ID, and use a compact set of 12 features without redundant columns.
2. **Prevent data leakage:** fill missing values and scale inside a scikit-learn `Pipeline`, so nothing is learned from the test data.
3. **Compare:** train Logistic Regression, Random Forest, Decision Tree, SGD and SVM against a majority-class baseline.
4. **Tune and select:** use grid search and repeated nested cross-validation instead of relying on one lucky split.
5. **Test features:** remove credit history and loan term, then measure the drop.

![Distributions of applicant income, co-applicant income, loan amount and approval](images/data-distributions.png)

## Repository contents

```
notebooks/
  01_preprocessing.ipynb   Data quality, encoding, imputation options, exploration
  02_models.ipynb          Five models, tuning, nested cross-validation, feature removal
images/                    Charts
requirements.txt           Python packages
```

## Run it

1. Install the packages: `pip install -r requirements.txt`
2. Get the training file from Analytics Vidhya's [Loan Prediction practice problem](https://datahack.analyticsvidhya.com/contest/practice-problem-loan-prediction-iii/) and save it as `notebooks/credit.csv`. The data is not included here.
3. Open the `notebooks` folder in Jupyter and run the notebooks in order. The nested cross-validation takes several minutes.

## Limitations

- The dataset is small (614 applications), and the test set has only 123.
- It records past decisions, so a model can learn any bias in them. The features include gender and marital status, which should not be used in a real lending decision without a fairness and legal review.
- The findings show what helps prediction in this dataset, not what causes a loan to be approved.

## Use of AI tools

I used AI tools to help resolve errors and work through problems in the code, and to prepare this documentation. I reviewed the results and take responsibility for my contributions.
