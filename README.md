# Heart Risk Estimator

A small web app that estimates a patient's risk of heart disease from 13 clinical values, then shows simple next steps based on the result. Built with Python, scikit-learn and Flask.

<!-- Add a screenshot: save it as screenshot.png in this folder, then uncomment the next line -->
<!-- ![App screenshot](screenshot.png) -->

## About this project

This started in 2024 as a class group project (team: add names here). The group compared several machine learning models for predicting heart disease and built a first version of the web app. I redesigned and extended the app in 2026.

**My contributions**
- **Bad dataset notebook** (`notebooks/Bad_Dataset.ipynb`): trained and compared five models (logistic regression, Naive Bayes, KNN, decision tree and random forest) on a second, harder dataset of 297 patients, to see how much data quality affects accuracy.
- **Web app**: redesigned the interface as a single page with a risk gauge, a colour-coded risk scale, yes/no toggles, and short recommendations that change with the result. I also corrected how the risk percentage is calculated (see Notes below).

## Results

| Dataset | Best model | Accuracy |
|---|---|---|
| Main dataset (303 patients) | Random Forest | about 90% |
| Harder dataset (297 patients) | Random Forest | about 60% |

The same five algorithms scored far worse on the harder dataset, which shows that the data matters at least as much as the algorithm.

## Run it yourself

```bash
git clone https://github.com/YOUR-USERNAME/heart-disease-prediction.git
cd heart-disease-prediction
pip install -r requirements.txt
python app.py
```

Then open the address it prints, usually `http://127.0.0.1:5000`.

## Folder structure

```
app.py                    Flask app and prediction route
heart_disease_model.py    Trains and saves the random forest model
heart.csv                 Main dataset (303 patients)
templates/index.html      The web page
notebooks/                Exploration and model comparison notebooks
```

## Notes and limitations

- **Small data.** Both datasets have only about 300 patients, and the test sets are tiny (about 60 patients, so one patient is worth about 1.6%). The accuracy figures are rough, not clinical evidence.
- **Label direction.** In `heart.csv`, `target = 1` marks the *healthier* group (younger patients, higher max heart rate, less exercise chest pain, fewer blocked vessels). The app therefore reports risk as `100 minus` the model's probability for class 1.
- **Not medical advice.** This is an educational project. It must not be used to make real medical decisions.

## Tech stack

Python, pandas, NumPy, scikit-learn, Flask, HTML, CSS and JavaScript.