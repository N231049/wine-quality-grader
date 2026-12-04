# Wine Quality Chemistry Explorer & Grader

A full-stack project for exploring the UCI Wine Quality data and comparing two supervised regression models: Random Forest and Decision Tree. The frontend is plain HTML/CSS/JavaScript; Flask provides the API and trains/saves reusable model artifacts. The backend uses Python csv and NumPy for data handling; it does not require pandas.

## Included files

- frontend/index.html, frontend/style.css, frontend/app.js — dashboard UI, interactive scatterplot, wine table, model selection, prediction form, and API calls.
- backend/app.py — Flask server, UCI CSV loading, data endpoints, and prediction endpoint.
- backend/models/random_forest_model.py — Random Forest configuration.
- backend/models/decision_tree_model.py — Decision Tree configuration.
- backend/models/model_factory.py — preprocessing, model training/evaluation, and joblib artifact saving.
- backend/train_models.py — standalone training command.
- backend/model_artifacts/ — trained .joblib files are generated here on first backend start or by the training command.

## Run on Windows

Install Python 3.10 or newer. Open PowerShell in the backend folder and run:

    py -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe app.py

Then open http://127.0.0.1:5000. On first launch, the backend downloads the red and white CSVs from UCI into backend/data/, trains both models, evaluates them, and saves random_forest.joblib and decision_tree.joblib. The ZIP includes all source code and dependencies, but not the generated binary model artifacts; the app creates them automatically.

If the backend machine cannot access the internet, download the two CSV files from the UCI dataset page and place them in backend/data/ with these exact names: winequality-red.csv and winequality-white.csv.

## Models and evaluation

The target is the sensory quality score. Chemistry inputs are standardized and wine color is one-hot encoded. Both estimators use the same reproducible, stratified 80/20 train/test split. The page compares MAE, RMSE, and R² on the held-out test rows. The Random Forest is the default grader; use the model selector to switch to Decision Tree. Display grade bands (High/Good/Typical/Low) summarize the predicted numeric score and are not original UCI classes.

## API

- GET /api/health — server, dataset, and available model status.
- GET /api/data — records with each model estimate, dataset summary, and comparison metrics.
- POST /api/predict — submit color, model, and all 11 chemistry fields.

backend/train_models.py can also be run after activating the environment to rebuild the model artifacts.

## Dataset citation

Cortez, P., Cerdeira, A., Almeida, F., Matos, T., & Reis, J. (2009). Wine Quality [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C56S3T. Licensed CC BY 4.0.