# Wine Quality Chemistry Explorer & Grader

A full-stack project for exploring the UCI Wine Quality data and comparing two supervised regression models: Random Forest and Decision Tree. The frontend is plain HTML/CSS/JavaScript; Flask provides the API and trains/saves reusable model artifacts. The backend uses Python csv and NumPy for data handling; it does not require pandas.

## Included files

- frontend/index.html, frontend/style.css, frontend/app.js — focused chemistry input form, color/model selectors, quality result, and API calls.
- backend/app.py — Flask server, UCI CSV loading, data endpoints, and prediction endpoint.
- backend/models/random_forest_model.py — Random Forest configuration.
- backend/models/decision_tree_model.py — Decision Tree configuration.
- backend/models/model_factory.py — preprocessing, model training/evaluation, and joblib artifact saving.
- backend/train_models.py — standalone training command.
- backend/data/winequality-red.csv and winequality-white.csv — bundled UCI datasets used for training and exploration.
- backend/model_artifacts/README.md — explains where generated model files are saved. Model .joblib files are generated during deployment build or first local use and are ignored by Git.
- .gitignore — excludes virtual environments, Python caches, and generated model artifacts from GitHub.
- render.yaml — Render deployment configuration.

## Run on Windows

Install Python 3.10 or newer. Open PowerShell in the project folder, enter the backend folder with cd backend, and run:

    py -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe app.py

Then open http://127.0.0.1:5000. The ZIP includes both original UCI CSVs in backend/data, so the dataset is ready locally and will be uploaded with the project. On the first prediction, if model artifacts are not present, the backend trains both models, evaluates them, and saves random_forest.joblib, decision_tree.joblib, and metrics.json. These generated files are excluded from GitHub; the app can regenerate them when needed.

If you later remove the bundled CSVs, the backend will try to download them from UCI. The source files use the semicolon-delimited UCI format.

## Models and evaluation

The target is the sensory quality score. Chemistry inputs are standardized and wine color is represented as a binary feature. Both estimators use the same reproducible, stratified 80/20 train/test split. The page compares MAE, RMSE, and R² on the held-out test rows. The Random Forest is the default grader; use the model selector to switch to Decision Tree. Display grade bands (High/Good/Typical/Low) summarize the predicted numeric score and are not original UCI classes.

## API

- GET /api/health — server, dataset, and available model status.
- GET /api/data — records with each model estimate, dataset summary, and comparison metrics.
- POST /api/predict — submit color, model, and all 11 chemistry fields.

backend/train_models.py can also be run after activating the environment to rebuild the model artifacts.

## Dataset citation

Cortez, P., Cerdeira, A., Almeida, F., Matos, T., & Reis, J. (2009). Wine Quality [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C56S3T. Licensed CC BY 4.0.

## Deploy online with Render

This project includes a Render Blueprint file (`render.yaml`). Put the full project folder in a GitHub repository, then in Render choose **New → Blueprint**, connect the repository, and deploy the `wine-quality-grader` service. Render reads the build and start commands from `render.yaml`; the service must run as a Web Service because the app includes a Flask API. The project includes the UCI CSVs, so deployment does not need a data download. Render trains both models during the build using backend/train_models.py, before serving requests.

Render free web services can spin down when idle, so the first request after inactivity may take about a minute. The service filesystem is temporary; this app can recreate its downloaded CSVs and model artifacts, so no persistent disk is needed.
