"""Random Forest wine-quality model configuration."""
from sklearn.ensemble import RandomForestRegressor

def build_random_forest():
    return RandomForestRegressor(
        n_estimators=80,
        max_depth=16,
        min_samples_leaf=2,
        max_features=1.0,
        random_state=42,
        n_jobs=1,
    )
