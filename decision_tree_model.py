"""Decision Tree wine-quality model configuration."""
from sklearn.tree import DecisionTreeRegressor

def build_decision_tree():
    return DecisionTreeRegressor(
        min_samples_leaf=4,
        random_state=42,
    )
