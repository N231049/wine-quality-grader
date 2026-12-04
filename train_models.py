"""Train both UCI wine-quality models and save reusable .joblib files."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from app import load_dataset
from models.model_factory import train_and_save

if __name__ == "__main__":
    data = load_dataset()
    models, metrics = train_and_save(data, HERE / "model_artifacts")
    print("Saved:", ", ".join(name + ".joblib" for name in models))
    for name, values in metrics.items():
        print(name, values)
