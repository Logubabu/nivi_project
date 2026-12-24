from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "student_data.csv"
MODEL_PATH = BASE_DIR / "student_model.pkl"

FEATURES = ["attendance", "study_hours", "previous_marks", "assignment_score"]
TARGET = "final_marks"

def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError("student_data.csv not found. Keep it beside train_model.py.")

    data = pd.read_csv(DATA_PATH)
    required = FEATURES + [TARGET]
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError(f"Missing columns in dataset: {missing}")

    data = data[required].dropna()
    X = data[FEATURES]
    y = data[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=10,
        random_state=42,
        min_samples_leaf=2
    )
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    print(f"Mean Absolute Error: {mean_absolute_error(y_test, predictions):.2f} marks")
    print(f"R² score: {r2_score(y_test, predictions):.3f}")

    joblib.dump({"model": model, "features": FEATURES}, MODEL_PATH)
    print(f"Model saved to: {MODEL_PATH}")

if __name__ == "__main__":
    main()
