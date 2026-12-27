"""
EV Guardian AI - Dataset Generation and Model Training Script
-------------------------------------------------------------
This script:
1. Creates a realistic demonstration dataset (battery_data.csv) for a
   48V-54V nominal light Electric Vehicle (EV) lithium-ion battery pack
   (roughly 14S Li-ion pack configuration).
2. Assigns battery risk labels (Normal, Warning, Critical) using clear,
   documented demonstration safety rules.
3. Trains a beginner-friendly Decision Tree Classifier using Scikit-learn.
4. Evaluates the model on unseen test data (accuracy, classification report,
   and confusion matrix).
5. Saves the trained model as battery_model.pkl using Joblib.

Note: This is a student innovation prototype using synthetic demonstration
data. It is NOT a certified EV safety system and cannot predict or prevent
actual battery fires.
"""

import os
import sys
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# File paths (kept simple in the project root folder)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, "battery_data.csv")
MODEL_FILE = os.path.join(BASE_DIR, "battery_model.pkl")

# Ordered class labels used consistently across training and dashboard
CLASS_LABELS = ["Normal", "Warning", "Critical"]
FEATURE_COLUMNS = ["Temperature_C", "Voltage_V", "Current_A"]


def assign_risk_label(temp_c: float, voltage_v: float, current_a: float) -> str:
    """
    Assign a demonstration risk label based on clear threshold rules
    for a 48V-54V nominal (14S) light EV lithium-ion battery pack.

    Configured Demonstration Limits:
    - Normal:
        Temperature : 15°C to 40°C
        Voltage     : 46.0V to 58.0V
        Current     : 0A to 50A
    - Critical:
        Temperature : > 55°C
        Voltage     : < 42.0V or > 61.5V
        Current     : > 85A
        OR combined stress:
            (Temperature >= 48°C and Current >= 65A)
            (Temperature >= 48°C and (Voltage < 46.0V or Voltage > 58.0V))
    - Warning:
        All other out-of-normal conditions between Normal and Critical limits.
    """
    is_critical = (
        temp_c > 55.0
        or voltage_v < 42.0
        or voltage_v > 61.5
        or current_a > 85.0
        or (temp_c >= 48.0 and current_a >= 65.0)
        or (temp_c >= 48.0 and (voltage_v < 46.0 or voltage_v > 58.0))
    )
    if is_critical:
        return "Critical"

    is_warning = (
        temp_c > 40.0
        or temp_c < 15.0
        or voltage_v < 46.0
        or voltage_v > 58.0
        or current_a > 50.0
    )
    if is_warning:
        return "Warning"

    return "Normal"


def create_demonstration_dataset(seed: int = 42) -> pd.DataFrame:
    """
    Generate 600 realistic demonstration battery readings covering
    Normal, Warning, and Critical operating scenarios.

    A small amount of realistic sensor jitter is added to the measured
    values after scenario generation so the dataset includes natural
    readings near class boundaries rather than overly rigid blocks.
    """
    rng = np.random.default_rng(seed)
    records = []

    def add_samples(count, temp_range, volt_range, curr_range):
        temps = rng.uniform(temp_range[0], temp_range[1], count)
        volts = rng.uniform(volt_range[0], volt_range[1], count)
        currs = rng.uniform(curr_range[0], curr_range[1], count)

        for t, v, c in zip(temps, volts, currs):
            # Apply the documented rule to the underlying true battery state
            label = assign_risk_label(t, v, c)

            # Simulate slight real-world sensor measurement noise
            t_meas = round(float(np.clip(t + rng.normal(0, 0.8), 10.0, 90.0)), 1)
            v_meas = round(float(np.clip(v + rng.normal(0, 0.25), 34.0, 70.0)), 2)
            c_meas = round(float(np.clip(c + rng.normal(0, 1.5), 0.0, 140.0)), 1)

            records.append({
                "Temperature_C": t_meas,
                "Voltage_V": v_meas,
                "Current_A": c_meas,
                "Risk_Level": label,
            })

    # --- 1. Normal operating scenarios (240 samples) ---
    add_samples(160, (22.0, 37.5), (47.5, 57.0), (5.0, 42.0))   # Typical city driving
    add_samples(50, (18.0, 26.0), (49.0, 56.5), (2.0, 18.0))    # Light cruising / idle
    add_samples(30, (34.0, 39.5), (46.5, 57.5), (30.0, 48.0))   # Warm day normal load

    # --- 2. Warning scenarios (200 samples) ---
    add_samples(55, (41.0, 53.0), (47.0, 56.8), (15.0, 48.0))   # Elevated temperature
    add_samples(45, (30.0, 44.0), (46.8, 56.5), (52.0, 82.0))   # High current draw
    add_samples(35, (28.0, 45.0), (42.6, 45.7), (15.0, 52.0))   # Undervoltage warning
    add_samples(35, (28.0, 45.0), (58.3, 61.1), (8.0, 38.0))    # Overvoltage warning
    add_samples(30, (42.0, 47.5), (46.2, 57.8), (50.0, 64.0))   # Combined moderate stress

    # --- 3. Critical scenarios (160 samples) ---
    add_samples(45, (56.5, 82.0), (45.0, 58.0), (20.0, 80.0))   # Severe overheating
    add_samples(30, (49.0, 68.0), (43.0, 59.0), (68.0, 118.0))  # High temp + high current
    add_samples(25, (50.0, 74.0), (37.0, 44.5), (40.0, 95.0))   # High temp + low voltage
    add_samples(20, (49.0, 70.0), (59.0, 66.5), (15.0, 65.0))   # High temp + overvoltage
    add_samples(20, (30.0, 52.0), (62.0, 68.0), (10.0, 55.0))   # Severe overcharge voltage
    add_samples(20, (34.0, 54.0), (36.0, 41.5), (55.0, 115.0))  # Deep discharge + heavy load

    df = pd.DataFrame(records)
    # Shuffle rows so classes are mixed naturally in the CSV file
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df


def train_and_evaluate(df: pd.DataFrame):
    """
    Split the dataset into training (80%) and testing (20%) sets,
    train a Decision Tree Classifier, print evaluation metrics,
    and save the trained model to disk with Joblib.
    """
    # Separate input features (X) and target label (y)
    X = df[FEATURE_COLUMNS]
    y = df["Risk_Level"]

    # Stratified split keeps class proportions similar in train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Create and train a readable, depth-limited Decision Tree Classifier
    # max_depth=6 prevents overfitting and keeps the tree easy to visualize/explain
    model = DecisionTreeClassifier(
        criterion="gini",
        max_depth=6,
        min_samples_leaf=3,
        random_state=42,
    )
    model.fit(X_train, y_train)

    # Predict risk labels on the unseen test set
    y_pred = model.predict(X_test)

    # Calculate and display real evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred, labels=CLASS_LABELS)

    print("=" * 55)
    print("EV Guardian AI - Decision Tree Model Evaluation")
    print("=" * 55)
    print(f"Total dataset records : {len(df)}")
    print(f"Training samples      : {len(X_train)}")
    print(f"Testing samples       : {len(X_test)}")
    print(f"Test Accuracy         : {accuracy * 100:.2f}%")
    print("\nClass Distribution in Dataset:")
    print(df["Risk_Level"].value_counts().reindex(CLASS_LABELS, fill_value=0).to_string())
    print("\nConfusion Matrix (rows=Actual, cols=Predicted):")
    cm_df = pd.DataFrame(
        cm,
        index=[f"Actual {c}" for c in CLASS_LABELS],
        columns=[f"Pred {c}" for c in CLASS_LABELS],
    )
    print(cm_df.to_string())
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, labels=CLASS_LABELS, zero_division=0))

    # Save trained model using Joblib
    joblib.dump(model, MODEL_FILE)
    print(f"Model saved successfully to: {MODEL_FILE}")

    # Quick sanity check on 3 example scenarios
    print("\nSanity Check on 3 Example Scenarios (Predicted by ML Model):")
    scenarios = pd.DataFrame(
        [
            {"Temperature_C": 30.0, "Voltage_V": 52.0, "Current_A": 22.0},
            {"Temperature_C": 47.0, "Voltage_V": 44.5, "Current_A": 62.0},
            {"Temperature_C": 64.0, "Voltage_V": 40.5, "Current_A": 95.0},
        ]
    )
    preds = model.predict(scenarios)
    for idx, row in scenarios.iterrows():
        print(
            f"  Scenario {idx + 1}: "
            f"Temp={row['Temperature_C']}°C, "
            f"Volt={row['Voltage_V']}V, "
            f"Curr={row['Current_A']}A -> Predicted: {preds[idx]}"
        )
    print("=" * 55)

    return model, accuracy, cm


def main():
    regenerate = "--regenerate" in sys.argv

    if regenerate or not os.path.exists(DATA_FILE):
        print("Generating demonstration dataset: battery_data.csv ...")
        df = create_demonstration_dataset(seed=42)
        df.to_csv(DATA_FILE, index=False)
        print(f"Saved {len(df)} records to: {DATA_FILE}\n")
    else:
        print(f"Loading existing dataset from: {DATA_FILE}\n")
        df = pd.read_csv(DATA_FILE)

    train_and_evaluate(df)


if __name__ == "__main__":
    main()
