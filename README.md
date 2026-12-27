# EV Guardian AI

**AI-Powered Electric Vehicle Battery Thermal Runaway Risk Prediction and Early Warning System**

*(Beginner-Friendly College Student Innovation Competition Prototype)*

---

## 1. Project Introduction

**EV Guardian AI** is a simple, practical, beginner-friendly Artificial Intelligence and Machine Learning project built to demonstrate how abnormal conditions in Electric Vehicle (EV) lithium-ion batteries can be identified early using software analytics.

The application analyzes three core battery parameters—**Temperature (°C)**, **Voltage (V)**, and **Current (A)**—classifies battery risk into **Normal**, **Warning**, or **Critical** using a **Decision Tree Classifier**, and presents clear visual alerts and safety recommendations through an interactive **Streamlit** dashboard.

> **Important Prototype Disclaimer:** This project uses **synthetic demonstration data** and a simple machine learning model for educational and competition demonstration purposes. It does **not** connect to real EV sensors and **cannot reliably predict or prevent actual battery fires**.

---

## 2. Problem Statement

Lithium-ion batteries used in Electric Vehicles are sensitive to overheating, overcharging, deep discharging, and excessive current draw. When abnormal operating conditions go unnoticed, batteries can experience accelerated degradation or dangerous thermal stress. Early identification of unusual patterns in basic battery readings can help users and technicians notice potential risks sooner.

---

## 3. Problem Description

Traditional basic monitoring systems often check only a single static threshold (for example, triggering an alert only after temperature crosses a high limit). However, battery abnormalities frequently develop gradually as a **rising temperature trend** or as **unusual combinations** of temperature, voltage, and current.

This student prototype explores how a simple, explainable Machine Learning classifier combined with rule-based trend and pattern checks can provide clearer, earlier, and more understandable safety alerts.

---

## 4. Objectives

- Create a realistic, well-documented demonstration CSV dataset for EV lithium-ion battery readings.
- Train and evaluate an explainable **Decision Tree Classifier** using Scikit-learn.
- Build a clean, readable **Streamlit** dashboard using a dark blue and white theme.
- Add value-adding safety features:
  - Smart temperature trend detection
  - Indicative 0–100 battery risk score
  - Abnormal parameter combination alerts
  - Risk-based safety recommendations
  - Session history tracking with graphs
  - Clearly labeled simulated live data mode
  - Downloadable CSV safety report
- Keep the code simple, commented, and easy for beginners to understand and explain.

---

## 5. Technologies Used

- **Python** – Core programming language
- **Pandas** – Loading, manipulating, and exporting CSV data
- **NumPy** – Numerical calculations and synthetic data generation
- **Scikit-learn** – Train/test splitting, **Decision Tree Classifier**, and evaluation metrics
- **Streamlit** – Interactive web dashboard
- **Matplotlib** – Risk gauge, trend plots, history graphs, confusion matrix, feature importance, and tree visualization
- **CSV Dataset** – Simple local data storage (`battery_data.csv`)
- **Joblib** – Saving and loading the trained model (`battery_model.pkl`)

*No deep learning, neural networks, cloud services, or external hardware are used.*

---

## 6. System Architecture

```text
+-----------------------------------+
|  battery_data.csv                 |
|  (600 Demonstration EV Records)   |
+-----------------+-----------------+
                  |
                  v
+-----------------------------------+
|  train_model.py                   |
|  - Load CSV with Pandas           |
|  - Stratified 80/20 Split         |
|  - Train Decision Tree Classifier |
|  - Evaluate Accuracy & CM         |
|  - Save via Joblib                |
+-----------------+-----------------+
                  |
                  v
+-----------------------------------+
|  battery_model.pkl                |
+-----------------+-----------------+
                  |
                  v
+-----------------------------------+
|  app.py (Streamlit Dashboard)     |
|  - Manual Input & Live Simulation |
|  - ML Risk Prediction             |
|  - Indicative Risk Score (0-100)  |
|  - Temperature Trend Analysis     |
|  - Abnormal Pattern Detection     |
|  - Safety Recommendations         |
|  - History Graphs & CSV Report    |
+-----------------------------------+
```

---

## 7. Working Methodology

1. **Dataset Preparation:** Generate 600 labeled demonstration records representing a **48V–54V nominal (14S) light EV lithium-ion battery pack** with slight realistic measurement noise.
2. **Feature Separation:** Use `Temperature_C`, `Voltage_V`, and `Current_A` as inputs (`X`) and `Risk_Level` as the target label (`y`).
3. **Train-Test Split:** Split data into **80% training (480 rows)** and **20% testing (120 rows)** using stratified sampling (`random_state=42`).
4. **Model Training:** Fit a depth-limited `DecisionTreeClassifier(criterion="gini", max_depth=6, min_samples_leaf=3, random_state=42)` to keep the model accurate yet easy to visualize and explain.
5. **Evaluation:** Measure real accuracy, confusion matrix, and classification report on unseen test data.
6. **Model Persistence:** Save the trained classifier to `battery_model.pkl` using Joblib.
7. **Interactive Deployment:** Load the model inside `app.py` to classify user inputs and simulated readings in real time, combined with trend analysis, pattern detection, risk scoring, and report generation.

---

## 8. Features

1. **Smart Temperature Trend Analysis:** Examines recent temperature readings as a sequence. If temperature increases continuously (e.g., `32°C → 35°C → 39°C → 43°C`), it displays:  
   *"Attention! Battery temperature is continuously increasing. Please inspect the battery condition."*
2. **Battery Risk Score (0–100):** Transparent, formula-based indicative score combining temperature (0–40), voltage deviation (0–20), current stress (0–15), and ML predicted risk bonus (0–25). Displayed with a semicircular gauge and progress bar. Clearly labeled as an indicative demonstration score, **not** actual fire probability.
3. **Abnormal Battery Pattern Detection:** Flags unusual combinations such as high temperature with abnormal voltage, continuously rising temperature with high current, out-of-limit readings, or rapid temperature jumps (≥ 5°C).
4. **Smart Safety Recommendations:** Shows clear, tailored guidance for **Normal**, **Warning**, and **Critical** states without claiming to prevent fires.
5. **Battery History and Monitoring:** Stores readings evaluated during the session in memory (`st.session_state`), plots Temperature, Voltage, Current, and Risk Score over time, and allows clearing history.
6. **Live Simulation Mode:** Generates synthetic readings under selectable profiles (*Gradual Escalation*, *Normal Driving*, *Critical Stress Event*, *Random Mixed*), with single-step, 5-step sequence, and optional auto-run controls. Clearly labeled as simulated data.
7. **Downloadable Battery Safety Report:** Exports a CSV report containing Date & Time, Temperature (°C), Voltage (V), Current (A), Predicted Risk, Indicative Risk Score, and Safety Recommendation.

---

## 9. Dataset Description

File: `battery_data.csv` (600 rows, 4 columns)

| Column | Unit | Description |
| :--- | :---: | :--- |
| `Temperature_C` | °C | Battery pack temperature reading |
| `Voltage_V` | V | Battery pack voltage reading |
| `Current_A` | A | Battery charge/discharge current reading |
| `Risk_Level` | Class | Target label: `Normal`, `Warning`, or `Critical` |

### Class Distribution
- **Normal:** 240 records
- **Warning:** 200 records
- **Critical:** 160 records

### Demonstration Labeling Rules (48V–54V Nominal Light EV Pack)
Labels are assigned systematically before small simulated sensor noise is added to the measured values:
- **Critical:**
  - Temperature > 55°C, OR
  - Voltage < 42.0V or > 61.5V, OR
  - Current > 85A, OR
  - Combined stress: Temperature ≥ 48°C with Current ≥ 65A, OR Temperature ≥ 48°C with Voltage outside 46.0V–58.0V
- **Warning:**
  - Any other reading outside Normal limits (Temperature > 40°C or < 15°C, Voltage < 46.0V or > 58.0V, Current > 50A)
- **Normal:**
  - Temperature 15°C–40°C, Voltage 46.0V–58.0V, and Current 0A–50A

### Verified Model Performance (Unseen 20% Test Set = 120 samples)
- **Test Accuracy:** `94.17%`
- **Confusion Matrix Summary:**
  - Normal: 48/48 correct
  - Warning: 37 correct, 3 predicted as Critical
  - Critical: 28 correct, 4 predicted as Warning

*(You can verify these exact numbers anytime by running `python train_model.py` or opening the **Model Performance** tab in the dashboard.)*

---

## 10. Project File Structure

```text
EV_Guardian_AI/
├── app.py               # Streamlit dashboard & all 7 special features
├── train_model.py       # Dataset generator + Decision Tree training script
├── battery_data.csv     # 600-row labeled demonstration dataset
├── battery_model.pkl    # Saved Scikit-learn Decision Tree model (Joblib)
├── requirements.txt     # Required Python libraries
└── README.md            # Complete project documentation
```

---

## 11. How to Install Dependencies

Open a terminal inside the `EV_Guardian_AI` folder and run:

```bash
pip install -r requirements.txt
```

---

## 12. How to Train the Model

`battery_data.csv` and `battery_model.pkl` are already generated, and you can retrain anytime with:

```bash
python train_model.py
```

To regenerate the demonstration CSV dataset from scratch and retrain:

```bash
python train_model.py --regenerate
```

---

## 13. How to Run the Streamlit Application

```bash
streamlit run app.py
```

Your browser will automatically open the **EV Guardian AI** dashboard (typically at `http://localhost:8501`).

---

## 14. Limitations and Future Improvements

### Current Limitations
- Uses **synthetic demonstration data**, not real EV Battery Management System (BMS) logs.
- Analyzes only 3 pack-level parameters (Temperature, Voltage, Current); real EV packs monitor individual cell voltages, State of Charge (SoC), State of Health (SoH), and cooling status.
- Session history is stored temporarily in Streamlit memory and resets when the session refreshes.
- A few boundary cases in the noisy test set fall between Warning and Critical; real safety systems must prioritize minimizing missed Critical alerts.
- Cannot predict or prevent actual thermal runaway or battery fires.

### Future Improvements
- Validate with publicly available real lithium-ion battery aging/thermal datasets.
- Add individual cell imbalance monitoring and State of Charge (SoC) / State of Health (SoH) tracking.
- Tune classification thresholds/class weights to improve recall for the **Critical** class.
- Save historical readings persistently in a lightweight database (e.g., SQLite).
- Add automated email/SMS alert simulation and multi-pack comparison charts.
