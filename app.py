"""
EV Guardian AI - Streamlit Dashboard
------------------------------------
AI-Powered Electric Vehicle Battery Thermal Runaway Risk Prediction
and Early Warning System (Student Innovation Competition Prototype).

Technologies used:
- Python, Pandas, NumPy, Scikit-learn (Decision Tree Classifier),
  Streamlit, Matplotlib, SQLite (built-in), CSV dataset, Joblib.

Note:
- All demonstration readings and simulation values are synthetic.
- The Battery Risk Score (0-100) is an indicative demonstration score,
  NOT the actual probability of a battery fire.
- This prototype is an educational early-warning demonstration and is
  NOT a certified real-world EV battery protection system.
"""

import os
import sqlite3
import time
from datetime import datetime

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Wedge
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import plot_tree


# -----------------------------------------------------------------------------
# 1. CONFIGURATION & CONSTANTS
# -----------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, "battery_data.csv")
MODEL_FILE = os.path.join(BASE_DIR, "battery_model.pkl")
DB_FILE = os.path.join(BASE_DIR, "battery_history.db")

FEATURE_COLUMNS = ["Temperature_C", "Voltage_V", "Current_A"]
CLASS_LABELS = ["Normal", "Warning", "Critical"]

# Configured demonstration limits for a 48V-54V nominal (14S) light EV pack
TEMP_NORMAL_MAX = 40.0
TEMP_CRITICAL = 55.0
TEMP_NORMAL_MIN = 15.0

VOLT_NORMAL_MIN = 46.0
VOLT_NORMAL_MAX = 58.0
VOLT_CRITICAL_MIN = 42.0
VOLT_CRITICAL_MAX = 61.5

CURR_NORMAL_MAX = 50.0
CURR_CRITICAL = 85.0

# Existing safety recommendation messages (preserved exactly)
RECOMMENDATIONS = {
    "Normal": (
        "Battery readings are within the configured normal range. "
        "Continue routine monitoring."
    ),
    "Warning": (
        "Abnormal battery readings detected. Avoid charging until the condition "
        "is checked and follow manufacturer guidance."
    ),
    "Critical": (
        "Potentially unsafe battery condition detected. Stop using and charging "
        "the vehicle if safe to do so, move away and contact qualified EV service "
        "personnel."
    ),
}

# Consistent Clean White, Soft Light Pink & Dark Navy colour palette
NAVY_PRIMARY = "#1B2A4A"     # Dark navy blue for main headings & emphasis
NAVY_DARK = "#14213D"        # Slightly deeper navy for strong contrast
LIGHT_BG = "#FFFFFF"         # Pure white main website background
SIDEBAR_BG = "#FDECEF"       # Soft light pink sidebar background
LIGHT_PINK_TINT = "#FFF5F7"  # Very light pink tint for notices & code chips
CARD_WHITE = "#FFFFFF"       # Pure white dashboard cards
BORDER_LIGHT = "#F3C6D0"     # Subtle light pink card border
TEXT_DARK = "#243044"        # Dark readable body text
TEXT_MUTED = "#5A6577"       # Readable muted grey-slate secondary text
PINK_PRIMARY = "#F4B6C2"     # Soft pink buttons & active highlights
PINK_HOVER = "#EC9CAE"       # Slightly deeper soft pink on hover
PINK_ACCENT = "#D97A94"      # Dusty rose accent for borders, icons & chart lines
PLOT_BG = "#FFFFFF"          # Pure white chart plot background

# Risk category colours (Green = Normal, Orange = Warning, Red = Critical)
RISK_COLORS = {
    "Normal": "#1E8E5A",    # Green
    "Warning": "#D97706",   # Orange
    "Critical": "#DC2626",  # Red
}

RISK_BG_COLORS = {
    "Normal": "#F0F9F4",
    "Warning": "#FFF7EB",
    "Critical": "#FEF2F2",
}

RISK_BORDER_COLORS = {
    "Normal": "#B7E1C8",
    "Warning": "#F6D098",
    "Critical": "#F5B8B8",
}

# Exact 7 navigation sections with simple icons
NAV_OPTIONS = [
    ("🏠 Dashboard Overview", "Dashboard Overview"),
    ("📊 Battery Monitoring", "Battery Monitoring"),
    ("🤖 AI Risk Prediction", "AI Risk Prediction"),
    ("📈 Temperature Trend Analysis", "Temperature Trend Analysis"),
    ("🗂️ Battery History", "Battery History"),
    ("🧠 Model Performance & Explainable AI", "Model Performance & Explainable AI"),
    ("🛡️ Safety Recommendations", "Safety Recommendations"),
]


# -----------------------------------------------------------------------------
# 2. PAGE SETUP & CLEAN WHITE + SOFT LIGHT PINK THEME CSS
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="EV Guardian AI",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)


def apply_custom_theme():
    """Apply a clean, simple white theme with a soft light pink sidebar and dark navy headings."""
    st.markdown(
        f"""
        <style>
            /* Pure white main background across all seven sections */
            .stApp {{
                background-color: {LIGHT_BG};
                color: {TEXT_DARK};
            }}
            header[data-testid="stHeader"] {{
                background-color: {LIGHT_BG};
            }}
            [data-testid="stToolbar"] {{
                background-color: {LIGHT_BG};
            }}
            .block-container {{
                padding-top: 1.5rem;
                padding-bottom: 2.2rem;
            }}
            h1, h2, h3, h4 {{
                color: {NAVY_PRIMARY} !important;
            }}
            p, li, label, .stMarkdown {{
                color: {TEXT_DARK};
            }}
            code {{
                background-color: {LIGHT_PINK_TINT};
                color: {NAVY_PRIMARY};
                border: 1px solid {BORDER_LIGHT};
                padding: 1px 6px;
                border-radius: 4px;
            }}
            [data-testid="stCaptionContainer"] p {{
                color: {TEXT_MUTED} !important;
            }}
            hr {{
                border-color: {BORDER_LIGHT};
                margin: 1.1rem 0;
            }}

            /* Soft light pink sidebar */
            [data-testid="stSidebar"] {{
                background-color: {SIDEBAR_BG};
                border-right: 1px solid {BORDER_LIGHT};
            }}
            [data-testid="stSidebar"] p,
            [data-testid="stSidebar"] span,
            [data-testid="stSidebar"] label,
            [data-testid="stSidebar"] h1,
            [data-testid="stSidebar"] h2,
            [data-testid="stSidebar"] h3,
            [data-testid="stSidebar"] h4 {{
                color: {NAVY_PRIMARY} !important;
            }}
            [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {{
                color: {TEXT_MUTED} !important;
            }}
            [data-testid="stSidebar"] hr {{
                border-color: {BORDER_LIGHT};
                margin: 0.9rem 0;
            }}

            /* Sidebar brand block */
            .sidebar-brand {{
                background-color: {CARD_WHITE};
                border: 1px solid {BORDER_LIGHT};
                border-top: 4px solid {PINK_ACCENT};
                border-radius: 10px;
                padding: 14px 12px;
                text-align: center;
                margin-bottom: 12px;
            }}
            .sidebar-brand-title {{
                font-size: 1.18rem;
                font-weight: 800;
                letter-spacing: 0.03em;
                color: {NAVY_PRIMARY};
                margin: 0;
            }}
            .sidebar-brand-sub {{
                font-size: 0.76rem;
                color: {TEXT_MUTED};
                margin-top: 3px;
            }}

            /* Sidebar navigation radio styling with clear soft pink selected highlight */
            [data-testid="stSidebar"] [role="radiogroup"] {{
                gap: 6px;
            }}
            [data-testid="stSidebar"] [role="radiogroup"] label {{
                padding: 9px 12px;
                border-radius: 8px;
                border: 1px solid transparent;
                border-left: 4px solid transparent;
                margin-bottom: 2px;
                cursor: pointer;
                background-color: transparent;
            }}
            [data-testid="stSidebar"] [role="radiogroup"] label:hover {{
                background-color: {LIGHT_PINK_TINT};
                border-color: {BORDER_LIGHT};
            }}
            [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {{
                background-color: {PINK_PRIMARY};
                border: 1px solid {PINK_HOVER};
                border-left: 4px solid {NAVY_PRIMARY};
                font-weight: 700;
            }}
            [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p {{
                font-weight: 700;
                color: {NAVY_PRIMARY} !important;
            }}
            [data-testid="stSidebar"] [role="radiogroup"] label > div:first-child {{
                display: none;
            }}
            [data-testid="stSidebar"] [role="radiogroup"] label p {{
                font-size: 0.91rem;
                color: {TEXT_DARK} !important;
                margin: 0;
            }}

            /* Sidebar mini status card */
            .sidebar-status {{
                background-color: {CARD_WHITE};
                border: 1px solid {BORDER_LIGHT};
                border-radius: 10px;
                padding: 12px;
                text-align: center;
                margin-bottom: 12px;
            }}

            /* Clean white top header banner */
            .page-banner {{
                background-color: {CARD_WHITE};
                border: 1px solid {BORDER_LIGHT};
                border-left: 6px solid {PINK_ACCENT};
                border-radius: 10px;
                padding: 18px 22px;
                margin-bottom: 18px;
            }}
            .page-banner-title {{
                font-size: 1.75rem;
                font-weight: 800;
                color: {NAVY_PRIMARY};
                margin: 0;
                letter-spacing: 0.02em;
            }}
            .page-banner-sub {{
                font-size: 0.97rem;
                color: {TEXT_MUTED};
                margin: 4px 0 0 0;
            }}

            /* White dashboard metric cards with subtle light pink borders */
            .metric-card {{
                background-color: {CARD_WHITE};
                border: 1px solid {BORDER_LIGHT};
                border-top: 4px solid {PINK_PRIMARY};
                border-radius: 10px;
                padding: 14px 16px;
                text-align: center;
                margin-bottom: 12px;
            }}
            .metric-label {{
                font-size: 0.77rem;
                font-weight: 700;
                color: {TEXT_MUTED};
                margin-bottom: 6px;
                text-transform: uppercase;
                letter-spacing: 0.05em;
            }}
            .metric-value {{
                font-size: 1.62rem;
                font-weight: 800;
                color: {NAVY_PRIMARY};
            }}
            .metric-unit {{
                font-size: 0.9rem;
                font-weight: 600;
                color: {TEXT_MUTED};
            }}

            /* White content cards with subtle light pink borders */
            .info-card {{
                background-color: {CARD_WHITE};
                border: 1px solid {BORDER_LIGHT};
                border-radius: 10px;
                padding: 16px 18px;
                margin-bottom: 12px;
                color: {TEXT_DARK};
            }}
            .info-card h4 {{
                margin-top: 0;
                margin-bottom: 8px;
                color: {NAVY_PRIMARY} !important;
                font-size: 1.04rem;
            }}

            /* Notice & simulation banners */
            .notice-banner {{
                background-color: {LIGHT_PINK_TINT};
                border: 1px solid {BORDER_LIGHT};
                border-left: 4px solid {PINK_ACCENT};
                border-radius: 8px;
                padding: 12px 16px;
                font-size: 0.93rem;
                color: {TEXT_DARK};
                margin-bottom: 14px;
            }}
            .sim-banner {{
                background-color: {RISK_BG_COLORS['Warning']};
                border: 1px solid {RISK_BORDER_COLORS['Warning']};
                border-left: 5px solid {RISK_COLORS['Warning']};
                border-radius: 8px;
                padding: 10px 15px;
                font-size: 0.92rem;
                font-weight: 600;
                color: #92400E;
                margin-bottom: 14px;
            }}

            /* Alert / recommendation cards */
            .alert-card {{
                border-radius: 8px;
                padding: 12px 16px;
                margin-bottom: 10px;
                font-size: 0.94rem;
                line-height: 1.45;
                color: {TEXT_DARK};
            }}

            /* Status badge */
            .status-badge {{
                display: inline-block;
                padding: 5px 14px;
                border-radius: 999px;
                font-weight: 700;
                font-size: 0.86rem;
                letter-spacing: 0.02em;
            }}

            /* Simple project workflow boxes */
            .workflow-step {{
                background-color: {CARD_WHITE};
                border: 1px solid {BORDER_LIGHT};
                border-top: 4px solid {PINK_PRIMARY};
                border-radius: 10px;
                padding: 14px 12px;
                text-align: center;
                height: 100%;
                margin-bottom: 8px;
            }}
            .workflow-num {{
                display: inline-block;
                background-color: {PINK_PRIMARY};
                color: {NAVY_PRIMARY};
                border-radius: 999px;
                width: 28px;
                height: 28px;
                line-height: 28px;
                font-size: 0.84rem;
                font-weight: 800;
                margin-bottom: 8px;
            }}
            .workflow-title {{
                font-weight: 700;
                color: {NAVY_PRIMARY};
                font-size: 0.95rem;
                margin-bottom: 4px;
            }}
            .workflow-desc {{
                font-size: 0.83rem;
                color: {TEXT_MUTED};
                line-height: 1.38;
            }}

            /* Soft pink buttons with dark navy readable text */
            .stButton > button {{
                background-color: {PINK_PRIMARY};
                color: {NAVY_PRIMARY};
                border: 1px solid {PINK_HOVER};
                border-radius: 8px;
                font-weight: 600;
            }}
            .stButton > button:hover {{
                background-color: {PINK_HOVER};
                color: {NAVY_DARK};
                border-color: {PINK_ACCENT};
            }}
            .stButton > button:focus {{
                color: {NAVY_PRIMARY};
                border-color: {NAVY_PRIMARY};
            }}
            .stButton > button:disabled {{
                background-color: #F6ECEF;
                color: #8E7F85;
                border-color: #E7D5DA;
            }}
            .stDownloadButton > button {{
                background-color: {PINK_PRIMARY};
                color: {NAVY_PRIMARY};
                border: 1px solid {PINK_HOVER};
                border-radius: 8px;
                font-weight: 600;
            }}
            .stDownloadButton > button:hover {{
                background-color: {PINK_HOVER};
                border-color: {PINK_ACCENT};
                color: {NAVY_DARK};
            }}
            [data-testid="stSidebar"] .stDownloadButton > button {{
                background-color: {CARD_WHITE};
                border: 1px solid {PINK_ACCENT};
                color: {NAVY_PRIMARY};
            }}
            [data-testid="stSidebar"] .stDownloadButton > button:hover {{
                background-color: {PINK_PRIMARY};
                border-color: {PINK_ACCENT};
                color: {NAVY_DARK};
            }}

            /* Streamlit built-in widgets styled cleanly for white theme */
            [data-testid="stMetric"] {{
                background-color: {CARD_WHITE};
                border: 1px solid {BORDER_LIGHT};
                border-radius: 10px;
                padding: 12px 14px;
            }}
            [data-testid="stMetricLabel"] p {{
                color: {TEXT_MUTED} !important;
                font-weight: 600;
            }}
            [data-testid="stMetricValue"] {{
                color: {NAVY_PRIMARY} !important;
            }}
            [data-testid="stExpander"] {{
                background-color: {CARD_WHITE};
                border: 1px solid {BORDER_LIGHT};
                border-radius: 8px;
            }}
            [data-testid="stExpander"] summary p {{
                color: {NAVY_PRIMARY} !important;
                font-weight: 600;
            }}
            [data-baseweb="select"] > div {{
                background-color: {CARD_WHITE} !important;
                color: {TEXT_DARK} !important;
                border-color: {BORDER_LIGHT} !important;
            }}
            [data-baseweb="select"] span,
            [data-baseweb="select"] div {{
                color: {TEXT_DARK} !important;
            }}
            [data-testid="stSlider"] label p {{
                color: {NAVY_PRIMARY} !important;
                font-weight: 600;
            }}
            [data-testid="stProgress"] > div > div > div > div {{
                background-color: {PINK_ACCENT};
            }}
            [data-testid="stAlert"] p {{
                color: {TEXT_DARK} !important;
            }}
            [data-testid="stDataFrame"] {{
                border: 1px solid {BORDER_LIGHT};
                border-radius: 8px;
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# -----------------------------------------------------------------------------
# 3. LOAD MODEL & DATASET (EXISTING FILES UNCHANGED)
# -----------------------------------------------------------------------------
@st.cache_resource
def load_model():
    """Load the saved Decision Tree Classifier model using Joblib."""
    if not os.path.exists(MODEL_FILE):
        return None
    return joblib.load(MODEL_FILE)


@st.cache_data
def load_dataset():
    """Load the demonstration CSV dataset using Pandas."""
    if not os.path.exists(DATA_FILE):
        return None
    return pd.read_csv(DATA_FILE)


def evaluate_loaded_model(model, df):
    """
    Reproduce the exact same 80/20 stratified split used in train_model.py
    to display real evaluation metrics on the Model Performance page.
    """
    X = df[FEATURE_COLUMNS]
    y = df["Risk_Level"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred, labels=CLASS_LABELS)
    report_dict = classification_report(
        y_test, y_pred, labels=CLASS_LABELS, output_dict=True, zero_division=0
    )
    return {
        "accuracy": acc,
        "confusion_matrix": cm,
        "report": report_dict,
        "train_count": len(X_train),
        "test_count": len(X_test),
        "total_count": len(df),
    }


# -----------------------------------------------------------------------------
# 4. SQLITE PERSISTENT HISTORY HELPERS
# -----------------------------------------------------------------------------
def init_database():
    """Create the local SQLite database and readings table if they do not exist."""
    with sqlite3.connect(DB_FILE) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS battery_readings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date_str TEXT NOT NULL,
                time_str TEXT NOT NULL,
                recorded_at TEXT NOT NULL,
                source TEXT NOT NULL,
                temperature_c REAL NOT NULL,
                voltage_v REAL NOT NULL,
                current_a REAL NOT NULL,
                predicted_risk TEXT NOT NULL,
                risk_score INTEGER NOT NULL,
                recommendation TEXT NOT NULL
            )
            """
        )
        conn.commit()


def db_insert_reading(entry: dict):
    """Save one evaluated battery reading into SQLite."""
    parts = entry["Date & Time"].split(" ", 1)
    date_str = parts[0]
    time_str = parts[1] if len(parts) > 1 else ""
    with sqlite3.connect(DB_FILE) as conn:
        conn.execute(
            """
            INSERT INTO battery_readings (
                date_str, time_str, recorded_at, source,
                temperature_c, voltage_v, current_a,
                predicted_risk, risk_score, recommendation
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                date_str,
                time_str,
                entry["Date & Time"],
                entry["Source"],
                entry["Temperature (°C)"],
                entry["Voltage (V)"],
                entry["Current (A)"],
                entry["Predicted Risk"],
                int(entry["Indicative Risk Score"]),
                entry["Safety Recommendation"],
            ),
        )
        conn.commit()


def db_load_history() -> list:
    """Load all saved battery readings from SQLite in chronological order."""
    with sqlite3.connect(DB_FILE) as conn:
        rows = conn.execute(
            """
            SELECT date_str, time_str, recorded_at, source,
                   temperature_c, voltage_v, current_a,
                   predicted_risk, risk_score, recommendation
            FROM battery_readings
            ORDER BY id ASC
            """
        ).fetchall()

    history = []
    for row in rows:
        history.append(
            {
                "Date": row[0],
                "Time": row[1],
                "Date & Time": row[2],
                "Source": row[3],
                "Temperature (°C)": float(row[4]),
                "Voltage (V)": float(row[5]),
                "Current (A)": float(row[6]),
                "Predicted Risk": row[7],
                "Indicative Risk Score": int(row[8]),
                "Safety Recommendation": row[9],
            }
        )
    return history


def db_clear_history():
    """Delete all saved readings from SQLite after user confirmation."""
    with sqlite3.connect(DB_FILE) as conn:
        conn.execute("DELETE FROM battery_readings")
        conn.commit()


def db_count_readings() -> int:
    """Return the number of records currently stored in SQLite."""
    with sqlite3.connect(DB_FILE) as conn:
        return int(conn.execute("SELECT COUNT(*) FROM battery_readings").fetchone()[0])


# -----------------------------------------------------------------------------
# 5. CORE ML & ANALYSIS LOGIC (PRESERVED + EXPLAINABLE AI)
# -----------------------------------------------------------------------------
def predict_risk_level(model, temp_c: float, voltage_v: float, current_a: float) -> str:
    """Use the trained Decision Tree Classifier to predict battery risk level."""
    input_df = pd.DataFrame(
        [[temp_c, voltage_v, current_a]],
        columns=FEATURE_COLUMNS,
    )
    return str(model.predict(input_df)[0])


def calculate_risk_score(
    temp_c: float, voltage_v: float, current_a: float, predicted_risk: str
) -> dict:
    """
    Calculate a simple, transparent indicative Battery Risk Score (0-100).

    Scoring breakdown (maximum 100 points):
    - Temperature score (0-40 pts): rises linearly from 30°C to 70°C.
    - Voltage deviation score (0-20 pts): 0 inside 46V-58V, rises outside.
    - Current stress score (0-15 pts): rises linearly from 45A to 105A.
    - ML predicted risk bonus (0-25 pts): Normal=0, Warning=12, Critical=25.

    NOTE: This is an indicative demonstration score, NOT the actual
    probability of a battery fire.
    """
    if temp_c <= 30.0:
        temp_score = 0.0
    elif temp_c < 15.0:
        temp_score = 10.0
    else:
        temp_score = min(40.0, ((temp_c - 30.0) / 40.0) * 40.0)

    if temp_c < TEMP_NORMAL_MIN:
        temp_score = max(temp_score, min(20.0, (TEMP_NORMAL_MIN - temp_c) * 2.0))

    if voltage_v < VOLT_NORMAL_MIN:
        volt_dev = VOLT_NORMAL_MIN - voltage_v
    elif voltage_v > VOLT_NORMAL_MAX:
        volt_dev = voltage_v - VOLT_NORMAL_MAX
    else:
        volt_dev = 0.0
    volt_score = min(20.0, (volt_dev / 8.0) * 20.0)

    if current_a <= 45.0:
        curr_score = 0.0
    else:
        curr_score = min(15.0, ((current_a - 45.0) / 60.0) * 15.0)

    ml_bonus_map = {"Normal": 0.0, "Warning": 12.0, "Critical": 25.0}
    ml_score = ml_bonus_map.get(predicted_risk, 0.0)

    total = int(round(np.clip(temp_score + volt_score + curr_score + ml_score, 0, 100)))

    return {
        "total": total,
        "temp_score": round(temp_score, 1),
        "volt_score": round(volt_score, 1),
        "curr_score": round(curr_score, 1),
        "ml_score": round(ml_score, 1),
    }


def analyze_temperature_trend(temperatures: list) -> dict:
    """
    Analyze a sequence of previous temperature readings to detect whether
    the battery temperature is continuously increasing.
    """
    if len(temperatures) < 3:
        return {
            "status": "Insufficient Data",
            "is_rising": False,
            "message": "Record at least 3 readings to run temperature trend analysis.",
            "delta_total": 0.0,
            "avg_rate": 0.0,
            "window": temperatures,
        }

    window = temperatures[-4:]
    diffs = [window[i] - window[i - 1] for i in range(1, len(window))]
    total_change = window[-1] - window[0]
    avg_rate = total_change / len(diffs)

    continuously_rising = all(d > 0 for d in diffs) and total_change >= 2.0
    continuously_falling = all(d < 0 for d in diffs) and total_change <= -2.0

    if continuously_rising:
        return {
            "status": "Rising Trend",
            "is_rising": True,
            "message": (
                "Attention! Battery temperature is continuously increasing. "
                "Please inspect the battery condition."
            ),
            "delta_total": round(total_change, 2),
            "avg_rate": round(avg_rate, 2),
            "window": window,
        }
    elif continuously_falling:
        return {
            "status": "Cooling Trend",
            "is_rising": False,
            "message": "Temperature is steadily decreasing across recent readings.",
            "delta_total": round(total_change, 2),
            "avg_rate": round(avg_rate, 2),
            "window": window,
        }
    else:
        return {
            "status": "Stable / Fluctuating",
            "is_rising": False,
            "message": "No continuous temperature rise detected in the latest readings.",
            "delta_total": round(total_change, 2),
            "avg_rate": round(avg_rate, 2),
            "window": window,
        }


def detect_abnormal_patterns(
    temp_c: float,
    voltage_v: float,
    current_a: float,
    trend_info: dict,
    prev_temp: float = None,
) -> list:
    """
    Identify unusual combinations of temperature, voltage, and current
    and return human-readable abnormal-condition alerts.
    """
    alerts = []

    high_temp = temp_c > TEMP_NORMAL_MAX
    low_temp = temp_c < TEMP_NORMAL_MIN
    unusual_volt = voltage_v < VOLT_NORMAL_MIN or voltage_v > VOLT_NORMAL_MAX
    high_curr = current_a > CURR_NORMAL_MAX

    if high_temp and unusual_volt:
        volt_type = "low voltage" if voltage_v < VOLT_NORMAL_MIN else "high voltage"
        alerts.append(
            f"Combined Anomaly: High temperature ({temp_c:.1f}°C) paired with "
            f"unusual {volt_type} ({voltage_v:.2f}V)."
        )

    if trend_info.get("is_rising") and high_curr:
        alerts.append(
            f"Combined Anomaly: Continuously rising temperature with high "
            f"current ({current_a:.1f}A). Check for overload or cooling issues."
        )

    limit_issues = []
    if temp_c > TEMP_CRITICAL:
        limit_issues.append(f"Temperature {temp_c:.1f}°C > {TEMP_CRITICAL:.0f}°C critical limit")
    elif low_temp:
        limit_issues.append(f"Temperature {temp_c:.1f}°C < {TEMP_NORMAL_MIN:.0f}°C low limit")

    if voltage_v < VOLT_CRITICAL_MIN:
        limit_issues.append(f"Voltage {voltage_v:.2f}V < {VOLT_CRITICAL_MIN:.1f}V deep-discharge limit")
    elif voltage_v > VOLT_CRITICAL_MAX:
        limit_issues.append(f"Voltage {voltage_v:.2f}V > {VOLT_CRITICAL_MAX:.1f}V overcharge limit")

    if current_a > CURR_CRITICAL:
        limit_issues.append(f"Current {current_a:.1f}A > {CURR_CRITICAL:.0f}A critical limit")

    if limit_issues:
        alerts.append("Out-of-Limit Readings: " + "; ".join(limit_issues) + ".")

    if prev_temp is not None and (temp_c - prev_temp) >= 5.0:
        alerts.append(
            f"Rapid Temperature Jump: Temperature increased by "
            f"+{temp_c - prev_temp:.1f}°C compared to the previous reading "
            f"({prev_temp:.1f}°C → {temp_c:.1f}°C)."
        )

    if not alerts:
        if high_temp:
            alerts.append(
                f"Elevated Temperature: {temp_c:.1f}°C is above the normal upper "
                f"limit of {TEMP_NORMAL_MAX:.0f}°C."
            )
        if unusual_volt:
            alerts.append(
                f"Voltage Outside Normal Range: {voltage_v:.2f}V is outside "
                f"{VOLT_NORMAL_MIN:.0f}V–{VOLT_NORMAL_MAX:.0f}V."
            )
        if high_curr:
            alerts.append(
                f"Elevated Current: {current_a:.1f}A is above the normal upper "
                f"limit of {CURR_NORMAL_MAX:.0f}A."
            )

    return alerts


def record_reading(
    model,
    temp_c: float,
    voltage_v: float,
    current_a: float,
    source: str = "Manual",
    save_to_db: bool = True,
):
    """Predict risk, compute score, optionally save to SQLite, and update session history."""
    predicted_risk = predict_risk_level(model, temp_c, voltage_v, current_a)
    score_info = calculate_risk_score(temp_c, voltage_v, current_a, predicted_risk)
    recommendation = RECOMMENDATIONS[predicted_risk]
    now = datetime.now()

    entry = {
        "Date": now.strftime("%Y-%m-%d"),
        "Time": now.strftime("%H:%M:%S"),
        "Date & Time": now.strftime("%Y-%m-%d %H:%M:%S"),
        "Source": source,
        "Temperature (°C)": round(float(temp_c), 1),
        "Voltage (V)": round(float(voltage_v), 2),
        "Current (A)": round(float(current_a), 1),
        "Predicted Risk": predicted_risk,
        "Indicative Risk Score": score_info["total"],
        "Safety Recommendation": recommendation,
    }
    if save_to_db:
        db_insert_reading(entry)
    st.session_state["history"].append(entry)
    st.session_state["last_score_breakdown"] = score_info
    return entry


def build_report_csv(history_list: list) -> bytes:
    """Create downloadable CSV bytes containing the battery safety report."""
    report_columns = [
        "Date & Time",
        "Temperature (°C)",
        "Voltage (V)",
        "Current (A)",
        "Predicted Risk",
        "Indicative Risk Score",
        "Safety Recommendation",
    ]
    df = pd.DataFrame(history_list)
    if df.empty:
        df = pd.DataFrame(columns=report_columns)
    else:
        df = df[report_columns]
    return df.to_csv(index=False).encode("utf-8")


def _extract_tree_path_steps(
    model, temp_c: float, voltage_v: float, current_a: float
) -> list:
    """
    Read the actual if/else split rules followed by the trained Decision Tree
    Classifier for the given battery readings.
    """
    if model is None or not hasattr(model, "decision_path") or not hasattr(model, "tree_"):
        return []

    input_df = pd.DataFrame([[temp_c, voltage_v, current_a]], columns=FEATURE_COLUMNS)
    input_values = input_df.iloc[0].to_dict()
    node_indicator = model.decision_path(input_df)
    leaf_id = model.apply(input_df)[0]
    tree = model.tree_

    friendly_names = {
        "Temperature_C": ("Temperature", "°C"),
        "Voltage_V": ("Voltage", "V"),
        "Current_A": ("Current", "A"),
    }

    steps = []
    for node_id in node_indicator.indices:
        if node_id == leaf_id:
            break
        feature_idx = tree.feature[node_id]
        feature_col = FEATURE_COLUMNS[feature_idx]
        threshold = float(tree.threshold[node_id])
        actual_val = float(input_values[feature_col])
        label, unit = friendly_names[feature_col]

        if actual_val <= threshold:
            steps.append(f"{label} ({actual_val:.2f}{unit}) ≤ {threshold:.2f}{unit}")
        else:
            steps.append(f"{label} ({actual_val:.2f}{unit}) > {threshold:.2f}{unit}")
    return steps


def generate_prediction_explanation(
    temp_c: float,
    voltage_v: float,
    current_a: float,
    predicted_risk: str,
    trend_info: dict = None,
    alerts: list = None,
    model=None,
) -> dict:
    """
    Build a beginner-friendly Explainable AI summary clearly separating:
    1. Decision Tree MODEL explanation (actual rule path & feature importance).
    2. Additional RULE-BASED observations (configured limits & trend checks).
    """
    # --- Parameter conditions (Rule-Based Observations) ---
    if temp_c > TEMP_CRITICAL:
        temp_cond = {
            "label": "Temperature",
            "reading": f"{temp_c:.1f} °C",
            "status": "Critical",
            "detail": (
                f"Above the {TEMP_CRITICAL:.0f}°C critical demonstration limit "
                f"(normal range: {TEMP_NORMAL_MIN:.0f}°C–{TEMP_NORMAL_MAX:.0f}°C)."
            ),
        }
    elif temp_c > TEMP_NORMAL_MAX:
        temp_cond = {
            "label": "Temperature",
            "reading": f"{temp_c:.1f} °C",
            "status": "Warning",
            "detail": (
                f"Elevated above the {TEMP_NORMAL_MAX:.0f}°C normal upper limit "
                f"(normal range: {TEMP_NORMAL_MIN:.0f}°C–{TEMP_NORMAL_MAX:.0f}°C)."
            ),
        }
    elif temp_c < TEMP_NORMAL_MIN:
        temp_cond = {
            "label": "Temperature",
            "reading": f"{temp_c:.1f} °C",
            "status": "Warning",
            "detail": (
                f"Below the {TEMP_NORMAL_MIN:.0f}°C normal lower limit "
                f"(normal range: {TEMP_NORMAL_MIN:.0f}°C–{TEMP_NORMAL_MAX:.0f}°C)."
            ),
        }
    else:
        temp_cond = {
            "label": "Temperature",
            "reading": f"{temp_c:.1f} °C",
            "status": "Normal",
            "detail": (
                f"Within the configured normal range "
                f"({TEMP_NORMAL_MIN:.0f}°C–{TEMP_NORMAL_MAX:.0f}°C)."
            ),
        }

    if voltage_v < VOLT_CRITICAL_MIN:
        volt_cond = {
            "label": "Voltage",
            "reading": f"{voltage_v:.2f} V",
            "status": "Critical",
            "detail": (
                f"Below the {VOLT_CRITICAL_MIN:.1f}V deep-discharge demonstration limit "
                f"(normal range: {VOLT_NORMAL_MIN:.0f}V–{VOLT_NORMAL_MAX:.0f}V)."
            ),
        }
    elif voltage_v > VOLT_CRITICAL_MAX:
        volt_cond = {
            "label": "Voltage",
            "reading": f"{voltage_v:.2f} V",
            "status": "Critical",
            "detail": (
                f"Above the {VOLT_CRITICAL_MAX:.1f}V overcharge demonstration limit "
                f"(normal range: {VOLT_NORMAL_MIN:.0f}V–{VOLT_NORMAL_MAX:.0f}V)."
            ),
        }
    elif voltage_v < VOLT_NORMAL_MIN:
        volt_cond = {
            "label": "Voltage",
            "reading": f"{voltage_v:.2f} V",
            "status": "Warning",
            "detail": (
                f"Slightly below the {VOLT_NORMAL_MIN:.0f}V normal lower limit "
                f"(normal range: {VOLT_NORMAL_MIN:.0f}V–{VOLT_NORMAL_MAX:.0f}V)."
            ),
        }
    elif voltage_v > VOLT_NORMAL_MAX:
        volt_cond = {
            "label": "Voltage",
            "reading": f"{voltage_v:.2f} V",
            "status": "Warning",
            "detail": (
                f"Slightly above the {VOLT_NORMAL_MAX:.0f}V normal upper limit "
                f"(normal range: {VOLT_NORMAL_MIN:.0f}V–{VOLT_NORMAL_MAX:.0f}V)."
            ),
        }
    else:
        volt_cond = {
            "label": "Voltage",
            "reading": f"{voltage_v:.2f} V",
            "status": "Normal",
            "detail": (
                f"Within the configured normal range "
                f"({VOLT_NORMAL_MIN:.0f}V–{VOLT_NORMAL_MAX:.0f}V)."
            ),
        }

    if current_a > CURR_CRITICAL:
        curr_cond = {
            "label": "Current",
            "reading": f"{current_a:.1f} A",
            "status": "Critical",
            "detail": (
                f"Above the {CURR_CRITICAL:.0f}A critical demonstration limit "
                f"(normal range: 0A–{CURR_NORMAL_MAX:.0f}A)."
            ),
        }
    elif current_a > CURR_NORMAL_MAX:
        curr_cond = {
            "label": "Current",
            "reading": f"{current_a:.1f} A",
            "status": "Warning",
            "detail": (
                f"Above the {CURR_NORMAL_MAX:.0f}A normal upper limit "
                f"(normal range: 0A–{CURR_NORMAL_MAX:.0f}A)."
            ),
        }
    else:
        curr_cond = {
            "label": "Current",
            "reading": f"{current_a:.1f} A",
            "status": "Normal",
            "detail": (
                f"Within the configured normal range "
                f"(0A–{CURR_NORMAL_MAX:.0f}A)."
            ),
        }

    # --- Additional rule-based observations (separate from ML path) ---
    rule_observations = []
    if temp_cond["status"] != "Normal":
        rule_observations.append(f"Temperature ({temp_c:.1f}°C): {temp_cond['detail']}")
    if volt_cond["status"] != "Normal":
        rule_observations.append(f"Voltage ({voltage_v:.2f}V): {volt_cond['detail']}")
    if curr_cond["status"] != "Normal":
        rule_observations.append(f"Current ({current_a:.1f}A): {curr_cond['detail']}")

    if temp_c >= 48.0 and current_a >= 65.0:
        rule_observations.append(
            f"Combined stress check: High temperature ({temp_c:.1f}°C ≥ 48°C) "
            f"together with heavy current ({current_a:.1f}A ≥ 65A)."
        )
    if temp_c >= 48.0 and (voltage_v < VOLT_NORMAL_MIN or voltage_v > VOLT_NORMAL_MAX):
        rule_observations.append(
            f"Combined stress check: High temperature ({temp_c:.1f}°C ≥ 48°C) "
            f"together with voltage outside {VOLT_NORMAL_MIN:.0f}V–{VOLT_NORMAL_MAX:.0f}V "
            f"({voltage_v:.2f}V)."
        )

    if trend_info and trend_info.get("is_rising"):
        rule_observations.append(
            f"Trend check: Recent temperature is continuously rising "
            f"(+{trend_info['delta_total']:.1f}°C across the latest readings)."
        )

    if alerts:
        for alert in alerts:
            if "Rapid Temperature Jump" in alert:
                rule_observations.append(alert)

    if not rule_observations:
        if predicted_risk == "Normal":
            rule_observations.append(
                f"All three readings—Temperature ({temp_c:.1f}°C), Voltage ({voltage_v:.2f}V), "
                f"and Current ({current_a:.1f}A)—are inside the configured normal demonstration ranges."
            )
            rule_observations.append(
                "No combined thermal, voltage, or current stress rule was triggered."
            )
        else:
            rule_observations.append(
                "Individual values sit inside the configured normal band, but the Decision Tree "
                "placed this point near a boundary learned from noisy demonstration data."
            )

    # --- Beginner-friendly explanation ---
    abnormal_params = [
        cond["label"].lower()
        for cond in (temp_cond, volt_cond, curr_cond)
        if cond["status"] != "Normal"
    ]
    if abnormal_params:
        param_text = ", ".join(abnormal_params[:-1]) + (
            f" and {abnormal_params[-1]}" if len(abnormal_params) > 1 else abnormal_params[0]
        )
    else:
        param_text = "no individual parameter"

    if predicted_risk == "Normal":
        if abnormal_params:
            simple_explanation = (
                f"The Decision Tree model classified these readings as Normal based on patterns "
                f"in the demonstration dataset, even though {param_text} is slightly outside the "
                f"configured normal range. Keep monitoring closely if readings continue to change."
            )
        else:
            simple_explanation = (
                f"With a temperature of {temp_c:.1f}°C, voltage of {voltage_v:.2f}V, and current "
                f"of {current_a:.1f}A, the battery reading sits inside the normal demonstration "
                f"ranges. Because none of the values indicate unusual stress, the Decision Tree "
                f"model predicts a Normal risk category."
            )
    elif predicted_risk == "Warning":
        simple_explanation = (
            f"The model predicts Warning because {param_text} moved outside the normal "
            f"demonstration range without reaching the severe critical region learned by the "
            f"model. This serves as an early heads-up to inspect the battery condition before "
            f"normal charging or heavy use."
        )
    else:
        simple_explanation = (
            f"The model predicts Critical because {param_text} reached levels or a combined "
            f"pattern associated with severe battery stress in the demonstration dataset. "
            f"High heat, extreme voltage, or very high current can push a lithium-ion battery "
            f"farther from safe operating limits, so immediate caution is recommended."
        )

    # --- Model Explanation (strictly from the trained Decision Tree) ---
    tree_steps = _extract_tree_path_steps(model, temp_c, voltage_v, current_a)
    feature_importance = {}
    if model is not None and hasattr(model, "feature_importances_"):
        feature_importance = {
            "Temperature (°C)": round(float(model.feature_importances_[0] * 100), 1),
            "Voltage (V)": round(float(model.feature_importances_[1] * 100), 1),
            "Current (A)": round(float(model.feature_importances_[2] * 100), 1),
        }

    return {
        "risk_category": predicted_risk,
        "temp_condition": temp_cond,
        "volt_condition": volt_cond,
        "curr_condition": curr_cond,
        "reasons": rule_observations,
        "simple_explanation": simple_explanation,
        "recommendation": RECOMMENDATIONS[predicted_risk],
        "tree_steps": tree_steps,
        "feature_importance": feature_importance,
    }


# -----------------------------------------------------------------------------
# 6. MATPLOTLIB CHART HELPERS (CLEAN WHITE THEME WITH MATCHING COLOURS)
# -----------------------------------------------------------------------------
def style_axes(ax, title: str, xlabel: str = "", ylabel: str = ""):
    """Apply pure white background, dark navy titles, and soft pink borders to Matplotlib Axes."""
    ax.set_facecolor(PLOT_BG)
    ax.set_title(title, color=NAVY_PRIMARY, fontsize=11, fontweight="bold", pad=10)
    ax.set_xlabel(xlabel, color=TEXT_MUTED, fontsize=9)
    ax.set_ylabel(ylabel, color=TEXT_MUTED, fontsize=9)
    ax.tick_params(colors=TEXT_DARK, labelsize=8.5)
    for spine in ax.spines.values():
        spine.set_color(BORDER_LIGHT)
    ax.set_axisbelow(True)
    ax.grid(True, linestyle="--", alpha=0.55, color=BORDER_LIGHT)


def plot_risk_gauge(score: int, risk_level: str):
    """Draw a clean semicircular indicative risk score gauge (0-100)."""
    fig, ax = plt.subplots(figsize=(4.4, 2.5), facecolor=CARD_WHITE)
    ax.set_facecolor(CARD_WHITE)

    # Green (Normal) / Orange (Warning) / Red (Critical)
    ax.add_patch(Wedge((0, 0), 1.0, 120, 180, width=0.24, color=RISK_COLORS["Normal"], alpha=0.92))
    ax.add_patch(Wedge((0, 0), 1.0, 60, 120, width=0.24, color=RISK_COLORS["Warning"], alpha=0.92))
    ax.add_patch(Wedge((0, 0), 1.0, 0, 60, width=0.24, color=RISK_COLORS["Critical"], alpha=0.92))

    angle_rad = np.deg2rad(180.0 - (score / 100.0) * 180.0)
    nx, ny = 0.72 * np.cos(angle_rad), 0.72 * np.sin(angle_rad)
    ax.plot([0, nx], [0, ny], color=NAVY_PRIMARY, linewidth=3.2, solid_capstyle="round", zorder=3)
    ax.scatter([0], [0], color=NAVY_PRIMARY, s=60, zorder=5)

    color = RISK_COLORS.get(risk_level, NAVY_PRIMARY)
    ax.text(
        0, 0.30, f"{score}/100", ha="center", va="center",
        fontsize=16, fontweight="bold", color=color, zorder=6,
        bbox=dict(boxstyle="round,pad=0.22", facecolor=CARD_WHITE, edgecolor=BORDER_LIGHT, linewidth=1.0),
    )
    ax.text(0, -0.14, "Indicative Demo Score", ha="center", va="center",
            fontsize=8.5, color=TEXT_MUTED)
    ax.text(-1.02, -0.12, "0", ha="center", fontsize=8, color=TEXT_MUTED)
    ax.text(1.02, -0.12, "100", ha="center", fontsize=8, color=TEXT_MUTED)

    ax.set_xlim(-1.18, 1.18)
    ax.set_ylim(-0.26, 1.12)
    ax.axis("off")
    plt.tight_layout(pad=0.2)
    return fig


def plot_temperature_trend(temperatures: list, title: str = "Battery Temperature Trend"):
    """Plot temperature over sequential readings with Warning and Critical limit lines."""
    fig, ax = plt.subplots(figsize=(7.5, 3.3), facecolor=CARD_WHITE)
    x = list(range(1, len(temperatures) + 1))

    ax.plot(x, temperatures, marker="o", linewidth=2.3, markersize=6.0,
            color=NAVY_PRIMARY, label="Temperature (°C)")
    ax.axhline(TEMP_NORMAL_MAX, color=RISK_COLORS["Warning"], linestyle="--", linewidth=1.4,
               label=f"Warning Limit ({TEMP_NORMAL_MAX:.0f}°C)")
    ax.axhline(TEMP_CRITICAL, color=RISK_COLORS["Critical"], linestyle="--", linewidth=1.4,
               label=f"Critical Limit ({TEMP_CRITICAL:.0f}°C)")

    for xi, ti in zip(x, temperatures):
        if ti > TEMP_CRITICAL:
            dot_color = RISK_COLORS["Critical"]
        elif ti > TEMP_NORMAL_MAX:
            dot_color = RISK_COLORS["Warning"]
        else:
            dot_color = RISK_COLORS["Normal"]
        ax.scatter([xi], [ti], color=dot_color, s=50, zorder=4)
        ax.text(xi, ti + 1.0, f"{ti:.1f}°C", ha="center", fontsize=7.5, color=TEXT_DARK)

    style_axes(ax, title, xlabel="Reading Sequence #", ylabel="Temperature (°C)")
    if temperatures:
        ymin = max(0, min(temperatures) - 6)
        ymax = max(max(temperatures), TEMP_CRITICAL) + 7
        ax.set_ylim(ymin, ymax)
    ax.set_xticks(x)
    ax.legend(facecolor=LIGHT_PINK_TINT, edgecolor=BORDER_LIGHT, labelcolor=TEXT_DARK,
              fontsize=8, loc="upper left")
    plt.tight_layout()
    return fig


def plot_history_panels(history_df: pd.DataFrame):
    """Plot simple 2x2 overview of Temperature, Voltage, Current, and Risk Score over time."""
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 5.6), facecolor=CARD_WHITE)
    x = list(range(1, len(history_df) + 1))

    panels = [
        (axes[0, 0], "Temperature (°C)", NAVY_PRIMARY, "Temperature Over Time", "°C",
         [(TEMP_NORMAL_MAX, RISK_COLORS["Warning"]), (TEMP_CRITICAL, RISK_COLORS["Critical"])]),
        (axes[0, 1], "Voltage (V)", PINK_ACCENT, "Voltage Over Time", "V",
         [(VOLT_NORMAL_MIN, RISK_COLORS["Warning"]), (VOLT_NORMAL_MAX, RISK_COLORS["Warning"])]),
        (axes[1, 0], "Current (A)", RISK_COLORS["Warning"], "Current Over Time", "A",
         [(CURR_NORMAL_MAX, RISK_COLORS["Warning"]), (CURR_CRITICAL, RISK_COLORS["Critical"])]),
        (axes[1, 1], "Indicative Risk Score", RISK_COLORS["Critical"], "Indicative Risk Score (0-100)", "Score",
         [(35, RISK_COLORS["Normal"]), (65, RISK_COLORS["Critical"])]),
    ]

    for ax, col, line_color, title, ylabel, lines in panels:
        values = history_df[col].tolist()
        ax.plot(x, values, marker="o", linewidth=2.1, markersize=4.5, color=line_color)
        for y_ref, ref_color in lines:
            ax.axhline(y_ref, color=ref_color, linestyle="--", linewidth=1.0, alpha=0.85)
        style_axes(ax, title, xlabel="Reading #", ylabel=ylabel)
        if col == "Indicative Risk Score":
            ax.set_ylim(0, 105)

    plt.tight_layout(pad=1.6)
    return fig


def plot_confusion_matrix_chart(cm: np.ndarray):
    """Plot a clear Confusion Matrix heatmap using soft white-to-pink tones."""
    fig, ax = plt.subplots(figsize=(5.0, 4.0), facecolor=CARD_WHITE)
    ax.set_facecolor(PLOT_BG)

    pink_cmap = LinearSegmentedColormap.from_list(
        "white_soft_pink", ["#FFFFFF", "#FAD9E0", "#E89BAE"]
    )
    im = ax.imshow(cm, cmap=pink_cmap)
    ax.set_xticks(range(len(CLASS_LABELS)))
    ax.set_yticks(range(len(CLASS_LABELS)))
    ax.set_xticklabels(CLASS_LABELS, color=TEXT_DARK, fontsize=9)
    ax.set_yticklabels(CLASS_LABELS, color=TEXT_DARK, fontsize=9)
    ax.set_xlabel("Predicted Label", color=TEXT_MUTED, fontsize=9.5, labelpad=8)
    ax.set_ylabel("Actual Label", color=TEXT_MUTED, fontsize=9.5, labelpad=8)
    ax.set_title("Confusion Matrix (Test Set)", color=NAVY_PRIMARY, fontsize=11,
                 fontweight="bold", pad=10)
    for spine in ax.spines.values():
        spine.set_color(BORDER_LIGHT)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color=NAVY_PRIMARY, fontsize=13, fontweight="bold")

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.outline.set_edgecolor(BORDER_LIGHT)
    cbar.ax.yaxis.set_tick_params(color=TEXT_MUTED)
    plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color=TEXT_DARK)
    plt.tight_layout()
    return fig


def plot_feature_importance(model):
    """Plot bar chart showing which battery parameter the Decision Tree relies on most."""
    fig, ax = plt.subplots(figsize=(5.0, 3.6), facecolor=CARD_WHITE)
    importances = model.feature_importances_ * 100
    labels = ["Temperature (°C)", "Voltage (V)", "Current (A)"]
    colors = [NAVY_PRIMARY, PINK_ACCENT, PINK_PRIMARY]

    bars = ax.bar(labels, importances, color=colors, edgecolor=BORDER_LIGHT, width=0.52)
    for bar, val in zip(bars, importances):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 1.2, f"{val:.1f}%",
                ha="center", color=NAVY_PRIMARY, fontsize=9.5, fontweight="bold")

    style_axes(ax, "Decision Tree Feature Importance", ylabel="Importance (%)")
    ax.set_ylim(0, max(importances) + 14)
    ax.grid(axis="x", visible=False)
    plt.tight_layout()
    return fig


# -----------------------------------------------------------------------------
# 7. SIMULATION GENERATOR (CLEARLY DEMONSTRATION DATA)
# -----------------------------------------------------------------------------
def generate_simulated_reading(profile: str, step: int) -> tuple:
    """
    Generate the next synthetic EV battery reading for Simulation Mode.
    Returns (temperature_c, voltage_v, current_a).
    """
    rng = np.random.default_rng()

    if profile == "Normal Driving":
        temp = float(np.clip(29.0 + rng.normal(0, 2.2), 23.0, 37.5))
        volt = float(np.clip(52.5 + rng.normal(0, 1.3), 48.0, 56.5))
        curr = float(np.clip(24.0 + rng.normal(0, 7.0), 6.0, 44.0))

    elif profile == "Gradual Escalation (Thermal Stress)":
        cycle_step = step % 8
        temp = float(np.clip(31.0 + cycle_step * 4.8 + rng.normal(0, 0.5), 29.0, 72.0))
        volt = float(np.clip(53.0 - cycle_step * 1.9 + rng.normal(0, 0.3), 39.0, 56.0))
        curr = float(np.clip(24.0 + cycle_step * 11.5 + rng.normal(0, 1.8), 12.0, 118.0))

    elif profile == "Critical Stress Event":
        temp = float(np.clip(62.0 + rng.normal(0, 4.5), 55.0, 78.0))
        volt = float(np.clip(40.2 + rng.normal(0, 1.2), 36.5, 43.0))
        curr = float(np.clip(95.0 + rng.normal(0, 8.0), 78.0, 125.0))

    else:  # Random Mixed Readings
        choice = rng.choice(["normal", "warning", "critical"], p=[0.45, 0.35, 0.20])
        if choice == "normal":
            temp = float(rng.uniform(24.0, 38.0))
            volt = float(rng.uniform(47.5, 56.8))
            curr = float(rng.uniform(8.0, 43.0))
        elif choice == "warning":
            temp = float(rng.uniform(42.0, 52.0))
            volt = float(rng.choice([rng.uniform(43.0, 45.4), rng.uniform(58.5, 60.8)]))
            curr = float(rng.uniform(48.0, 74.0))
        else:
            temp = float(rng.uniform(57.0, 74.0))
            volt = float(rng.uniform(37.5, 41.5))
            curr = float(rng.uniform(86.0, 118.0))

    return round(temp, 1), round(volt, 2), round(curr, 1)


def make_default_sim_buffer(model) -> list:
    """Create the initial 4 Normal baseline readings for the simulation graph."""
    baseline = [
        (28.5, 52.8, 18.0),
        (29.0, 52.4, 21.5),
        (29.4, 52.1, 23.0),
        (30.0, 52.0, 22.0),
    ]
    buf = []
    now = datetime.now()
    for t, v, c in baseline:
        pred = predict_risk_level(model, t, v, c)
        score = calculate_risk_score(t, v, c, pred)["total"]
        buf.append(
            {
                "Date": now.strftime("%Y-%m-%d"),
                "Time": now.strftime("%H:%M:%S"),
                "Date & Time": now.strftime("%Y-%m-%d %H:%M:%S"),
                "Source": "Simulation Baseline",
                "Temperature (°C)": t,
                "Voltage (V)": v,
                "Current (A)": c,
                "Predicted Risk": pred,
                "Indicative Risk Score": score,
                "Safety Recommendation": RECOMMENDATIONS[pred],
            }
        )
    return buf


# -----------------------------------------------------------------------------
# 8. UI COMPONENT HELPERS
# -----------------------------------------------------------------------------
def render_kpi_cards(entry: dict):
    """Display temperature, voltage, current, and risk score/category in separate cards."""
    risk = entry["Predicted Risk"]
    risk_color = RISK_COLORS.get(risk, NAVY_PRIMARY)
    score = entry["Indicative Risk Score"]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Temperature</div>
                <div class="metric-value">{entry["Temperature (°C)"]:.1f} <span class="metric-unit">°C</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Voltage</div>
                <div class="metric-value">{entry["Voltage (V)"]:.2f} <span class="metric-unit">V</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Current</div>
                <div class="metric-value">{entry["Current (A)"]:.1f} <span class="metric-unit">A</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            f"""
            <div class="metric-card" style="border-top-color:{risk_color};">
                <div class="metric-label">Risk Score &amp; Category</div>
                <div class="metric-value" style="color:{risk_color};">{score}<span class="metric-unit" style="color:{TEXT_MUTED};">/100</span> • <span style="font-size:1.15rem;">{risk}</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_recommendation_box(risk_level: str):
    """Render a clean, colour-coded Smart Safety Recommendation card."""
    color = RISK_COLORS[risk_level]
    bg = RISK_BG_COLORS[risk_level]
    border = RISK_BORDER_COLORS[risk_level]
    message = RECOMMENDATIONS[risk_level]
    st.markdown(
        f"""
        <div class="alert-card" style="background-color:{bg}; border:1px solid {border}; border-left:5px solid {color};">
            <strong style="color:{color}; font-size:1.02rem;">{risk_level} Safety Guidance</strong><br/>
            <span style="color:{TEXT_DARK};">{message}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_pattern_alerts(alerts: list):
    """Display abnormal pattern alerts or a clean all-clear banner."""
    if not alerts:
        st.markdown(
            f"""
            <div class="alert-card" style="background-color:{RISK_BG_COLORS['Normal']}; border:1px solid {RISK_BORDER_COLORS['Normal']}; border-left:4px solid {RISK_COLORS['Normal']};">
                <strong style="color:{RISK_COLORS['Normal']};">No Abnormal Patterns Detected</strong><br/>
                <span style="color:{TEXT_DARK};">Current combination of temperature, voltage, and current is within configured normal limits.</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        for alert in alerts:
            st.markdown(
                f"""
                <div class="alert-card" style="background-color:{RISK_BG_COLORS['Critical']}; border:1px solid {RISK_BORDER_COLORS['Critical']}; border-left:4px solid {RISK_COLORS['Critical']};">
                    <strong style="color:{RISK_COLORS['Critical']};">Abnormal Condition Alert:</strong> <span style="color:{TEXT_DARK};">{alert}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_prediction_explanation(explanation: dict):
    """
    Display Explainable AI section clearly distinguishing:
    - Decision Tree MODEL explanation (rule path + feature importance)
    - Additional RULE-BASED observations (configured limits & trend checks)
    """
    risk = explanation["risk_category"]
    risk_color = RISK_COLORS.get(risk, NAVY_PRIMARY)
    risk_bg = RISK_BG_COLORS.get(risk, CARD_WHITE)
    risk_border = RISK_BORDER_COLORS.get(risk, BORDER_LIGHT)

    st.markdown("#### Explainable AI — Why Was This Risk Level Predicted?")

    # Header card with Predicted Risk Category badge
    st.markdown(
        f"""
        <div class="info-card" style="border:1px solid {risk_border}; border-left:5px solid {risk_color}; background-color:{risk_bg};">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
                <div>
                    <div class="metric-label" style="margin-bottom:2px;">Predicted Risk Category</div>
                    <div style="font-size:1.35rem; font-weight:800; color:{risk_color};">{risk}</div>
                </div>
                <span class="status-badge" style="color:{risk_color}; border:1px solid {risk_color}; background-color:{CARD_WHITE};">
                    Decision Tree Output
                </span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 3 Parameter Condition Cards
    c1, c2, c3 = st.columns(3)
    for col, cond in zip(
        (c1, c2, c3),
        (
            explanation["temp_condition"],
            explanation["volt_condition"],
            explanation["curr_condition"],
        ),
    ):
        status_color = RISK_COLORS.get(cond["status"], NAVY_PRIMARY)
        with col:
            st.markdown(
                f"""
                <div class="info-card" style="border-top:4px solid {status_color}; height:100%;">
                    <div class="metric-label">{cond["label"]} Condition</div>
                    <div style="font-size:1.25rem; font-weight:800; color:{NAVY_PRIMARY}; margin:2px 0;">
                        {cond["reading"]}
                    </div>
                    <div style="font-size:0.86rem; font-weight:700; color:{status_color}; margin-bottom:6px;">
                        Status: {cond["status"]}
                    </div>
                    <div style="font-size:0.86rem; color:{TEXT_MUTED}; line-height:1.4;">
                        {cond["detail"]}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Side-by-side: MODEL Explanation vs RULE-BASED Observations
    m_col, r_col = st.columns(2)
    with m_col:
        steps_html = "".join(
            f"<li style='margin-bottom:5px; color:{TEXT_DARK};'><code>{step}</code></li>"
            for step in explanation.get("tree_steps", [])
        ) or f"<li style='color:{TEXT_MUTED};'>Rule path unavailable.</li>"

        fi = explanation.get("feature_importance", {})
        fi_line = (
            " | ".join(f"<strong>{k}:</strong> {v:.1f}%" for k, v in fi.items())
            if fi
            else "N/A"
        )
        st.markdown(
            f"""
            <div class="info-card" style="height:100%; border-top:4px solid {NAVY_PRIMARY};">
                <div class="metric-label" style="margin-bottom:6px; color:{NAVY_PRIMARY};">
                    1. Decision Tree Model Explanation (ML)
                </div>
                <p style="font-size:0.86rem; color:{TEXT_MUTED}; margin-bottom:8px;">
                    Actual <code>if/else</code> threshold checks followed by the saved model:
                </p>
                <ol style="margin:0 0 10px 0; padding-left:18px; font-size:0.86rem;">
                    {steps_html}
                </ol>
                <div style="background-color:{LIGHT_PINK_TINT}; border:1px solid {BORDER_LIGHT}; border-radius:6px; padding:8px 10px; font-size:0.82rem; color:{TEXT_DARK};">
                    <strong>Global Feature Importance:</strong><br/>{fi_line}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with r_col:
        reason_items_html = "".join(
            f"<li style='margin-bottom:6px; color:{TEXT_DARK};'>{reason}</li>"
            for reason in explanation["reasons"]
        )
        st.markdown(
            f"""
            <div class="info-card" style="height:100%; border-top:4px solid {PINK_ACCENT};">
                <div class="metric-label" style="margin-bottom:6px; color:{PINK_ACCENT};">
                    2. Additional Rule-Based Observations
                </div>
                <p style="font-size:0.86rem; color:{TEXT_MUTED}; margin-bottom:8px;">
                    Simple engineering checks based on configured demonstration limits &amp; trends:
                </p>
                <ul style="margin:0; padding-left:18px; font-size:0.88rem; line-height:1.45;">
                    {reason_items_html}
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Plain-English beginner summary
    st.markdown(
        f"""
        <div class="notice-banner">
            <strong>Simple Explanation (Beginner-Friendly):</strong><br/>
            {explanation["simple_explanation"]}
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("##### Recommended Safety Action")
    render_recommendation_box(risk)
    st.caption(
        "Note: Model explanations reflect the Decision Tree trained on synthetic demonstration data. "
        "Rule-based observations are separate safety-limit checks. This prototype has not been tested on real EV batteries."
    )


def initialize_session_state(model):
    """Initialize SQLite database, load persistent history, and set simulation defaults."""
    init_database()

    # Seed 4 initial Normal demo readings only if SQLite table is empty
    if db_count_readings() == 0:
        seed_readings = [
            (28.5, 52.8, 18.0),
            (29.0, 52.4, 21.5),
            (29.4, 52.1, 23.0),
            (30.0, 52.0, 22.0),
        ]
        st.session_state["history"] = []
        for t, v, c in seed_readings:
            record_reading(model, t, v, c, source="Initial Demo", save_to_db=True)
    elif "history" not in st.session_state:
        st.session_state["history"] = db_load_history()

    if "input_temp" not in st.session_state:
        st.session_state["input_temp"] = 30.0
    if "input_volt" not in st.session_state:
        st.session_state["input_volt"] = 52.0
    if "input_curr" not in st.session_state:
        st.session_state["input_curr"] = 22.0

    # Simulation state
    if "sim_step" not in st.session_state:
        st.session_state["sim_step"] = 0
    if "sim_running" not in st.session_state:
        st.session_state["sim_running"] = False
    if "sim_auto_count" not in st.session_state:
        st.session_state["sim_auto_count"] = 0
    if "sim_buffer" not in st.session_state:
        st.session_state["sim_buffer"] = make_default_sim_buffer(model)
    if "confirm_clear_history" not in st.session_state:
        st.session_state["confirm_clear_history"] = False


def set_preset_inputs(temp_c: float, volt_v: float, curr_a: float):
    """Callback to cleanly load preset scenario values into input sliders."""
    st.session_state["input_temp"] = float(temp_c)
    st.session_state["input_volt"] = float(volt_v)
    st.session_state["input_curr"] = float(curr_a)


# -----------------------------------------------------------------------------
# 9. MAIN APPLICATION
# -----------------------------------------------------------------------------
def main():
    apply_custom_theme()

    model = load_model()
    dataset_df = load_dataset()

    if model is None or dataset_df is None:
        st.error(
            "Model file (`battery_model.pkl`) or dataset (`battery_data.csv`) was not found. "
            "Please make sure both files exist in `D:\\EV_Guardian_AI`."
        )
        st.stop()

    initialize_session_state(model)

    history = st.session_state["history"]
    latest = history[-1] if history else None
    temps_list = [row["Temperature (°C)"] for row in history]
    trend_info = analyze_temperature_trend(temps_list)

    # --- Soft Light Pink Sidebar Navigation ---
    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <div class="sidebar-brand-title">⚡ EV GUARDIAN AI</div>
                <div class="sidebar-brand-sub">Battery Risk Prediction &amp; Early Warning</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        nav_labels = [label for label, _ in NAV_OPTIONS]
        label_to_page = dict(NAV_OPTIONS)
        selected_label = st.radio(
            "Navigation Menu",
            nav_labels,
            label_visibility="collapsed",
        )
        page = label_to_page[selected_label]

        st.divider()
        if latest:
            r_color = RISK_COLORS[latest["Predicted Risk"]]
            st.markdown(
                f"""
                <div class="sidebar-status">
                    <div style="font-size:0.72rem; text-transform:uppercase; letter-spacing:0.06em; color:{TEXT_MUTED}; font-weight:700;">
                        Latest Battery Status
                    </div>
                    <div style="font-size:1.25rem; font-weight:800; color:{r_color}; margin:3px 0;">
                        {latest["Predicted Risk"]}
                    </div>
                    <div style="font-size:0.84rem; color:{TEXT_DARK};">
                        Risk Score: {latest["Indicative Risk Score"]}/100 (Demo)
                    </div>
                    <div style="font-size:0.78rem; color:{TEXT_MUTED}; margin-top:4px;">
                        Saved readings (SQLite): {len(history)}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.download_button(
            label="📥 Download Safety Report (CSV)",
            data=build_report_csv(history),
            file_name=f"ev_guardian_safety_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            use_container_width=True,
        )
        st.caption("Educational prototype • Demonstration data only.")

    # --- Consistent Top Header Banner ---
    st.markdown(
        """
        <div class="page-banner">
            <div class="page-banner-title">EV GUARDIAN AI</div>
            <div class="page-banner-sub">
                AI-Powered Electric Vehicle Battery Thermal Runaway Risk Prediction and Early Warning System
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # -------------------------------------------------------------------------
    # SECTION 1: DASHBOARD OVERVIEW
    # -------------------------------------------------------------------------
    if page == "Dashboard Overview":
        st.markdown(
            f"""
            <div class="notice-banner">
                <strong>Welcome!</strong> EV Guardian AI is an educational AI-based battery monitoring
                system that analyzes temperature, voltage and current to identify abnormal battery
                conditions and predict risk levels as
                <strong style="color:{RISK_COLORS['Normal']};">Normal</strong>,
                <strong style="color:{RISK_COLORS['Warning']};">Warning</strong> or
                <strong style="color:{RISK_COLORS['Critical']};">Critical</strong>.
                <br/><span style="color:{TEXT_MUTED}; font-size:0.88rem;">
                Quick Start: Use the light pink menu on the left to open <strong>Battery Monitoring</strong>
                for live simulation, <strong>AI Risk Prediction</strong> to test custom values, or
                <strong>Model Performance &amp; Explainable AI</strong> to inspect how the model works.
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Latest battery snapshot cards
        st.subheader("Current Battery Snapshot")
        if latest:
            render_kpi_cards(latest)
            if trend_info["is_rising"]:
                st.warning(f"📈 {trend_info['message']}")
        else:
            st.info("No readings stored yet. Open AI Risk Prediction or Battery Monitoring to add a reading.")

        st.divider()

        # Simple, clear 3-column explanation
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(
                """
                <div class="info-card" style="height:100%;">
                    <h4>What This Project Does</h4>
                    <p style="font-size:0.92rem; margin-bottom:0;">
                        Accepts battery readings (temperature, voltage, and current), predicts the
                        risk category using a trained Decision Tree model, calculates an indicative
                        risk score (0–100), tracks temperature trends, and provides clear safety guidance.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                """
                <div class="info-card" style="height:100%;">
                    <h4>Why EV Battery Monitoring Matters</h4>
                    <p style="font-size:0.92rem; margin-bottom:0;">
                        Lithium-ion EV batteries are sensitive to overheating, overcharging, deep
                        discharging, and high current loads. Spotting unusual patterns early helps
                        users and students understand how thermal stress warnings work.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c3:
            eval_info = evaluate_loaded_model(model, dataset_df)
            st.markdown(
                f"""
                <div class="info-card" style="height:100%;">
                    <h4>How the System Works</h4>
                    <p style="font-size:0.92rem; margin-bottom:0;">
                        A Scikit-learn <strong>Decision Tree Classifier</strong> trained on
                        {eval_info['total_count']} demonstration records ({eval_info['accuracy']*100:.2f}%
                        test accuracy) works alongside rule-based trend checks and an Explainable AI
                        panel to make every prediction easy to understand.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Three Risk Categories
        st.subheader("Three Risk Categories")
        rc1, rc2, rc3 = st.columns(3)
        with rc1:
            st.markdown(
                f"""
                <div class="info-card" style="background-color:{RISK_BG_COLORS['Normal']}; border:1px solid {RISK_BORDER_COLORS['Normal']}; border-top:4px solid {RISK_COLORS['Normal']};">
                    <h4 style="color:{RISK_COLORS['Normal']} !important;">Normal</h4>
                    <p style="font-size:0.88rem; margin:0;">
                        Temp 15–40°C, Voltage 46–58V, Current 0–50A.<br/>
                        Continue routine monitoring.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with rc2:
            st.markdown(
                f"""
                <div class="info-card" style="background-color:{RISK_BG_COLORS['Warning']}; border:1px solid {RISK_BORDER_COLORS['Warning']}; border-top:4px solid {RISK_COLORS['Warning']};">
                    <h4 style="color:{RISK_COLORS['Warning']} !important;">Warning</h4>
                    <p style="font-size:0.88rem; margin:0;">
                        Readings moved outside normal limits (early stress).<br/>
                        Avoid charging until checked.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with rc3:
            st.markdown(
                f"""
                <div class="info-card" style="background-color:{RISK_BG_COLORS['Critical']}; border:1px solid {RISK_BORDER_COLORS['Critical']}; border-top:4px solid {RISK_COLORS['Critical']};">
                    <h4 style="color:{RISK_COLORS['Critical']} !important;">Critical</h4>
                    <p style="font-size:0.88rem; margin:0;">
                        Severe temperature, voltage, current, or combined stress.<br/>
                        Stop use if safe and seek EV service.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Simple 4-step Project Workflow diagram
        st.subheader("Simple Project Workflow")
        w1, w2, w3, w4 = st.columns(4)
        workflow_steps = [
            (w1, "1", "Battery Readings", "Manual sliders or simulated Temperature, Voltage & Current inputs."),
            (w2, "2", "Decision Tree AI", "Saved ML model predicts Normal, Warning or Critical."),
            (w3, "3", "Analysis & Explainable AI", "Calculates risk score (0–100), trends, patterns & explanations."),
            (w4, "4", "Alerts & History", "Shows safety guidance, saves to SQLite & exports CSV report."),
        ]
        for col, num, title, desc in workflow_steps:
            with col:
                st.markdown(
                    f"""
                    <div class="workflow-step">
                        <div class="workflow-num">{num}</div>
                        <div class="workflow-title">{title}</div>
                        <div class="workflow-desc">{desc}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.caption(
            "Note: This is an educational prototype built with synthetic demonstration data "
            "for a 48V–54V nominal light EV battery pack—not a certified real-world EV protection system."
        )

    # -------------------------------------------------------------------------
    # SECTION 2: BATTERY MONITORING (+ IMPROVED SIMULATION CONTROLS)
    # -------------------------------------------------------------------------
    elif page == "Battery Monitoring":
        st.subheader("Battery Monitoring & Live Simulation Mode")
        st.markdown(
            """
            <div class="sim-banner">
                ⚠ DEMONSTRATION DATA – Simulated readings below are synthetic values for
                educational testing, NOT actual live EV battery sensor data.
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Simulation profile & status
        p_col, s_col = st.columns([2.2, 1.0])
        with p_col:
            sim_profile = st.selectbox(
                "Simulation Scenario Profile",
                [
                    "Gradual Escalation (Thermal Stress)",
                    "Normal Driving",
                    "Critical Stress Event",
                    "Random Mixed Readings",
                ],
                help="Select how simulated battery readings change each step.",
            )
        with s_col:
            state_text = "Running" if st.session_state["sim_running"] else "Stopped"
            state_color = RISK_COLORS["Normal"] if st.session_state["sim_running"] else TEXT_MUTED
            st.markdown(
                f"""
                <div class="info-card" style="padding:10px 14px; text-align:center; margin-top:22px;">
                    <span style="font-size:0.82rem; color:{TEXT_MUTED}; font-weight:600;">Simulation Status:</span>
                    <strong style="color:{state_color}; margin-left:6px;">● {state_text}</strong>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Start / Stop / Reset / Step controls
        b1, b2, b3, b4 = st.columns(4)
        with b1:
            if st.button("▶ Start Simulation", use_container_width=True):
                st.session_state["sim_running"] = True
                st.session_state["sim_auto_count"] = 0
                t, v, c = generate_simulated_reading(sim_profile, st.session_state["sim_step"])
                st.session_state["sim_step"] += 1
                entry = record_reading(model, t, v, c, source="Simulated", save_to_db=True)
                st.session_state["sim_buffer"].append(entry)
                st.success("Simulation started (demonstration data).")
                st.rerun()
        with b2:
            if st.button("⏹ Stop Simulation", use_container_width=True):
                st.session_state["sim_running"] = False
                st.info("Simulation stopped.")
                st.rerun()
        with b3:
            if st.button("🔄 Reset Simulation", use_container_width=True):
                st.session_state["sim_running"] = False
                st.session_state["sim_step"] = 0
                st.session_state["sim_auto_count"] = 0
                st.session_state["sim_buffer"] = make_default_sim_buffer(model)
                st.success("Simulation reset to the baseline demonstration readings (SQLite history preserved).")
                st.rerun()
        with b4:
            if st.button("⏭ Step Once (+1 Reading)", use_container_width=True):
                st.session_state["sim_running"] = False
                t, v, c = generate_simulated_reading(sim_profile, st.session_state["sim_step"])
                st.session_state["sim_step"] += 1
                entry = record_reading(model, t, v, c, source="Simulated", save_to_db=True)
                st.session_state["sim_buffer"].append(entry)
                st.rerun()

        sim_buf = st.session_state["sim_buffer"]
        sim_latest = sim_buf[-1]
        sim_temps = [r["Temperature (°C)"] for r in sim_buf]
        sim_trend = analyze_temperature_trend(sim_temps)

        render_kpi_cards(sim_latest)

        # Gauge + Updating Temperature Trend Graph
        g_col, t_col = st.columns([1.15, 2.0])
        with g_col:
            fig_gauge = plot_risk_gauge(
                sim_latest["Indicative Risk Score"], sim_latest["Predicted Risk"]
            )
            st.pyplot(fig_gauge, use_container_width=True)
            plt.close(fig_gauge)

            st.progress(
                sim_latest["Indicative Risk Score"] / 100.0,
                text=f"Indicative Risk Score: {sim_latest['Indicative Risk Score']} / 100",
            )
            st.caption(
                "Indicative demonstration score only—not the actual probability of a battery fire."
            )

        with t_col:
            fig_trend = plot_temperature_trend(
                sim_temps[-12:],
                title="Updating Temperature Trend Graph (Simulated Demonstration Data)",
            )
            st.pyplot(fig_trend, use_container_width=True)
            plt.close(fig_trend)

        if sim_trend["is_rising"]:
            st.warning(f"📈 {sim_trend['message']}")

        prev_temp = sim_temps[-2] if len(sim_temps) >= 2 else None
        alerts = detect_abnormal_patterns(
            sim_latest["Temperature (°C)"],
            sim_latest["Voltage (V)"],
            sim_latest["Current (A)"],
            sim_trend,
            prev_temp=prev_temp,
        )
        st.markdown("#### Abnormal Battery Pattern Detection")
        render_pattern_alerts(alerts)

        st.markdown("#### Safety Recommendation")
        render_recommendation_box(sim_latest["Predicted Risk"])

        st.markdown("#### Recent Simulated Readings (Newest First)")
        st.dataframe(
            pd.DataFrame(sim_buf[-6:][::-1])[
                ["Date", "Time", "Temperature (°C)", "Voltage (V)",
                 "Current (A)", "Predicted Risk", "Indicative Risk Score"]
            ],
            use_container_width=True,
            hide_index=True,
        )

        # Safe bounded auto-simulation loop while Running
        if st.session_state["sim_running"]:
            if st.session_state["sim_auto_count"] < 15:
                time.sleep(1.5)
                t, v, c = generate_simulated_reading(sim_profile, st.session_state["sim_step"])
                st.session_state["sim_step"] += 1
                st.session_state["sim_auto_count"] += 1
                entry = record_reading(model, t, v, c, source="Simulated", save_to_db=True)
                st.session_state["sim_buffer"].append(entry)
                st.rerun()
            else:
                st.session_state["sim_running"] = False
                st.info("Simulation paused automatically after 15 readings. Click Start Simulation to continue.")

    # -------------------------------------------------------------------------
    # SECTION 3: AI RISK PREDICTION (WITH EXPLAINABLE AI)
    # -------------------------------------------------------------------------
    elif page == "AI Risk Prediction":
        st.subheader("AI Risk Prediction & Interactive Testing")
        st.write(
            "Adjust the sliders below or load a sample scenario, then click **Predict Risk**. "
            "Predictions come directly from the saved **Decision Tree Classifier** (`battery_model.pkl`) "
            "and are saved automatically to your local SQLite battery history."
        )

        st.markdown("##### Quick-Test Scenario Presets")
        p1, p2, p3 = st.columns(3)
        with p1:
            st.button(
                "🟢 Load Normal Scenario",
                on_click=set_preset_inputs,
                args=(30.0, 52.0, 22.0),
                use_container_width=True,
            )
        with p2:
            st.button(
                "🟠 Load Warning Scenario",
                on_click=set_preset_inputs,
                args=(47.0, 44.5, 62.0),
                use_container_width=True,
            )
        with p3:
            st.button(
                "🔴 Load Critical Scenario",
                on_click=set_preset_inputs,
                args=(64.0, 40.5, 95.0),
                use_container_width=True,
            )

        st.divider()

        in1, in2, in3 = st.columns(3)
        with in1:
            temp_input = st.slider(
                "Battery Temperature (°C)",
                min_value=10.0,
                max_value=90.0,
                step=0.5,
                key="input_temp",
                help="Normal demonstration range: 15°C to 40°C.",
            )
        with in2:
            volt_input = st.slider(
                "Battery Voltage (V)",
                min_value=34.0,
                max_value=70.0,
                step=0.1,
                key="input_volt",
                help="Normal demonstration range: 46.0V to 58.0V (48V–54V nominal pack).",
            )
        with in3:
            curr_input = st.slider(
                "Battery Current (A)",
                min_value=0.0,
                max_value=135.0,
                step=0.5,
                key="input_curr",
                help="Normal demonstration range: 0A to 50A.",
            )

        if st.button("🔍 Predict Risk", use_container_width=True):
            entry = record_reading(
                model, temp_input, volt_input, curr_input, source="Manual Test", save_to_db=True
            )
            st.session_state["last_manual_entry"] = entry
            st.success(
                f"Prediction complete: **{entry['Predicted Risk']}** "
                f"(Indicative Score: {entry['Indicative Risk Score']}/100). Saved to SQLite history."
            )

        display_entry = st.session_state.get("last_manual_entry", latest)
        if display_entry:
            st.markdown("### Prediction Result")
            render_kpi_cards(display_entry)

            breakdown = calculate_risk_score(
                display_entry["Temperature (°C)"],
                display_entry["Voltage (V)"],
                display_entry["Current (A)"],
                display_entry["Predicted Risk"],
            )

            col_g, col_b = st.columns([1.1, 1.5])
            with col_g:
                fig_g = plot_risk_gauge(breakdown["total"], display_entry["Predicted Risk"])
                st.pyplot(fig_g, use_container_width=True)
                plt.close(fig_g)
                st.progress(breakdown["total"] / 100.0)
                st.caption(
                    "Indicative demonstration risk score (0–100), NOT the actual "
                    "probability of a battery fire."
                )

            with col_b:
                st.markdown("#### Indicative Risk Score Breakdown")
                breakdown_df = pd.DataFrame(
                    [
                        {"Factor": "Temperature Contribution (max 40)", "Points": breakdown["temp_score"]},
                        {"Factor": "Voltage Deviation (max 20)", "Points": breakdown["volt_score"]},
                        {"Factor": "Current Stress (max 15)", "Points": breakdown["curr_score"]},
                        {"Factor": "ML Predicted Risk Bonus (max 25)", "Points": breakdown["ml_score"]},
                        {"Factor": "Total Indicative Score (0–100)", "Points": breakdown["total"]},
                    ]
                )
                st.dataframe(breakdown_df, use_container_width=True, hide_index=True)

            updated_temps = [r["Temperature (°C)"] for r in st.session_state["history"]]
            updated_trend = analyze_temperature_trend(updated_temps)
            prev_t = updated_temps[-2] if len(updated_temps) >= 2 else None
            alerts = detect_abnormal_patterns(
                display_entry["Temperature (°C)"],
                display_entry["Voltage (V)"],
                display_entry["Current (A)"],
                updated_trend,
                prev_temp=prev_t,
            )

            if updated_trend["is_rising"]:
                st.warning(f"📈 {updated_trend['message']}")

            st.markdown("#### Abnormal Pattern Alerts")
            render_pattern_alerts(alerts)

            st.divider()
            explanation = generate_prediction_explanation(
                display_entry["Temperature (°C)"],
                display_entry["Voltage (V)"],
                display_entry["Current (A)"],
                display_entry["Predicted Risk"],
                trend_info=updated_trend,
                alerts=alerts,
                model=model,
            )
            render_prediction_explanation(explanation)

    # -------------------------------------------------------------------------
    # SECTION 4: TEMPERATURE TREND ANALYSIS
    # -------------------------------------------------------------------------
    elif page == "Temperature Trend Analysis":
        st.subheader("Smart Temperature Trend Analysis")
        st.write(
            "Instead of checking only a single temperature value, EV Guardian AI "
            "analyzes the sequence of recent readings to detect whether battery "
            "temperature is **continuously increasing**."
        )

        btn_col1, _ = st.columns([1.8, 2.2])
        with btn_col1:
            if st.button("📈 Demo Rising Trend (32→35→39→43°C)", use_container_width=True):
                demo_seq = [
                    (32.0, 52.0, 32.0),
                    (35.0, 51.4, 42.0),
                    (39.0, 50.6, 51.0),
                    (43.0, 49.8, 58.0),
                ]
                for t, v, c in demo_seq:
                    record_reading(model, t, v, c, source="Trend Demo", save_to_db=True)
                st.success("Added 4 rising temperature demonstration readings.")
                st.rerun()

        history = st.session_state["history"]
        temps_list = [r["Temperature (°C)"] for r in history]
        trend_info = analyze_temperature_trend(temps_list)

        if trend_info["is_rising"]:
            st.error(f"🚨 {trend_info['message']}")
        elif trend_info["status"] == "Cooling Trend":
            st.success(f"❄️ {trend_info['message']}")
        else:
            st.info(f"ℹ️ {trend_info['message']}")

        m1, m2, m3 = st.columns(3)
        with m1:
            st.metric("Trend Status", trend_info["status"])
        with m2:
            st.metric("Recent Window Change", f"{trend_info['delta_total']:+.1f} °C")
        with m3:
            st.metric("Avg. Change per Reading", f"{trend_info['avg_rate']:+.2f} °C/step")

        if temps_list:
            window_text = " → ".join(f"{t:.1f}°C" for t in trend_info["window"])
            st.markdown(f"**Latest Analyzed Sequence:** `{window_text}`")

            fig_trend = plot_temperature_trend(
                temps_list, title="Session & Saved Temperature Trend Analysis"
            )
            st.pyplot(fig_trend, use_container_width=True)
            plt.close(fig_trend)

            if latest and trend_info["is_rising"] and latest["Current (A)"] > CURR_NORMAL_MAX:
                st.warning(
                    f"Abnormal Pattern: Rising temperature combined with elevated "
                    f"current ({latest['Current (A)']:.1f}A)."
                )
        else:
            st.info("No temperature readings available yet.")

    # -------------------------------------------------------------------------
    # SECTION 5: BATTERY HISTORY (SQLITE + CONFIRMATION BEFORE CLEAR)
    # -------------------------------------------------------------------------
    elif page == "Battery History":
        st.subheader("Battery History (Saved with SQLite)")
        st.write(
            "Previous battery readings are stored persistently in a local SQLite database "
            "(`battery_history.db`) so records remain available when you reopen the app."
        )

        h_col1, h_col2, h_col3 = st.columns([2.0, 1.4, 1.2])
        with h_col1:
            st.caption(f"Total saved records in SQLite: **{len(history)}**")
        with h_col2:
            st.download_button(
                label="📥 Download CSV Report",
                data=build_report_csv(history),
                file_name=f"ev_guardian_safety_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with h_col3:
            if st.button("🗑 Clear History", use_container_width=True, disabled=len(history) == 0):
                st.session_state["confirm_clear_history"] = True
                st.rerun()

        # Safe confirmation prompt before deleting SQLite records
        if st.session_state["confirm_clear_history"]:
            st.warning(
                "⚠ Are you sure you want to permanently clear all saved battery records "
                "from the local SQLite database?"
            )
            cc1, cc2, _ = st.columns([1.3, 1.0, 2.5])
            with cc1:
                if st.button("✅ Yes, Clear All Records", use_container_width=True):
                    db_clear_history()
                    st.session_state["history"] = []
                    st.session_state.pop("last_manual_entry", None)
                    st.session_state["confirm_clear_history"] = False
                    st.success("All saved battery history records have been cleared.")
                    st.rerun()
            with cc2:
                if st.button("✖ Cancel", use_container_width=True):
                    st.session_state["confirm_clear_history"] = False
                    st.info("Clear history cancelled. Your records are safe.")
                    st.rerun()

        if not history:
            st.info(
                "History is currently empty. Evaluate a reading in AI Risk Prediction "
                "or run Battery Monitoring to record new entries."
            )
        else:
            history_df = pd.DataFrame(history)

            counts = history_df["Predicted Risk"].value_counts()
            c1, c2, c3 = st.columns(3)
            with c1:
                st.metric("Normal Readings", int(counts.get("Normal", 0)))
            with c2:
                st.metric("Warning Readings", int(counts.get("Warning", 0)))
            with c3:
                st.metric("Critical Readings", int(counts.get("Critical", 0)))

            fig_hist = plot_history_panels(history_df)
            st.pyplot(fig_hist, use_container_width=True)
            plt.close(fig_hist)

            st.markdown("#### Saved Battery Readings Table (Newest First)")
            display_cols = [
                "Date",
                "Time",
                "Temperature (°C)",
                "Voltage (V)",
                "Current (A)",
                "Predicted Risk",
                "Indicative Risk Score",
                "Source",
            ]
            st.dataframe(
                history_df.iloc[::-1][display_cols],
                use_container_width=True,
                hide_index=True,
            )

    # -------------------------------------------------------------------------
    # SECTION 6: MODEL PERFORMANCE & EXPLAINABLE AI
    # -------------------------------------------------------------------------
    elif page == "Model Performance & Explainable AI":
        st.subheader("Model Performance & Explainable AI")
        eval_info = evaluate_loaded_model(model, dataset_df)

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            st.metric("Test Accuracy", f"{eval_info['accuracy']*100:.2f}%")
        with k2:
            st.metric("Total Samples", eval_info["total_count"])
        with k3:
            st.metric("Training Split (80%)", eval_info["train_count"])
        with k4:
            st.metric("Testing Split (20%)", eval_info["test_count"])

        st.caption(
            "All metrics are computed directly from the unchanged `battery_data.csv` and "
            "`battery_model.pkl` using `train_test_split(test_size=0.2, random_state=42, stratify=y)`."
        )

        cm_col, fi_col = st.columns(2)
        with cm_col:
            fig_cm = plot_confusion_matrix_chart(eval_info["confusion_matrix"])
            st.pyplot(fig_cm, use_container_width=True)
            plt.close(fig_cm)
        with fi_col:
            fig_fi = plot_feature_importance(model)
            st.pyplot(fig_fi, use_container_width=True)
            plt.close(fig_fi)

        # Clearly distinguish ML explanations from rule-based observations
        ex1, ex2 = st.columns(2)
        with ex1:
            st.markdown(
                f"""
                <div class="info-card" style="border-top:4px solid {NAVY_PRIMARY}; height:100%;">
                    <h4>What the ML Model Explains</h4>
                    <ul style="font-size:0.9rem; margin-bottom:0;">
                        <li>Uses a saved <strong>Decision Tree Classifier</strong> (<code>max_depth=6</code>).</li>
                        <li>Predicts <strong>Normal</strong>, <strong>Warning</strong>, or <strong>Critical</strong>
                            by following learned <code>if/else</code> thresholds on Temperature, Voltage, and Current.</li>
                        <li><strong>Feature importance</strong> above shows how strongly each parameter helped
                            the tree separate risk classes during training.</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with ex2:
            st.markdown(
                f"""
                <div class="info-card" style="border-top:4px solid {PINK_ACCENT}; height:100%;">
                    <h4>What Rule-Based Checks Add</h4>
                    <ul style="font-size:0.9rem; margin-bottom:0;">
                        <li>Compares each reading against clear demonstration limits (15–40°C, 46–58V, 0–50A).</li>
                        <li>Flags <strong>continuous rising temperature trends</strong> across recent readings.</li>
                        <li>Detects <strong>combined abnormal patterns</strong> (e.g., high heat with unusual voltage or current).</li>
                        <li>Computes the <strong>indicative 0–100 risk score</strong> transparently.</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("#### Per-Class Classification Report")
        rows = []
        for label in CLASS_LABELS:
            d = eval_info["report"][label]
            rows.append(
                {
                    "Risk Class": label,
                    "Precision": f"{d['precision']:.2f}",
                    "Recall": f"{d['recall']:.2f}",
                    "F1-Score": f"{d['f1-score']:.2f}",
                    "Test Support": int(d["support"]),
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        # Keep plot_tree fontsize as integer (fontsize=7)
        st.markdown("#### Decision Tree Diagram (Top 3 Levels for Readability)")
        fig_tree, ax_tree = plt.subplots(figsize=(11, 4.4), facecolor=CARD_WHITE)
        ax_tree.set_facecolor(CARD_WHITE)
        plot_tree(
            model,
            feature_names=FEATURE_COLUMNS,
            class_names=list(model.classes_),
            filled=True,
            rounded=True,
            max_depth=3,
            fontsize=7,
            ax=ax_tree,
        )
        ax_tree.set_title(
            "Trained Decision Tree Classifier (Top 3 Levels)",
            color=NAVY_PRIMARY,
            fontsize=11,
            fontweight="bold",
        )
        plt.tight_layout()
        st.pyplot(fig_tree, use_container_width=True)
        plt.close(fig_tree)

        st.markdown("#### Dataset Assumptions & Labeling Rules")
        st.markdown(
            """
            <div class="info-card">
                <p style="font-size:0.92rem;">The demonstration dataset (<code>battery_data.csv</code>)
                represents a <strong>48V–54V nominal (14S) light EV lithium-ion battery pack</strong>
                with 600 synthetic records (240 Normal, 200 Warning, 160 Critical). Small measurement
                noise is added to simulate realistic boundary readings.</p>
                <ul style="font-size:0.9rem; margin-bottom:0;">
                    <li><strong>Normal:</strong> Temperature 15–40°C, Voltage 46.0–58.0V, Current 0–50A</li>
                    <li><strong>Critical:</strong> Temperature &gt; 55°C, Voltage &lt; 42.0V or &gt; 61.5V,
                        Current &gt; 85A, OR combined stress (Temp ≥ 48°C with Current ≥ 65A or abnormal voltage)</li>
                    <li><strong>Warning:</strong> All other out-of-normal conditions between Normal and Critical</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.expander("Preview Sample Rows from battery_data.csv"):
            st.dataframe(dataset_df.head(15), use_container_width=True, hide_index=True)

    # -------------------------------------------------------------------------
    # SECTION 7: SAFETY RECOMMENDATIONS
    # -------------------------------------------------------------------------
    elif page == "Safety Recommendations":
        st.subheader("Safety Recommendations")

        if latest:
            st.markdown(f"#### Current Active Recommendation (Latest Reading: {latest['Date & Time']})")
            render_kpi_cards(latest)
            render_recommendation_box(latest["Predicted Risk"])
        else:
            st.info("No active reading available. Add a reading to see tailored safety guidance.")

        st.divider()
        st.markdown("#### Reference Guide by Risk Level")
        for lvl in CLASS_LABELS:
            render_recommendation_box(lvl)

        st.markdown(
            """
            <div class="notice-banner">
                <strong>Important Educational Disclaimer:</strong> EV Guardian AI is an
                <strong>educational early-warning prototype</strong> built with synthetic
                demonstration data. It is <strong>NOT</strong> a certified real-world EV
                battery protection system and cannot reliably predict or prevent actual
                battery fires. Always follow the official EV manufacturer's guidance and
                contact qualified service personnel if you suspect a real battery fault.
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.download_button(
            label="📥 Download Complete Battery Safety Report (CSV)",
            data=build_report_csv(history),
            file_name=f"ev_guardian_safety_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
        )


if __name__ == "__main__":
    main()
