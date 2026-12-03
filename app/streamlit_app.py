
from pathlib import Path
import hashlib

import joblib
import numpy as np
import pandas as pd
import streamlit as st


# ==========================================
# 1. Configuration
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = BASE_DIR / "models" / "har_logistic_regression.joblib"
SAMPLE_PATH = BASE_DIR / "app" / "sample_features.csv"

ACTIVITY_NAMES = {
    1: "WALKING",
    2: "WALKING_UPSTAIRS",
    3: "WALKING_DOWNSTAIRS",
    4: "SITTING",
    5: "STANDING",
    6: "LAYING",
}

FEATURE_COLUMNS = [
    f"feature_{i:03d}"
    for i in range(1, 562)
]


# ==========================================
# 2. Load the trained model
# ==========================================

st.set_page_config(
    page_title="Human Activity Recognition",
    page_icon="🏃",
    layout="wide"
)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


st.title("Human Activity Recognition")

st.write(
    "Predict physical activities using smartphone "
    "accelerometer and gyroscope features."
)

st.caption(
    "Model: Logistic Regression | "
    "Test Accuracy: 94.98% | "
    "Macro F1: 95.00%"
)

if not MODEL_PATH.exists():
    st.error(f"Model not found: {MODEL_PATH}")
    st.stop()

model = load_model()


# ==========================================
# 3. About the model
# ==========================================

with st.expander("About this model and how to use it"):
    st.markdown("""
    This application uses a Logistic Regression model
    trained on the UCI Human Activity Recognition dataset.

    **How to use**

    1. Select sample data or upload a compatible CSV.
    2. Review the input data.
    3. Click **Run Predictions**.
    4. Review the results and download them.

    **Input requirements**

    - Exactly 561 engineered sensor features.
    - Column names: feature_001 through feature_561.
    - Optional `actual_activity` column for evaluation.
    - Raw accelerometer data is not supported directly.

    **Note:** The model can make incorrect predictions.
    """)


# ==========================================
# 4. Select input data
# ==========================================

st.subheader("1. Select Input Data")

source = st.radio(
    "Choose a data source",
    ["Try Sample Data", "Upload CSV"],
    horizontal=True
)

data = None

if source == "Try Sample Data":

    if SAMPLE_PATH.exists():

        data = pd.read_csv(SAMPLE_PATH)

        st.info(
            "This example dataset contains real UCI HAR "
            "observations, including challenging cases "
            "if the updated sample file has been generated."
        )

        st.download_button(
            label="Download Sample CSV",
            data=SAMPLE_PATH.read_bytes(),
            file_name="sample_features.csv",
            mime="text/csv"
        )

    else:
        st.warning("Sample data file not found.")

else:

    uploaded_file = st.file_uploader(
        "Upload a CSV containing 561 engineered features",
        type=["csv"]
    )

    if uploaded_file is not None:
        try:
            data = pd.read_csv(uploaded_file)

        except Exception as error:
            st.error(f"Unable to read CSV: {error}")
            st.stop()


if data is None:
    st.info("Select sample data or upload a CSV to begin.")
    st.stop()


# ==========================================
# 5. Preview input data
# ==========================================

st.subheader("2. Data Preview")

st.write(
    f"Rows: {len(data)} | Columns: {len(data.columns)}"
)

st.caption("Showing the first eight feature columns.")

st.dataframe(
    data.iloc[:5, :8],
    hide_index=True
)


# ==========================================
# 6. Validate input data
# ==========================================

if data.empty:
    st.error("The CSV contains no observations.")
    st.stop()

if data.columns.duplicated().any():
    st.error("The CSV contains duplicate column names.")
    st.stop()

expected_columns = set(FEATURE_COLUMNS)
allowed_columns = expected_columns | {"actual_activity"}

provided_columns = set(data.columns)

missing_columns = expected_columns - provided_columns
extra_columns = provided_columns - allowed_columns

if missing_columns or extra_columns:

    st.error(
        "Invalid CSV format. Expected 561 feature columns "
        "named feature_001 through feature_561, with an "
        "optional actual_activity column."
    )

    st.stop()


# Ensure correct feature order
features = data[FEATURE_COLUMNS].copy()

# Convert values to numeric
features = features.apply(
    pd.to_numeric,
    errors="coerce"
)

feature_array = features.to_numpy(dtype=float)

if not np.isfinite(feature_array).all():

    st.error(
        "The CSV contains missing, nonnumeric, "
        "or infinite feature values."
    )

    st.stop()


# Validate optional actual labels
actual_activities = None

if "actual_activity" in data.columns:

    actual_activities = (
        data["actual_activity"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    if not actual_activities.isin(ACTIVITY_NAMES.values()).all():

        st.error(
            "Invalid actual_activity labels. "
            "Use the six supported activity names."
        )

        st.stop()


# ==========================================
# 7. Run predictions on button click
# ==========================================

# Detect when input data changes
data_hash = hashlib.sha256(
    pd.util.hash_pandas_object(
        data, index=True
    ).to_numpy().tobytes()
).hexdigest()

input_id = f"{source}:{data_hash}"

# Clear previous predictions if input changed
if st.session_state.get("input_id") != input_id:

    st.session_state["input_id"] = input_id
    st.session_state["prediction_results"] = None


if st.button("Run Predictions", type="primary"):

    # Preserve feature names if the model was fitted
    # using a named Pandas DataFrame
    model_columns = getattr(
        model, "feature_names_in_", None
    )

    if model_columns is not None:
        model_input = features.copy()
        model_input.columns = model_columns
    else:
        model_input = feature_array

    predictions = model.predict(model_input)

    predicted_activities = [
        ACTIVITY_NAMES[int(label)]
        for label in predictions
    ]

    results = pd.DataFrame({
        "Sample": range(1, len(predictions) + 1),
        "Predicted Activity": predicted_activities
    })

    # Include actual labels when available
    if actual_activities is not None:

        results["Actual Activity"] = (
            actual_activities.to_numpy()
        )

        results["Status"] = np.where(
            results["Predicted Activity"]
            == results["Actual Activity"],
            "Correct",
            "Incorrect"
        )

    st.session_state["prediction_results"] = results


# ==========================================
# 8. Display prediction results
# ==========================================

results = st.session_state["prediction_results"]

if results is None:
    st.info("Click Run Predictions to classify the data.")
    st.stop()


st.subheader("3. Prediction Results")

st.success(
    f"Successfully classified {len(results)} observations."
)

st.dataframe(
    results,
    hide_index=True
)


# ==========================================
# 9. Evaluate predictions (if labels exist)
# ==========================================

if "Status" in results.columns:

    correct_count = (
        results["Status"] == "Correct"
    ).sum()

    incorrect_count = (
        results["Status"] == "Incorrect"
    ).sum()

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Correct Predictions",
        int(correct_count)
    )

    col2.metric(
        "Incorrect Predictions",
        int(incorrect_count)
    )

    col3.metric(
        "Sample Accuracy",
        f"{correct_count / len(results):.1%}"
    )

    st.caption(
        "This curated example dataset deliberately includes "
        "difficult observations. Its accuracy is not "
        "representative of the full test-set accuracy."
    )

else:

    st.info(
        "No actual labels were provided. "
        "Predictions are available, but correctness "
        "cannot be evaluated."
    )


# ==========================================
# 10. Activity distribution
# ==========================================

st.subheader("4. Activity Distribution")

counts = (
    results["Predicted Activity"]
    .value_counts()
    .reindex(
        list(ACTIVITY_NAMES.values()),
        fill_value=0
    )
)

chart_data = (
    counts.rename_axis("Activity")
    .reset_index(name="Count")
)

st.bar_chart(
    chart_data,
    x="Activity",
    y="Count"
)


# ==========================================
# 11. Download prediction results
# ==========================================

st.download_button(
    label="Download Predictions CSV",
    data=results.to_csv(index=False).encode("utf-8"),
    file_name="har_predictions.csv",
    mime="text/csv"
)
