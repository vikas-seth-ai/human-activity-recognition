
from pathlib import Path
import argparse

import joblib
import numpy as np
import pandas as pd



# python scripts/create_demo_sample.py --total 30 --incorrect 6 --seed 42

# ==========================================
# 1. Configuration
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "src" / "data"

MODEL_PATH = (
    ROOT / "models" / "har_logistic_regression.joblib"
)

OUTPUT_PATH = ROOT / "app" / "sample_features.csv"

ACTIVITY_NAMES = {
    1: "WALKING",
    2: "WALKING_UPSTAIRS",
    3: "WALKING_DOWNSTAIRS",
    4: "SITTING",
    5: "STANDING",
    6: "LAYING",
}


# ==========================================
# 2. Command-line arguments
# ==========================================

parser = argparse.ArgumentParser(
    description="Generate curated HAR demo samples."
)

parser.add_argument(
    "--total",
    type=int,
    default=16,
    help="Total number of samples (default: 16)"
)

parser.add_argument(
    "--incorrect",
    type=int,
    default=4,
    help="Number of incorrectly predicted samples (default: 4)"
)

parser.add_argument(
    "--seed",
    type=int,
    default=42,
    help="Random seed for reproducibility (default: 42)"
)

args = parser.parse_args()

TOTAL_SAMPLES = args.total
INCORRECT_SAMPLES = args.incorrect
CORRECT_SAMPLES = TOTAL_SAMPLES - INCORRECT_SAMPLES

if TOTAL_SAMPLES < 1:
    parser.error("--total must be at least 1")

if INCORRECT_SAMPLES < 0 or INCORRECT_SAMPLES > TOTAL_SAMPLES:
    parser.error(
        "--incorrect must be between 0 and --total"
    )

rng = np.random.default_rng(args.seed)


# ==========================================
# 3. Load test dataset
# ==========================================

X_test = pd.read_csv(
    DATA_DIR / "X_test.txt",
    sep=r"\s+",
    header=None
)

y_test = pd.read_csv(
    DATA_DIR / "y_test.txt",
    sep=r"\s+",
    header=None
).iloc[:, 0]

if X_test.shape[1] != 561:
    raise ValueError(
        f"Expected 561 features, found {X_test.shape[1]}"
    )

if len(X_test) != len(y_test):
    raise ValueError(
        "Feature and label row counts do not match."
    )


# ==========================================
# 4. Load model and predict all test samples
# ==========================================

model = joblib.load(MODEL_PATH)

# If the model was fitted with named columns,
# preserve those names for prediction.
model_feature_names = getattr(
    model, "feature_names_in_", None
)

if model_feature_names is not None:
    model_input = X_test.copy()
    model_input.columns = model_feature_names
else:
    model_input = X_test.to_numpy()

predictions = model.predict(model_input)

comparison = pd.DataFrame({
    "actual": y_test.to_numpy(),
    "predicted": predictions
})

comparison["correct"] = (
    comparison["actual"] == comparison["predicted"]
)


# ==========================================
# 5. Separate correct and incorrect examples
# ==========================================

correct_pool = comparison[
    comparison["correct"]
]

incorrect_pool = comparison[
    ~comparison["correct"]
]

print("Available test observations:")
print(f"Correct: {len(correct_pool)}")
print(f"Incorrect: {len(incorrect_pool)}")

if CORRECT_SAMPLES > len(correct_pool):
    raise ValueError(
        f"Requested {CORRECT_SAMPLES} correct examples, "
        f"but only {len(correct_pool)} are available."
    )

if INCORRECT_SAMPLES > len(incorrect_pool):
    raise ValueError(
        f"Requested {INCORRECT_SAMPLES} incorrect examples, "
        f"but only {len(incorrect_pool)} are available."
    )


# ==========================================
# 6. Helper for balanced sampling
# ==========================================

def balanced_sample_indices(
    pool,
    count,
    activity_ids,
    random_generator
):
    """
    Select observations across the requested activities
    in round-robin order.

    This helps avoid selecting everything from one class.
    """

    buckets = {}

    for activity_id in activity_ids:

        indices = pool.index[
            pool["actual"] == activity_id
        ].to_numpy()

        buckets[activity_id] = (
            random_generator.permutation(indices).tolist()
        )

    selected = []

    while len(selected) < count:

        found_any = False

        for activity_id in activity_ids:

            if len(selected) >= count:
                break

            if buckets[activity_id]:

                selected.append(
                    buckets[activity_id].pop()
                )

                found_any = True

        if not found_any:
            break

    return selected


# ==========================================
# 7. Choose correctly classified examples
# ==========================================

correct_indices = balanced_sample_indices(
    pool=correct_pool,
    count=CORRECT_SAMPLES,
    activity_ids=list(ACTIVITY_NAMES),
    random_generator=rng
)


# ==========================================
# 8. Choose incorrectly classified examples
# ==========================================

# Prefer difficult SITTING/STANDING examples
sitting_standing_errors = incorrect_pool[
    incorrect_pool["actual"].isin([4, 5])
]

priority_count = min(
    INCORRECT_SAMPLES,
    len(sitting_standing_errors)
)

incorrect_indices = balanced_sample_indices(
    pool=sitting_standing_errors,
    count=priority_count,
    activity_ids=[4, 5],
    random_generator=rng
)

# Fill remaining slots using other real errors
remaining = (
    INCORRECT_SAMPLES - len(incorrect_indices)
)

if remaining > 0:

    remaining_pool = incorrect_pool.drop(
        index=incorrect_indices
    )

    additional_indices = balanced_sample_indices(
        pool=remaining_pool,
        count=remaining,
        activity_ids=list(ACTIVITY_NAMES),
        random_generator=rng
    )

    incorrect_indices.extend(additional_indices)


# ==========================================
# 9. Combine selected observations
# ==========================================

selected_indices = (
    correct_indices + incorrect_indices
)

if len(selected_indices) != TOTAL_SAMPLES:
    raise RuntimeError(
        "Unable to select the requested sample count."
    )

sample = X_test.loc[selected_indices].copy()

sample.columns = [
    f"feature_{i:03d}"
    for i in range(1, 562)
]

# Actual labels are metadata, not model features
sample["actual_activity"] = (
    y_test.loc[selected_indices]
    .map(ACTIVITY_NAMES)
    .to_numpy()
)

# Shuffle rows to mix correct and incorrect examples
sample = sample.sample(
    frac=1,
    random_state=args.seed
).reset_index(drop=True)


# ==========================================
# 10. Save CSV
# ==========================================

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

sample.to_csv(
    OUTPUT_PATH,
    index=False
)


# ==========================================
# 11. Display summary
# ==========================================

actual_correct = len(correct_indices)
actual_incorrect = len(incorrect_indices)

demo_accuracy = (
    actual_correct / TOTAL_SAMPLES
)

print("\nDemo dataset generated successfully!")
print("-" * 45)

print(f"Total samples: {TOTAL_SAMPLES}")
print(f"Correct predictions: {actual_correct}")
print(f"Incorrect predictions: {actual_incorrect}")
print(f"Demo accuracy: {demo_accuracy:.2%}")

print("\nActual activity distribution:")

print(
    sample["actual_activity"].value_counts()
)

print(f"\nSaved to: {OUTPUT_PATH}")
