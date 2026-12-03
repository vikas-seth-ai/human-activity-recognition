# Human Activity Recognition
A machine learning project that classifies human physical activities using smartphone accelerometer and gyroscope data.

## The Problem
Recognizing six human activities using smartphone sensor data. These activities include:
- Walking
- Walking Upstairs
- Walking Downstairs
- Sitting
- Standing
- Laying

Human Activity Recognition can be used in fitness tracking, health monitoring and context-aware smart devices.

## The Dataset
This project uses UCI HAR (Human Activity Recognition Using Smartphone Dataset).

| Property| Value|
|:---|:---|
|Total Samples|10,299|
|Training samples|7,352|
|Test Samples|2,947|
|Participants|30|
|Features| 561 engineered numerical features|
|Target| 6 activity classes|

The features were derived from smartphone accelerometer and gyroscope measurements.

The dataset includes predefined training and test sets, with different participants in each set.
**Note**: The raw dataset is not included in this repository. Download it from the UCI website using the link below.

Link to the Dataset:
[UCI HAR Dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones).


## The Methodology
#### EDA
- Examining Activity Distributions.
- Checking missing values and feature ranges.
- Comparing selected sensor features across activites.
- IDentifying potentially difficult activity classifications.

#### Model Training
- Logistic Regression, using a StandardScaler pipeline.
- Random Forest Classifier

#### Model Validation
- Used 5-fold GroupKFold cross-validation.
- Groups were derived using participant ID.
GroupKFold ensures that data from the same participant does not appear in both training and validation sets within the same fold. This helps evaluate how well the model generalizes to unseen participants.

#### Hyperparameter Tunning
Used GridSearchCV to experiment with:
- Regularization strength (C) for Logistic Regressionion.
- Maximum tree depth and minimum leaf size for Random Forest.

The best models were subsequently evaluated using the official held-out test set.

## Results
#### Final Test Set Performance
|Model|Accuacy|Macro F1|
|---|---|---|
|**Logistic Regression**|**94.98%**|**95.00%**|
|Random Forest|92.30%|92.09%|


#### Model Evaluation

The confusion matrix highlights the activities
that were most frequently misclassified.

![Logistic Regression Confusion Matrix](reports/figures/logistic_regression_test_confusion_matrix.png)

#### Key Findings
- Logistic Regressionion outperformed Random Forest on both cross-validation and final test evaluation.
- SITTING and STANDING were among the most difficult activities to distinguish.
- LAYING has the highest accuracy. 
- SITTING and STANDING remained the most challenging activities to distinguish.
- Hyperparamter tunning produced only modest improvements.

## Project Structure
```
human-activity-recognition/
├── notebooks/
│   ├── 01_eda.ipynb
│   └── 02_classical_ml.ipynb
├── models/
│   └── har_logistic_regression.joblib
├── reports/
│   └── figures/
├── requirements.txt
├── .gitignore
└── README.md
```

**Notebooks**:
- 01_eda.ipynb — Dataset exploration, visualization, and data-quality analysis.
- 02_classical_ml.ipynb — Model training, cross-validation, tuning, and final evaluation.

The saved Logistic Regression model includes its preprocessing pipeline.

## Live Demo

Try the interactive Human Activity Recognition application:

**[Launch Streamlit App](https://human-activity-recognition-using-smartphones.streamlit.app/)**

The application allows users to:
- Explore sample sensor data.
- Run activity predictions.
- Compare predictions against actual activities.
- Examine correctly and incorrectly classified observations.
- Upload compatible CSV files and download predictions.

**Note:** The sample dataset is deliberately curated to include
challenging observations. Its accuracy does not represent the
model's overall test accuracy of 94.98%.


## How to Reproduce

#### Clone the Repository
```bash
git clone https://github.com/vikas-seth-ai/human-activity-recognition.git
cd human-activity-recognition
```

#### Create a Python virtual environment and install dependencies
```
python -m venv .venv
source .venv/bin/activate

python -m pip install -r requirements.txt
```
#### Download the Dataset

Download the [UCI HAR Dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones).

Place the dataset files under `src/data`
```
activity_labels.txt
features.txt
subject_test.txt
subject_train.txt
X_test.txt
X_train.txt
y_test.txt
y_train.txt
```

#### Run the notebooks

Open the project in VS Code with Jupyter support and select the project's Python environment.

Execute the notebooks in this order:


- [01_eda.ipynb](notebooks/01_eda.ipynb) — Dataset exploration and visualization.
- [02_classical_ml.ipynb](notebooks/02_classical_ml.ipynb) — Model training and evaluation.


Run them with the working directory set to notebooks/, matching the relative dataset paths used by the project.

## Future enhancements: 
- [ ] Build an interactive Streamlit application for activity prediction.
- [ ] Train a 1D Convolutional Neural Network (CNN) on raw sensor signals using PyTorch.
- [ ] Compare classical machine learning with deep learning approaches.
- [ ] Explore live sensor-based activity prediction.


