# Player Engagement Analysis and Prediction

A machine learning project for analysing online gaming behaviour and classifying player engagement into **Low**, **Medium**, and **High** categories. The project combines exploratory data analysis, supervised multiclass classification, and an interactive Streamlit application that serves a trained model through a saved Joblib bundle.

| Dataset | Classification | Selected model | Reported test accuracy |
| :--- | :--- | :--- | ---: |
| 40,034 player records | 3 engagement levels | CatBoost | **92.13%** |

**Technology stack:** Python · Pandas · NumPy · Scikit-learn · LightGBM · CatBoost · Matplotlib · Seaborn · Joblib · Streamlit

---

## Contents

- [Project overview](#project-overview)
- [Dataset](#dataset)
- [Methodology and system architecture](#methodology-and-system-architecture)
- [Exploratory data analysis](#exploratory-data-analysis)
- [Model performance](#model-performance)
- [Streamlit application](#streamlit-application)
- [Repository structure](#repository-structure)
- [Installation and usage](#installation-and-usage)
- [Testing](#testing)
- [Limitations and future work](#limitations-and-future-work)
- [Data source and references](#data-source-and-references)

## Project overview

Online games generate structured information about player activity, preferences and progression. Understanding the patterns associated with engagement can support the evaluation of game balance, accessibility and the overall player experience.

This project treats engagement prediction as a multiclass classification problem. It uses demographic and gameplay-related variables to learn patterns associated with the engagement labels in the dataset. The final prediction interface enables users to enter player attributes and view the predicted engagement category and associated class probabilities.

### Objectives

- Validate and explore the player behaviour dataset.
- Examine the distribution of engagement levels and relationships among features.
- Prepare categorical and numerical predictors for machine learning.
- Compare four ensemble classification algorithms.
- Select a model based on reported evaluation metrics and persist it for inference.
- Provide an accessible web interface for making engagement predictions.

## Dataset

The project uses the `online_gaming_behavior_dataset.csv` dataset.

| Property | Value |
| :--- | ---: |
| Observations | 40,034 |
| Total columns | 13 |
| Predictor variables | 11 |
| Missing values | 0 |
| Duplicate records | 0 |
| Unique player identifiers | 40,034 |
| Target classes | 3 |

These dataset statistics are documented in the project report. The CSV was reported to contain 40,034 data rows, rather than the 40,035 observations stated in the initial presentation summary.

### Feature dictionary

| Column | Type | Description |
| :--- | :--- | :--- |
| `PlayerID` | Identifier | Unique player identifier; excluded from model inputs |
| `Age` | Numerical | Age in years |
| `Gender` | Categorical | Recorded gender category |
| `Location` | Categorical | Geographic category |
| `GameGenre` | Categorical | Preferred game genre |
| `PlayTimeHours` | Numerical | Recorded playtime in hours |
| `InGamePurchases` | Binary | Recorded purchase indicator (0 or 1) |
| `GameDifficulty` | Ordinal | Easy, Medium or Hard |
| `SessionsPerWeek` | Numerical | Number of weekly gaming sessions |
| `AvgSessionDurationMinutes` | Numerical | Average session length in minutes |
| `PlayerLevel` | Numerical | In-game progression level |
| `AchievementsUnlocked` | Numerical | Number of unlocked achievements |
| `EngagementLevel` | Target | Low, Medium or High |

### Engagement distribution

| Engagement level | Player count | Proportion |
| :--- | ---: | ---: |
| Low | 10,324 | 25.79% |
| Medium | 19,374 | 48.39% |
| High | 10,336 | 25.82% |
| **Total** | **40,034** | **100.00%** |

The Medium class is the most frequent category. Low and High have nearly equal representation. Stratified splitting is used to preserve class proportions in the training and test subsets.

## Methodology and system architecture

The project separates model development from application inference. The fitted model and its preprocessing metadata are stored together so that the application can prepare new inputs consistently with the training workflow.

```mermaid
flowchart TD
    A["Player behaviour CSV"] --> B["Validation and exploratory data analysis"]
    B --> C["Stratified 80:20 train-test split"]
    C --> D["Fit preprocessing on training data"]
    D --> E["Train Random Forest, Gradient Boosting, LightGBM and CatBoost"]
    E --> F["Evaluate on held-out test data"]
    F --> G["Select best reported model: CatBoost"]
    G --> H["Save model and preprocessing metadata with Joblib"]
    I["Streamlit player profile"] --> J["Apply saved feature encoding, order and scaling"]
    H --> J
    H --> K["Loaded trained model"]
    J --> K
    K --> L["Predicted engagement level and class probabilities"]
```

### Model-development pipeline

1. Load the dataset and validate its schema.
2. Inspect missing values, duplicates, distributions and class balance.
3. Separate the target from predictors and remove the player identifier.
4. Partition the dataset using a stratified 80:20 train–test split.
5. Fit categorical encodings and numerical preprocessing on the training subset, then apply them consistently to test inputs.
6. Train and compare Random Forest, Gradient Boosting, LightGBM and CatBoost.
7. Evaluate performance using accuracy and ROC-AUC, supplemented by class-wise diagnostics where available.
8. Save the chosen model and the preprocessing information required for inference.

### Technology stack

| Technology | Purpose |
| :--- | :--- |
| Python | Programming and application logic |
| Pandas & NumPy | Data manipulation and numerical operations |
| Matplotlib & Seaborn | Exploratory visualisation |
| Scikit-learn | Preprocessing, train–test splitting, baseline classifiers and evaluation |
| LightGBM & CatBoost | Gradient-boosting classifiers |
| Joblib | Serialization of the fitted model and preprocessing artifacts |
| Streamlit | Interactive prediction interface |
| Jupyter Notebook | Exploratory analysis and model experimentation |

## Exploratory data analysis

The project examines five main visualisations:

| Visualisation | Analysis |
| :--- | :--- |
| Age distribution | Distribution of recorded player ages |
| Game genre count plot | Representation of different game genres |
| Engagement count plot | Frequency of the three target classes |
| Playtime boxplot by engagement | Comparison of playtime distributions across classes |
| Correlation heatmap | Relationships among numerical variables |

### Key observations

- The report records no missing values or duplicate records in the analysed CSV.
- Medium engagement represents approximately half of the dataset.
- Playtime distributions overlap across engagement categories; playtime alone is not a complete indicator of engagement.
- Multiple behavioural and gameplay features are therefore considered jointly in classification.

## Model performance

The four supervised classifiers were compared in the project presentation. The following values are reproduced from the model comparison in the project report and presentation:

| Model | Reported accuracy | Reported ROC-AUC |
| :--- | ---: | ---: |
| **CatBoost** | **92.13%** | **0.9464** |
| Random Forest | 91.48% | 0.9441 |
| LightGBM | 91.27% | **0.9464** |
| Gradient Boosting | 90.75% | 0.9455 |

**Model selection:** CatBoost achieved the highest reported accuracy and tied with LightGBM on ROC-AUC, making it the selected classifier for the saved-model prediction workflow.

Accuracy measures the proportion of correct classifications. ROC-AUC summarises discrimination ability; the original multiclass AUC averaging convention was not specified in the presentation. These are historical project results, not independently reproduced benchmark scores or a guarantee of performance on new data.

## Streamlit application

The application provides a browser-based interface for predicting engagement without retraining the model on every request.

### Application features

- Structured player profile inputs for demographic and gameplay attributes.
- A saved-model loading workflow using Joblib.
- Consistent feature encoding, column ordering and scaling.
- Predicted engagement category: Low, Medium or High.
- Class probability visualisation when the model provides probabilities.
- A responsive dashboard with clear input validation and model-loading feedback.

### Prediction workflow

1. Launch the Streamlit application.
2. Enter the attributes of a player.
3. Submit the prediction form.
4. Review the predicted engagement level and class probabilities.

The saved bundle used by the styled inference app is named `engagement_model_bundle.joblib`. Keep this file next to the application script and preserve the fitted preprocessing metadata with the model.

Only load Joblib artifacts obtained from a trusted source.

## Repository structure

Suggested layout for publishing the saved-model application:

```text
Player-Engagement-Prediction/
├── app.py                             # Final Streamlit inference app
├── engagement_model_bundle.joblib     # Saved model and preprocessing metadata
├── online_gaming_behavior_dataset.csv # Original dataset, if redistribution is permitted
├── Player_Engagement.ipynb             # EDA and model-training notebook
├── randomized_player_prediction_test.csv  # Synthetic test inputs (optional)
├── requirements.txt                   # Python dependencies
├── README.md                          # Project documentation
└── .gitignore                         # Local, temporary and sensitive files
```

Use the actual name of your final notebook and application file. The instructions below assume the inference script has been named `app.py`. If retaining `styled_app.py`, substitute that filename in the run command.

## Installation and usage

### Prerequisites

- 64-bit Python 3.12 is a practical starting environment for this project on Windows.
- The package versions used for training the saved model should match the versions used for inference wherever possible.
- A trusted `engagement_model_bundle.joblib` file is required for the saved-model app.

### 1. Download the repository

Clone your repository using its GitHub URL, or download it as a ZIP and extract the project folder. Open Command Prompt from that folder.

### 2. Create a virtual environment (Windows CMD)

```cmd
py -3.12 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
```

Use the original training environment's Python version if it differs from Python 3.12.

### 3. Install the dependencies

```cmd
python -m pip install -r requirements.txt
```

If the requirements file has not yet been created, the core saved-model application dependencies can be installed with:

```cmd
python -m pip install streamlit joblib numpy pandas scikit-learn catboost
```

For notebook-based analysis and training, also install:

```cmd
python -m pip install matplotlib seaborn lightgbm jupyter
```

Pin the exact package versions from the working training environment in `requirements.txt` before sharing the saved model. A model serialized with a different version of scikit-learn or CatBoost may not load correctly.

### 4. Start the Streamlit server

Make sure the application script and model bundle are in the same directory, then run:

```cmd
python -m streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser if it does not open automatically.

### 5. Troubleshooting

| Issue | Resolution |
| :--- | :--- |
| `pip` is not recognized | Run `python -m pip` or `py -m pip` instead |
| Streamlit cannot find the app | Open CMD in the project directory and check the script filename |
| Saved model file not found | Confirm the bundle filename matches the application code |
| `No module named 'catboost'` | Install CatBoost in the same Python environment as Streamlit |
| Model compatibility or deserialization error | Match the original Python and library versions used during training |

## Testing

The randomized test CSV can be used to exercise the prediction workflow using synthetic player attributes with the same field structure as the original dataset.

- Check that valid input profiles produce one of the three engagement categories.
- Confirm that all required features are provided and prepared in the fitted feature order.
- Where probabilities are available, verify that they are finite, between 0 and 1, and sum to approximately 1.
- Exercise different categorical combinations and numeric values within the supported input ranges.

The individual prediction form can be tested using rows from the synthetic CSV. If the deployed application supports batch upload, the CSV can also be used to exercise that workflow. Randomized records are useful for functional testing, but do not by themselves establish model accuracy or generalisation.

## Limitations and future work

- Engagement categories in the supplied data are not equivalent to future churn, long-term retention or well-being.
- The target-label construction and sampling process require further documentation.
- Reproduce the model scores with a fixed, documented training configuration and environment.
- Evaluate real-world performance on independent and longitudinal datasets.
- Examine per-class performance, probability calibration and subgroup fairness.
- Extend the dashboard with validated batch inference and model interpretation visualisations.

This project is an academic prototype intended to support responsible analysis of player experience. Predictions are statistical estimates and should not be interpreted as causal conclusions or used to pressure players into longer play or greater spending.

## Data source and references

- Dataset source cited in the project presentation: [Player Engagement Analysis Prediction — Kaggle](https://www.kaggle.com/code/sulaniishara/player-engagement-analysis-prediction).
- Project documentation: *Player Engagement — Final Draft* (performance comparison, slide 15) and *Player Engagement — Project Report* (dataset checks and model performance, Tables 6.1, 6.2 and 7.1).
- [Streamlit documentation](https://docs.streamlit.io/)
- [Scikit-learn documentation](https://scikit-learn.org/stable/)
- [CatBoost documentation](https://catboost.ai/docs/)
- [LightGBM documentation](https://lightgbm.readthedocs.io/)

Check the original dataset's redistribution terms before publishing the CSV or derived artifacts. A software license should be added only after the repository owner has selected one.
