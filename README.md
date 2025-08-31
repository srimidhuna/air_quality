Air Quality Prediction – Machine Learning Pipeline

This project builds a Machine Learning pipeline to predict the Air Quality Index (AQI_Bucket) using environmental and city-level features. The workflow covers data preprocessing, class balancing, model comparison, and hyperparameter tuning to find the best-performing classifier.

📂 Dataset

File: city_day_balanced.csv (preprocessed & balanced version)

Target column: AQI_Bucket

Features: All other columns except city (removed to avoid leakage)

⚙️ Workflow
1. Data Cleaning

Removed irrelevant columns (e.g., city)

Handled missing values by imputation or dropping rows (depending on the proportion of missingness)

Ensured correct datatypes (e.g., numeric conversion where applicable)

2. Encoding

Target variable AQI_Bucket contained categories:

Good, Moderate, Poor, Satisfactory, Very Poor, Severe

Used Label Encoding for models like XGBoost

Used One-Hot Encoding for metrics like ROC-AUC (multi-class classification)

3. Balancing

The original dataset was imbalanced across AQI_Bucket categories

Applied resampling techniques to balance classes (oversampling minority categories)

Final dataset: city_day_balanced.csv

4. Model Training & Evaluation

Tested multiple classifiers:

Decision Tree

Random Forest

AdaBoost

Gradient Boosting

XGBoost

Metrics used for evaluation (macro/weighted averages):

Accuracy

Precision

Recall

F1-Score

ROC-AUC

5. Best Model Selection

Compared performance across all models

Selected Decision Tree as the best interpretable model (or Random Forest/XGBoost if higher accuracy was observed)

6. Hyperparameter Tuning

Applied GridSearchCV with Stratified K-Fold Cross-Validation (5 folds)

Decision Tree tuning parameters:

criterion: ["gini", "entropy"]

max_depth: [3, 5, 10, None]

min_samples_split: [2, 5, 10]

min_samples_leaf: [1, 2, 4]

7. Final Evaluation

Confusion Matrix for each fold

Single aggregated ROC Curve (average across folds)

Reported best hyperparameters and metrics

📊 Results

Multiple models were compared; Decision Tree with tuned hyperparameters gave the best balance between interpretability and performance.

Evaluation metrics per fold were stored, and best fold per metric was highlighted.

ROC Curve demonstrated strong multi-class separability.

📈 Outputs

Confusion Matrix (heatmap per fold)

Aggregated ROC Curve

Metrics per fold (Accuracy, Precision, Recall, F1, ROC-AUC)

Best parameters chosen by GridSearchCV

🚀 How to Run

Install dependencies:

pip install -r requirements.txt


Run the pipeline:

python app.py

📦 Requirements
pandas
numpy
scikit-learn
xgboost
matplotlib
seaborn


Install via:

pip install pandas numpy scikit-learn xgboost matplotlib seaborn


APP LINK: https://airquality-kcpyvcpgt6nzf8y6hdxp4r.streamlit.app/
