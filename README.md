# Poverty Data Analytics & Prediction System

A Streamlit web application based on the uploaded `EntermProject` Google Colab notebook.

## Features
- Descriptive analytics: regional bar chart, regional share donut chart, poverty threshold scatterplot, and 2018/2021 comparison.
- Predictive analytics: interactive form to estimate `High_Poverty_2021`.
- Model comparison: Accuracy, Precision, Recall, F1-score, and ROC-AUC.
- ROC curve comparison and individual confusion matrices.
- Dataset explorer, missing-value summary, CSV upload, and CSV download.

## Machine learning models
1. Gaussian Naive Bayes
2. Decision Tree
3. Logistic Regression
4. Random Forest
5. Support Vector Machine (SVC)

All models use the same stratified 80/20 default train-test split (adjustable in the sidebar), random state 42, and the poverty notebook's feature columns:
`Region`, `Geo_Level`, `Threshold_2018`, `Poor_Families_2018`, `CV_2018`, `SE_2018`, `CI_Lower_2018`, `CI_Upper_2018`.

Target: `High_Poverty_2021` (binary 0/1).

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy to Streamlit Community Cloud
1. Extract this ZIP file.
2. Create a GitHub repository and upload `app.py`, `requirements.txt`, and `README.md` to the repository root.
3. Open https://share.streamlit.io/ and sign in with GitHub.
4. Choose **Create app**, select your repository and branch, and set the main file path to `app.py`.
5. Click **Deploy**.

The app downloads the default CSV from the public GitHub repository referenced in the notebook. If that source is unavailable, upload `poverty_dataset_clean.csv` through the app's sidebar.

## Important notes
- This project treats `High_Poverty_2021` as the classification target and uses the eight predictor columns listed above.
- The separate Decent Work dataset code in the notebook is not combined with this poverty model pipeline.
- Metrics shown by the app are calculated when the app trains the models on the loaded dataset. They are not hard-coded.
- Predictions are estimates for learning and analytical demonstration; they are not official government poverty classifications.
