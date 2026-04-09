# 📄 Resume Classification using Machine Learning

An end-to-end NLP and Machine Learning project that automatically classifies resumes into job categories using text processing, exploratory data analysis, and multiple classification algorithms.

---

## 📌 Problem Statement

Recruiters spend hours manually screening resumes. This project builds an automated pipeline to:
- Extract and clean text from raw resume documents
- Analyze resume patterns (skills, experience, education)
- Classify resumes into job categories using ML models
- Deploy the best model via a Flask web API

---

## 🗂️ Project Structure

```
├── resume_classification_eda.ipynb   # Phase 1-8: Full EDA pipeline
├── Model_Building.ipynb              # 9 ML models + evaluation
├── app.py                            # Flask API for deployment
├── logistic_model.pkl                # Saved best model
├── scaler.pkl                        # Saved scaler
├── Resumes.zip                       # Raw resume dataset (.docx files)
└── README.md
```

---

## 🔍 EDA Pipeline (8 Phases)

### Phase 1 — Data Loading
- Loaded raw `.doc` and `.docx` resume files from folder structure
- Converted `.doc` files to `.docx` using Python automation
- Extracted full text from each resume into a structured DataFrame

### Phase 2 — Text Cleaning
- Converted text to lowercase
- Removed punctuation, numbers, tabs, newlines
- Removed English stopwords using NLTK

### Phase 3 — Keyword & Skill Analysis
- Extracted top 20 most frequent words across all resumes
- Generated **Word Cloud** visualization of resume keywords
- Tracked 50+ technical skills (Python, SQL, TensorFlow, React, etc.)

### Phase 4 — Technical Skills Analysis
- Counted skill frequency across all resumes
- Visualized top 20 in-demand technical skills using Seaborn bar chart

### Phase 5 — Experience Extraction
- Used Regex to extract years of experience from resume text
- Analyzed experience distribution using boxplots and scatter plots

### Phase 6 — Education Extraction
- Extracted education levels (B.Tech, MBA, PhD, etc.)
- Visualized education distribution using Plotly pie chart

### Phase 7 — Job Title Extraction
- Identified job roles mentioned in resumes
- Tracked roles like Data Analyst, Software Engineer, ML Engineer etc.

### Phase 8 — Resume Clustering
- Applied **TF-IDF Vectorization** (1500 features)
- Used **KMeans Clustering** with elbow method + silhouette scoring
- Grouped resumes into 4 clusters
- Visualized clusters using **PCA** (2D and 3D projections)

---

## 🤖 Model Building & Comparison

9 classification models were trained and compared using **TF-IDF + 75/25 train-test split**:

| Model | Description |
|-------|-------------|
| KNN Classifier | K=41 neighbors |
| Decision Tree | Gini criterion |
| Random Forest | 200 estimators |
| SVM | RBF kernel |
| Logistic Regression | ✅ Best performer |
| Bagging Classifier | KNN base |
| AdaBoost | 100 estimators |
| Gradient Boosting | 100 estimators, lr=1.0 |
| Naive Bayes | Multinomial |

All models evaluated on: **Accuracy, Precision, Recall, F1-Score, Confusion Matrix**

---

## 🚀 Flask Deployment

The best model (Logistic Regression) is deployed as a REST API using Flask.

### Run the app:
```bash
pip install -r requirements.txt
python app.py
```

### API Endpoint:
```
POST /predict
Content-Type: application/json

{
  "features": [...]
}
```

### Response:
```json
{
  "prediction": 3
}
```

---

## 🛠️ Tech Stack

| Category | Tools |
|----------|-------|
| Language | Python |
| NLP | NLTK, TF-IDF, Regex |
| ML | Scikit-learn, XGBoost |
| Visualization | Matplotlib, Seaborn, Plotly, WordCloud |
| Deployment | Flask, Joblib |
| Data | python-docx, pandas, numpy |

---

## ⚙️ Installation

```bash
# Clone the repo
git clone https://github.com/casca0106/resume-classification
cd resume-classification

# Install dependencies
pip install -r requirements.txt

# Run EDA notebook
jupyter notebook resume_classification_eda.ipynb

# Run Model Building notebook
jupyter notebook Model_Building.ipynb

# Run Flask app
python app.py
```

---

## 📋 Requirements

```
flask
joblib
numpy
pandas
scikit-learn
xgboost
nltk
matplotlib
seaborn
plotly
wordcloud
python-docx
```

---

## 👩‍💻 Author

**Tanmayee Chaudhari**
B.Tech Data Science | 2025
[LinkedIn](https://linkedin.com/in/tanmayee-chaudhari-708939229) | [GitHub](https://github.com/casca0106)
