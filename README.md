# 📊 No-Code ML Studio (Auto-EDA & Model Benchmarker)

An interactive Streamlit web application that lets users upload any tabular CSV dataset, clean missing values, explore Matplotlib visualizations, benchmark Regression and Classification models side-by-side, and run live "what-if" predictions or export trained models.

🔗 **Live Demo:** [Add your Streamlit Cloud URL here]

## ✨ Features
- **Flexible Data Loader:** Upload any `.csv` file or test immediately with built-in sample datasets.
- **Interactive Preprocessing:** Drop irrelevant columns, handle missing values (`dropna`, mean/mode, or zero-fill), auto-encode categorical columns (`pd.get_dummies`), and download cleaned CSVs.
- **Visual EDA:** Generate Histograms, Scatter Plots, Bar Charts, and Pie Charts dynamically with Matplotlib.
- **Model Benchmarking:**
  - **Regression:** Compares `LinearRegression` vs. `PolynomialFeatures` + `LinearRegression` (`R²`, `MSE`, Actual vs. Predicted plots).
  - **Classification:** Compares `LogisticRegression` (with `StandardScaler` pipeline) vs. `DecisionTreeClassifier` (`Accuracy`, Confusion Matrix, Classification Report).
- **Live Inference & Export:** Dynamically generated prediction form with probability confidence scores (`predict_proba`) and `.pkl` model download via `joblib`.

## 🛠️ Tech Stack
- **Python**, **NumPy**, **Pandas**
- **Scikit-Learn**, **Joblib**
- **Matplotlib**, **Streamlit**

## 🚀 Run Locally
```bash
git clone https://github.com/<your-username>/ml-studio.git
cd ml-studio
python -m venv venv
# Windows PowerShell:
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```