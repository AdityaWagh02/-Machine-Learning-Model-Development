# 🤖 Machine Learning Model Development

A complete, modular ML pipeline covering data preprocessing, model training, evaluation, and prediction.

## 🛠 Tech Stack
- **Python 3.10+**
- **Scikit-learn** — Model training & evaluation
- **Pandas / NumPy** — Data manipulation
- **Matplotlib / Seaborn** — Visualizations
- **Joblib** — Model persistence

## 📁 Project Structure
```
2_ML_Project/
├── main.py                # Full pipeline entry point
├── data_preprocessing.py  # Load, clean, encode, split, scale
├── model_training.py      # Train multiple models & compare
├── prediction.py          # Load saved model & predict
└── requirements.txt
```

## 🚀 Setup & Run

```bash
cd 2_ML_Project
pip install -r requirements.txt
python main.py
```

## 🔄 Pipeline Steps
1. **Load data** – uses Iris by default; swap in any CSV
2. **Explore** – shape, dtypes, nulls, statistics
3. **Preprocess** – handle nulls, encode categoricals, scale features
4. **Train & compare** – 5 models side-by-side (Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, SVM)
5. **Evaluate best** – classification report + confusion matrix heatmap
6. **Save** – best model + scaler persisted with joblib
7. **Predict** – single-sample demo prediction

## 📊 Output Files
| File | Description |
|------|-------------|
| `best_model.pkl` | Trained best model |
| `best_model_scaler.pkl` | Fitted StandardScaler |
| `confusion_matrix.png` | Confusion matrix heatmap |
| `model_comparison.png` | Accuracy bar chart |

## 💡 Extend This Project
- Swap the Iris dataset for your own CSV
- Add cross-validation (`cross_val_score`)
- Tune hyperparameters with `GridSearchCV`
- Use TensorFlow/Keras for deep learning
- Build a Flask/FastAPI prediction API
- Deploy on Heroku / Render
