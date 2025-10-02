# 🎬 Movie Data Analysis

This project analyzes movie data (U.S. releases) using Python.  
It includes data preprocessing, visualization, and predictive modeling with regression techniques.

## 📊 Features
- Exploratory Data Analysis (EDA)
- Data normalization (StandardScaler, MinMaxScaler)
- Visualizations (histograms, scatter plots, heatmaps, bar/pie charts)
- Regression models:
  - Linear Regression
  - Support Vector Regression (linear, poly, rbf)
  - Neural Network (MLP Regressor)
- Model evaluation with R² and MSE

## 📂 Project Structure
```
movie-data-analysis/
│
├── README.md
├── requirements.txt
├── data/
│   └── Movies_US.csv
├── src/
│   ├── data_preprocessing.py
│   ├── visualization.py
│   ├── modeling.py
│   └── evaluation.py
└── results/
```

## ⚙️ Requirements
Install dependencies with:
```bash
pip install -r requirements.txt
```

## 🚀 Usage
1. Load and preprocess dataset (`src/data_preprocessing.py`)
2. Run visualizations (`src/visualization.py`)
3. Train models (`src/modeling.py`)
4. Evaluate results (`src/evaluation.py`)

---
Created as part of NGN 112: Introduction to AI & Data Science (AUS, Spring 2024)
