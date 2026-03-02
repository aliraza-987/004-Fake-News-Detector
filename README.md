# 📰 Fake News Detector

A machine learning project that detects whether a news article is Fake or Real.

## 📋 What This Project Does
- Loads 44,000+ real and fake news articles
- Cleans and processes the text data
- Trains 3 different ML models and compares them
- Includes a live detector where you paste any headline and get a prediction

## 📊 Results
| Model | Accuracy | Verdict |
|-------|----------|---------|
| Logistic Regression | 98.79% | Strong |
| Naive Bayes | 93.57% | Fast but less accurate |
| SVM | 99.52% | WINNER ✅ |

## 🛠️ Libraries Used
- pandas, numpy - for data handling
- scikit-learn - for machine learning models
- nltk - for text cleaning
- matplotlib - for graphs
- joblib - for saving the trained model

## 🚀 How To Run
1. Install libraries: `pip install pandas numpy scikit-learn nltk matplotlib joblib`
2. Run: `python main.py`
3. Paste any news headline in the live detector!