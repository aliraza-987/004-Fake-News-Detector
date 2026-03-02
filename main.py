print("Loading libraries...")
import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report
import joblib
import nltk
nltk.download('stopwords', quiet=True)
from nltk.corpus import stopwords

print("\nLoading dataset...")
fake = pd.read_csv('data/Fake.csv')
real = pd.read_csv('data/True.csv')
fake['label'] = 0
real['label'] = 1
df = pd.concat([fake, real], ignore_index=True)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)
print(f"Total articles: {len(df)}")
print(f"Fake articles: {len(fake)}")
print(f"Real articles: {len(real)}")

print("\nCleaning text...")
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return ' '.join(words)

df['clean_text'] = (df['title'] + ' ' + df['text']).apply(clean_text)
print("Cleaning done!")

print("\nPreparing data...")
X = df['clean_text']
y = df['label']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Training samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")

print("\nConverting text to numbers...")
vectorizer = TfidfVectorizer(max_features=10000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)
print("Done!")

print("\nTraining 3 models...")
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'Naive Bayes': MultinomialNB(),
    'SVM': LinearSVC(max_iter=2000)
}
results = {}
for name, model in models.items():
    print(f"  Training {name}...")
    model.fit(X_train_vec, y_train)
    y_pred = model.predict(X_test_vec)
    accuracy = accuracy_score(y_test, y_pred)
    results[name] = accuracy
    print(f"  {name} Accuracy: {accuracy * 100:.2f}%")

best_model_name = max(results, key=results.get)
best_accuracy = results[best_model_name]
print(f"\nBest Model: {best_model_name} with {best_accuracy * 100:.2f}% accuracy!")

print("\n--- Detailed Report ---")
best_model = models[best_model_name]
y_pred_best = best_model.predict(X_test_vec)
print(classification_report(y_test, y_pred_best, target_names=['Fake', 'Real']))

print("\nSaving model...")
joblib.dump(best_model, 'model.pkl')
joblib.dump(vectorizer, 'vectorizer.pkl')
print("Model saved!")

print("\nCreating visualizations...")
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
model_names = list(results.keys())
accuracies = [v * 100 for v in results.values()]
colors = ['#3498db', '#2ecc71', '#e74c3c']
bars = axes[0].bar(model_names, accuracies, color=colors)
axes[0].set_title('Model Accuracy Comparison', fontsize=14, fontweight='bold')
axes[0].set_ylabel('Accuracy (%)')
axes[0].set_ylim([80, 100])
for bar, acc in zip(bars, accuracies):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                f'{acc:.2f}%', ha='center', fontsize=11, fontweight='bold')
label_counts = df['label'].value_counts()
axes[1].pie(label_counts, labels=['Fake News', 'Real News'],
            autopct='%1.1f%%', colors=['#e74c3c', '#2ecc71'], startangle=90)
axes[1].set_title('Dataset Distribution', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('results.png')
print("Visualization saved!")
plt.show()

print("\n" + "="*50)
print("FAKE NEWS DETECTOR")
print("="*50)
print("Paste any news headline or article and I'll tell you if it's FAKE or REAL!")
print("Type 'quit' to exit\n")

while True:
    user_input = input("Enter news text: ")
    if user_input.lower() == 'quit':
        print("Goodbye!")
        break
    cleaned = clean_text(user_input)
    vectorized = vectorizer.transform([cleaned])
    prediction = best_model.predict(vectorized)[0]
    if prediction == 0:
        print("Result: FAKE NEWS ❌\n")
    else:
        print("Result: REAL NEWS ✅\n")

print("\nPROJECT COMPLETE!")