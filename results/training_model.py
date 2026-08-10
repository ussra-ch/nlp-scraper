import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import learning_curve
from sklearn.pipeline import Pipeline


train_data = pd.read_csv("./data/bbc_news_train.csv")
test_data = pd.read_csv("./data/bbc_news_tests.csv")

print(" test rows:", len(test_data))
x_train = train_data["Text"]
y_train = train_data["Category"]
x_test = test_data["Text"]
y_test = test_data["Category"]

train_texts = set(train_data["Text"])

test_data = test_data[~test_data["Text"].isin(train_texts)]

print("Train rows:", len(train_data))
print("Clean test rows:", len(test_data))
model = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words="english")),
    ("classifier", LogisticRegression(max_iter=1000)),
])

model.fit(x_train, y_train)
predictions = model.predict(x_test)
accuracy = accuracy_score(y_test, predictions)
print("Accuracy:", accuracy)
print(classification_report(y_test, predictions))

train_sizes, train_scores, test_scores = learning_curve(
    model,
    x_train,
    y_train,
    cv=5,
    scoring="accuracy",
    train_sizes=[0.1, 0.25, 0.5, 0.75, 1.0],
)

train_scores_mean = train_scores.mean(axis=1)
test_scores_mean = test_scores.mean(axis=1)

plt.figure(figsize=(8, 5))
plt.plot(train_sizes, train_scores_mean, marker="o", label="Training accuracy")
plt.plot(train_sizes, test_scores_mean, marker="o", label="Validation accuracy")
plt.xlabel("Training examples")
plt.ylabel("Accuracy")
plt.title("Topic Classifier Learning Curves")
plt.legend()
plt.grid(True)
plt.savefig("./results/learning_curves.png")

joblib.dump(model, "./results/topic_classifier.pkl")