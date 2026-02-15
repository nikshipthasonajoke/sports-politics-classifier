"""
Sports vs Politics Text Classification
Assignment 1 – Problem 4
"""

import os
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report


def load_data():
    texts = []
    labels = []

    with open("sports.txt", "r", encoding="utf-8") as f:
        for line in f:
            texts.append(line.strip())
            labels.append("SPORTS")

    with open("politics.txt", "r", encoding="utf-8") as f:
        for line in f:
            texts.append(line.strip())
            labels.append("POLITICS")

    return texts, labels


def evaluate_model(model, X_train, X_test, y_train, y_test, name):
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    acc = accuracy_score(y_test, predictions)

    print(f"\n{name} Accuracy: {acc:.4f}")
    print(classification_report(y_test, predictions))


def main():
    texts, labels = load_data()

    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42
    )

    # TF-IDF Features
    vectorizer = TfidfVectorizer(ngram_range=(1, 2))
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    # Model 1: Naive Bayes
    nb = MultinomialNB()
    evaluate_model(nb, X_train_vec, X_test_vec, y_train, y_test, "Naive Bayes")

    # Model 2: Logistic Regression
    lr = LogisticRegression(max_iter=1000)
    evaluate_model(lr, X_train_vec, X_test_vec, y_train, y_test, "Logistic Regression")

    # Model 3: Support Vector Machine
    svm = LinearSVC()
    evaluate_model(svm, X_train_vec, X_test_vec, y_train, y_test, "SVM")


if __name__ == "__main__":
    main()
