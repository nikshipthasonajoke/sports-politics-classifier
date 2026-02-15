# Sports vs Politics Text Classification

## Overview

This project implements a machine learning-based text classification system that categorizes documents into two classes:

* **Sports**
* **Politics**

The objective of this project is to explore classical Natural Language Processing (NLP) techniques and evaluate the performance of different machine learning models on a binary text classification task.

---

## Dataset

The dataset consists of:

* **40 Sports documents**
* **40 Politics documents**
* **Total: 80 documents**

Each document is stored as a single line in its respective file:

* `sports.txt`
* `politics.txt`

The dataset is balanced to ensure that both classes are equally represented.

---

## Feature Engineering

Text documents are converted into numerical features using **TF-IDF (Term Frequency–Inverse Document Frequency)**.

Configuration used:

* Unigrams and Bigrams
* `ngram_range = (1, 2)`

TF-IDF helps reduce the influence of common words while highlighting terms that are more informative for classification.

---

## Models Implemented

Three classical machine learning models were implemented and compared:

1. **Multinomial Naive Bayes**
2. **Logistic Regression**
3. **Support Vector Machine (Linear SVM)**

All models were trained using TF-IDF features.

---

## Results

| Model               | Accuracy |
| ------------------- | -------- |
| Naive Bayes         | 75.00%   |
| Logistic Regression | 62.50%   |
| SVM                 | 87.50%   |

Among the evaluated models, **SVM achieved the highest accuracy (87.5%)** on the test set.

---

## How to Run

### Step 1: Install Dependencies

Make sure Python is installed. Then install required libraries:

```
pip install numpy scikit-learn
```

### Step 2: Run the Classifier

From the project directory, execute:

```
python problem4_classifier.py
```

The script will train the models and display accuracy metrics.

---

## Project Structure

```
sports-politics-classifier/
│
├── sports.txt
├── politics.txt
├── problem4_classifier.py
├── report.pdf
├── README.md
```

---

## Limitations

* The dataset size is relatively small (80 documents).
* Short documents may limit contextual understanding.
* No deep learning models were explored.
* Performance may vary with larger or more diverse datasets.

---

## Conclusion

This project demonstrates that traditional machine learning techniques combined with TF-IDF features can effectively perform binary text classification. Among the tested models, Support Vector Machines provided the best performance on the given dataset.

---

