# Lab 01: Sentiment Analysis Using Traditional Machine Learning

## 1. Laboratory Session
* **Lab Number:** Lab 01
* **Title:** Sentiment Analysis Using Traditional Machine Learning

## 2. Objective
The objective of this practical activity is to practice basic Natural Language Processing (NLP) tasks, including text preprocessing, Bag-of-Words (BoW) feature extraction, and training/evaluating a traditional machine learning model for sentiment analysis.

## 3. Tasks and Implementation
* **Dataset:** Used the `yelp_labelled.txt` file from the UCI Sentiment Labelled Sentences dataset (1,000 labelled reviews).
* **Text Preprocessing:** Converted text to lowercase, removed punctuation and unnecessary characters using Regex, stripped extra whitespace, and created a `clean_text` column.
* **Data Exploration:** Inspected positive (`1`) and negative (`0`) examples and identified the most frequently occurring words.
* **Feature Extraction & Modeling:** Split the dataset into 80% training (800 samples) and 20% testing (200 samples). Converted text into numerical features using `CountVectorizer` (Bag-of-Words with English stop words removed) and trained a Logistic Regression classifier.
* **Code:** Full implementation is available in [`notebook/Lab01_Sentiment_Analysis.ipynb`](notebook/Lab01_Sentiment_Analysis.ipynb).

## 4. Results and Evidence
* **Model Performance (Logistic Regression on 200 Test Samples):**
  * **Accuracy:** `0.7650` (76.5%)
  * **Precision:** `0.8519`
  * **Recall:** `0.6635`
  * **F1-Score:** `0.7459`
  * **Confusion Matrix Breakdown:** 84 True Negatives, 69 True Positives, 12 False Positives, and 35 False Negatives.

### Original vs. Preprocessed Text
![Text Preprocessing](screenshots/preprocessing.PNG)

### Evaluation & Confusion Matrix
![Evaluation Results](screenshots/evaluation.PNG)

### Testing with New Sentences
![New Predictions](screenshots/predictions.PNG)

## 5. Observations
* Removing punctuation, capitalization, and English stop words effectively cleaned the raw reviews (e.g., `"Wow... Loved this place."` became `"wow loved this place"`).
* The Logistic Regression model achieved high **Precision (0.8519)** for positive reviews (only 12 False Positives), meaning when it predicts a review is positive, it is usually correct. However, **Recall (0.6635)** was lower due to 35 positive reviews being misclassified as negative.
* On unseen sentences, the model accurately classified strongly polarised statements (`"amazing"`, `"great"`, `"worst"`), while classifying the neutral sentence (`"It was okay, nothing special."`) as Negative—highlighting the limitation of binary classification and Bag-of-Words models that ignore context and nuance.

## 6. Learning Outcomes
* Gained hands-on experience in cleaning and preprocessing raw text data using Python and Regex.
* Understood how to convert text into numerical representations using Bag-of-Words (`CountVectorizer`).
* Learned how to train a traditional ML classifier and interpret Accuracy, Precision, Recall, F1-Score, and Confusion Matrix results.
