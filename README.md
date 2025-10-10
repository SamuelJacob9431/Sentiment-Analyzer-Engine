# Naive Bayes Sentiment Analyzer

A simple **Sentiment Analysis** project built in **pure Python** without using machine learning libraries.  
It uses a **Naive Bayes Classifier** trained on Amazon Reviews to determine whether a given review is **Positive** or **Negative**.  
The program supports both single review testing and multiple review analysis with graphical visualization.

---

## Features

- Trains a Naive Bayes Classifier from scratch
- Cleans and preprocesses text (tokenization, stopword removal)
- Predicts sentiment (Positive / Negative) for user-input reviews
- Supports both single and multiple review testing
- Generates bar and pie charts for sentiment distribution
- Works completely offline without external APIs

---

## Project Structure

Sentiment-Analysis/
  - amazon_review.csv # Dataset file (Amazon product reviews)
  - nb-classifier1.py # Main Python script with model & menu
  - README.md # Project documentation

---

## How it works:
This project implements the Naive Bayes algorithm manually using probability theory:
## P(class | words) ∝ P(class) × Π P(word_i | class)

---

## Steps:

Load and balance the dataset (positive and negative reviews).

Clean text: lowercase, remove punctuation, and filter stopwords.

Count word frequencies for each class.

Apply Laplace smoothing to handle unseen words.

Use log probabilities for numerical stability.

Convert results into normalized probability-based confidence scores.
---
## Technologies Used

1) Python 3

2) Matplotlib (for graph visualization)

3) CSV Dataset (Amazon Reviews)

Don't forget to star! :)

### Will work on this further!

branch 2 has GUI based on Customtkinter
