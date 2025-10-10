import csv
import math
import re
import random
from collections import defaultdict
import matplotlib.pyplot as plt

# -------------------------
# Load & balance dataset
# -------------------------
filename = "amazon_review.csv"
pos_samples, neg_samples = [], []

with open(filename, "r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        if not row.get("overall") or not row.get("reviewText"):
            continue
        rating = float(row["overall"])
        text = row["reviewText"].strip()
        if rating >= 4:
            pos_samples.append((text, "pos"))
        elif rating <= 2:
            neg_samples.append((text, "neg"))
        if len(pos_samples) >= 300 and len(neg_samples) >= 300:
            break

min_len = min(len(pos_samples), len(neg_samples))
reviews = pos_samples[:min_len] + neg_samples[:min_len]
random.shuffle(reviews)

print(f"Training samples: {len(reviews)} (pos={min_len}, neg={min_len})")

# -------------------------
# Preprocessing
# -------------------------
stopwords = {
    "the","and","for","this","that","was","with","but","are","you","not","have",
    "had","its","has","too","very","from","all","just","were","when","your","out",
    "get","can","will","they","their","what","which","who","why","how","does","did"
}

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    words = [w for w in text.split() if len(w) > 2 and w not in stopwords]
    return words

# -------------------------
# Train Naive Bayes
# -------------------------
word_freq = {"pos": defaultdict(int), "neg": defaultdict(int)}
class_counts = {"pos": 0, "neg": 0}
total_words = {"pos": 0, "neg": 0}
vocab = set()

for text, label in reviews:
    class_counts[label] += 1
    for w in clean_text(text):
        word_freq[label][w] += 1
        total_words[label] += 1
        vocab.add(w)

print(f"Vocabulary size: {len(vocab)}")

# -------------------------
# Prediction function
# -------------------------
def predict(text):
    words = clean_text(text)
    total_docs = sum(class_counts.values())
    pos_prior = (class_counts["pos"] + 1) / (total_docs + 2)
    neg_prior = (class_counts["neg"] + 1) / (total_docs + 2)
    log_pos, log_neg = math.log(pos_prior), math.log(neg_prior)

    for w in words:
        pos_prob = (word_freq["pos"][w] + 1) / (total_words["pos"] + len(vocab))
        neg_prob = (word_freq["neg"][w] + 1) / (total_words["neg"] + len(vocab))
        log_pos += math.log(pos_prob)
        log_neg += math.log(neg_prob)

    max_log = max(log_pos, log_neg)
    pos_p = math.exp(log_pos - max_log)
    neg_p = math.exp(log_neg - max_log)
    prob_pos = pos_p / (pos_p + neg_p)
    prob_neg = neg_p / (pos_p + neg_p)

    sentiment = "Positive" if prob_pos >= 0.5 else "Negative"
    return sentiment, prob_pos, prob_neg

# -------------------------
# Graph function
# -------------------------
def show_graph(reviews, gui_axes=None):
    """
    reviews: list of tuples (text, sentiment)
    gui_axes: tuple of matplotlib axes (bar_ax, pie_ax) if embedding in GUI
    """
    sentiments = [r[1] for r in reviews]
    pos_count = sentiments.count("Positive")
    neg_count = sentiments.count("Negative")

    if gui_axes:
        # Update GUI axes
        bar_ax, pie_ax = gui_axes
        bar_ax.clear()
        pie_ax.clear()

        bar_ax.bar(["Positive", "Negative"], [pos_count, neg_count], color=["green","red"])
        bar_ax.set_title("Sentiment Count")

        if pos_count + neg_count > 0:
            pie_ax.pie([pos_count, neg_count], labels=["Positive","Negative"], 
                       colors=["green","red"], autopct="%1.1f%%")
            pie_ax.set_title("Sentiment Percentage")
        else:
            pie_ax.text(0.5, 0.5, "No Data", ha="center", va="center")
    else:
        # Console mode - show separate plots
        plt.figure(figsize=(6,4))
        plt.bar(["Positive", "Negative"], [pos_count, neg_count], color=["green","red"])
        plt.title("Sentiment Distribution")
        plt.xlabel("Sentiment")
        plt.ylabel("Count")
        plt.show()

        plt.figure(figsize=(5,5))
        plt.pie([pos_count, neg_count], labels=["Positive", "Negative"], colors=["green","red"], autopct="%1.1f%%")
        plt.title("Sentiment Percentage")
        plt.show()

# -------------------------
# Console menu
# -------------------------
def menu():
    print("\nHello! This is a Naive Bayes Sentiment Analyzer")
    print("1. Test a single review")
    print("2. Analyze multiple reviews & show graph")
    print("3. Exit")

if __name__ == "__main__":
    while True:
        menu()
        choice = input("Enter choice: ").strip()

        if choice == "1":
            text = input("Enter review: ")
            sentiment, p_pos, p_neg = predict(text)
            print(f"→ Sentiment: {sentiment} (Pos={p_pos:.2f}, Neg={p_neg:.2f})")

        elif choice == "2":
            n = int(input("How many reviews? "))
            all_reviews = []
            for i in range(n):
                text = input(f"Review {i+1}: ")
                sentiment, _, _ = predict(text)
                all_reviews.append((text, sentiment))
                print(f"→ {sentiment}")
            show_graph(all_reviews)

        elif choice == "3":
            print("Exiting program. Goodbye!")
            break

        else:
            print("Invalid choice. Try again.")
