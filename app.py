import customtkinter as ctk
from tkinter import messagebox
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.pyplot as plt
from IU326_IU354 import predict

class SentimentApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Naive Bayes Sentiment Analyzer")
        self.geometry("950x700")
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("dark-blue")

        self.left_frame = ctk.CTkFrame(self, width=340)
        self.left_frame.pack(side="left", fill="y", padx=(15,10), pady=15)
        self.right_frame = ctk.CTkFrame(self)
        self.right_frame.pack(side="right", fill="both", expand=True, padx=(10,15), pady=15)

        self._build_left()
        self._build_right()
        self.reviews_data = []

    def _build_left(self):
        ctk.CTkLabel(self.left_frame, text="Sentiment Controls", font=ctk.CTkFont(size=16, weight="bold")).pack(pady=(10,15))
        ctk.CTkLabel(self.left_frame, text="Single Review Input", anchor="w").pack(fill="x", padx=10)
        self.single_entry = ctk.CTkTextbox(self.left_frame, height=120)
        self.single_entry.pack(fill="x", padx=10, pady=(5,10))
        ctk.CTkButton(self.left_frame, text="Analyze Single Review", command=self.analyze_single).pack(fill="x", padx=10, pady=(0,15))
        ctk.CTkLabel(self.left_frame, text="Multiple Reviews (each line a review)", anchor="w").pack(fill="x", padx=10)
        self.batch_entry = ctk.CTkTextbox(self.left_frame, height=150)
        self.batch_entry.pack(fill="x", padx=10, pady=(5,10))
        ctk.CTkButton(self.left_frame, text="Analyze Multiple Reviews", command=self.analyze_batch).pack(fill="x", padx=10, pady=(0,10))
        ctk.CTkButton(self.left_frame, text="Clear All Results", fg_color="#ff5555", hover_color="#ff3333", command=self.clear_results).pack(fill="x", padx=10, pady=(15,0))

    def _build_right(self):
        ctk.CTkLabel(self.right_frame, text="Prediction Results", font=ctk.CTkFont(size=16, weight="bold")).pack(pady=(10,5))
        self.results_box = ctk.CTkTextbox(self.right_frame, wrap="word", height=200)
        self.results_box.pack(fill="x", padx=10, pady=(5,15))
        self.fig, (self.ax_bar, self.ax_pie) = plt.subplots(1, 2, figsize=(8, 3.5))
        plt.tight_layout()
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.right_frame)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=10, pady=(0,10))

    def analyze_single(self):
        text = self.single_entry.get("0.0", "end").strip()
        if not text:
            messagebox.showwarning("Empty Input", "Please enter a review.")
            return
        sentiment, p_pos, p_neg = predict(text)
        result = f"Review: {text}\n→ Sentiment: {sentiment} (Pos={p_pos:.2f}, Neg={p_neg:.2f})\n\n"
        self.results_box.insert("end", result)
        self.reviews_data.append((text, sentiment))
        self._update_graph()

    def analyze_batch(self):
        raw = self.batch_entry.get("0.0", "end").strip()
        if not raw:
            messagebox.showwarning("Empty Input", "Please enter one or more reviews.")
            return
        lines = [r.strip() for r in raw.split("\n") if r.strip()]
        for text in lines:
            sentiment, p_pos, p_neg = predict(text)
            self.results_box.insert("end", f"Review: {text}\n→ Sentiment: {sentiment} (Pos={p_pos:.2f}, Neg={p_neg:.2f})\n\n")
            self.reviews_data.append((text, sentiment))
        self._update_graph()

    def clear_results(self):
        self.results_box.delete("1.0", "end")
        self.reviews_data.clear()
        self.ax_bar.clear()
        self.ax_pie.clear()
        self.canvas.draw()

    def _update_graph(self):
        self.ax_bar.clear()
        self.ax_pie.clear()
        pos = sum(1 for r in self.reviews_data if r[1] == "Positive")
        neg = sum(1 for r in self.reviews_data if r[1] == "Negative")
        self.ax_bar.bar(["Positive", "Negative"], [pos, neg], color=["#2ecc71", "#e74c3c"])
        self.ax_bar.set_title("Sentiment Count")
        if pos + neg > 0:
            self.ax_pie.pie([pos, neg], labels=["Positive", "Negative"], colors=["#2ecc71", "#e74c3c"], autopct="%1.1f%%")
            self.ax_pie.set_title("Sentiment Percentage")
        else:
            self.ax_pie.text(0.5, 0.5, "No Data", ha="center", va="center")
        self.canvas.draw()

if __name__ == "__main__":
    app = SentimentApp()
    app.mainloop()
