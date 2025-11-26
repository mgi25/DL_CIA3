# sms_spam_gui.py
#
# Tkinter GUI to type an SMS and classify it as SPAM / HAM
# using the trained sms_spam_model.h5 and sms_tokenizer.json

import tkinter as tk
from tkinter import messagebox

import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import tokenizer_from_json
import json
import os

# ---------- CONFIG ----------
MODEL_PATH = "sms_spam_model.h5"
TOKENIZER_PATH = "sms_tokenizer.json"
CONFIG_PATH = "sms_config.json"

class SpamApp:
    def __init__(self, root):
        self.root = root
        self.root.title("SMS Spam Detector (NN)")

        # Load model + tokenizer + config
        if not os.path.exists(MODEL_PATH) or not os.path.exists(TOKENIZER_PATH):
            messagebox.showerror(
                "Error",
                "Model or tokenizer not found.\nRun train_sms_spam_nn.py first."
            )
            root.destroy()
            return

        self.model = tf.keras.models.load_model(MODEL_PATH)

        with open(TOKENIZER_PATH, "r", encoding="utf-8") as f:
            tokenizer_json = f.read()
        self.tokenizer = tokenizer_from_json(tokenizer_json)

        with open(CONFIG_PATH, "r") as f:
            cfg = json.load(f)
        self.max_len = int(cfg["MAX_LEN"])

        # --- UI elements ---
        # Label
        tk.Label(root, text="Enter SMS message:", font=("Arial", 12)).pack(
            anchor="w", padx=10, pady=(10, 0)
        )

        # Text box (multi-line)
        self.text_box = tk.Text(root, width=60, height=6, font=("Arial", 11))
        self.text_box.pack(padx=10, pady=5)

        # Predict button
        self.predict_btn = tk.Button(root, text="Predict", command=self.predict)
        self.predict_btn.pack(pady=(5, 0))

        # Clear button
        self.clear_btn = tk.Button(root, text="Clear", command=self.clear_text)
        self.clear_btn.pack(pady=(2, 10))

        # Result label
        self.result_label = tk.Label(root, text="", font=("Arial", 14))
        self.result_label.pack(padx=10, pady=10)

    def clear_text(self):
        self.text_box.delete("1.0", tk.END)
        self.result_label.config(text="")

    def predict(self):
        message = self.text_box.get("1.0", tk.END).strip()
        if not message:
            self.result_label.config(text="Please type a message first.")
            return

        # Encode with tokenizer
        seq = self.tokenizer.texts_to_sequences([message])
        padded = pad_sequences(seq, maxlen=self.max_len, padding="post", truncating="post")

        # Predict probability of spam
        prob = float(self.model.predict(padded, verbose=0)[0][0])

        if prob >= 0.5:
            label = "SPAM"
        else:
            label = "NOT SPAM"

        self.result_label.config(
            text=f"Prediction: {label}  (spam probability: {prob*100:.2f}%)"
        )

def main():
    root = tk.Tk()
    app = SpamApp(root)
    root.mainloop()

if __name__ == "__main__":
    main()
