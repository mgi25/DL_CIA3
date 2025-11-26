# train_sms_spam_uci.py
#
# Reads the original UCI file "SMSSpamCollection",
# trains a small NN, and saves:
#   - sms_spam_model.h5
#   - sms_tokenizer.json
#   - sms_config.json

import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, GlobalAveragePooling1D, Dense
from tensorflow.keras.preprocessing.text import Tokenizer, tokenizer_from_json
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.model_selection import train_test_split
import json

# -------- CONFIG --------
DATA_PATH = "SMSSpamCollection.txt"   # file you downloaded from UCI
NUM_WORDS = 10000
OOV_TOKEN = "<OOV>"
MAX_LEN = 50
TEST_SIZE = 0.2
RANDOM_STATE = 42


def load_data():
    """
    UCI format: each line = label<TAB>message
    label is 'ham' or 'spam'
    """
    df = pd.read_csv(
        DATA_PATH,
        sep="\t",
        header=None,
        names=["label", "text"],
        encoding="latin-1"
    )

    # Map labels to 0 (ham) / 1 (spam)
    df["label"] = df["label"].map({"ham": 0, "spam": 1}).astype(int)

    texts = df["text"].astype(str).values
    labels = df["label"].values

    return texts, labels


def main():
    # 1. Load data
    texts, labels = load_data()
    print("Total samples:", len(texts))

    # 2. Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=labels,
    )

    # 3. Tokenizer on training texts
    tokenizer = Tokenizer(num_words=NUM_WORDS, oov_token=OOV_TOKEN)
    tokenizer.fit_on_texts(X_train)

    def encode(texts):
        seqs = tokenizer.texts_to_sequences(texts)
        return pad_sequences(
            seqs,
            maxlen=MAX_LEN,
            padding="post",
            truncating="post",
        )

    X_train_seq = encode(X_train)
    X_test_seq = encode(X_test)
    y_train = np.array(y_train)
    y_test = np.array(y_test)

    # 4. Build model
    model = Sequential(
        [
            Embedding(NUM_WORDS, 16, input_length=MAX_LEN),
            GlobalAveragePooling1D(),
            Dense(16, activation="relu"),
            Dense(1, activation="sigmoid"),  # spam probability
        ]
    )

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    model.summary()

    # 5. Train
    history = model.fit(
        X_train_seq,
        y_train,
        epochs=10,
        batch_size=32,
        validation_split=0.1,
        verbose=1,
    )

    # 6. Evaluate
    loss, acc = model.evaluate(X_test_seq, y_test, verbose=0)
    print(f"\nTest accuracy: {acc:.4f}")
    print(f"Test loss: {loss:.4f}")

    # 7. Save model
    model.save("sms_spam_model.h5")
    print("Model saved as sms_spam_model.h5")

    # 8. Save tokenizer
    tokenizer_json = tokenizer.to_json()
    with open("sms_tokenizer.json", "w", encoding="utf-8") as f:
        f.write(tokenizer_json)
    print("Tokenizer saved as sms_tokenizer.json")

    # 9. Save config for GUI
    with open("sms_config.json", "w") as f:
        json.dump({"MAX_LEN": MAX_LEN, "NUM_WORDS": NUM_WORDS}, f)

    print("\nTraining complete.")


if __name__ == "__main__":
    main()


#URGENT! Your account will be blocked. Verify your details at http://abc.xyz now.
#WINNER!! Get a free vacation for 2. Reply YES to claim.
#Congratulations! You have won a free iPhone. Click this link now to claim your prize!

