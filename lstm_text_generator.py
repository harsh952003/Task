"""
LSTM Text Generation
"""

import argparse
import random
import re
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.layers import LSTM, Dense, Dropout, Embedding
from tensorflow.keras.models import Sequential
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer


# -------------------- Seed --------------------
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


# -------------------- Read TXT --------------------
def read_text(path):
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    text = path.read_text(encoding="utf-8", errors="ignore")

    # Remove Gutenberg header/footer
    start = text.upper().find("*** START OF THE PROJECT GUTENBERG EBOOK")
    end = text.upper().find("*** END OF THE PROJECT GUTENBERG EBOOK")

    if start != -1 and end != -1:
        text = text[start:end]

    return text


# -------------------- Clean --------------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# -------------------- Sequences --------------------
def build_sequences(text, seq_len, vocab_size, max_tokens=None):
    tokenizer = Tokenizer(num_words=vocab_size, oov_token="<OOV>")
    tokenizer.fit_on_texts([text])

    tokens = tokenizer.texts_to_sequences([text])[0]

    if max_tokens:
        tokens = tokens[:max_tokens]

    X, y = [], []
    for i in range(seq_len, len(tokens)):
        X.append(tokens[i - seq_len:i])
        y.append(tokens[i])

    return np.array(X), np.array(y), tokenizer


# -------------------- Split --------------------
def train_val_split(X, y, val_ratio=0.1):
    split = int(len(X) * (1 - val_ratio))
    return X[:split], X[split:], y[:split], y[split:]


# -------------------- Model --------------------
def build_model(vocab_size, seq_len, embed_dim, lstm_units):
    model = Sequential([
        Embedding(vocab_size, embed_dim, input_length=seq_len),
        LSTM(lstm_units, return_sequences=True),
        Dropout(0.2),
        LSTM(lstm_units),
        Dense(vocab_size, activation="softmax")
    ])

    model.compile(loss="sparse_categorical_crossentropy",
                  optimizer="adam",
                  metrics=["accuracy"])
    return model


# -------------------- Sampling --------------------
def sample_with_temperature(probs, temperature=1.0):
    probs = np.asarray(probs).astype("float64")
    probs = np.log(np.clip(probs, 1e-10, 1.0)) / max(temperature, 1e-6)
    probs = np.exp(probs)
    probs /= np.sum(probs)
    return np.random.choice(len(probs), p=probs)


# -------------------- Generate --------------------
def generate_text(model, tokenizer, seed_text, seq_len, n_words=40, temperature=0.9):
    index_word = tokenizer.index_word
    result = seed_text.split()

    for _ in range(n_words):
        seq = tokenizer.texts_to_sequences([" ".join(result)])[0]
        seq = pad_sequences([seq[-seq_len:]], maxlen=seq_len, padding="pre")

        probs = model.predict(seq, verbose=0)[0]
        idx = sample_with_temperature(probs, temperature)

        word = index_word.get(idx, "")
        if word and word != "<OOV>":
            result.append(word)

    return " ".join(result)


# -------------------- Args --------------------
def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--dataset", type=str, default="pg100-images.txt")
    parser.add_argument("--seq-len", type=int, default=20)
    parser.add_argument("--vocab-size", type=int, default=8000)
    parser.add_argument("--max-tokens", type=int, default=80000)
    parser.add_argument("--embed-dim", type=int, default=128)
    parser.add_argument("--lstm-units", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--gen-words", type=int, default=50)

    return parser.parse_args()


# -------------------- Main --------------------
def main():
    args = parse_args()
    set_seed()

    path = Path(args.dataset)
    print(f"Loading dataset: {path}")

    text = clean_text(read_text(path))

    X, y, tokenizer = build_sequences(
        text, args.seq_len, args.vocab_size, args.max_tokens
    )

    vocab_size = min(args.vocab_size, len(tokenizer.word_index) + 1)

    X_train, X_val, y_train, y_val = train_val_split(X, y, args.val_ratio)

    model = build_model(vocab_size, args.seq_len, args.embed_dim, args.lstm_units)

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=args.patience, restore_best_weights=True),
        ModelCheckpoint("best_model.keras", save_best_only=True)
    ]

    model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks
    )

    print("\nGenerated Samples:\n")

    seeds = [
        "to be or not to be",
        "the king and the queen"
    ]

    for i, seed in enumerate(seeds, 1):
        output = generate_text(
            model, tokenizer, seed,
            args.seq_len, args.gen_words, args.temperature
        )
        print(f"Sample {i}:\n{output}\n")


if __name__ == "__main__":
    main()