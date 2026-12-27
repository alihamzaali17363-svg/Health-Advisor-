"""Launch the first version, a desktop window.

gui.py calls a chat() function it never defines and needs a icon.jpg icon
that is not in the project. This supplies both, then runs gui.py unchanged.

The shipped chatbotmodel.h5 / words.pkl / classes.pkl belong to a different bot
(moped rental), so a model is trained from intents.json on first launch and
saved as desktop_model.npz. Same network and settings as training_py.py, but in
NumPy, so TensorFlow is not needed. It retrains when intents.json changes.

Usage: python run_desktop.py
"""

import hashlib
import json
import os
import random
import runpy
import tkinter

import nltk
import numpy as np
from nltk.stem import WordNetLemmatizer

os.chdir(os.path.dirname(os.path.abspath(__file__)))

MODEL_FILE = "desktop_model.npz"
ERROR_THRESHOLD = 0.25
IGNORE = {"?", "!", ".", ","}
UNKNOWN = "Sorry, I didn't understand that."

lemmatizer = WordNetLemmatizer()


def tokenize(text):
    return {lemmatizer.lemmatize(w.lower()) for w in nltk.word_tokenize(text)} - IGNORE


def bag_of_words(text, words):
    tokens = tokenize(text)
    return np.array([float(w in tokens) for w in words])


def softmax(x):
    x = np.exp(x - x.max(axis=1, keepdims=True))
    return x / x.sum(axis=1, keepdims=True)


def predict(x, params):
    w1, b1, w2, b2, w3, b3 = params
    x = np.maximum(x @ w1 + b1, 0)
    x = np.maximum(x @ w2 + b2, 0)
    return softmax(x @ w3 + b3)


def train(x, y, epochs=200, batch=5, lr=0.01, momentum=0.9, drop=0.5):
    rng = np.random.default_rng(0)
    params = []
    sizes = [x.shape[1], 128, 64, y.shape[1]]
    for n_in, n_out in zip(sizes, sizes[1:]):
        limit = np.sqrt(6 / (n_in + n_out))
        params += [rng.uniform(-limit, limit, (n_in, n_out)), np.zeros(n_out)]
    velocity = [np.zeros_like(p) for p in params]

    for _ in range(epochs):
        order = rng.permutation(len(x))
        for start in range(0, len(x), batch):
            idx = order[start:start + batch]
            w1, b1, w2, b2, w3, b3 = params
            a0 = x[idx]
            z1 = a0 @ w1 + b1
            m1 = (rng.random(z1.shape) >= drop) / (1 - drop)
            a1 = np.maximum(z1, 0) * m1
            z2 = a1 @ w2 + b2
            m2 = (rng.random(z2.shape) >= drop) / (1 - drop)
            a2 = np.maximum(z2, 0) * m2

            d3 = (softmax(a2 @ w3 + b3) - y[idx]) / len(idx)
            d2 = (d3 @ w3.T) * m2 * (z2 > 0)
            d1 = (d2 @ w2.T) * m1 * (z1 > 0)
            grads = [a0.T @ d1, d1.sum(0), a1.T @ d2, d2.sum(0), a2.T @ d3, d3.sum(0)]
            for p, v, g in zip(params, velocity, grads):  # Nesterov SGD
                v *= momentum
                v -= lr * g
                p += momentum * v - lr * g
    return params


def load_or_train(raw, intents):
    digest = hashlib.sha256(raw).hexdigest()
    if os.path.exists(MODEL_FILE):
        with np.load(MODEL_FILE) as f:
            if str(f["digest"]) == digest:
                return list(f["words"]), list(f["classes"]), [f[f"p{i}"] for i in range(6)]

    print("Training on intents.json ...")
    samples = [(p, i["tag"]) for i in intents for p in i["patterns"]]
    words = sorted(set().union(*(tokenize(p) for p, _ in samples)))
    classes = sorted({tag for _, tag in samples})
    x = np.array([bag_of_words(p, words) for p, _ in samples])
    y = np.eye(len(classes))[[classes.index(tag) for _, tag in samples]]
    params = train(x, y)
    np.savez(MODEL_FILE, digest=digest, words=words, classes=classes,
             **{f"p{i}": p for i, p in enumerate(params)})
    return words, classes, params


with open("intents.json", "rb") as f:
    _raw = f.read()
_intents = json.loads(_raw.decode("utf-8"))["intents"]
responses = {i["tag"]: i["responses"] for i in _intents}
words, classes, params = load_or_train(_raw, _intents)


def chat(message):
    bag = bag_of_words(message, words)
    if not bag.any():
        return UNKNOWN
    scores = predict(bag[None, :], params)[0]
    best = int(np.argmax(scores))
    if scores[best] <= ERROR_THRESHOLD:
        return UNKNOWN
    return random.choice(responses[classes[best]])


def set_icon_if_possible(self, *args, **kwargs):
    try:
        return original_iconbitmap(self, *args, **kwargs)
    except tkinter.TclError:
        return None  # icon missing or not an .ico: keep the default one


original_iconbitmap = tkinter.Wm.wm_iconbitmap

if __name__ == "__main__":
    tkinter.Tk.iconbitmap = set_icon_if_possible
    runpy.run_path("gui.py", init_globals={"chat": chat}, run_name="__main__")
