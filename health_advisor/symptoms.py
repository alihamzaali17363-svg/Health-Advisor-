"""Symptom models.

Diagnoser: DDXPlus patients -> condition, working from partly known answers.
  * naive Bayes picks the most informative next question and gives the ranking
  * a neural network trained on partly hidden patients is kept for comparison;
    it did worse in evaluate.py, so the chat does not use it
TextClassifier: free text -> one of 22 conditions (gretelai/symptom_to_diagnosis).
"""

import ast
import csv
import io
import json
import re
import zipfile

import joblib
import numpy as np

from .knowledge import CONDITIONS, LOCATIONS, PHRASES
from .paths import DATA, MODELS

# Share of answers assumed wrong, so one mistaken answer cannot rule a condition out.
WRONG_ANSWERS = 0.01
# In chat no symptom counts as more certain than this. Nearly every simulated cold comes
# with a headache, so without a limit one honest "no" would rule a cold out.
CHAT_LIMIT = 0.7
AGE_EDGES = [1, 5, 15, 30, 45, 60, 75]
_LOC = {f"V_{v}": name for name, values in LOCATIONS.items() for v in values}
_DENY_EN = re.compile(r"\b(no|not|without|never|don'?t|doesn'?t|didn'?t|isn'?t|haven'?t|hasn'?t|denies)\b", re.I)
_DENY_UR = re.compile(r"^\w*\W*(?:\w+\W+){0,3}?(?:نہیں|نہ|nahi|nahin|nai)\b", re.I)
_BREAK = r"[.;,!?،۔]|\bbut\b|\band (?:i|have|a|my)\b|لیکن|مگر|\blekin\b|\bmagar\b"


def binary_features():
    evidence = json.loads((DATA / "ddxplus/release_evidences.json").read_text(encoding="utf-8"))
    codes = [k for k, v in evidence.items() if v["data_type"] == "B"]
    derived = list(LOCATIONS) + ["PAIN_severe", "PAIN_sudden", "SKIN_itch", "TRAVEL"]
    return codes + derived, {k: v["question_en"] for k, v in evidence.items()}


def to_features(evidences):
    """DDXPlus evidence codes -> the set of our yes/no features that are true."""
    found = set()
    for item in evidences:
        code, _, value = item.partition("_@_")
        if not value:
            found.add(code)
        elif code == "E_55" and value in _LOC:
            found.add(_LOC[value])
        elif code == "E_204" and value != "V_10":
            found.add("TRAVEL")
        elif code == "E_56" and int(value) >= 7:
            found.add("PAIN_severe")
        elif code == "E_59" and int(value) >= 7:
            found.add("PAIN_sudden")
        elif code == "E_136" and int(value) >= 3:
            found.add("SKIN_itch")
    return found


def load_patients(split, features, limit=None):
    """Returns answers (0/1), age bucket, sex (0 female, 1 male), condition names, first complaint."""
    column = {f: i for i, f in enumerate(features)}
    rows, ages, sexes, labels, first = [], [], [], [], []
    archive = zipfile.ZipFile(DATA / f"ddxplus/release_{split}_patients.zip")
    with io.TextIOWrapper(archive.open(archive.namelist()[0]), encoding="utf-8") as f:
        for n, r in enumerate(csv.DictReader(f)):
            if limit and n >= limit:
                break
            row = np.zeros(len(features), dtype=np.int8)
            for name in to_features(ast.literal_eval(r["EVIDENCES"])):
                if name in column:
                    row[column[name]] = 1
            rows.append(row)
            ages.append(np.searchsorted(AGE_EDGES, int(r["AGE"]), side="right"))
            sexes.append(int(r["SEX"] == "M"))
            labels.append(r["PATHOLOGY"])
            first.append(column.get(r["INITIAL_EVIDENCE"].split("_@_")[0], -1))
    return np.array(rows), np.array(ages), np.array(sexes), np.array(labels), np.array(first)


def entropy2(p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


class Diagnoser:
    """Known answers are a matrix with 1 yes, -1 no, 0 not known yet."""

    def fit(self, x, age, sex, y, features, epochs=14, seed=0, log=print):
        from sklearn.neural_network import MLPClassifier

        self.features = list(features)
        self.classes, target = np.unique(y, return_inverse=True)
        k = len(self.classes)
        one_hot = np.eye(k)[target]
        count = one_hot.sum(0)
        self.p = (one_hot.T @ x + 0.5) / (count[:, None] + 1)          # P(yes | condition)
        self.p_age = (one_hot.T @ np.eye(8)[age] + 1) / (count[:, None] + 8)
        self.p_sex = (one_hot.T @ np.eye(2)[sex] + 1) / (count[:, None] + 2)
        self.prior = (count + 1) / (count + 1).sum()

        rng = np.random.default_rng(seed)
        # Question usefulness overall, so hidden patterns resemble real chats.
        mean = self.prior @ self.p
        gain = entropy2(mean) - self.prior @ entropy2(self.p)
        weight = 0.15 + 0.85 * gain / gain.max()
        net = MLPClassifier((256, 128), batch_size=256, learning_rate_init=1e-3, random_state=seed)
        for epoch in range(epochs):
            order = rng.permutation(len(x))
            net.learning_rate_init = 1e-3 if epoch < epochs * 0.6 else 2e-4
            if epoch:
                net._optimizer.learning_rate_init = net._optimizer.learning_rate = net.learning_rate_init
            for part in np.array_split(order, 8):
                known = self.hide(x[part], rng, weight)
                net.partial_fit(self.inputs(known, age[part], sex[part]), target[part], classes=np.arange(k))
            log(f"  epoch {epoch + 1}/{epochs} loss {net.loss_:.3f}")
        self.weights = [w.astype(np.float32) for w in net.coefs_]
        self.biases = [b.astype(np.float32) for b in net.intercepts_]
        self.p = self.p * (1 - 2 * WRONG_ANSWERS) + WRONG_ANSWERS
        return self

    @staticmethod
    def hide(x, rng, weight):
        """Keep a random share of each patient's answers; symptoms they have are kept more often."""
        share = rng.beta(0.6, 1.2, size=(len(x), 1))
        chance = np.where(x == 1, np.minimum(1, share * 1.5 + 0.1), share * weight * 1.5)
        return np.where(rng.random(x.shape) < chance, np.where(x == 1, 1, -1), 0).astype(np.int8)

    @staticmethod
    def inputs(known, age, sex):
        """sex may be -1 for not given."""
        ages, sexes = np.eye(8, dtype=np.float32)[age], np.zeros((len(known), 2), dtype=np.float32)
        given = np.asarray(sex) >= 0
        sexes[given, np.asarray(sex)[given]] = 1
        return np.hstack([known.astype(np.float32), ages, sexes])

    def bayes(self, known, age, sex, prior=None):
        prior = self.prior if prior is None else prior
        score = np.log(prior) + (known == 1) @ np.log(self.p).T + (known == -1) @ np.log(1 - self.p).T
        score = score + np.log(self.p_age[:, age]).T
        given = np.asarray(sex) >= 0
        score[given] += np.log(self.p_sex[:, np.asarray(sex)[given]]).T
        score = np.exp(score - score.max(1, keepdims=True))
        return score / score.sum(1, keepdims=True)

    def network(self, known, age, sex, prior=None):
        h = self.inputs(known, age, sex)
        for w, b in zip(self.weights[:-1], self.biases[:-1]):
            h = np.maximum(h @ w + b, 0)
        score = h @ self.weights[-1] + self.biases[-1]
        if prior is not None:
            score = score + np.log(prior / self.prior)
        score = np.exp(score - score.max(1, keepdims=True))
        return score / score.sum(1, keepdims=True)

    def information(self, known, posterior, allowed=None):
        """Expected drop in uncertainty from asking each question."""
        gain = entropy2(posterior @ self.p) - posterior @ entropy2(self.p)
        gain[known != 0] = -1
        if allowed is not None:
            gain[:, ~allowed] = -1
        return gain

    def for_chat(self):
        """Adjust the symptom table for real people instead of simulated ones."""
        sore, pain = self.features.index("E_97"), self.features.index("LOC_throat")
        # The data files a sore throat under either name, depending on the condition.
        self.p[:, sore] = np.maximum(self.p[:, sore], self.p[:, pain])
        self.p = np.minimum(self.p, CHAT_LIMIT)
        return self

    def chat_prior(self):
        weights = np.array([CONDITIONS[c][1] for c in self.classes])
        return weights / weights.sum()

    def save(self):
        MODELS.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.__dict__, MODELS / "diagnoser.joblib")

    @classmethod
    def load(cls):
        model = cls()
        model.__dict__.update(joblib.load(MODELS / "diagnoser.joblib"))
        return model


def understand(text):
    """Symptoms mentioned in free text: {feature: 1 has it, -1 says they do not}."""
    text = text.replace("’", "'")
    found = {}
    for feature, pattern in PHRASES.items():
        for m in pattern.finditer(text):
            before = re.split(_BREAK, text[:m.start()], flags=re.I)[-1]
            after = re.split(_BREAK, text[m.end():], flags=re.I)[0]
            denied = (any(len(before[d.end():].split()) <= 4 for d in _DENY_EN.finditer(before))
                      or bool(_DENY_UR.search(after)))
            # Saying it once positively is enough.
            found[feature] = max(found.get(feature, -1), -1 if denied else 1)
    # DDXPlus keeps a sore throat apart from pain located in the throat; counting both
    # would argue against a cold.
    if "E_97" in found:
        found.pop("LOC_throat", None)
    if any(v == 1 for f, v in found.items() if f.startswith(("LOC_", "PAIN_"))):
        found["E_53"] = 1
    return found


def load_texts(split):
    lines = (DATA / f"symptoms/{split}.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines if line.strip()]
    return [r["input_text"] for r in rows], [r["output_text"] for r in rows]
