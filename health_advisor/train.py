"""Train everything (fixed seeds).

Usage: python -m health_advisor.train            all parts, side by side
       python -m health_advisor.train diagnoser  one part: diagnoser, texts, search or heart
"""

import subprocess
import sys
import time

import joblib

from .paths import MODELS, PROJECT

# Lowest search score that counts as an answer; see evaluate.py for how it does.
SEARCH_THRESHOLD = 0.85


def diagnoser():
    from .symptoms import Diagnoser, binary_features, load_patients

    features, _ = binary_features()
    x, age, sex, y, _ = load_patients("validate", features)
    print(f"  {len(x)} patients, {len(features)} features", flush=True)
    Diagnoser().fit(x, age, sex, y, features, log=lambda m: print(m, flush=True)).save()


def texts():
    from sklearn.linear_model import LogisticRegression

    from .embedder import embed
    from .router import training_examples
    from .symptoms import load_texts

    MODELS.mkdir(parents=True, exist_ok=True)
    x, y = load_texts("train")
    joblib.dump(LogisticRegression(alpha=1 / 30, max_iter=3000).fit(embed(x), y), MODELS / "texts.joblib")
    x, y = training_examples()
    joblib.dump(LogisticRegression(alpha=1 / 30, max_iter=3000, class_weight="balanced").fit(embed(x), y),
                MODELS / "router.joblib")


def search():
    from .search import Search

    s = Search().build()
    s.threshold = SEARCH_THRESHOLD
    s.save()
    print(f"  {len(s.entries)} answered questions indexed", flush=True)


def heart():
    from .heart import train

    train()


PARTS = {"diagnoser": diagnoser, "texts": texts, "search": search, "heart": heart}


def main():
    if len(sys.argv) > 1:
        start = time.time()
        PARTS[sys.argv[1]]()
        print(f"{sys.argv[1]} done in {time.time() - start:.0f}s", flush=True)
        return
    running = [subprocess.Popen([sys.executable, "-m", "health_advisor.train", name], cwd=PROJECT) for name in PARTS]
    sys.exit(max(abs(p.wait()) for p in running))


if __name__ == "__main__":
    main()
