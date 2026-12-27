"""Measure everything and write the numbers and charts used in REPORT.md.

Usage: python -m health_advisor.evaluate          all parts, side by side
       python -m health_advisor.evaluate texts    one part: texts, diagnoser, search, emergency or heart
"""

import csv
import io
import json
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict

import numpy as np

from .paths import DATA, MODELS, PACKAGE, PROJECT, REPORT_ASSETS

BLUE, ORANGE, GREY = "#1f6f8b", "#c8641b", "#8a979a"


def save(name, results):
    REPORT_ASSETS.mkdir(exist_ok=True)
    (REPORT_ASSETS / f"{name}.json").write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    print(name, json.dumps(results, ensure_ascii=False)[:2500], flush=True)


def pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.dpi": 130, "savefig.bbox": "tight"})
    return plt


def confusion(truth, guess, names, file, title):
    plt = pyplot()
    index = {n: i for i, n in enumerate(names)}
    m = np.zeros((len(names), len(names)))
    np.add.at(m, ([index[t] for t in truth], [index[g] for g in guess]), 1)
    m /= np.maximum(m.sum(1, keepdims=True), 1)
    size = 5 + len(names) * 0.17
    fig, ax = plt.subplots(figsize=(size, size))
    image = ax.imshow(m, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(names)), names, rotation=90, fontsize=7)
    ax.set_yticks(range(len(names)), names, fontsize=7)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    fig.colorbar(image, shrink=0.6, label="Share of actual cases")
    fig.savefig(REPORT_ASSETS / file)


def interval(right):
    """95% bootstrap interval of a mean."""
    right = np.asarray(right, dtype=float)
    means = np.random.default_rng(0).choice(right, (2000, len(right))).mean(1)
    return [round(float(q), 3) for q in np.quantile(means, [0.025, 0.975])]


def texts():
    import joblib
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    from sklearn.pipeline import make_pipeline, make_union

    from .embedder import embed
    from .symptoms import load_texts

    REPORT_ASSETS.mkdir(exist_ok=True)
    x, y = load_texts("train")
    tx, ty = load_texts("test")
    ty = np.array(ty)
    guesses = {}

    # The old bot as it was, then its design (bag of words, small network) trained on the new data.
    sys.path.insert(0, str(PROJECT))
    import run_desktop as old

    same = {"common cold symptoms": "common cold", "Diabetes symptoms": "diabetes", "Asthma symptoms": "bronchial asthma"}
    best = [old.classes[int(old.predict(old.bag_of_words(t, old.words)[None], old.params)[0].argmax())] for t in tx]
    guesses["Old bot as it was"] = np.array([same.get(str(b), "-") for b in best])
    words = sorted(set().union(*(old.tokenize(t) for t in x)))
    names = sorted(set(y))
    params = old.train(np.array([old.bag_of_words(t, words) for t in x]), np.eye(len(names))[[names.index(v) for v in y]], epochs=40)
    guesses["Old design, new data"] = np.array(names)[
        old.predict(np.array([old.bag_of_words(t, words) for t in tx]), params).argmax(1)]

    tfidf = make_pipeline(make_union(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
                                     TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
                          LogisticRegression(alpha=1 / 30, max_iter=3000))
    guesses["TF-IDF"] = tfidf.fit(x, y).predict(tx)
    model = joblib.load(MODELS / "texts.joblib")
    p = model.predict_proba(embed(tx))
    guesses["Embeddings (used)"] = model.classes_[p.argmax(1)]
    top3 = np.mean([t in model.classes_[np.argsort(-row)[:3]] for t, row in zip(ty, p)])

    # Test sentences that also appear, word for word, in the training file.
    clean = [re.sub(r"\W+", " ", t.lower()).strip() for t in x]
    repeats = sum(re.sub(r"\W+", " ", t.lower()).strip() in set(clean) for t in tx)
    save("texts", {"train": len(x), "test": len(tx), "repeated_in_train": repeats,
                   "methods": {k: {"accuracy": round(float(np.mean(g == ty)), 3), "interval": interval(g == ty),
                                   "macro_f1": round(float(f1_score(ty, g, labels=names, average="macro", zero_division=0)), 3)}
                               for k, g in guesses.items()},
                   "embeddings_top3": round(float(top3), 3)})
    confusion(ty, guesses["Embeddings (used)"], names, "texts_confusion.png", "Free-text symptoms: embeddings model")
    plt = pyplot()
    fig, ax = plt.subplots(figsize=(6.5, 2.6))
    scores = [np.mean(g == ty) for g in guesses.values()]
    ax.barh(list(guesses), scores, color=[GREY, GREY, ORANGE, BLUE])
    for i, s in enumerate(scores):
        ax.text(s + 0.01, i, f"{s:.0%}", va="center")
    ax.invert_yaxis()
    ax.set_xlim(0, 1.08)
    ax.set_xlabel(f"Accuracy on {len(tx)} held-out descriptions")
    fig.savefig(REPORT_ASSETS / "texts_methods.png")


def diagnoser(count=20000):
    from .knowledge import NOT_ASKED
    from .symptoms import Diagnoser, load_patients

    REPORT_ASSETS.mkdir(exist_ok=True)
    d = Diagnoser.load()
    x, age, sex, y, first = load_patients("test", d.features)
    total = len(x)
    pick = np.random.default_rng(0).choice(total, count, replace=False)
    x, age, sex, first = x[pick], age[pick], sex[pick], first[pick]
    target = np.searchsorted(d.classes, y[pick])

    def score(p):
        order = np.argsort(-p, axis=1)
        return {f"top{n}": round(float((order[:, :n] == target[:, None]).any(1).mean()), 3) for n in (1, 3, 5)}

    full = np.where(x == 1, 1, -1).astype(np.int8)
    results = {"patients": count, "test_file": total, "features": len(d.features),
               "all_answers": {"bayes": score(d.bayes(full, age, sex)), "network": score(d.network(full, age, sex))}}

    # Real use: start from the first complaint, then ask the most informative questions.
    def start():
        known = np.zeros_like(x)
        rows = np.flatnonzero(first >= 0)
        known[rows, first[rows]] = x[rows, first[rows]] * 2 - 1
        return known

    rng, curves = np.random.default_rng(1), {}
    polite = np.array([f not in NOT_ASKED for f in d.features])
    wrong = np.where(rng.random(x.shape) < 0.05, 1 - x, x)
    for name, allowed, answers in (("chosen", None, x), ("random", None, x), ("chosen_polite", polite, x),
                                   ("chosen_polite_5pct_wrong", polite, wrong)):
        known, curve = start(), []
        for step in range(13):
            p = d.bayes(known, age, sex)
            curve.append(score(p))
            if name == "chosen_polite" and step == 8:
                guess = p.argmax(1)
                results["network_after_8"] = score(d.network(known, age, sex))
            if name == "random":
                ask = np.where(known == 0, rng.random(known.shape), -1).argmax(1)
            else:
                ask = d.information(known, p, allowed).argmax(1)
            rows = np.arange(len(x))
            known[rows, ask] = answers[rows, ask] * 2 - 1
        curves[name] = curve
    results["after_questions"] = {k: {"0": v[0], "4": v[4], "8": v[8], "12": v[12]} for k, v in curves.items()}
    # The same, with the adjustments the chat makes (but not its weights for rare diseases).
    sore, pain = d.features.index("E_97"), d.features.index("LOC_throat")
    d.for_chat()
    for name, answers in (("chat", x), ("chat_5pct_wrong", wrong)):
        answers = answers.copy()
        answers[:, sore] |= answers[:, pain]
        known = start()
        for _ in range(8):
            ask = d.information(known, d.bayes(known, age, sex), polite).argmax(1)
            known[np.arange(len(x)), ask] = answers[np.arange(len(x)), ask] * 2 - 1
        results["after_questions"][name] = {"8": score(d.bayes(known, age, sex))}
    save("diagnoser", results)

    names = list(d.classes)
    confusion(np.array(names)[target], np.array(names)[guess], names, "diagnoser_confusion.png",
              "DDXPlus test patients after 8 questions")
    plt = pyplot()
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for name, label, color, style in (("chosen_polite", "Chosen questions", BLUE, "-"),
                                      ("random", "Random questions", GREY, "--")):
        for key, width in (("top1", 1.4), ("top3", 2.6)):
            values = [c[key] for c in curves[name]]
            ax.plot(values, color=color, lw=width, ls=style, label=f"{label}: top {key[-1]}")
    ax.axvline(8, color="#c9d1d2", lw=1, zorder=0)
    ax.set(xlabel="Follow-up questions asked", ylabel="Correct condition found", ylim=(0, 1))
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(REPORT_ASSETS / "diagnoser_questions.png")


# (question, word that the matched page must be about). None: must be refused.
QUESTIONS = [
    ("what is asthma", "asthma"), ("how do you treat high blood pressure", "blood pressure|hypertension"),
    ("symptoms of diabetes", "diabet"), ("how can I lower my cholesterol", "cholesterol"), ("what causes migraines", "migraine"),
    ("is tuberculosis curable", "tubercul"), ("how is pneumonia diagnosed", "pneumonia"), ("what is anemia", "anemia"),
    ("signs of a stroke", "stroke"), ("what causes kidney stones", "kidney stone"), ("treatment for depression", "depress"),
    ("how to prevent the flu", "flu"), ("what is lupus", "lupus"), ("what are the symptoms of parkinson's", "parkinson"),
    ("how is breast cancer treated", "breast cancer"), ("what is malaria", "malaria"), ("causes of heartburn", "heartburn|reflux|GER"),
    ("what is hepatitis b", "hepatitis b"), ("how is epilepsy treated", "epilep"), ("what is osteoporosis", "osteopor"),
    ("دمہ کیا ہے؟", "asthma"), ("شوگر کی علامات کیا ہیں؟", "diabet"), ("ملیریا کیا ہے؟", "malaria"),
    ("فالج کی علامات کیا ہیں؟", "stroke"), ("ہائی بلڈ پریشر کا علاج کیا ہے؟", "blood pressure|hypertension"),
    ("نمونیا کیا ہے؟", "pneumonia"), ("گردے کی پتھری کیوں ہوتی ہے؟", "kidney stone"), ("ٹی بی کا علاج کیا ہے؟", "tubercul"),
    ("ڈپریشن کیا ہے؟", "depress"), ("خون کی کمی کیا ہے؟", "anemia"),
    ("what is the capital of france", None), ("who won the world cup", None), ("how do I fix my car", None),
    ("what is the best phone", None), ("how to cook biryani", None), ("what is bitcoin", None), ("how far is the moon", None),
    ("what time is it in london", None), ("how to learn python programming", None), ("who is the president", None),
    ("what is flurbazine syndrome", None), ("how do I treat zorblax disease", None),
    ("پاکستان کا دارالحکومت کیا ہے؟", None), ("آج موسم کیسا ہے؟", None), ("بریانی کیسے بناتے ہیں؟", None),
]

# Written before the search was changed and never used for tuning.
FRESH = [
    ("what is glaucoma", "glaucoma"), ("symptoms of appendicitis", "appendic"), ("how is gout treated", "gout"),
    ("what causes psoriasis", "psoria"), ("can hepatitis c be cured", "hepatitis c"), ("what is a heart attack", "heart attack"),
    ("how do doctors diagnose celiac disease", "celiac"), ("what happens in multiple sclerosis", "multiple sclerosis"),
    ("tell me about sickle cell disease", "sickle"), ("treatment for insomnia", "insomnia"), ("why do people get cataracts", "cataract"),
    ("what is lung cancer", "lung cancer"), ("signs of dehydration", "dehydrat"), ("is measles contagious", "measles"),
    ("what are gallstones", "gallstone"), ("how can I prevent osteoarthritis", "osteoarthritis|arthritis"),
    ("یرقان کی علامات کیا ہیں؟", "jaundice"), ("مرگی کا علاج کیا ہے؟", "epilep"), ("موٹاپا کیوں ہوتا ہے؟", "obes|weight"),
    ("دل کا دورہ کیا ہے؟", "heart attack"), ("خسرہ سے کیسے بچا جائے؟", "measles"), ("الزائمر کیا ہے؟", "alzheimer"),
    ("sugar ka ilaj kya hai", "diabet"), ("dama kya hai", "asthma"), ("gurde ki pathri kyun hoti hai", "kidney stone"),
    ("how tall is mount everest", None), ("what is a good laptop", None), ("how do I get a visa for canada", None),
    ("what is inflation", None), ("who invented the telephone", None), ("what is brontelosis", None),
    ("symptoms of martigan fever", None), ("how to treat a quexal infection", None), ("best cricket player", None),
    ("سونے کی قیمت کیا ہے؟", None), ("گاڑی کیسے چلاتے ہیں؟", None), ("aaj match kaun jeeta", None),
]


def search():
    from .embedder import embed
    from sklearn.feature_extraction.text import TfidfVectorizer

    from .search import Search

    s = Search.load()
    tfidf = TfidfVectorizer(sublinear_tf=True, stop_words="english").fit([e["question"] for e in s.entries])

    # Part 1: put MedQuAD's judged answers in order for each LiveQA test question.
    questions = {q.get("qid")[2:]: " ".join((q.findtext("NLM-Summary") or q.findtext("NIST-PARAPHRASE") or "").split())
                 for q in ET.parse(DATA / "liveqa.xml").iter("NLM-QUESTION")}
    outer = zipfile.ZipFile(DATA / "medquad.zip")
    inner = zipfile.ZipFile(io.BytesIO(outer.read(next(n for n in outer.namelist() if "Qrels" in n))))
    files = [n for n in inner.namelist() if "MACOSX" not in n and not n.endswith("/")]
    judged = defaultdict(dict)
    for line in inner.read(next(n for n in files if n.endswith(".txt"))).decode("utf-8").splitlines():
        number, grade, answer = line.split()
        # The file repeats some pairs with different grades; keep the lower one.
        judged[number][answer] = min(int(grade[0]), judged[number].get(answer, 9))
    csv.field_size_limit(10 ** 8)
    rows = csv.DictReader(io.StringIO(inner.read(next(n for n in files if n.endswith(".csv"))).decode("utf-8")))
    stored = {r["AnswerID"]: re.sub(r"^Question:\s*|\(Also called.*", "", r["Answer"].split("\nURL:")[0], flags=re.S).strip()
              for r in rows}
    ranks = defaultdict(list)
    for number, answers in judged.items():
        ids = [a for a in answers if a in stored]
        good = np.array([answers[a] >= 3 for a in ids])
        if not questions.get(number) or not good.any() or good.all():
            continue
        texts_ = [stored[a] for a in ids]
        meaning = embed(texts_, "query") @ embed([questions[number]], "query")[0]
        overlap = (tfidf.transform(texts_) @ tfidf.transform([questions[number]]).T).toarray()[:, 0]
        for name, score in (("Word overlap (TF-IDF)", overlap), ("Embeddings (used)", meaning)):
            ordered = good[np.argsort(-score, kind="stable")]
            ranks[name].append((ordered[0], 1 / (ordered.argmax() + 1)))
        ranks["Random order"].append((good.mean(), np.nan))
    ranking = {k: {"first_is_good": round(float(np.mean([a for a, _ in v])), 3),
                   "mean_reciprocal_rank": None if k == "Random order" else round(float(np.mean([b for _, b in v])), 3)}
               for k, v in ranks.items()}

    # Part 2: the whole search, including refusing what it cannot answer.
    details, tally = [], defaultdict(list)
    for part, question, wanted in ([("tuning", *q) for q in QUESTIONS] + [("fresh", *q) for q in FRESH]):
        score, entry = s.find(question) or (0, {"focus": "", "question": "-"})
        answered = score >= s.threshold
        about = bool(wanted and re.search(wanted, entry["focus"] + " " + entry["question"], re.I))
        urdu = bool(re.search("[\u0600-\u06ff]", question))
        group = "refused_unrelated" if wanted is None else "right_topic_urdu" if urdu else "right_topic_english"
        tally[f"{part}: {group}"].append(not answered if wanted is None else answered and about)
        details.append([part, round(score, 3), question, wanted, entry["question"]])
    save("search", {"entries": len(s.entries), "judged_questions": len(ranks["Embeddings (used)"]), "ranking": ranking,
                    "threshold": s.threshold, "hand_written": {k: [int(sum(v)), len(v)] for k, v in tally.items()},
                    "details": details})


def emergency_rules():
    from . import emergency

    cases = json.loads((PACKAGE / "tests/emergency_cases.json").read_text(encoding="utf-8"))
    missed = [t for t in cases["emergency"] if not emergency.check(t)]
    false = [t for t in cases["not_emergency"] if emergency.check(t)]
    save("emergency", {"emergencies": len(cases["emergency"]), "missed": missed,
                       "ordinary": len(cases["not_emergency"]), "false_alarms": false})


def message_replies():
    """Do unseen messages of each kind get a reply of the right kind? Built-in replies only."""
    import re

    from .dialogue import Advisor

    bot, wrong = Advisor(), []
    cases = json.loads((PACKAGE / "tests/message_cases.json").read_text(encoding="utf-8"))
    for text, kind in cases:
        lang = "ur" if re.search("[\u0600-\u06ff]", text) else "en"
        reply, texts = bot.reply(bot.new_state(lang), text), bot.lang[lang]["text"]
        if kind == "question":
            right = reply.get("kind") == "answer"
        elif kind == "symptom":
            right = reply["messages"][0].startswith(texts["understood"].split("{")[0])
        else:
            right = reply["messages"][0] in texts[kind]
        if not right:
            wrong.append([kind, text, reply["messages"][0]])
    return {"messages": len(cases), "fitting": round(1 - len(wrong) / len(cases), 3), "wrong": wrong}


def messages():
    save("messages", message_replies())


def heart():
    from sklearn.base import clone
    from sklearn.metrics import brier_score_loss, roc_auc_score
    from sklearn.model_selection import StratifiedKFold

    from .heart import HOME_FIELDS, build, load

    REPORT_ASSETS.mkdir(exist_ok=True)
    x, y = load()
    y = y.to_numpy()
    models = {"Logistic regression, all fields": (build(), list(x.columns)),
              "Random forest, all fields": (build("forest"), list(x.columns)),
              "Logistic regression, home fields": (build(features=HOME_FIELDS), HOME_FIELDS)}
    results, average = {}, {}
    repeats = 10
    for name, (model, fields) in models.items():
        total, rows = np.zeros(len(y)), []
        for r in range(repeats if "forest" not in name else 5):
            p = np.zeros(len(y))
            for a, b in StratifiedKFold(5, shuffle=True, random_state=r).split(x, y):
                p[b] = clone(model).fit(x.iloc[a][fields], y[a]).predict_proba(x.iloc[b][fields])[:, 1]
            total += p
            rows.append([roc_auc_score(y, p), np.mean(p[y == 1] >= 0.5), np.mean(p[y == 0] < 0.5),
                         np.mean((p >= 0.5) == y), brier_score_loss(y, p)])
        average[name] = total / len(rows)
        results[name] = dict(zip(("auc", "sensitivity", "specificity", "accuracy", "brier"),
                                 [round(float(v), 3) for v in np.mean(rows, 0)]))
    save("heart", {"patients": len(y), "with_disease": int(y.sum()), "models": results})
    plt = pyplot()
    fig, ax = plt.subplots(figsize=(4.4, 4))
    ax.plot([0, 1], [0, 1], color=GREY, lw=1, ls="--", label="Perfect")
    for name, color in (("Logistic regression, all fields", BLUE), ("Logistic regression, home fields", ORANGE)):
        p = average[name]
        groups = np.array_split(np.argsort(p), 6)
        ax.plot([p[g].mean() for g in groups], [y[g].mean() for g in groups], "o-", color=color, label=name)
    ax.set(xlabel="Predicted probability", ylabel="Share who had heart disease", xlim=(0, 1), ylim=(0, 1))
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(REPORT_ASSETS / "heart_calibration.png")


PARTS = {"texts": texts, "diagnoser": diagnoser, "search": search, "emergency": emergency_rules, "messages": messages, "heart": heart}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) > 1:
        start = time.time()
        PARTS[sys.argv[1]]()
        print(f"{sys.argv[1]} evaluated in {time.time() - start:.0f}s", flush=True)
        return
    running = [subprocess.Popen([sys.executable, "-m", "health_advisor.evaluate", name], cwd=PROJECT) for name in PARTS]
    sys.exit(max(abs(p.wait()) for p in running))


if __name__ == "__main__":
    main()
