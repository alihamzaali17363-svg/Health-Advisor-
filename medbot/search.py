"""Meaning-based search over answered NIH questions (MedQuAD).

An answer must be about the rarest topic word in the question. Without that rule
the embeddings happily match an invented disease to a real one. Questions in Urdu
or Roman Urdu are first turned into a simple English question.
"""

import re
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter

import joblib
import numpy as np

from .embedder import embed
from .paths import DATA, MODELS

# Words that say what kind of question it is, not what it is about.
GENERIC = set("""symptom sign cause treatment treat treated treating cure cured curable prevent prevented prevention diagnose diagnosed
diagnosis test risk disease disorder syndrome condition illness problem people person patient mean means meaning information
explain describe define tell know get got have need want help work affect happen common kind type way thing good bad best
lower reduce reducing stop avoid manage deal long last serious dangerous contagious inherited hereditary genetic difference
doctor medicine medical health healthy food eat feel start effect available outlook prognosis complication really usually
someone anyone make makes caused causing please normal early main different many much possible chance spread live living
i my me you your we our it its he she they them their this that these those what which who whom whose when where why how
is are was were be been being am do does did done can could will would should may might must shall a an the and or but if of
at by for with about against between into through during before after above below to from up down in out on off over under
again then once here there all any both each few more most other some such no nor not only own same so than too very just
""".split())

# Urdu and Roman Urdu names -> English. The longest name found in the question wins.
TERMS = {
    r"ہائی بلڈ پریشر|بلڈ پریشر|فشار خون|blood pressure": "high blood pressure", r"شوگر|ذیابیطس|sugar|ziabetes": "diabetes",
    r"دمہ|دمے|dama|damma": "asthma", r"ملیریا": "malaria", r"ڈینگی": "dengue", r"ٹائیفائیڈ|typhoid": "typhoid fever",
    r"نمونیا|نمونیہ|namonia": "pneumonia", r"ٹی ?بی|تپ دق|\btb\b": "tuberculosis", r"فالج|falij|faalij": "stroke",
    r"دل کا دورہ|دل کے دورے|dil ka da?ura": "heart attack", r"ہارٹ فیل": "heart failure", r"دل کی بیماری|dil ki bimari": "heart disease",
    r"یرقان|پیلیا|yarqan": "jaundice", r"ہیپاٹائٹس سی|kala yarqan|کالا یرقان": "hepatitis c", r"ہیپاٹائٹس بی": "hepatitis b",
    r"ہیپاٹائٹس": "hepatitis", r"گردے (کی|میں) پتھری|gurde ki pathri": "kidney stones", r"پتے (کی|میں) پتھری": "gallstones",
    r"گردوں کی بیماری|گردے کی بیماری|گردے فیل": "kidney disease", r"خون کی کمی|khoon ki kami|انیمیا": "anemia",
    r"ڈپریشن|افسردگی": "depression", r"مرگی|mirgi": "epilepsy", r"چھاتی (کا|کے) (کینسر|سرطان)": "breast cancer",
    r"پھیپھڑوں (کا|کے) (کینسر|سرطان)": "lung cancer", r"خون (کا|کے) (کینسر|سرطان)": "leukemia", r"کینسر|سرطان": "cancer",
    r"آدھے سر|مائیگرین|migraine": "migraine", r"سر ?درد|sar ?dard": "headache", r"کولیسٹرول": "cholesterol",
    r"تیزابیت|سینے کی جلن|tezabiyat": "heartburn", r"معدے (کا|کے) السر|السر": "peptic ulcer", r"قبض|qabz": "constipation",
    r"اسہال|دست": "diarrhea", r"بواسیر|bawaseer": "hemorrhoids", r"موٹاپ|motapa": "obesity", r"تھائیرائیڈ|تھائرائیڈ": "thyroid",
    r"گٹھیا|جوڑوں (کا|کے|کی) (درد|سوزش)|joro ka dard": "arthritis", r"ہڈیوں (کی|کا) (کمزوری|بھربھرا)": "osteoporosis",
    r"چنبل": "psoriasis", r"ایگزیما": "eczema", r"خسرہ|khasra": "measles", r"کالی کھانسی": "whooping cough",
    r"لاکڑا کاکڑا|چکن پاکس|چیچک": "chickenpox", r"فلو": "flu", r"نزلہ|زکام|nazla|zukam": "common cold", r"الرجی": "allergy",
    r"ایڈز|ایچ آئی وی": "HIV/AIDS", r"پارکنسن": "parkinson's disease", r"الزائمر": "alzheimer's disease", r"بے خوابی": "insomnia",
    r"گھبراہٹ|بے چینی": "anxiety disorders", r"موتیا": "cataract", r"کالا موتیا": "glaucoma", r"تھیلیسیمیا": "thalassemia",
    r"بخار|bukha?r": "fever",
}
KINDS = [(r"علامات|علامت|alamat|nishani", "What are the symptoms of {}?"), (r"علاج|ilaj|elaj", "What are the treatments for {}?"),
         (r"کیوں|وجہ|وجوہات|اسباب|wajah|kyu", "What causes {}?"), (r"بچ|bach", "How to prevent {}?"),
         (r"تشخیص|tashkhees", "How to diagnose {}?")]
# Spellings and abbreviations people use for words the pages write differently.
ALIASES = {"hypertension": "high blood pressure", "tb": "tuberculosis", "bp": "blood pressure", "influenza": "flu",
           "anaemia": "anemia", "diarrhoea": "diarrhea", "oedema": "edema", "leukaemia": "leukemia", "tumour": "tumor",
           "piles": "hemorrhoids", "gerd": "gastroesophageal reflux", "std": "sexually transmitted"}


def stem(word):
    if len(word) <= 3 or word.endswith(("ss", "is", "us")):
        return word
    return re.sub(r"ies$", "y", word) if word.endswith("ies") else re.sub(r"s$", "", word)


def tokens(text):
    return [w for w in re.findall(r"[a-z0-9]+", re.sub(r"'s\b", "", text.lower().replace("\u2019", "'")))]


def topics(text):
    """The words a question is about, as stems."""
    skip = GENERIC | {stem(w) for w in GENERIC}
    return [stem(w) for w in tokens(text) if w not in skip and stem(w) not in skip]


def to_english(question):
    """A simple English version of an Urdu question; unchanged if it is English, None if no known topic."""
    roman = re.search(r"\b(kya|kaise|kyu?n|hai|hain|ka|ki|ke|se|hota|hoti)\b", question, re.I)
    if not re.search("[\u0600-\u06ff]", question) and not roman:
        return question
    found = [(len(m.group()), english) for pattern, english in TERMS.items() if (m := re.search(pattern, question, re.I))]
    if not found:
        return question if roman else None
    kind = next((k for p, k in KINDS if re.search(p, question, re.I)), "What is {}?")
    return kind.format(max(found)[1])


def tidy(question):
    return re.sub(r"\s+\?", "?", question.replace("What is (are)", "What is"))


def read_medquad():
    """Every question that still has an answer: dicts with question, answer, focus, url, source."""
    entries, seen = [], set()
    with zipfile.ZipFile(DATA / "medquad.zip") as archive:
        for name in sorted(archive.namelist()):
            if not name.endswith(".xml"):
                continue
            root = ET.fromstring(archive.read(name))
            focus = (root.findtext("Focus") or "").strip()
            for pair in root.iter("QAPair"):
                question = " ".join((pair.findtext("Question") or "").split())
                answer = re.sub(r"[ \t]+", " ", pair.findtext("Answer") or "").strip()
                if not question or len(answer) < 40 or (question, answer[:200]) in seen:
                    continue
                seen.add((question, answer[:200]))
                entries.append({"question": question, "answer": answer, "focus": focus,
                                "url": root.get("url", ""), "source": root.get("source", "")})
    return entries


def shorten(answer, limit=700):
    answer = re.sub(r"\s*\n\s*", "\n", answer)
    if len(answer) <= limit:
        return answer
    cut = answer[:limit]
    end = max(cut.rfind(". "), cut.rfind(".\n"))
    return cut[:end + 1] if end > limit * 0.4 else cut.rsplit(" ", 1)[0] + " ..."


class Search:
    def build(self):
        self.entries = read_medquad()
        questions = [e["question"] for e in self.entries]
        self.vectors = embed(questions, "query").astype(np.float16)
        self.index_words()
        self.threshold = 0.0
        return self

    def index_words(self):
        """Which entries mention each topic word in their question or title."""
        self.about = {}
        for i, e in enumerate(self.entries):
            for word in set(topics(e["question"] + " " + e["focus"])):
                self.about.setdefault(word, []).append(i)
        # Real words, so that the spelling fixer leaves them alone.
        count = Counter(w for e in self.entries for w in set(tokens(e["question"] + " " + e["answer"])))
        self.known_words = {w for w, n in count.items() if n >= 3} | GENERIC

    def find(self, question):
        """(score, entry) of the best entry about the question's rarest topic, or None."""
        question = to_english(question)
        if not question:
            return None
        for short, full in ALIASES.items():
            question = re.sub(rf"\b{short}\b", full, question, flags=re.I)
        words = topics(question)
        if not words:
            return None
        rarest = min(words, key=lambda w: len(self.about.get(w, ())))
        allowed = self.about.get(rarest)
        if not allowed:
            return None
        # Prefer entries that share more of the topic words, then the closest meaning.
        shared = np.zeros(len(self.entries))
        for word in set(words):
            shared[self.about.get(word, [])] += 1 / len(set(words))
        allowed = np.array(allowed)
        meaning = self.vectors[allowed].astype(np.float32) @ embed([question], "query")[0]
        best = int(np.argmax(meaning + 0.1 * shared[allowed]))
        return float(meaning[best]), self.entries[allowed[best]]

    def answer(self, question):
        """The entry that answers the question, or None when nothing is close enough."""
        found = self.find(question)
        return found[1] if found and found[0] >= self.threshold else None

    def save(self):
        MODELS.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.__dict__, MODELS / "search.joblib")

    @classmethod
    def load(cls):
        s = cls()
        s.__dict__.update(joblib.load(MODELS / "search.joblib"))
        s.vectors = s.vectors.astype(np.float32)
        return s
