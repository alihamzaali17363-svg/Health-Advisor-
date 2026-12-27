"""Read details out of free text: spelling mistakes, age, sex and length of illness."""

import re
from difflib import get_close_matches

from .paths import PACKAGE

# Words that matter for symptoms and emergencies; only these are ever corrected to.
IMPORTANT = """fever cough headache throat stomach diarrhea vomiting nausea dizzy dizziness tired tiredness fatigue swelling
swollen breathe breathing breath chest pain rash itchy itching sneezing chills shivering sweating heartburn bloating weakness
muscle joint anxious anxiety palpitations wheezing phlegm congestion runny appetite urinate thirsty blurred numbness tingling
bleeding blood unconscious seizure suicide poison pregnant migraine backache constipation faint fainting heart attack stroke""".split()
# Real English words (from WordNet) that look like a misspelt symptom, such as "earache" and "headache".
REAL_WORDS = set((PACKAGE / "real_words.txt").read_text(encoding="utf-8").split())
ROMAN = re.compile(r"\b(hai|hain|mein|mujhe|mera|meri|mere|aur|nahi|raha|rahi|dard)\b", re.I)
DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")

NUMBERS = {"a": 1, "an": 1, "one": 1, "two": 2, "couple of": 2, "a couple of": 2, "three": 3, "few": 3, "a few": 3, "four": 4,
           "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "several": 5, "many": 14,
           "ایک": 1, "دو": 2, "تین": 3, "چار": 4, "پانچ": 5, "چھ": 6, "سات": 7, "دس": 10, "چند": 3, "کئی": 5,
           "ek": 1, "do": 2, "teen": 3, "char": 4, "chaar": 4, "panch": 5, "paanch": 5, "kai": 5}
UNITS = [(r"hours?|گھنٹ\w*|ghant\w*", 0), (r"days?|دن(?:وں)?|din", 1), (r"weeks?|ہفت\w*|haft\w*", 7),
         (r"months?|مہین\w*|ماہ|mahin\w*", 30), (r"years?|سال\w*|saal", 365)]
_NUMBER = r"\d{1,3}|" + "|".join(sorted(map(re.escape, NUMBERS), key=len, reverse=True))
_LENGTH = [(re.compile(rf"\b({_NUMBER})\s*({unit})\b(?![\s-]*old)", re.I), days) for unit, days in UNITS]
_SINCE = [(r"since (this morning|today|last night)|started today|آج (سے|صبح)|\baaj se", 0), (r"since yesterday|\bکل سے|\bkal se", 1),
          (r"(since|for) (the )?last week|پچھلے ہفتے", 7), (r"(since|for) (the )?last month|پچھلے مہینے", 30),
          (r"for (weeks|a long time|ages)|کافی عرصے|بہت دنوں|kafi din", 14), (r"for (months|years)", 60)]
_AGE = re.compile(r"\b(\d{1,3})[\s-]*(?:years?|yrs?)[\s-]*old\b|\bage[d:]?\s*(?:is\s*)?(\d{1,3})\b|\bi(?:'m| am) (\d{1,3})\b(?!\s*(?:weeks?|months?|days?|kg|%))"
                  r"|عمر\s*(\d{1,3})|(\d{1,3})\s*سال (?:کا|کی|کے)\b|umar\s*(\d{1,3})", re.I)
_MONTHS_OLD = re.compile(r"\b\d{1,2}[\s-]*(months?|weeks?|days?)[\s-]*old\b|\d{1,2}\s*(ماہ|مہینے) (کا|کی)\b", re.I)
_FEMALE = re.compile(r"\bi(?:'m| am) (?:a )?(?:\d+[\s-]*year[\s-]*old )?(?:female|woman|girl|pregnant)\b"
                     r"|\bmy (?:\d+[\s-]*\w+[\s-]*old )?(daughter|mother|mom|wife|sister|grandmother)\b|حاملہ|میری (بیٹی|امی|والدہ|بیوی|بہن)|meri (beti|ammi|biwi|behan)", re.I)
_MALE = re.compile(r"\bi(?:'m| am) (?:a )?(?:\d+[\s-]*year[\s-]*old )?(?:male|man|boy)\b"
                   r"|\bmy (?:\d+[\s-]*\w+[\s-]*old )?(son|father|dad|husband|brother|grandfather)\b|میر[اے] (بیٹ[اے]|ابو|والد|شوہر|بھائی)|mer[ae] (beta|abbu|shohar|bhai)", re.I)


def fix_spelling(text, known_words):
    """Correct misspelt symptom words, leaving every real word alone."""
    if ROMAN.search(text):
        return text

    def fix(match):
        word = match.group()
        low = word.lower()
        if low in known_words or low in IMPORTANT or low in REAL_WORDS:
            return word
        swapped = next((w for w in IMPORTANT if sorted(w) == sorted(low)), None)        # pian -> pain
        if swapped:
            return swapped
        close = get_close_matches(low, IMPORTANT, 1, 0.85 if len(low) == 4 else 0.8)
        return close[0] if close else word
    return re.sub(r"(?<![\w'])[A-Za-z]{4,}(?![\w'])", fix, text)


def days_ill(text):
    """Length of illness in days, or None if the text does not say."""
    text = text.translate(DIGITS)
    for pattern, days in _SINCE:
        if re.search(pattern, text, re.I):
            return days
    found = []
    for pattern, days in _LENGTH:
        for m in pattern.finditer(text):
            # "45 سال کی" is an age, not a length of time.
            if days == 365 and (re.match(r"\s*(کا|کی|کے|ka|ki)\b", text[m.end():]) or re.search(r"(عمر|umar)\s*$", text[:m.start()], re.I)):
                continue
            number = m.group(1).lower()
            found.append((int(number) if number.isdigit() else NUMBERS[number]) * days)
    return max(found) if found else None


def age_of(text):
    text = text.translate(DIGITS)
    if _MONTHS_OLD.search(text):
        return 0
    m = _AGE.search(text)
    age = int(next(g for g in m.groups() if g)) if m else None
    return age if age is not None and age <= 120 else None


def sex_of(text):
    """0 female, 1 male, None not said."""
    female, male = bool(_FEMALE.search(text)), bool(_MALE.search(text))
    return None if female == male else 0 if female else 1
