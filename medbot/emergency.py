"""Fixed emergency rules in English, Urdu and Roman Urdu.

Deliberately not a trained model: these must behave predictably. When unsure
they lean towards warning. Checked before anything else in the chat.
"""

import re

NEGATION_EN = re.compile(
    r"\b(no|not|without|never|don'?t|doesn'?t|didn'?t|isn'?t|haven'?t|hasn'?t|denies|deny)\b", re.I)
NEGATION_UR = re.compile(r"^\W*(?:\w+\W+){0,2}?(?:نہیں|نہ|nahi|nahin|nai)\b", re.I)

CHEST = (r"(chest (is )?(pain|hurt\w*|pressure|tight\w*)|(pain|pressure|tightness|heaviness) (in|on) (my |the )?chest"
         r"|سین[ےہ] (میں|پر) (\w+ )?(درد|دباؤ|جکڑن)|se+ne? (mein|me|main|mai) (\w+ )?(dard|dabao))")
BREATH = (r"(short(ness)? of breath|breathless\w*|difficulty breathing|trouble breathing"
          r"|(can'?t|cannot|can not|unable to|hard to|struggling to) breathe?"
          r"|سانس (لینے|لینا) (میں )?(دشواری|مشکل|تکلیف)|سانس (پھول|نہیں|رک)|sa+ns (nahi|lene|phool|ruk))")
RADIATE = (r"((left|both) arm|jaw|sweat\w*|faint\w*|passed out|بائیں بازو|جبڑ|پسین|بے ?ہوش"
           r"|baa?ye?n? ba+zu|jabr|pasin|behosh)")

# (kind, patterns that must ALL match). "negatable" patterns are ignored when denied.
RULES = [
    ("suicide", [r"(suicid\w*|kill(ing)? myself|end(ing)? my (own )?life|want to die|wanna die|better off dead"
                 r"|hurt(ing)? myself|harm(ing)? myself|self[- ]harm|take my own life|don'?t want to (live|be alive)"
                 r"|خودکشی|خود کشی|مرنا چاہت|جینا نہیں چاہت|اپنی جان لی|خود کو (نقصان|ختم)"
                 r"|khud ?kushi|marna chaht|jeena nahi|apni jaa?n le)"]),
    ("urgent", [CHEST, BREATH]),
    ("urgent", [CHEST, RADIATE]),
    ("urgent", [r"(heart attack|دل کا دورہ|dil ka da?ura)"]),
    ("urgent", [r"(can'?t breathe|cannot breathe|can not breathe|unable to breathe|stopped breathing|not breathing"
                r"|choking|(lips|face) (are |is |turn\w* )*blue|سانس نہیں (آ|لے)|سانس رک|sa+ns nahi|sa+ns ruk)"]),
    ("urgent", [r"(face (is )?(droop\w*|numb)|droop\w* face|slurred speech|(can'?t|cannot) (speak|talk)|having a stroke"
                r"|(sudden\w*) (\w+ ){0,3}(weakness|numb\w*|vision loss|blind\w*|confus\w*)"
                r"|(one side|left side|right side) (\w+ ){0,5}(weak\w*|numb\w*|paraly\w*)"
                r"|(weak\w*|numb\w*|paraly\w*) (\w+ ){0,4}(one|left|right) side"
                r"|فالج|چہرہ (ٹیڑھا|لٹک)|بولنے میں (دشواری|مشکل)|اچانک (کمزوری|سن)|جسم کا ایک حصہ"
                r"|fa+lij|chehra terh)"]),
    ("urgent", [r"((severe|heavy|uncontrolled|a lot of|non-?stop) bleeding|bleeding (heavily|a lot|badly|won'?t stop)"
                r"|(won'?t|will not|doesn'?t) stop bleeding|(vomit\w*|cough\w*|throwing) (up )?(\w+ )?blood"
                r"|خون (نہیں رک|بند نہیں|بہت بہہ)|بہت (زیادہ )?خون (بہ|نکل)|خون کی (الٹی|قے)"
                r"|kho+n (nahi ruk|band nahi)|boha?t (zyada )?kho+n)"]),
    ("urgent", [r"(unconscious|unresponsive|won'?t wake up|passed out|seizure|convulsion\w*|fits"
                r"|بے ?ہوش|دورے پڑ|مرگی کا دور|behosh)"]),
    ("urgent", [r"(anaphyla\w*|(throat|tongue|face|lips) (\w+ ){0,2}(swelling|swollen|closing)"
                r"|(swelling|swollen) (\w+ ){0,3}(throat|tongue|face|lips)|(گل[اے]|زبان|چہر[ہے]|ہونٹ) (\w+ )?سوج)"]),
    ("urgent", [r"(overdos\w*|poison(ed|ing)|swallowed (bleach|acid|poison|pesticide|battery)|took too many (pills|tablets)"
                r"|زہر|زیادہ گولیاں|zehr|zeher|zyada goliya)"]),
    ("urgent", [r"(worst headache|thunderclap|stiff neck (\w+ ){0,4}fever|fever (\w+ ){0,5}stiff neck"
                r"|زندگی کا (سب سے )?شدید (ترین )?سر ?درد)"]),
    ("urgent", [r"(pregnan\w*|حاملہ|حمل|hamla)", r"(bleeding|severe pain|خون|شدید درد|kho+n)"]),
]
RULES = [(kind, [re.compile(p, re.I) for p in patterns]) for kind, patterns in RULES]

# "What is a stroke?" asks for information; "I think I'm having a stroke" does not.
QUESTION = re.compile(
    r"^\s*(what|which|how (common|is|are|does|do doctors|can (i|you|we) prevent)|why|define|explain|tell me about|is there|"
    r"causes? of|symptoms? of|treatments? (of|for))\b|کیا ہ(ے|یں|وت)|کی علامات|سے بچاؤ|kya (hai|hota)", re.I)
PERSONAL = re.compile(r"\b(i|i'?m|my|me|he|she|his|her|we|someone|mujhe|mera|meri|mere)\b|مجھے|میر[اےی]|ہمیں|اسے|اس کے", re.I)


def _found(pattern, text):
    for m in pattern.finditer(text):
        before = re.split(r"[.;,!?،۔]|\bbut\b|لیکن|مگر|\blekin\b", text[:m.start()])[-1]
        after = re.split(r"[.;,!?،۔]|لیکن|مگر|\blekin\b", text[m.end():])[0]
        denied_en = any(len(before[n.end():].split()) <= 4 for n in NEGATION_EN.finditer(before))
        if not denied_en and not NEGATION_UR.search(after):
            return True
    return False


def check(text):
    """Return 'suicide', 'urgent' or None."""
    text = text.replace("’", "'")
    asking = QUESTION.search(text) and not PERSONAL.search(text)
    for kind, patterns in RULES:
        # Statements about suicide are never dismissed as denied.
        if kind == "suicide":
            if patterns[0].search(text) and not asking:
                return kind
        elif not asking and all(_found(p, text) for p in patterns):
            return kind
    return None
