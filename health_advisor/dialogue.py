"""The conversation: emergency check, routing, follow-up questions, results."""

import json
import re

import joblib
import numpy as np

from . import emergency
from .care import LONG_ILLNESS, ORDER, Care
from .embedder import embed
from .knowledge import (CONDITIONS, FEMALE_ONLY, LABELS_EN, NOT_ASKED, QUESTIONS_EN, RED_FLAGS, RED_PAIRS)
from .paths import MODELS, PACKAGE
from .reading import DIGITS, age_of, days_ill, fix_spelling, sex_of
from .search import Search, shorten, tidy
from .symptoms import AGE_EDGES, Diagnoser, binary_features, understand

MAX_QUESTIONS = 8
MIN_QUESTIONS = 5         # the model is surer than it should be, so always ask a few
CONFIDENT = 0.9           # after that, stop early above this
EXTRA_QUESTIONS = 4       # asked when someone adds a symptom after seeing the result
SINCE = {"since_today": 0, "since_days": 2, "since_week": 7, "since_weeks": 21, "skip": None}
SURE = 0.3                # least probability for acting on the message type
CAUTION = 2               # softens the certainty shown; the order of the conditions stays the same
TEXT_MIN = 0.5            # least probability for showing the text model's suggestion
QUESTION_FORM = re.compile(
    r"\?\s*$|؟\s*$|^\s*(what|which|how|why|when|who|can|is|are|does|do|should|tell me|explain|define)\b"
    r"|کیا ہ|کیسے|کیوں|کی علامات|کا علاج|kya h|kaise|kyu?n|ka ilaj|ki alamat", re.I)
ADDING = re.compile(r"\b(also|too|as well|forgot|another symptom|in addition|now i|bhi)\b|بھی|بھول", re.I)
CANCEL = re.compile(r"^\W*(stop|cancel|quit|exit|start over|restart|never mind|nevermind|forget it|بند کر|رہنے د|چھوڑ|rehne do|band kar|choro)\b", re.I)
# Asking what or how much to take. Often names a symptom too, but needs a different answer.
MEDICINE = re.compile(
    r"\b(what|which|how (much|many)|right|correct|safe)\b.*\b(dos(e|age)|tablets?|pills?|mg|medicines?|medication|syrup)\b"
    r"|(کون سی|کونسی|کتنی|کوئی).{0,20}(دوا|گولی|گولیاں)|(دوا|گولی|گولیاں).{0,20}(کتنی|کون سی|کونسی|بتا|لوں)"
    r"|(ko?n ?si|kitni|koi).{0,20}(dawa|goli)|(dawa|goli)\w*.{0,20}(kitni|ko?nsi|batao|bata|loon|khaun)", re.I)
# Parts of the body somebody may name without saying what is wrong.
PARTS = [("knee", r"knees?|گھٹن\w*|ghutn\w*"), ("back", r"back|کمر|kamar"), ("stomach", r"stomach|tummy|belly|پیٹ|pait"),
         ("head", r"head|سر|sar"), ("throat", r"throat|گل[ےا]|gal[ae]"), ("ear", r"ears?|کان|kaan"), ("eye", r"eyes?|آنکھ\w*|aankh\w*"),
         ("skin", r"skin|جلد|jild"), ("leg", r"legs?|foot|feet|ankles?|ٹانگ\w*|پاؤں|tang\w*|paon"), ("arm", r"arms?|hands?|wrists?|بازو|ہاتھ|bazu|haath"),
         ("shoulder", r"shoulders?|کندھ\w*|kandh\w*"), ("neck", r"neck|گردن|gardan"), ("chest", r"chest|سین[ےہ]|seen[ae]")]
PARTS = [(name, re.compile(rf"\b({pattern})\b", re.I)) for name, pattern in PARTS]
YES = re.compile(r"^\W*(yes|yeah|yep|y|yup|sure|a little|sometimes|ہاں|جی|ha+n|ji|g)\b", re.I)
NO = re.compile(r"^\W*(no|nope|n|not really|never|نہیں|نہ|جی نہیں|nahi|nahin|nai|ji nahi)\b", re.I)
UNSURE = re.compile(r"not sure|don'?t know|unsure|maybe|skip|معلوم نہیں|پتہ نہیں|pata nahi", re.I)
# The text model's names that mean the same as a DDXPlus condition.
SAME = {"common cold": "URTI", "pneumonia": "Pneumonia", "gastroesophageal reflux disease": "GERD",
        "bronchial asthma": "Bronchospasm / acute asthma exacerbation", "allergy": "Allergic sinusitis"}


def load_language(lang):
    return json.loads((PACKAGE / "i18n" / f"{lang}.json").read_text(encoding="utf-8"))


class Advisor:
    def __init__(self):
        self.lang = {"en": load_language("en"), "ur": load_language("ur")}
        self.diagnoser = Diagnoser.load().for_chat()
        self.router = joblib.load(MODELS / "router.joblib")
        self.texts = joblib.load(MODELS / "texts.joblib")
        self.search = Search.load()
        self.care = Care()
        self.questions_en = {**binary_features()[1], **QUESTIONS_EN}
        self.column = {f: i for i, f in enumerate(self.diagnoser.features)}
        self.prior = self.diagnoser.chat_prior()

    # ---- wording -------------------------------------------------------------
    def say(self, state, key, **values):
        text = self.lang[state["lang"]]["text"][key]
        if isinstance(text, list):          # several versions: use the next one each time
            said = state.setdefault("memo", {}).setdefault("said", {})
            said[key] = said.get(key, -1) + 1
            text = text[said[key] % len(text)]
        return text.format(**values)

    def question(self, state, feature):
        if state["lang"] == "ur":
            return self.lang["ur"]["questions"].get(feature, self.questions_en[feature])
        return self.questions_en[feature]

    def label(self, state, feature):
        labels = self.lang["ur"]["labels"] if state["lang"] == "ur" else LABELS_EN
        return labels.get(feature) or self.question(state, feature).rstrip("?؟")

    def condition(self, state, name):
        if state["lang"] == "ur":
            return self.lang["ur"]["conditions"][name]
        return CONDITIONS[name][0] if name in CONDITIONS else name[0].upper() + name[1:]

    def buttons(self, state, *keys):
        return [{"label": self.say(state, k), "value": k} for k in keys]

    def chips(self, state, *keys, **values):
        """Suggestions to tap. Each sends a full sentence, as if the person had typed it."""
        chips = self.lang[state["lang"]]["chips"]
        return [{"label": chips[k][0].format(**values), "value": chips[k][1].format(**values)} for k in keys]

    # ---- entry point ---------------------------------------------------------
    @staticmethod
    def new_state(lang="en"):
        return {"lang": lang, "stage": "idle", "known": {}, "asked": [], "text": "", "age": None, "sex": -1, "sex_asked": False,
                "days": None, "days_asked": False, "last": None,
                "words": "", "urgency": None}

    def reply(self, state, message, patient=None):
        """Update state and return a dict with 'messages' (text blocks) and optional extras.

        patient: age, sex and since from the start form, used for the next case unless the message says otherwise.
        """
        if patient:
            state["patient"] = patient
        reply = self.respond(state, message)
        case = state if state["stage"] != "idle" else {**state, **state["last"]} if reply.get("kind") == "result" or state["last"] else None
        reply["case"] = self.case_summary(case)[:-1] if case else None       # without the patient's own words
        return reply

    def respond(self, state, message):
        message = message.strip()[:1000]
        if message == "explain_result":
            return self.explain(state)
        fixed = fix_spelling(message, self.search.known_words)
        danger = emergency.check(message) or emergency.check(fixed)
        state["typed"] = message          # as written, for the printed summary
        message = fixed
        if danger:
            self.reset(state)
            return {"kind": "emergency", "messages": [self.say(state, danger)]}
        if state["stage"] != "idle":
            if CANCEL.search(message):
                self.reset(state)
                return self.open(state, "cancelled", "fever", "stomach", "mood")
            return self.follow_up(state, message) or self.aside(state, message)
        return self.fresh(state, message)

    def open(self, state, key, *chips, **values):
        """A reply that Claude may write instead, when it is switched on."""
        reply = {"messages": [self.say(state, key, **values)], "ai": True}
        if chips:
            reply["suggestions"] = self.chips(state, *chips)
        return reply

    def pending(self, state):
        """The question that is still open, with its buttons."""
        stage = state["stage"]
        if stage == "age":
            return {"messages": [self.say(state, "ask_age")]}
        if stage == "sex":
            return {"messages": [self.say(state, "ask_sex")], "buttons": self.buttons(state, "male", "female", "skip")}
        if stage == "days":
            return {"messages": [self.say(state, "ask_days")], "stage": "days",
                    "buttons": self.buttons(state, "since_today", "since_days", "since_week", "since_weeks", "skip")}
        return {"messages": [self.question(state, state["asked"][-1])], "buttons": self.buttons(state, "yes", "no", "unknown"),
                "progress": [len(state["asked"]), MAX_QUESTIONS]}

    def aside(self, state, message, hint="answer_buttons"):
        """Something that does not answer the open question: respond to it, then ask the question again."""
        pending = self.pending(state)
        reply = {"messages": [self.say(state, hint)], "ai": True}
        if QUESTION_FORM.search(message) and len(message.split()) > 2 and not MEDICINE.search(message):
            entry = self.search.answer(message)
            if entry:
                reply = {**self.answer(state, message), "kind": None}
        return {**pending, **reply, "messages": reply["messages"], "again": pending["messages"][0]}

    def reset(self, state):
        state.update(self.new_state(state["lang"]))

    def fresh(self, state, message):
        if not re.search(r"\w", message):
            return self.lost(state, message)
        found = {f: v for f, v in understand(message).items() if f in self.column}
        asking = bool(QUESTION_FORM.search(message))
        if MEDICINE.search(message):
            route = "medicine"
        elif any(v == 1 for v in found.values()) and not asking:
            route = "symptom"
        else:
            chance = self.router.predict_proba(embed([message]))[0]
            route = self.router.classes_[chance.argmax()] if chance.max() >= SURE else "unclear"
            if route == "symptom" and asking and not re.search(r"\b(i|my|me)\b|مجھے|میر|mujhe|mer[aei]", message, re.I):
                route = "question"
            # Short questions such as "ٹی بی کیا ہے؟" can look like something else. The search finds nothing for
            # questions that are not about health, so a match settles it.
            if asking and route in ("other", "unclear", "thanks", "goodbye") and self.search.answer(message):
                route = "question"
        if route == "question":
            return self.answer(state, message)
        if route == "symptom":
            if state["last"] and any(v == 1 for v in found.values()) and ADDING.search(message):
                return self.continue_case(state, message, found)
            return self.start(state, message, found)
        if route == "vague" and any(pattern.search(message) for _, pattern in PARTS):
            return self.lost(state, message)
        if route in ("vague", "help"):
            return self.open(state, route, "fever", "pain", "stomach", "breathing", "skin", "mood")
        if route == "feelings":
            return self.open(state, route, "anxious", "sleep", "low")
        if route == "medicine":
            return self.open(state, route, "fever", "pain", "stomach")
        if route == "unclear":
            return self.lost(state, message)
        return self.open(state, route)

    def lost(self, state, message):
        """The message could not be read. Use what is in it, and offer different help each time."""
        part = next((name for name, pattern in PARTS if pattern.search(message)), None)
        if part:
            name = self.lang[state["lang"]]["parts"][part]
            reply = self.open(state, "part", part=name)
            pain = () if part == "skin" else ("part_pain",)
            reply["suggestions"] = self.chips(state, *pain, "part_swelling", "part_itch", part=name)
            return reply
        return self.open(state, "unclear", "fever", "pain", "stomach", "breathing", "skin", "mood")

    def explain(self, state):
        """The last result in plain sentences."""
        last = (state["last"] or {}).get("best")
        if not last:
            return self.open(state, "nothing_to_explain", "fever", "pain", "stomach")
        comma = "، " if state["lang"] == "ur" else ", "
        lines = [self.say(state, "explain_match", name=last["name"], level=self.lang[state["lang"]]["ui"][last["level"]])]
        if last["because"]:
            lines.append(self.say(state, "explain_because", items=comma.join(last["because"])))
        lines += [last["treat"], self.say(state, "how_soon", when=last["when"]), self.say(state, "explain_end")]
        return {"messages": lines, "ai": True}

    def facts(self, state, message):
        """What Claude is told besides the chat itself."""
        data = {}
        case = state if state["stage"] != "idle" else state["last"]
        if case:
            known = case["known"].items()
            data["case"] = {"age": case["age"], "sex": {0: "female", 1: "male"}.get(case["sex"]), "days_ill": case["days"],
                            "has": [LABELS_EN[f] for f, v in known if v == 1 and f in LABELS_EN and f != "E_53"],
                            "does_not_have": [LABELS_EN[f] for f, v in known if v == -1 and f in LABELS_EN and f != "E_53"]}
        if state["last"] and state["stage"] == "idle":
            data["symptom_check_result"] = state["last"].get("report")
        if state["stage"] != "idle":
            data["open_question"] = self.pending_text(state)
        entry = self.search.answer(message) if message != "explain_result" else None
        source = None
        if entry:
            data["nih_passage"] = {"question": tidy(entry["question"]), "text": shorten(entry["answer"], 2500), "source": entry["source"]}
            source = {"name": entry["source"], "url": entry["url"]}
        return data, source

    def pending_text(self, state):
        return self.pending(state)["messages"][0]

    # ---- medical questions -----------------------------------------------------
    def answer(self, state, message):
        entry = self.search.answer(message)
        if not entry:
            return self.open(state, "no_answer")
        messages = [self.say(state, "did_you_mean", question=tidy(entry["question"]))]
        if state["lang"] == "ur":
            messages.append(self.say(state, "english_answer"))
        return {"kind": "answer", "ai": True, "messages": messages, "passage": shorten(entry["answer"]),
                "source": {"name": entry["source"], "url": entry["url"]}}

    # ---- symptoms ----------------------------------------------------------------
    def start(self, state, message, found):
        self.reset(state)
        patient = state.pop("patient", None) or {}
        state["text"], state["words"] = message, state["typed"]
        state["known"] = found
        suggestion = self.from_text(state)
        if not any(v == 1 for v in found.values()):
            # Nothing the question model knows (e.g. thirst): use the text model alone.
            if suggestion:
                return self.finish(state, [], suggestion)
            self.reset(state)
            return self.lost(state, message)
        danger = self.dangerous(state)
        if danger:
            return danger
        state["age"], state["days"] = age_of(message), days_ill(message)
        if state["age"] is None:
            state["age"] = patient.get("age")
        if state["days"] is None and patient.get("since"):
            state["days"] = SINCE[patient["since"]]
        sex = sex_of(message)
        if sex is None:
            sex = patient.get("sex")
        if sex is not None:
            state["sex"], state["sex_asked"] = sex, True
        return self.proceed(state, self.summary(state, found))

    def continue_case(self, state, message, found):
        """Add symptoms to the case just finished and ask a few more questions."""
        last = state["last"]
        self.reset(state)
        state.update({k: v for k, v in last.items() if k not in ("best", "report")}, days_asked=True, asked=last["asked"][-(MAX_QUESTIONS - EXTRA_QUESTIONS):])
        state["known"].update(found)
        state["text"] = (state["text"] + ". " + message)[:1000]
        state["words"] = (state["words"] + "\n" + state["typed"])[:2000]
        lead = [self.say(state, "updated")] + self.summary(state, found)
        return self.dangerous(state) or self.proceed(state, lead)

    def proceed(self, state, lead=()):
        """Ask for whatever basic fact is still missing, then the medical questions."""
        lead = list(lead)
        if state["age"] is None:
            state["stage"] = "age"
            return {"messages": lead + [self.say(state, "ask_age")]}
        if not state["sex_asked"]:
            state["stage"] = "sex"
            return {"messages": lead + [self.say(state, "ask_sex")], "buttons": self.buttons(state, "male", "female", "skip")}
        if state["days"] is None and not state["days_asked"]:
            state["stage"] = "days"
            return {"messages": lead + [self.say(state, "ask_days")], "stage": "days",
                    "buttons": self.buttons(state, "since_today", "since_days", "since_week", "since_weeks", "skip")}
        state["stage"] = "asking"
        reply = self.next_step(state)
        return {**reply, "messages": lead + reply["messages"]}

    def summary(self, state, found):
        lines = []
        for value, key in ((1, "understood"), (-1, "denied")):
            features = [f for f, v in found.items() if v == value]
            if any(f.startswith(("LOC_", "PAIN_")) for f in features):
                features = [f for f in features if f != "E_53"]
            names = list(dict.fromkeys(self.label(state, f) for f in features))
            if names:
                lines.append(self.say(state, key, items=("، " if state["lang"] == "ur" else ", ").join(names)))
        return lines

    def dangerous(self, state):
        yes = {f for f, v in state["known"].items() if v == 1}
        if yes & RED_FLAGS or any(a in yes and b in yes for a, b in RED_PAIRS):
            self.reset(state)
            return {"kind": "emergency", "messages": [self.say(state, "urgent")]}
        return None

    def follow_up(self, state, message):
        low = message.lower()
        if state["stage"] == "age":
            number = re.search(r"-?\d+", message.translate(DIGITS))
            more = {f: v for f, v in understand(message).items() if f in self.column}
            if not number and more and not QUESTION_FORM.search(message):
                state["known"].update(more)
                return self.dangerous(state) or self.proceed(state, self.summary(state, more))
            if not number:
                return self.aside(state, message, "bad_age")
            if not 0 <= int(number.group()) <= 120:
                return {"messages": [self.say(state, "bad_age")]}
            state["age"] = 0 if age_of(message) == 0 else int(number.group())
            return self.proceed(state)

        if state["stage"] == "sex":
            if low != "skip" and QUESTION_FORM.search(message) and len(message.split()) > 2:
                return None
            if re.search(r"female|woman|girl|عورت|خاتون|لڑکی|aurat|larki", low):
                state["sex"] = 0
            elif re.search(r"\bm(ale|an)?\b|\bboy\b|مرد|لڑکا|mard|larka", low):
                state["sex"] = 1
            elif low not in ("skip", "unknown") and not UNSURE.search(low) and len(message.split()) > 2:
                return None
            state["sex_asked"] = True
            return self.proceed(state)

        if state["stage"] == "days":
            if low not in SINCE and days_ill(message) is None and QUESTION_FORM.search(message) and len(message.split()) > 2:
                return None
            state["days_asked"] = True
            state["days"] = SINCE.get(low, days_ill(message))
            state["known"].update({f: v for f, v in understand(message).items() if f in self.column})
            return self.dangerous(state) or self.proceed(state)

        feature = state["asked"][-1]
        extra = {f: v for f, v in understand(message).items() if f in self.column}
        if UNSURE.search(low) or low == "unknown":
            pass
        elif NO.search(low):
            state["known"][feature] = -1
        elif YES.search(low):
            state["known"][feature] = 1
        elif not extra:
            return None
        for f, v in extra.items():
            if f != feature or f not in state["known"]:
                state["known"][f] = v
        return self.dangerous(state) or self.next_step(state)

    def vectors(self, state):
        known = np.zeros((1, len(self.column)), dtype=np.int8)
        for f, v in state["known"].items():
            known[0, self.column[f]] = v
        age = np.array([np.searchsorted(AGE_EDGES, state["age"], side="right")])
        return known, age, np.array([state["sex"]])

    def next_step(self, state):
        known, age, sex = self.vectors(state)
        ranking = self.diagnoser.bayes(known, age, sex, self.prior)[0]
        cautious = ranking ** (1 / CAUTION)
        cautious /= cautious.sum()
        count = len(state["asked"])
        if count < MIN_QUESTIONS or (count < MAX_QUESTIONS and cautious.max() < CONFIDENT):
            blocked = NOT_ASKED | set(state["asked"]) | (FEMALE_ONLY if state["sex"] == 1 else set())
            if state["known"].get("E_53") != 1:
                blocked = blocked | {"PAIN_severe", "PAIN_sudden"}
            allowed = np.array([f not in blocked for f in self.diagnoser.features])
            gain = self.diagnoser.information(known, ranking[None], allowed)[0]
            best = int(gain.argmax())
            if gain[best] > (0 if count < MIN_QUESTIONS else 0.005):
                feature = self.diagnoser.features[best]
                state["asked"].append(feature)
                return {"messages": [self.question(state, feature)],
                        "buttons": self.buttons(state, "yes", "no", "unknown"),
                        "progress": [count + 1, MAX_QUESTIONS]}
        return self.finish(state, cautious, self.from_text(state))

    def from_text(self, state):
        """Conditions suggested by the free-text model, best first."""
        p = self.texts.predict_proba(embed([state["text"]]))[0]
        return [str(self.texts.classes_[i]) for i in np.argsort(-p)[:2] if p[i] >= TEXT_MIN]

    def finish(self, state, ranking, suggestion):
        lang, results = state["lang"], []
        have = [f for f, v in state["known"].items() if v == 1 and f != "E_53"]
        ranking = np.asarray(ranking)
        for i in np.argsort(-ranking)[:3]:
            if ranking[i] < 0.05:
                continue
            name = str(self.diagnoser.classes[i])
            p = self.diagnoser.p[i]
            # Symptoms the person has that are typical of this condition and not of most others.
            typical = self.diagnoser.prior @ self.diagnoser.p
            reasons = sorted((f for f in have if f in LABELS_EN and p[self.column[f]] > max(0.25, typical[self.column[f]])),
                             key=lambda f: -p[self.column[f]] / typical[self.column[f]])[:4]
            level = "strong" if ranking[i] >= 0.6 else "some" if ranking[i] >= 0.25 else "weak"
            results.append({"id": name, "name": self.condition(state, name),
                            "ask": f"What is {CONDITIONS[name][0].split(' (')[0]}?", "level": level,
                            "urgent": CONDITIONS[name][2], "because": [self.label(state, f) for f in reasons],
                            "care": self.care.plan(name, level, lang)})
        shown = {r["id"] for r in results}
        also = [{"id": s, "name": self.condition(state, s), "ask": f"What is {s}?", "care": self.care.plan(s, "some", lang)}
                for s in suggestion if SAME.get(s) not in shown]

        unsure = not also and (not results or results[0]["level"] == "weak")
        messages = [self.say(state, "result" if results else "result_text" if also else "nothing_clear")]
        if results and unsure:
            messages.append(self.say(state, "unsure"))
        general = self.care.general(lang) if unsure else None
        plans = [r["care"] for r in results + also] + ([general] if general else [])
        # Adding a symptom to a case must never make the advice less urgent.
        urgency = max([self.care.urgency(plans, state)] + ([state["urgency"]] if state["urgency"] else []), key=ORDER.index)
        end = [self.say(state, "how_soon", when=self.care.text("when", urgency, lang))]
        if state["days"] is not None and state["days"] >= LONG_ILLNESS and "E_201" in have:
            end.append(self.say(state, "long_cough"))
        pregnant = state["known"].get("E_167") == 1 or bool(re.search(r"\bpregnant\b|حاملہ", state["text"], re.I))
        cautions = self.care.cautions([r["id"] for r in results + also], state, lang, pregnant)
        reply = {"kind": "result", "messages": messages, "results": results, "also": also,
                 "also_note": self.say(state, "result_text") if results and also else "", "general": general,
                 "end": end, "urgency": urgency, "cautions": cautions, "summary": self.case_summary(state)}
        last = {k: state[k] for k in ("known", "asked", "text", "age", "sex", "sex_asked", "days", "words")}
        last["urgency"] = urgency
        best = (results + also)[0] if results or also else None
        care = best["care"] if best else general
        last["best"] = best and {"name": best["name"], "level": best.get("level", "some"), "because": best.get("because", []),
                                 "treat": care["treat"], "when": self.care.text("when", urgency, lang)}
        last["report"] = {"possible_causes": [{"name": r["name"], "match": r.get("level", "separate text model"), "because": r.get("because", []),
                                               "home_care": r["care"]["home"], "usual_treatment": r["care"]["treat"],
                                               "doctor": r["care"]["doctor"]} for r in results + also],
                          "when_to_see_a_doctor": self.care.text("when", urgency, lang)}
        self.reset(state)
        state["last"] = last          # so that "I also have ..." can continue this case
        return reply

    def case_summary(self, state):
        """The facts of the case, for the printed page."""
        rows = []
        if state["age"] is not None:
            rows.append([self.say(state, "sum_age"), str(state["age"])])
        if state["sex"] >= 0:
            rows.append([self.say(state, "sum_sex"), self.say(state, "male" if state["sex"] else "female")])
        if state["days"] is not None:
            rows.append([self.say(state, "sum_days"), self.say(state, "days", n=state["days"]) if state["days"] else self.say(state, "today")])
        comma = "، " if state["lang"] == "ur" else ", "
        for value, key in ((1, "sum_yes"), (-1, "sum_no")):
            names = [self.label(state, f) for f, v in state["known"].items() if v == value and f in LABELS_EN]
            if names:
                rows.append([self.say(state, key), comma.join(dict.fromkeys(names))])
        other = [f"{self.question(state, f)} {self.say(state, 'yes' if v == 1 else 'no')}" for f, v in state["known"].items()
                 if v in (1, -1) and f in state["asked"] and f not in LABELS_EN and f != "E_53"]
        if other:
            rows.append([self.say(state, "sum_other"), "\n".join(other)])
        rows.append([self.say(state, "sum_words"), state["words"]])
        return rows
