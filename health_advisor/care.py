"""What to do about each condition: home care, usual treatment, which doctor, how soon."""

import json

from .paths import PACKAGE

ORDER = ["if_needed", "soon", "today", "emergency"]      # least to most urgent
LONG_ILLNESS = 14                                        # days


class Care:
    def __init__(self):
        self.data = json.loads((PACKAGE / "i18n" / "care.json").read_text(encoding="utf-8"))
        self.plans = {name: plan for plan in self.data["plans"] for name in plan["for"]}

    def text(self, part, key, lang):
        return self.data[part][key][lang]

    def plan(self, name, level, lang):
        """The plan as shown. A serious condition that fits only weakly gets 'have it ruled out'
        instead of instructions to call an ambulance."""
        plan = self.plans[name]
        when, doctor = plan["when"], plan["doctor"]
        unlikely = level == "weak" and when == "emergency"
        if unlikely:
            when, doctor = "today", "gp"
        return {"home": [] if unlikely else plan[lang]["home"], "treat": plan[lang]["treat"], "rule_out": unlikely,
                "doctor": self.text("doctors", doctor, lang), "when": self.text("when", when, lang), "urgency": when}

    def general(self, lang):
        return {**self.data["general"][lang], "rule_out": False, "doctor": self.text("doctors", "gp", lang),
                "when": self.text("when", "soon", lang), "urgency": "soon"}

    def urgency(self, plans, state):
        """How soon to be seen, over all plans shown, also counting age and length of illness."""
        found = [p["urgency"] for p in plans]
        fever = state["known"].get("E_91") == 1
        days, age = state["days"], state["age"]
        if days is not None and days >= LONG_ILLNESS:
            found.append("soon")
        if fever and (days is not None and days > 3 or age is not None and (age < 1 or age >= 65)):
            found.append("today")
        return max(found, key=ORDER.index)

    def cautions(self, names, state, lang, pregnant):
        keys = ["medicine"]
        if any(self.plans[n].get("antibiotic") for n in names):
            keys.append("antibiotic")
        if state["age"] is not None and state["age"] < 16:
            keys.append("child")
        if state["age"] is not None and state["age"] >= 65:
            keys.append("older")
        if pregnant:
            keys.append("pregnant")
        return [self.text("cautions", k, lang) for k in keys]
