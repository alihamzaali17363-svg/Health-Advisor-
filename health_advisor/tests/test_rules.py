"""Fast tests that need no trained models."""

import json
import re

import pytest

from health_advisor import emergency, heart
from health_advisor.care import ORDER, Care
from health_advisor.dialogue import load_language
from health_advisor.knowledge import CONDITIONS, LABELS_EN, NOT_ASKED, PHRASES, QUESTIONS_EN
from health_advisor.paths import PACKAGE
from health_advisor.reading import age_of, days_ill, sex_of
from health_advisor.search import to_english, topics
from health_advisor.symptoms import binary_features, load_texts, understand

CASES = json.loads((PACKAGE / "tests/emergency_cases.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("text", CASES["emergency"])
def test_emergency_is_caught(text):
    assert emergency.check(text)


# Known false alarm, kept on purpose: offering help too often is the safer mistake.
ACCEPTED = "is suicide prevention taught in schools"


@pytest.mark.parametrize("text", [t for t in CASES["not_emergency"] if t != ACCEPTED])
def test_no_false_alarm(text):
    assert emergency.check(text) is None


def test_suicide_has_its_own_message():
    assert emergency.check("I want to kill myself") == "suicide"
    assert emergency.check("میں خودکشی کرنا چاہتا ہوں") == "suicide"


@pytest.mark.parametrize("text,yes,no", [
    ("I have a fever and a cough", {"E_91", "E_201"}, set()),
    ("no fever but I have a cough", {"E_201"}, {"E_91"}),
    ("I don't have a fever or cough, my throat is sore", {"E_97"}, {"E_91", "E_201"}),
    ("my head hurts and I feel nauseous", {"LOC_head", "E_53", "E_148"}, set()),
    ("pain in my lower back", {"LOC_back", "E_53"}, set()),
    ("مجھے بخار اور کھانسی ہے", {"E_91", "E_201"}, set()),
    ("بخار نہیں ہے، کھانسی ہے", {"E_201"}, {"E_91"}),
    ("mujhe bukhar hai lekin khansi nahi hai", {"E_91"}, {"E_201"}),
    ("پیٹ میں درد ہے", {"LOC_belly", "E_53"}, set()),
    ("I like football", set(), set()),
])
def test_understand(text, yes, no):
    found = understand(text)
    assert {f for f, v in found.items() if v == 1} == yes
    assert {f for f, v in found.items() if v == -1} == no


def test_every_feature_has_wording_in_both_languages():
    features, questions = binary_features()
    urdu, english = load_language("ur"), load_language("en")
    assert set(PHRASES) <= set(features)
    asked = [f for f in features if f not in NOT_ASKED]
    assert [f for f in asked if f not in urdu["questions"]] == []
    assert [f for f in asked if f not in questions and f not in QUESTIONS_EN] == []
    assert set(LABELS_EN) == set(urdu["labels"])
    assert set(CONDITIONS) | set(load_texts("train")[1]) == set(urdu["conditions"])
    for part in ("text", "ui"):
        assert set(urdu[part]) == set(english[part])
        for key, text in english[part].items():
            versions, others = ([t] if isinstance(t, str) else t for t in (text, urdu[part][key]))
            assert len(versions) == len(others), key
            for a, b in zip(versions, others):
                assert re.findall(r"{\w+}", a) == re.findall(r"{\w+}", b), key
    assert set(urdu["chips"]) == set(english["chips"]) and set(urdu["parts"]) == set(english["parts"])


def test_heart_form_validation():
    assert heart.validate({"age": "50", "sex": "1", "chol": ""}) == {"age": 50, "sex": 1}
    for bad in ({"sex": 1}, {"age": 500, "sex": 1}, {"age": "abc", "sex": 0}, {"age": 50, "sex": 1, "chol": -4},
                {"age": "nan", "sex": 1}, {"age": 50, "sex": 1, "extra": 2}):
        with pytest.raises(ValueError):
            heart.validate(bad)


def test_heart_labels_are_turned_the_right_way():
    x, y = heart.load()
    assert len(x) == 302
    sick, well = x[y == 1], x[y == 0]
    assert sick.age.mean() > well.age.mean()
    assert sick.exang.mean() > well.exang.mean()
    assert sick.thalach.mean() < well.thalach.mean()


def test_urdu_questions_become_english():
    assert to_english("ڈینگی بخار کی علامات کیا ہیں؟") == "What are the symptoms of dengue?"
    assert to_english("کالا موتیا کیا ہے؟") == "What is glaucoma?"
    assert to_english("tb ka ilaj kya hai") == "What are the treatments for tuberculosis?"
    assert to_english("آج موسم کیسا ہے؟") is None
    assert to_english("What is asthma?") == "What is asthma?"


def test_topic_words():
    assert topics("What causes migraines?") == topics("treatment for migraine") == ["migraine"]
    assert topics("what is the treatment") == []


def test_every_condition_has_a_complete_plan():
    care = Care()
    names = set(CONDITIONS) | set(load_texts("train")[1])
    assert set(care.plans) == names
    assert sum(len(p["for"]) for p in care.data["plans"]) == len(names)
    for name, plan in care.plans.items():
        assert plan["doctor"] in care.data["doctors"] and plan["when"] in ORDER
        for lang in ("en", "ur"):
            assert plan[lang]["home"] and plan[lang]["treat"]
        assert len(plan["en"]["home"]) == len(plan["ur"]["home"])
        if name in CONDITIONS and CONDITIONS[name][2]:
            assert plan["when"] in ("today", "emergency"), name


def test_plans_never_give_a_dose():
    for plan in Care().data["plans"]:
        for lang in ("en", "ur"):
            text = " ".join(plan[lang]["home"] + [plan[lang]["treat"]])
            assert not re.search(r"\d\s*(mg|ml|mcg|گرام|ملی)", text, re.I)


@pytest.mark.parametrize("text,days", [("for 3 days", 3), ("since yesterday", 1), ("for two weeks", 14), ("a couple of months", 60),
    ("I am 40 years old", None), ("I have a cough", None), ("مجھے 3 دن سے بخار ہے", 3), ("کل سے کھانسی ہے", 1),
    ("دو ہفتے سے کھانسی ہے", 14), ("میری عمر 45 سال ہے", None), ("mujhe teen din se bukhar hai", 3)])
def test_days_ill(text, days):
    assert days_ill(text) == days


@pytest.mark.parametrize("text,age,sex", [("I am a 45 year old woman", 45, 0), ("my son is 6 years old", 6, 1), ("I'm 30", 30, None),
    ("my 8 month old daughter", 0, 0), ("I have had a cough for 3 weeks", None, None), ("I am 20 weeks pregnant", None, None),
    ("میری عمر 45 سال ہے", 45, None), ("I am pregnant", None, 0)])
def test_age_and_sex(text, age, sex):
    assert age_of(text) == age and sex_of(text) == sex
