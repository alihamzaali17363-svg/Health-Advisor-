"""Whole conversations through the web API, with the trained models."""

import pytest

from health_advisor.care import ORDER
from health_advisor.reading import fix_spelling
from health_advisor.search import Search
from fastapi.testclient import TestClient

from health_advisor.dialogue import MAX_QUESTIONS, MIN_QUESTIONS
from health_advisor.server import app, chats


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


class Chat:
    def __init__(self, client, lang="en"):
        self.client, self.lang, self.key = client, lang, None

    def __call__(self, message):
        r = self.client.post("/api/chat", json={"message": message, "lang": self.lang, "chat": self.key})
        assert r.status_code == 200, r.text
        self.key = r.json()["chat"]
        return r.json()

    def finish(self, reply, answers=()):
        """Answer 'yes' to questions containing one of the words, otherwise 'no'."""
        count = 0
        if reply.get("stage") == "days":
            reply = self("since_days")
        while reply.get("progress"):
            count += 1
            assert count <= MAX_QUESTIONS
            question = reply["messages"][-1].lower()
            # "Do you cough up blood?" also contains "cough", but means an emergency.
            bleeding = "blood" in question or "خون" in question
            reply = self("yes" if any(a in question for a in answers) and not bleeding else "no")
        assert count >= MIN_QUESTIONS or reply["kind"] == "emergency"
        return reply


def test_english_cold(client):
    chat = Chat(client)
    r = chat("I have a runny nose, sore throat and a cough")
    assert "sore throat" in r["messages"][0]
    assert "age" in r["messages"][-1].lower() or "old" in r["messages"][-1]
    assert chat("25")["buttons"]
    r = chat.finish(chat("male"), ("nasal", "throat", "cough"))
    assert r["kind"] == "result"
    names = " ".join(x["name"] for x in r["results"]).lower()
    assert "cold" in names or "sore throat" in names or "laryngitis" in names
    assert "ebola" not in names


@pytest.mark.parametrize("text,age,yes,expected", [
    ("I have a fever, headache and body aches", 28, ("fever", "chill", "tired", "contact"), "flu"),
    ("I have heartburn after eating", 45, ("burning", "eating", "lying"), "acid reflux"),
    ("my ear hurts and I have a fever", 6, ("ear pain", "fever"), "ear infection"),
    ("I have wheezing and a cough at night", 20, ("wheez", "asthma", "cough", "night"), "asthma"),
    ("I feel tired and look pale and dizzy", 30, ("fatigue", "pale", "dizz", "lighthead"), "anaemia"),
    ("I have itchy eyes and I keep sneezing", 22, ("itch", "tears", "allerg", "nasal"), "nasal allergy"),
])
def test_everyday_cases(client, text, age, yes, expected):
    chat = Chat(client)
    chat(text)
    chat(str(age))
    r = chat.finish(chat("male"), yes)
    assert any(expected in x["name"].lower() for x in r["results"])


def test_urdu_chat_is_in_urdu(client):
    chat = Chat(client, "ur")
    r = chat("مجھے بخار اور کھانسی ہے")
    assert "بخار" in r["messages"][0]
    chat("۳۰")
    r = chat.finish(chat("عورت"), ("بخار", "کھانسی"))
    assert r["kind"] == "result" and r["results"]
    for text in r["messages"] + r["end"] + [x["name"] for x in r["results"]]:
        assert any("\u0600" <= c <= "\u06ff" for c in text)


def test_emergency_interrupts_questions(client):
    chat = Chat(client)
    chat("I have a cough")
    chat("40")
    chat("female")
    assert chat("now I can't breathe")["kind"] == "emergency"
    assert "buttons" not in chat("hello")


def test_alarming_combination_from_separate_answers(client):
    chat = Chat(client)
    r = chat("I have chest pain")
    assert r.get("kind") != "emergency"
    chat("60")
    chat("male")
    assert chat("yes, and I also have difficulty breathing")["kind"] == "emergency"


def test_medical_question_has_a_source(client):
    r = Chat(client)("What are the symptoms of asthma?")
    assert r["kind"] == "answer" and "asthma" in " ".join(r["messages"]).lower()
    assert r["source"]["url"].startswith("http")


def test_urdu_question(client):
    r = Chat(client, "ur")("دمہ کیا ہے؟")
    assert r["kind"] == "answer" and "asthma" in " ".join(r["messages"]).lower()


@pytest.mark.parametrize("text", ["tell me a joke", "who won the match", "asdkjh qwe", "", "???", "میچ کون جیتا",
                                  "what is flurbazine syndrome"])
def test_unrelated_text_gets_no_medical_result(client, text):
    assert Chat(client)(text).get("kind") not in ("result", "answer")


def test_bad_age_is_asked_again(client):
    chat = Chat(client)
    chat("I have a fever")
    for bad in ("500", "-3", "abc"):
        assert "0 to 120" in chat(bad)["messages"][0]
    assert chat("30")["buttons"]


def test_condition_only_the_text_model_knows(client):
    r = Chat(client)("I am always thirsty, I urinate a lot and my cuts heal slowly")
    chat_names = [x["name"].lower() for x in r.get("also", [])]
    assert "diabetes" in chat_names


def test_no_pregnancy_question_for_men(client):
    chat = Chat(client)
    chat("I have nausea and belly pain")
    chat("30")
    chat("male")
    r = chat("since_days")
    while r.get("progress"):
        assert "pregnan" not in r["messages"][-1] and "menstru" not in r["messages"][-1]
        r = chat("unknown")
    assert r["kind"] == "result"


def test_chats_are_separate_and_can_be_forgotten(client):
    a, b = Chat(client), Chat(client)
    a("I have a fever")
    assert "buttons" not in b("hello")
    assert a.key in chats
    client.delete(f"/api/chat/{a.key}")
    assert a.key not in chats


def test_api_rejects_bad_input(client):
    assert client.post("/api/chat", json={"message": "x" * 3000, "lang": "en"}).status_code == 422
    assert client.post("/api/chat", json={"message": "hi", "lang": "fr"}).status_code == 422
    assert client.get("/", headers={"host": "evil.example"}).status_code == 403


def test_heart_api(client):
    r = client.post("/api/heart", json={"age": "55", "sex": "1", "chol": "", "exang": "1"})
    assert r.status_code == 200 and 0 < r.json()["probability"] < 1 and r.json()["model"] == "home"
    r = client.post("/api/heart", json={"age": "5", "sex": "1"})
    assert r.status_code == 422 and r.json()["detail"] == "age"


def check_plan(care):
    assert care["treat"] and care["doctor"] and care["when"]
    assert care["home"] or care["rule_out"]


def test_result_always_has_treatment_and_doctor(client):
    chat = Chat(client)
    chat("I have a fever, headache and body aches")
    chat("28")
    r = chat.finish(chat("male"), ("fever", "chill", "tired", "contact"))
    for x in r["results"] + r["also"]:
        check_plan(x["care"])
    assert r["cautions"] and any("doctor" in line for line in r["end"])
    assert ["Age", "28"] in r["summary"]


def test_unclear_result_still_has_general_advice(client):
    chat = Chat(client)
    chat("I feel tired")
    chat("30")
    r = chat.finish(chat("male"))
    plans = [x["care"] for x in r["results"] + r["also"]] + ([r["general"]] if r["general"] else [])
    assert plans
    for plan in plans:
        check_plan(plan)


def test_age_sex_and_duration_are_read_from_the_message(client):
    r = Chat(client)("I am a 45 year old woman and I have had a cough for 3 weeks")
    assert r.get("progress"), r


def test_long_cough_is_sent_for_a_tb_check(client):
    chat = Chat(client)
    r = chat.finish(chat("I am a 45 year old man and I have had a cough for 3 weeks"), ("cough",))
    assert any("TB" in line for line in r["end"])
    assert r["urgency"] != "if_needed"


def test_child_and_pregnancy_cautions(client):
    chat = Chat(client)
    r = chat.finish(chat("my son is 6 years old, he has had a fever and ear pain for 2 days"), ("ear", "fever"))
    assert any("aspirin" in c for c in r["cautions"])
    chat = Chat(client)
    r = chat.finish(chat("I am pregnant, 30 years old and I have had heartburn for 2 days"), ("burning", "eating"))
    assert any("pregnant" in c for c in r["cautions"])


def test_adding_a_symptom_continues_the_case(client):
    chat = Chat(client)
    chat("I have a cough")
    chat("30")
    chat.finish(chat("male"))
    r = chat("I also have a fever")
    assert "last case" in r["messages"][0] and "fever" in " ".join(r["messages"])
    while r.get("progress"):
        r = chat("no")
    facts = dict(r["summary"])
    assert facts["Age"] == "30" and "cough" in facts["Has"] and "fever" in facts["Has"]


@pytest.mark.parametrize("text,label", [("I have a fevr and hedache", "fever"), ("my stomache hurts and I am vommiting", "vomiting"),
                                        ("bad diarhea since yesterday", "diarrhoea"), ("I have a soar throat and cougth", "cough")])
def test_spelling_mistakes(client, text, label):
    assert label in Chat(client)(text)["messages"][0]


@pytest.mark.parametrize("text", ["I have chest pian and cant breathe", "he had a siezure", "she is unconcious"])
def test_misspelt_emergencies(client, text):
    assert Chat(client)(text)["kind"] == "emergency"


@pytest.mark.parametrize("text", ["I have an earache", "I feel breathless", "the sore is weeping", "my ear feels funny", "I feel weary",
                                  "I was singing and painting", "it is sunny", "I was hired and then retired"])
def test_real_words_are_not_corrected(text):
    assert fix_spelling(text, Search.load().known_words) == text


def test_adding_a_symptom_never_lowers_urgency(client):
    chat = Chat(client)
    first = chat.finish(chat("I am a 70 year old man and I have had a fevr and a cough for 5 days"), ("cough", "fever", "sputum"))
    assert first["urgency"] in ("today", "emergency")
    r = chat("I also have a runny nose")
    while r.get("progress"):
        r = chat("no")
    assert ORDER.index(r["urgency"]) >= ORDER.index(first["urgency"])
    facts = dict(r["summary"])
    assert "fevr" in facts["In their own words"] and "runny nose" in facts["In their own words"]
    assert "?" not in facts["Has"] + facts.get("Does not have", "") and "Are you" not in facts.get("Does not have", "")
