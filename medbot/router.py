"""Decide what a message is: small talk, a medical question, symptoms, or something else."""

import json
import random

from .paths import PROJECT
from .search import read_medquad
from .symptoms import load_texts

SMALLTALK = ("greetings", "goodbye", "age", "name")

EXTRA = {
    "greetings": ["hello there", "good morning", "salam", "assalam o alaikum", "السلام علیکم", "ہیلو", "آداب", "kya haal hai", "صبح بخیر"],
    "goodbye": ["ok bye", "see you", "خدا حافظ", "اللہ حافظ", "allah hafiz", "khuda hafiz", "پھر ملیں گے"],
    "age": ["آپ کی عمر کیا ہے", "تمہاری عمر کتنی ہے", "aap ki umar kya hai"],
    "name": ["آپ کون ہیں", "آپ کا نام کیا ہے", "aap ka naam kya hai", "are you a real doctor", "are you a robot", "are you a person",
             "who made you", "کیا آپ اصلی ڈاکٹر ہیں", "kya aap doctor hain"],
    "help": ["what can you do", "how can you help me", "what do you do", "i need help", "help", "how do i use this", "what can i ask you",
             "how do i start", "what are your features", "i don't know what to write", "show me what you can do", "guide me",
             "آپ کیا کر سکتے ہیں", "میری مدد کریں", "میں کیا پوچھ سکتا ہوں", "یہ کیسے کام کرتا ہے", "aap kaise madad karte hain", "meri madad karo",
             "main kya pooch sakta hoon"],
    "vague": ["i feel bad", "i am sick", "i am ill", "i don't feel good", "i feel sick", "i feel unwell", "i am unwell", "not feeling well",
              "i am not okay", "i feel awful", "i feel terrible today", "something feels wrong in my body", "i have a health problem",
              "i have a problem with my health", "my body feels strange", "i have been unwell for days", "i think i have a disease",
              "i need medical advice", "my condition is getting worse", "طبیعت ٹھیک نہیں", "میں بیمار ہوں", "میری صحت ٹھیک نہیں ہے",
              "مجھے کچھ ہو گیا ہے", "کئی دن سے طبیعت خراب ہے", "tabiyat kharab hai", "meri sehat theek nahi", "mujhe acha nahi lag raha",
              "main theek nahi hoon", "mujhe koi bemari hai"],
    "feelings": ["i am sad", "i feel depressed", "i am very stressed", "i feel hopeless", "i am anxious all the time", "i am worried",
                 "i feel alone", "i am under a lot of pressure", "i can't stop crying", "i feel empty inside", "i am scared", "i am so upset",
                 "i have no motivation", "i feel nervous before my exam", "i am heartbroken", "i don't enjoy anything", "my mood is low",
                 "i overthink everything", "میں اداس ہوں", "مجھے بہت ٹینشن ہے", "میں ڈپریشن میں ہوں", "مجھے گھبراہٹ رہتی ہے", "میں بہت اکیلا محسوس کرتا ہوں",
                 "مجھے ڈر لگتا ہے", "main udaas hoon", "main pareshan hoon", "mujhe depression hai", "mera dil nahi lagta", "mujhe ghabrahat hoti hai"],
    "medicine": ["how much paracetamol should i take", "what is the dose of aspirin", "which medicine should i take", "give me a medicine",
                 "can i take ibuprofen with alcohol", "is it safe to take two painkillers", "how many tablets a day", "what tablet is good for a headache",
                 "recommend a medicine for cough", "can i stop taking my medicine", "should i take antibiotics", "how many mg of this drug",
                 "can i give my baby cough syrup", "prescribe me something", "کون سی دوا لوں", "دوا بتائیں", "کتنی گولیاں لینی چاہئیں",
                 "کیا میں یہ دوا بند کر دوں", "سر درد کی دوا بتائیں", "konsi dawai loon", "dawa batao", "kitni goliyan khaun", "khansi ki dawa batayen"],
    "thanks": ["thanks", "thank you", "thank you so much", "that was helpful", "ok great", "thx", "شکریہ", "بہت شکریہ", "shukriya",
               "bohat shukriya", "appreciate it", "cheers"],
    "question": ["کیا شوگر کا علاج ممکن ہے؟", "ڈینگی کیسے پھیلتا ہے؟", "ملیریا کی علامات کیا ہیں؟", "ہائی بلڈ پریشر سے کیسے بچا جا سکتا ہے؟",
                 "دمہ کیا ہے؟", "یرقان کی وجہ کیا ہے؟", "ٹی بی کا علاج کیا ہے؟", "مائیگرین کیوں ہوتا ہے؟", "کینسر کی اقسام کیا ہیں؟",
                 "sugar ka ilaj kya hai", "dengue kaise phailta hai", "malaria ki alamat kya hain", "how is asthma treated",
                 "what causes high blood pressure", "can diabetes be prevented", "is migraine hereditary", "what foods are good for anemia",
                 "how do vaccines work", "tell me about tuberculosis", "how to prevent flu", "what is a normal blood pressure",
                 "difference between type 1 and type 2 diabetes", "is pneumonia contagious", "how long does the flu last"],
    "symptom": ["مجھے بخار ہے", "مجھے کل سے کھانسی اور بخار ہے", "میرے سر میں بہت درد ہے", "پیٹ میں درد اور الٹی ہو رہی ہے",
                "جسم پر خارش اور دانے ہیں", "مجھے بہت تھکاوٹ رہتی ہے", "گلے میں درد ہے", "کمر میں درد ہے", "سانس لینے میں مشکل ہے",
                "mujhe bukhar hai", "mere sar mein dard hai", "pait mein dard hai", "mujhe khansi aur nazla hai", "ulti aa rahi hai",
                "my head hurts", "i have a fever", "my stomach hurts", "i have been coughing for three days", "i feel dizzy",
                "my back is killing me", "i am always thirsty and urinate a lot", "my son has a fever and rash", "i feel very weak",
                "my knee is swollen", "i can't sleep and feel tired", "burning when i pee", "my ear hurts"],
    "other": ["what is the weather today", "who won the match", "tell me a joke", "write me a poem", "what is the capital of france",
              "book a flight to dubai", "play some music", "how do i fix my car", "what is 2 plus 2", "who is the prime minister",
              "help me with my homework", "how to learn python", "what time is it", "recommend a movie", "best phone to buy", "stock prices",
              "translate this sentence", "how to cook biryani", "i want pizza", "i am bored", "my laptop is slow", "football news",
              "asdf qwer", "blah blah", "آج موسم کیسا ہے", "مجھے لطیفہ سناؤ", "پاکستان کا دارالحکومت کیا ہے", "میچ کون جیتا",
              "aaj mausam kaisa hai", "mujhe gana sunao", "how to invest money", "is there a god", "sell my house",
              "i love cricket", "what is bitcoin", "how do airplanes fly", "how far is the moon", "history of rome", "fix my phone screen"],
}


def training_examples(seed=0):
    """(texts, labels) balanced so that no single source drowns the others."""
    rng = random.Random(seed)
    intents = json.loads((PROJECT / "intents.json").read_text(encoding="utf-8"))["intents"]
    data = {name: list(items) for name, items in EXTRA.items()}
    for intent in intents:
        if intent["tag"] in SMALLTALK:
            data[intent["tag"]] += intent["patterns"]
        elif intent["tag"].endswith("symptoms"):
            data["symptom"] += intent["patterns"]
    data["question"] += rng.sample([e["question"] for e in read_medquad()], 250)
    data["symptom"] += rng.sample(load_texts("train")[0], 200)
    pairs = [(text, name) for name, items in data.items() for text in items]
    return [p[0] for p in pairs], [p[1] for p in pairs]
