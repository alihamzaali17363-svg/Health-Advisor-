"""Hand-written knowledge: how people phrase symptoms, and facts about conditions.

Features are DDXPlus question codes (E_..) plus a few derived ones:
LOC_*  where the pain is,  PAIN_*  how it feels,  SKIN_itch,  TRAVEL.
"""

import re

# DDXPlus body-part codes grouped into areas a person would name.
LOCATIONS = {
    "LOC_head": [25, 62, 89, 124, 166, 167],
    "LOC_face": [125, 126, 108, 109, 110, 111, 122, 121, 118, 57, 58, 59, 60, 90, 91, 32, 116, 117],
    "LOC_ear": [129, 130],
    "LOC_throat": [148, 115, 20, 21, 33, 174, 163, 137],
    "LOC_neck": [26, 38, 53, 54, 175, 176],
    "LOC_chest": [29, 101, 55, 56, 159, 160],
    "LOC_back": [39, 40, 170, 171, 127, 128, 113, 114],
    "LOC_belly": [187, 197, 87, 88, 103, 104, 84, 85, 14, 15],
    "LOC_groin": [16, 17, 153, 158, 168, 169],
    "LOC_arm": [30, 31, 194, 195, 27, 28, 45, 46, 177, 178, 78, 79],
    "LOC_leg": [51, 52, 92, 93, 119, 120, 172, 173, 105, 106, 47, 48, 34, 35, 99, 100],
}
PAIN = r"(pain\w*|ache\w*|aching|hurt\w*|sore\w*|cramp\w*)"
UR_PAIN = r"(درد|تکلیف|dard|dard|takleef)"


def _pain(en, ur):
    return (rf"({en})\W*(\w+\W+){{0,2}}{PAIN}|{PAIN}\W+(\w+\W+){{0,3}}({en})\b"
            rf"|({ur})\W*(\w+\W+){{0,2}}{UR_PAIN}")


# Phrases that mention each feature: English, Urdu script, Roman Urdu.
PHRASES = {
    "E_91": r"\bfever\w*|high temperature|running a temperature|بخار|bukh?a+r",
    "E_201": r"\bcough\w*|کھانسی|kha+n?si",
    "E_97": r"(sore|scratchy|painful|raw) throat|throat (is |feels |really )*(sore|hurt\w*|scratchy|pain\w*)|گل[اےہ]\w* (میں )?(درد|خراب|خراش)|gal[ae] (mein |me |main )?(dard|kharab|kharash)",
    "E_181": r"runny nose|(stuffy|blocked|congested|stuffed)[ -]?(up )?nose|nose (is |keeps |has been )*(running|runny|blocked|stuffy|stuffed)|nasal congestion|\bcongest\w*|نزلہ|ناک (بہ|بند)|nazla|naak (beh|band)",
    "E_182": r"(green|yellow)\w* (nasal|mucus|snot|discharge)|(پیلا|سبز) (نزلہ|ریشہ)",
    "E_66": r"short(ness)? of breath|breathless\w*|(difficulty|trouble|hard|problem\w*) (in |to |with )?breath\w*|can'?t (breathe|catch my breath)|سانس (لینے|لینا) (میں )?(دشواری|مشکل|تکلیف)|سانس پھول|sa+ns (phool|lene)",
    "E_214": r"\bwheez\w*|whistling (sound )?when|سیٹی|خرخر",
    "E_148": r"nause\w*|feel(ing)? sick|want to vomit|queasy|متلی|جی متلا|دل خراب|matli|ji matla",
    "E_211": r"\bvomit\w*|throw\w* up|threw up|الٹ[یی]|قے|ulti",
    "E_51": r"diarrh\w*|loose (motion|stool)\w*|دست|اسہال|پیچش|loose motion|\bdast\b",
    "E_94": r"\bchills?\b|shiver\w*|کپکپی|سردی لگ|kapkapi|sardi lag",
    "E_50": r"sweat\w*|پسین\w+|pasin\w*",
    "E_82": r"\bfaint\w*|about to (pass out|faint)|چکر|chakk?ar",
    "E_76": r"\bdizz\w*|light-?headed\w*|سر گھوم|sar ghoom",
    "E_89": r"\bfatigue\w*|\btired\w*|exhaust\w*|no energy|تھکاوٹ|تھکن|تھکا|thaka+[vw]at|thakan",
    "E_144": r"(muscle|body|joint)\w*( and \w+)? (pain\w*|ache\w*)|(ache|pain) all over|(muscles|body) (\w+ )?(hurt|ache)\w*|جسم (میں )?درد|بدن (میں )?درد|پٹھوں (میں )?درد|(jism|badan) (mein |me |main )?dard",
    "E_161": r"(loss of|lost my|no|poor) appetite|not hungry|بھوک (نہیں|کم|ختم)|bhook (nahi|kam)",
    "E_162": r"(losing|lost) (\w+ ){0,2}weight|weight loss|وزن (کم|گھٹ)|wazan kam",
    "E_96": r"(gain\w*|put on) (\w+ )?weight|weight gain|وزن بڑھ|wazan barh",
    "E_155": r"palpitation\w*|(heart|pulse) (is |feels |keeps |has been |was )*(racing|pounding|beating fast|fast|fluttering)|racing heart|دل (کی دھڑکن|تیز|زور)|dhar?kan",
    "E_173": r"heart ?burn|acid reflux|burning (\w+ ){0,4}(chest|stomach|throat)|سینے (میں |کی )?جلن|تیزابیت|معدے (میں |کی )?جلن|jalan|tezabiyat",
    "E_30": r"bloat\w*|پیٹ پھول|اپھارہ|pet phool",
    "E_129": r"\brash\w*|\bhives\b|red (spots|patches|bumps)|(skin) (\w+ ){0,3}(red|peeling|lesion\w*|bump\w*|spots)|blister\w*|خارش|دانے|چھال[ےا]|kharish|\bdane\b",
    "SKIN_itch": r"itch(y|ing|es)? (\w+ ){0,3}(skin|rash|arms?|legs?|body)|(skin|rash|body) (\w+ ){0,3}itch\w*|خارش|kharish",
    "E_170": r"itchy eyes?|eyes? (\w+ )?itch\w*|آنکھوں میں خارش",
    "E_127": r"watery eyes?|eyes? (\w+ )?water\w*|tearing|آنکھوں سے پانی",
    "E_74": r"(red|bloodshot) eyes?|eyes? (are |is )?red|آنکھیں? (لال|سرخ)|aa?nkh\w* (laal|surkh)",
    "E_169": r"itchy (nose|throat)|(nose|throat) (\w+ )?itch\w*|sneez\w*|چھینک|chh?ee?nk",
    "E_103": r"(lost|loss of|can'?t) (\w+ ){0,3}smell|سونگھ",
    "E_151": r"swell\w*|swollen|سوجن|سوج|sujan|soojan",
    "E_9": r"(swollen|painful) (lymph )?(nodes?|glands?)|lumps? in my neck|غدود",
    "E_212": r"hoarse\w*|(lost|losing) my voice|voice (\w+ ){0,2}(deep|hoarse|gone)|آواز (بیٹھ|بھاری)|awa+z baith",
    "E_65": r"(difficulty|trouble|hard|painful|hurts) (\w+ )?swallow\w*|can'?t swallow|نگلنے (میں )?(دشواری|مشکل|تکلیف)|nigalne",
    "E_16": r"anxious|anxiety|panic\w*|nervous|گھبراہٹ|بے چینی|ghabrahat|bechaini",
    "E_114": r"irritab\w*|mood swings?|چڑچڑ",
    "E_39": r"\bconfus\w*|disorient\w*",
    "E_177": r"numb\w*|tingl\w*|سن ہو|جھنجھناہٹ|sunn",
    "E_140": r"(black|tarry) (stool|poop)\w*|(stool|poop)\w* (\w+ )?black|کالا پاخانہ",
    "E_179": r"blood in (\w+ )?(stool|poop)|bloody stool|پاخانے میں خون",
    "E_45": r"cough\w* (up )?(\w+ )?blood|کھانسی میں خون",
    "E_210": r"(vomit\w*|throw\w* up) (up )?(\w+ )?blood|خون کی (الٹی|قے)",
    "E_77": r"\b(phlegm|sputum|mucus)\b|بلغم|balgh?am",
    "E_188": r"dark urine|pale stools?|پیشاب (گہرا|پیلا)",
    "E_154": r"\bpale\b|رنگ پیلا",
    "E_84": r"weak(ness)? in (\w+ ){0,3}(arms?|legs?)|(arms?|legs?) (\w+ )?weak|(ٹانگوں|بازوؤں) میں کمزوری",
    "E_52": r"double vision|seeing double|دو دو نظر",
    "E_206": r"mouth (ulcers?|sores?)|منہ (میں |کے )?(چھالے|زخم)",
    "E_219": r"(worse|more) at night|رات کو (زیادہ|بڑھ)",
    "E_215": r"(worse|after|when i) (\w+ ){0,2}eat(ing)?|کھانے کے بعد",
    "E_104": r"(have|had|with) (high blood pressure|hypertension)|بلڈ پریشر|blood pressure (hai|high)",
    "E_69": r"(i have|i am|i'm) (a )?diabet\w*|شوگر (کا|کی) مریض|sugar (ka|ki) mare+z",
    "E_124": r"i have asthma|(had|history of) asthma|مجھے دمہ|dama hai",
    "E_79": r"\bi (\w+ )?smoke|smoker|سگریٹ|cigarette",
    "E_167": r"\bpregnant\b|حاملہ",
    "TRAVEL": r"(travell?ed|came back|returned) (\w+ ){0,3}(from|abroad|to)\b|بیرون ملک",
    "LOC_head": _pain("head|temples?|forehead", "سر|sar|sir") + r"|head-?ache\w*|migraine\w*|سر ?درد|sar ?dard",
    "LOC_face": _pain("face|eyes?|cheeks?|jaw|tooth|teeth|sinus\\w*", "چہرے|آنکھ\\w*|جبڑے|دانت\\w*|daa?nt"),
    "LOC_ear": _pain("ears?", "کان|kaa?n") + r"|ear-?ache",
    "LOC_throat": _pain("throat", "گلے|galay|gale"),
    "LOC_neck": _pain("neck", "گردن|gardan"),
    "LOC_chest": _pain("chest|ribs?", "سینے|چھاتی|see?ne|chaa?ti") + r"|chest (tight\w*|pressure)|tight\w* in (my |the )?chest",
    "LOC_back": _pain("back", "کمر|kamar") + r"|back-?ache",
    "LOC_belly": _pain("belly|stomach|abdom\\w*|tummy", "پیٹ|معدے|pai?t|mede") + r"|stomach-?ache",
    "LOC_groin": _pain("groin|testic\\w*", "جانگھ"),
    "LOC_arm": _pain("arms?|shoulders?|elbows?", "بازو|کندھے|baa?zu|kandhe"),
    "LOC_leg": _pain("legs?|knees?|thighs?|calf|calves|hips?|ankles?", "ٹانگ\\w*|گھٹن\\w*|taa?ng\\w*|ghutn\\w*"),
    "PAIN_severe": r"(severe|unbearable|terrible|intense|excruciating|worst) (\w+ ){0,2}pain|شدید (\w+ )?درد|shadeed dard",
}
PHRASES = {k: re.compile(v, re.I) for k, v in PHRASES.items()}

# Never asked in chat: too sensitive for a demo, or meaningless to most people.
# They still count in the DDXPlus benchmark.
NOT_ASKED = {
    "E_17", "E_189", "E_2", "E_61", "E_115", "E_62", "E_27", "E_163", "E_195", "E_183", "E_207", "E_48", "E_102",
    "E_11", "E_141", "E_28", "E_165", "E_139", "E_197", "E_184", "E_149", "E_137", "E_147", "E_31", "E_123", "E_153",
    "E_187", "E_1", "E_160", "E_198", "E_199", "E_200", "E_60", "E_35", "E_7", "E_143", "E_209", "E_12", "E_120",
    "E_121", "E_142", "E_29", "E_46", "E_101", "E_72", "E_4", "E_18", "E_138", "E_44", "E_126", "E_81", "E_158",
    "LOC_throat",  # asked as "sore throat"
}
FEMALE_ONLY = {"E_145", "E_167"}

# A "yes" to one of these stops the questions and advises urgent care.
RED_FLAGS = {"E_210", "E_45", "E_156", "E_43", "E_159", "E_194", "E_63", "E_128"}
RED_PAIRS = [("LOC_chest", "E_66"), ("LOC_chest", "E_50"), ("LOC_chest", "E_82"), ("E_66", "E_75"),
             ("E_42", "E_66"), ("E_129", "E_66")]

# code: (plain English name, how common [1 common, 0.3 uncommon, 0.05 rare], needs urgent care)
# DDXPlus lists rare and common diseases almost equally often, so without the
# second number the chat would suggest Ebola for a fever. These weights are a
# judgement, not taken from a dataset; the benchmark is reported without them.
CONDITIONS = {
    "Spontaneous pneumothorax": ("Collapsed lung (pneumothorax)", 0.05, True),
    "Cluster headache": ("Cluster headache", 0.3, False),
    "Boerhaave": ("Tear in the food pipe (Boerhaave syndrome)", 0.05, True),
    "Spontaneous rib fracture": ("Rib fracture", 0.3, False),
    "GERD": ("Acid reflux (GERD)", 1, False),
    "HIV (initial infection)": ("Early HIV infection", 0.05, False),
    "Anemia": ("Anaemia (low iron or blood count)", 1, False),
    "Viral pharyngitis": ("Viral sore throat", 1, False),
    "Inguinal hernia": ("Groin hernia", 0.3, False),
    "Myasthenia gravis": ("Myasthenia gravis (muscle weakness)", 0.05, False),
    "Whooping cough": ("Whooping cough", 0.3, False),
    "Anaphylaxis": ("Severe allergic reaction (anaphylaxis)", 0.3, True),
    "Epiglottitis": ("Epiglottitis (throat swelling)", 0.05, True),
    "Guillain-Barré syndrome": ("Guillain-Barré syndrome", 0.05, True),
    "Acute laryngitis": ("Laryngitis (inflamed voice box)", 1, False),
    "Croup": ("Croup", 0.3, True),
    "PSVT": ("Fast heart rhythm (PSVT)", 0.3, True),
    "Atrial fibrillation": ("Irregular heart rhythm (atrial fibrillation)", 0.3, True),
    "Bronchiectasis": ("Bronchiectasis (widened airways)", 0.05, False),
    "Allergic sinusitis": ("Nasal allergy", 1, False),
    "Chagas": ("Chagas disease", 0.01, False),
    "Scombroid food poisoning": ("Fish-related food poisoning", 0.05, False),
    "Myocarditis": ("Inflamed heart muscle (myocarditis)", 0.05, True),
    "Larygospasm": ("Laryngospasm (vocal cord spasm)", 0.05, True),
    "Acute dystonic reactions": ("Muscle reaction to a medicine (dystonia)", 0.05, True),
    "Localized edema": ("Local swelling (oedema)", 0.3, False),
    "SLE": ("Lupus (SLE)", 0.05, False),
    "Tuberculosis": ("Tuberculosis (TB)", 0.3, False),
    "Unstable angina": ("Unstable angina (heart)", 0.3, True),
    "Stable angina": ("Stable angina (heart)", 0.3, True),
    "Ebola": ("Ebola", 0.001, True),
    "Acute otitis media": ("Middle ear infection", 1, False),
    "Panic attack": ("Panic attack", 1, False),
    "Bronchospasm / acute asthma exacerbation": ("Asthma attack", 1, True),
    "Bronchitis": ("Bronchitis", 1, False),
    "Acute COPD exacerbation / infection": ("COPD flare-up", 0.3, True),
    "Pulmonary embolism": ("Blood clot in the lung", 0.3, True),
    "URTI": ("Common cold / upper airway infection", 1, False),
    "Influenza": ("Flu (influenza)", 1, False),
    "Pneumonia": ("Pneumonia", 0.6, True),
    "Acute rhinosinusitis": ("Sinus infection", 1, False),
    "Chronic rhinosinusitis": ("Long-term sinusitis", 0.6, False),
    "Bronchiolitis": ("Bronchiolitis", 0.3, True),
    "Pulmonary neoplasm": ("Lung tumour", 0.05, False),
    "Possible NSTEMI / STEMI": ("Heart attack", 0.3, True),
    "Sarcoidosis": ("Sarcoidosis", 0.05, False),
    "Pancreatic neoplasm": ("Pancreatic tumour", 0.05, False),
    "Acute pulmonary edema": ("Fluid in the lungs", 0.3, True),
    "Pericarditis": ("Pericarditis (inflamed heart lining)", 0.05, True),
}

# Clearer wording than the dataset's own question text.
QUESTIONS_EN = {
    "LOC_head": "Do you have a headache?", "LOC_face": "Is there pain in your face, eyes, teeth or jaw?",
    "LOC_ear": "Do you have ear pain?", "LOC_throat": "Is the pain in your throat?",
    "LOC_neck": "Do you have neck pain?", "LOC_chest": "Do you have chest pain?",
    "LOC_back": "Do you have back pain?", "LOC_belly": "Do you have belly or stomach pain?",
    "LOC_groin": "Do you have pain in the groin?", "LOC_arm": "Do you have pain in an arm or shoulder?",
    "LOC_leg": "Do you have pain in a leg, knee or hip?",
    "PAIN_severe": "Is the pain severe (7 or more out of 10)?", "PAIN_sudden": "Did the pain start suddenly?",
    "SKIN_itch": "Is your skin itchy?", "TRAVEL": "Have you travelled abroad in the last 4 weeks?",
    "E_53": "Do you have pain related to this problem?",
    "E_129": "Do you have a rash, redness or other skin problem?",
    "E_146": "Are you taking a new blood-thinning medicine?",
    "E_202": "Is it a whooping cough (long fits followed by a gasp)?",
    "E_116": "Have you had a cold in the last 2 weeks?",
}
# Short names used when listing what was understood.
LABELS_EN = {
    "E_91": "fever", "E_201": "cough", "E_97": "sore throat", "E_181": "blocked or runny nose",
    "E_182": "coloured nasal discharge", "E_66": "difficulty breathing", "E_214": "wheezing", "E_148": "nausea",
    "E_211": "vomiting", "E_51": "diarrhoea", "E_94": "chills", "E_50": "sweating", "E_82": "feeling faint",
    "E_76": "dizziness", "E_89": "tiredness", "E_144": "body aches", "E_161": "loss of appetite",
    "E_162": "weight loss", "E_96": "weight gain", "E_155": "fast heartbeat", "E_173": "heartburn",
    "E_30": "bloating", "E_129": "skin problem", "SKIN_itch": "itchy skin", "E_170": "itchy eyes",
    "E_127": "watery eyes", "E_74": "red eyes", "E_169": "itchy nose or sneezing", "E_103": "loss of smell",
    "E_151": "swelling", "E_9": "swollen glands", "E_212": "hoarse voice", "E_65": "trouble swallowing",
    "E_16": "anxiety", "E_114": "irritability", "E_39": "confusion", "E_177": "numbness or tingling",
    "E_140": "black stools", "E_179": "blood in stool", "E_45": "coughing blood", "E_210": "vomiting blood",
    "E_77": "phlegm", "E_188": "pale stools or dark urine", "E_154": "pale skin", "E_84": "limb weakness",
    "E_52": "double vision", "E_206": "mouth ulcers", "E_219": "worse at night", "E_215": "worse after eating",
    "E_104": "high blood pressure", "E_69": "diabetes", "E_124": "asthma", "E_79": "smoking",
    "E_167": "pregnancy", "TRAVEL": "recent travel", "LOC_head": "headache", "LOC_face": "face or jaw pain",
    "LOC_ear": "ear pain", "LOC_throat": "throat pain", "LOC_neck": "neck pain", "LOC_chest": "chest pain",
    "LOC_back": "back pain", "LOC_belly": "stomach pain", "LOC_groin": "groin pain",
    "LOC_arm": "arm or shoulder pain", "LOC_leg": "leg pain", "PAIN_severe": "severe pain",
    "PAIN_sudden": "sudden pain", "E_53": "pain", "E_88": "severe tiredness", "E_41": "contact with a sick person",
    "E_220": "pain when breathing in", "E_203": "coughing fits", "E_64": "breathless with little effort",
    "E_218": "worse with effort", "E_217": "worse lying down", "E_175": "feeling generally unwell", "E_32": "poor appetite",
    "E_174": "weight or appetite loss", "E_14": "chest pain at rest", "E_111": "fear of dying", "E_226": "often has allergies",
}
