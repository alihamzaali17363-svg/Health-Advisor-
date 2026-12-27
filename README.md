# Health Advisor: a health information chatbot

Health Advisor (first called MedBot) runs in your browser and understands English, Urdu and Roman Urdu.
It works offline once set up. Claude AI can be switched on for more natural conversation.
It is an educational project. **It does not diagnose, it can be wrong, and it does not replace a doctor.**

## What it does
- **Symptom check:** fill in a short form, answer up to 8 follow-up questions, and see possible causes with the reasons for each.
- **Treatment and doctor:** every result says what to do at home, the usual treatment, which doctor to see and how soon. It never gives doses.
- **Case record:** the facts collected so far stay visible beside the conversation.
- **Summary for your doctor:** print the symptoms, answers and results.
- **Medical questions:** finds the closest answer from US National Institutes of Health pages and links to the source.
- **Emergency warnings:** fixed rules spot signs such as chest pain with breathlessness and stop the normal chat.
- **Heart check:** a short form that gives an educational risk estimate.
- **Conversation:** unclear or vague messages get a helpful reply and choices to tap. With Claude AI on, Claude answers these, health questions and questions about your result.
- **Voice:** speak your message, or listen to replies, where the browser supports it.

## Start it (Windows PowerShell, in this folder)
```powershell
& "$env:USERPROFILE\.venvs\medbot\Scripts\python.exe" -m medbot.server
```
Then open <http://127.0.0.1:8000>. Press Ctrl+C to stop.

## Turn on Claude AI (optional)
Each Claude reply costs money, roughly 2 to 4 US cents by our estimate. Emergencies and the symptom check never use Claude.
1. Create a Claude Console account at <https://platform.claude.com>, add credit, and set a spending limit.
2. Sign in on this computer: `ant auth login   # or set ANTHROPIC_API_KEY`, ant CLI: <https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart>
3. Restart Health Advisor and press **Turn on** under Settings, Claude AI. The same page says why if it cannot connect.

Never put a key in the project files. To use another Claude model, set `MEDBOT_MODEL` before starting.

## Set it up on another computer
You need Python 3.12 or newer, and about 180 MB of downloads plus the Python packages.
```powershell
py -m venv "$env:USERPROFILE\.venvs\medbot"
$python = "$env:USERPROFILE\.venvs\medbot\Scripts\python.exe"
& $python -m pip install -r medbot\requirements.txt
& $python -m medbot.download_data
& $python -m medbot.train
& $python -m medbot.server
```
Data and trained models are stored in `.medbot` in your user folder, outside this project.
To run the old-bot comparison in `evaluate`, also run `& $python -m nltk.downloader punkt_tab wordnet`.

## Check it
```powershell
& $python -m pytest medbot\tests     # tests
& $python -m medbot.evaluate         # all the numbers and charts in REPORT.md
```

## How it is organised
| File | Purpose |
|---|---|
| `medbot/emergency.py` | Emergency rules, checked first |
| `medbot/router.py` | Tells symptoms, questions and small talk apart |
| `medbot/symptoms.py`, `knowledge.py` | Symptom models, phrases and condition facts |
| `medbot/dialogue.py` | The conversation |
| `medbot/care.py`, `i18n/care.json` | Treatment, doctor and urgency for each condition |
| `medbot/reading.py`, `real_words.txt` | Reads age, sex, length of illness and spelling mistakes |
| `medbot/assistant.py` | The connection to Claude, and its instructions |
| `medbot/search.py`, `embedder.py` | Meaning-based search |
| `medbot/heart.py` | Heart-risk model |
| `medbot/server.py`, `static/`, `i18n/` | Web server, page, and texts in both languages |
| `medbot/train.py`, `evaluate.py`, `tests/` | Training, measurements and tests |
| `run_medbot.py`, `gui.py` | The first version, a desktop window |

Accuracy, methods and limits are in [REPORT.md](REPORT.md).

## Privacy
The server only accepts connections from this computer. Chats stay in memory and disappear when it stops.
With Claude AI on, the messages in the chat, age, sex, symptoms and results are sent to Anthropic, which may keep them for 30 days.
It is off until you switch it on, and the page asks first. Voice is the other exception. Voice typing may send
your speech to an online service such as Google, and some voices that read replies aloud (including Edge's Urdu voices) are online too. Health Advisor asks before using either.

## Data credits
- DDXPlus: Fansi Tchango et al., 2022, <https://arxiv.org/abs/2205.09148>
- Symptom descriptions: Gretel, `gretelai/symptom_to_diagnosis`, Apache 2.0
- MedQuAD: Ben Abacha and Demner-Fushman, BMC Bioinformatics, 2019, CC BY 4.0. LiveQA-Med 2017 test questions, by the same team, are used for evaluation.
- Protected word list: from WordNet, Princeton University
- Embedding model: `intfloat/multilingual-e5-small`, MIT, in the ONNX conversion by Xenova
- Heart disease data: UCI Machine Learning Repository
