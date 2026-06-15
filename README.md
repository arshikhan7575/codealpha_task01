# FAQ Chatbot — Setup & Run Guide

## Project Structure
```
faq_chatbot/
├── app.py              ← Flask backend (NLP engine)
├── faqs.json           ← FAQ dataset (edit to add your own)
├── requirements.txt    ← Python dependencies
├── templates/
│   └── index.html      ← Chat UI
└── README.md
```

## Setup (Mac/Linux)

### 1. Create and activate virtual environment
```bash
python3 -m venv chatbot_env
source chatbot_env/bin/activate
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the app
```bash
python3 app.py
```

### 4. Open in browser
```
http://localhost:5000
```

---

## Features
- TF-IDF + Cosine Similarity matching
- NLP preprocessing (lemmatization, stopword removal, POS tagging)
- Spell correction (pyspellchecker)
- Confidence score on every answer
- Category filtering (sidebar)
- Related questions as clickable chips
- Thumbs up/down feedback
- Typing indicator animation
- Session stats
- Suggested starter questions
- Fallback message when no match found

## Adding your own FAQs
Edit `faqs.json` — each entry needs:
```json
{
  "category": "Your Category",
  "question": "What is the question?",
  "answer": "This is the answer."
}
```
Restart the server after editing.

## API Endpoints
| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | /api/chat | Send a message |
| GET | /api/categories | List all categories |
| GET | /api/suggestions | Get suggested questions |
| POST | /api/feedback | Submit thumbs up/down |
| GET | /api/stats | Session statistics |
| GET | /api/history | Conversation history |
