"""
============================================================
  FAQ Chatbot Backend
  Stack: Flask + NLTK + scikit-learn (TF-IDF + Cosine Similarity)
  Features:
    - TF-IDF vectorization
    - Cosine similarity matching
    - NLP preprocessing (tokenize, lemmatize, stopword removal)
    - Spell correction (pyspellchecker)
    - Confidence threshold (low-confidence fallback)
    - Category filtering
    - Conversation history
    - Feedback collection
    - Suggested questions
============================================================
"""

import json
import re
import string
import os
from datetime import datetime
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS

import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# ─── Download NLTK data ───────────────────────────────────
for pkg in ['punkt', 'stopwords', 'wordnet', 'averaged_perceptron_tagger', 'punkt_tab']:
    try:
        nltk.download(pkg, quiet=True)
    except Exception:
        pass

# ─── App setup ────────────────────────────────────────────
app = Flask(__name__)
CORS(app)

# ─── Load FAQ data ────────────────────────────────────────
with open('faqs.json', 'r') as f:
    FAQ_DATA = json.load(f)

questions   = [item['question'] for item in FAQ_DATA]
answers     = [item['answer']   for item in FAQ_DATA]
categories  = [item['category'] for item in FAQ_DATA]
unique_cats = sorted(set(categories))

# ─── NLP setup ────────────────────────────────────────────
lemmatizer = WordNetLemmatizer()
stop_words  = set(stopwords.words('english'))
# Keep question words — they carry meaning in FAQ matching
keep_words  = {'what','when','where','who','why','how','which','do','does','can','is','are'}
stop_words -= keep_words

feedback_log   = []   # stores {"question", "answer", "rating", "timestamp"}
conversation_history = []  # per-session history (in-memory)

# ─── Spell correction (optional, graceful fallback) ───────
try:
    from spellchecker import SpellChecker
    spell = SpellChecker()
    SPELL_AVAILABLE = True
except ImportError:
    SPELL_AVAILABLE = False

def correct_spelling(text: str) -> str:
    if not SPELL_AVAILABLE:
        return text
    words = text.split()
    corrected = []
    for w in words:
        candidates = spell.candidates(w)
        if candidates:
            corrected.append(spell.correction(w) or w)
        else:
            corrected.append(w)
    return ' '.join(corrected)

# ─── Text preprocessing ───────────────────────────────────
def get_wordnet_pos(word):
    tag = nltk.pos_tag([word])[0][1][0].upper()
    tag_map = {'J': wordnet.ADJ, 'V': wordnet.VERB, 'N': wordnet.NOUN, 'R': wordnet.ADV}
    return tag_map.get(tag, wordnet.NOUN)

def preprocess(text: str) -> str:
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t not in string.punctuation]
    tokens = [lemmatizer.lemmatize(t, get_wordnet_pos(t)) for t in tokens if t not in stop_words]
    return ' '.join(tokens)

# ─── Build TF-IDF index ───────────────────────────────────
processed_questions = [preprocess(q) for q in questions]

vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),   # unigrams + bigrams for better matching
    min_df=1,
    analyzer='word'
)
tfidf_matrix = vectorizer.fit_transform(processed_questions)

# ─── Core matching logic ──────────────────────────────────
CONFIDENCE_THRESHOLD = 0.15   # below this → "I don't know"

def find_best_match(user_query: str, category_filter: str = None):
    corrected = correct_spelling(user_query)
    processed = preprocess(corrected)

    try:
        query_vec = vectorizer.transform([processed])
    except Exception:
        return None, 0.0, -1

    sims = cosine_similarity(query_vec, tfidf_matrix).flatten()

    # Apply category filter
    if category_filter and category_filter != 'All':
        for i, cat in enumerate(categories):
            if cat != category_filter:
                sims[i] = 0.0

    best_idx   = int(np.argmax(sims))
    best_score = float(sims[best_idx])

    if best_score < CONFIDENCE_THRESHOLD:
        return None, best_score, -1

    return answers[best_idx], best_score, best_idx

def get_related_questions(idx: int, n: int = 3) -> list:
    """Return questions from the same category, excluding the matched one."""
    cat = categories[idx] if idx >= 0 else None
    related = [
        questions[i] for i, c in enumerate(categories)
        if c == cat and i != idx
    ]
    return related[:n]

def get_suggested_questions(category: str = None, n: int = 5) -> list:
    if category and category != 'All':
        pool = [q for q, c in zip(questions, categories) if c == category]
    else:
        # One from each category
        seen = set()
        pool = []
        for q, c in zip(questions, categories):
            if c not in seen:
                pool.append(q)
                seen.add(c)
    return pool[:n]

# ─── Routes ───────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/chat', methods=['POST'])
def chat():
    data       = request.get_json()
    user_msg   = data.get('message', '').strip()
    cat_filter = data.get('category', 'All')

    if not user_msg:
        return jsonify({'error': 'Empty message'}), 400

    answer, score, idx = find_best_match(user_msg, cat_filter)

    # Save to conversation history
    conversation_history.append({
        'role': 'user',
        'text': user_msg,
        'timestamp': datetime.now().strftime('%H:%M')
    })

    if answer:
        related = get_related_questions(idx)
        response = {
            'answer':    answer,
            'confidence': round(score * 100, 1),
            'category':  categories[idx],
            'matched_question': questions[idx],
            'related':   related,
            'idx':       idx,
            'found':     True
        }
        conversation_history.append({
            'role': 'bot',
            'text': answer,
            'timestamp': datetime.now().strftime('%H:%M')
        })
    else:
        fallback = (
            "I'm not sure I have a good answer for that. "
            "Try rephrasing your question, or browse by category. "
            "You can also contact support at support@company.com."
        )
        response = {
            'answer':    fallback,
            'confidence': round(score * 100, 1),
            'category':  None,
            'related':   get_suggested_questions(cat_filter),
            'idx':       -1,
            'found':     False
        }
        conversation_history.append({
            'role': 'bot',
            'text': fallback,
            'timestamp': datetime.now().strftime('%H:%M')
        })

    return jsonify(response)

@app.route('/api/categories', methods=['GET'])
def get_categories():
    return jsonify({'categories': ['All'] + unique_cats})

@app.route('/api/suggestions', methods=['GET'])
def suggestions():
    cat = request.args.get('category', 'All')
    return jsonify({'suggestions': get_suggested_questions(cat)})

@app.route('/api/feedback', methods=['POST'])
def feedback():
    data = request.get_json()
    feedback_log.append({
        'question':  data.get('question'),
        'answer':    data.get('answer'),
        'rating':    data.get('rating'),   # 'up' or 'down'
        'timestamp': datetime.now().isoformat()
    })
    return jsonify({'status': 'ok'})

@app.route('/api/history', methods=['GET'])
def history():
    return jsonify({'history': conversation_history[-20:]})

@app.route('/api/stats', methods=['GET'])
def stats():
    total   = len(feedback_log)
    helpful = sum(1 for f in feedback_log if f['rating'] == 'up')
    return jsonify({
        'total_questions': len(conversation_history) // 2,
        'total_feedback':  total,
        'helpful_pct':     round(helpful / total * 100) if total else 0,
        'categories':      unique_cats
    })

if __name__ == '__main__':
    print("=" * 50)
    print("  FAQ Chatbot running at http://localhost:5000")
    print("=" * 50)
    app.run(debug=True, port=5000)
