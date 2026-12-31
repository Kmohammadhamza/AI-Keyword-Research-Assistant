# AI Keyword Research Assistant

Task ID: AI-CM-006 | Student Code: DAS017904
Task link: ADD YOUR TASK LINK HERE

Expands a seed keyword, classifies search intent, estimates metrics, scores
priority and clusters keywords.

**Volume, difficulty, CPC and trend are simulated, not real search data.**

## Setup
    python -m venv venv
    source venv/bin/activate        # Windows: venv\Scripts\activate
    pip install -r requirements.txt

## Run
    python main.py "machine learning"
    python main.py "digital marketing" --clusters 4 --competitors competitors.txt
    python app.py                   # web app at http://127.0.0.1:5000
    python -m pytest                # tests

## Features
Keyword expansion, intent classification, difficulty / volume / CPC estimation,
TF-IDF + K-Means clustering, priority scoring, content type and SERP feature
suggestions, competitor gap (from a list you provide), trend label, CSV/Excel
export, Flask web interface.

## Files
- `keyword_assistant.py`: core logic
- `main.py`: command line
- `app.py`, `templates/index.html`: web interface
- `test_assistant.py`: tests
