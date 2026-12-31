# Project Report: AI Keyword Research Assistant

**Task ID:** AI-CM-006  **Student Code:** DAS017904  **Name:** MOHAMMAD khan

## 1. Objective
Build a tool that discovers, analyses and prioritises keywords for SEO content planning.

## 2. Technologies
Python, NLTK (Porter stemmer), scikit-learn (TF-IDF, K-Means), Pandas, Flask.

## 3. Method
1. **Expansion:** the seed is placed into modifier templates (informational,
   commercial, transactional, navigational, long-tail, year). Duplicates are removed.
2. **Intent:** whole-word rule matching. The intent with most matches wins.
   Confidence is its share of all matches; no match defaults to informational (30%).
3. **Metrics (simulated):** volume depends on word count, difficulty and CPC on
   intent. Keywords of 4+ words get 20 points less difficulty. A hash of the
   keyword seeds the random generator, so results repeat.
4. **Priority:** min(volume/1000, 50) + (100 - difficulty) x 0.45, plus 10 for
   commercial/transactional or minus 10 for navigational, limited to 0-100.
5. **Clustering:** the seed and stop words are removed (the seed is in every
   keyword), words are stemmed, intent is added as a feature, then TF-IDF and K-Means.
6. **Content mapping:** term rules choose a content type and likely SERP features.

## 4. Testing
Automated tests cover intent classification, duplicate removal, repeatability,
score range, clustering, empty input, the web page and both exports.

## 5. Limitations
- Metrics and trends are not real data.
- Intent is rule-based, not a trained model.
- Template expansion can produce unnatural phrases.
- Short keywords give TF-IDF little to work with, so cluster sizes can be uneven.

## 6. Future Work
Google Keyword Planner or Ahrefs integration, a trained intent classifier,
and sentence embeddings for clustering.
