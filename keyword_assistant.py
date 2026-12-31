"""AI Keyword Research Assistant (Task AI-CM-006).

Expands a seed keyword, classifies search intent, estimates metrics,
scores priority and clusters the results.

NOTE: search volume, difficulty, CPC and trend are SIMULATED from simple
heuristics. They are not real search data. Use Google Keyword Planner,
Ahrefs or SEMrush for real numbers.
"""

import hashlib
import random
import re
from collections import Counter
from datetime import date

import pandas as pd
from nltk.stem import PorterStemmer
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

YEAR = date.today().year

# Each modifier is a template; {kw} is replaced with the seed keyword.
MODIFIERS = {
    "informational": ["what is {kw}", "how to learn {kw}", "why {kw}", "{kw} guide",
                      "{kw} tutorial", "{kw} tips", "{kw} examples", "{kw} benefits"],
    "commercial": ["best {kw}", "top {kw}", "{kw} review", "{kw} comparison",
                   "{kw} alternative", "{kw} pros and cons"],
    "transactional": ["buy {kw} course", "{kw} price", "{kw} course cost",
                      "cheap {kw} course", "{kw} discount", "{kw} free trial",
                      "{kw} download"],
    "navigational": ["{kw} login", "{kw} sign up", "{kw} dashboard"],
    "long_tail": ["{kw} for beginners", "{kw} step by step", "{kw} near me",
                  "{kw} for small business", "{kw} for students"],
    "year_based": ["{kw} " + str(YEAR), "{kw} " + str(YEAR + 1), "latest {kw}"],
}

# Checked in this order, so "best price" counts as transactional on a tie.
INTENT_TERMS = {
    "navigational": ["login", "log in", "sign up", "dashboard", "account", "portal"],
    "transactional": ["buy", "price", "cost", "cheap", "discount", "deal", "coupon",
                      "free trial", "download", "order"],
    "commercial": ["best", "top", "review", "comparison", "vs", "alternative",
                   "rating", "pros and cons"],
    "informational": ["how", "what", "why", "when", "where", "which", "who", "guide",
                      "tutorial", "tips", "learn", "definition", "meaning",
                      "examples", "benefits"],
}

CONTENT_RULES = [  # (term, content type), first match wins
    ("how", "How-to Guide"), ("tutorial", "Tutorial"), ("step by step", "Tutorial"),
    ("what", "Explainer Article"), ("vs", "Comparison"), ("comparison", "Comparison"),
    ("alternative", "Listicle"), ("best", "Listicle"), ("top", "Listicle"),
    ("review", "Review"), ("price", "Pricing Page"), ("cost", "Pricing Page"),
    ("guide", "Pillar Guide"), ("examples", "Listicle"),
]
DEFAULT_CONTENT = {"informational": "Blog Post", "commercial": "Buyer's Guide",
                   "transactional": "Landing Page", "navigational": "Login / Home Page"}


def has_term(text, term):
    """Whole-word match, so 'top' does not match 'stop'."""
    return re.search(rf"\b{re.escape(term)}\b", text) is not None


def clean(text):
    """Lowercase, drop punctuation and collapse spaces."""
    return " ".join(re.sub(r"[^\w\s+#-]", " ", str(text).lower()).split())


def seeded_rng(keyword):
    """Same keyword always gives the same simulated metrics."""
    return random.Random(int(hashlib.sha256(keyword.encode()).hexdigest(), 16))


class KeywordResearchAssistant:
    def __init__(self):
        self.stemmer = PorterStemmer()
        self.seed = ""
        self.keywords = []
        self.clusters = {}

    def expand(self, seed):
        """Return {keyword: modifier_type}, without duplicates."""
        seed = clean(seed)
        if not seed:
            raise ValueError("Seed keyword cannot be empty")
        found = {seed: "seed"}
        for category, templates in MODIFIERS.items():
            for template in templates:
                found.setdefault(template.format(kw=seed), category)
        return found

    def classify_intent(self, keyword):
        """Return (intent, confidence 0-100)."""
        text = clean(keyword)
        scores = {intent: sum(has_term(text, t) for t in terms)
                  for intent, terms in INTENT_TERMS.items()}
        total = sum(scores.values())
        if total == 0:
            return "informational", 30  # low-confidence default
        intent = max(scores, key=scores.get)
        return intent, round(100 * scores[intent] / total)

    def content_type(self, keyword, intent):
        for term, content in CONTENT_RULES:
            if has_term(keyword, term):
                return content
        return DEFAULT_CONTENT[intent]

    def serp_features(self, keyword, intent):
        features = []
        if re.match(r"(how|what|why|when|where|which|who)\b", keyword):
            features += ["Featured Snippet", "People Also Ask"]
        if has_term(keyword, "tutorial") or has_term(keyword, "how"):
            features.append("Video Results")
        if has_term(keyword, "near me"):
            features.append("Local Pack")
        if intent == "transactional":
            features.append("Shopping / Ads")
        if intent == "commercial":
            features.append("Review Stars")
        if intent == "navigational":
            features.append("Sitelinks")
        return ", ".join(features) or "Organic Results"

    def estimate_metrics(self, keyword, intent):
        """Simulated volume, difficulty, CPC and 12-month trend."""
        rng = seeded_rng(keyword)
        words = len(keyword.split())
        volume_range = {1: (50000, 200000), 2: (10000, 50000), 3: (2000, 15000)}
        volume = rng.randint(*volume_range.get(words, (100, 3000)))
        low, high = {"transactional": (60, 90), "commercial": (50, 80),
                     "informational": (20, 60), "navigational": (10, 40)}[intent]
        difficulty = rng.randint(low, high)
        if words >= 4:  # long-tail keywords face less competition
            difficulty = max(10, difficulty - 20)
        cpc_range = {"transactional": (2.0, 10.0), "commercial": (1.0, 5.0)}
        cpc = round(rng.uniform(*cpc_range.get(intent, (0.5, 2.5))), 2)
        change = rng.randint(-30, 40)
        trend = "Rising" if change > 10 else "Falling" if change < -10 else "Stable"
        return {"search_volume": volume, "difficulty": difficulty, "cpc": cpc,
                "trend_pct": change, "trend": trend, "word_count": words}

    @staticmethod
    def priority_score(volume, difficulty, intent):
        """Volume (max 50) + ease (max 45) +/- 10 for intent, kept within 0-100.

        Buying intent gets a bonus. Navigational gets a penalty, because people
        searching for a login page want one specific site.
        """
        volume_points = min(volume / 1000, 50)
        ease_points = (100 - difficulty) * 0.45
        bonus = {"transactional": 10, "commercial": 10, "navigational": -10}.get(intent, 0)
        return round(max(0, min(volume_points + ease_points + bonus, 100)), 1)

    def research(self, seed):
        self.seed = clean(seed)
        rows = []
        for keyword, modifier_type in self.expand(seed).items():
            intent, confidence = self.classify_intent(keyword)
            metrics = self.estimate_metrics(keyword, intent)
            rows.append({
                "keyword": keyword, "modifier_type": modifier_type,
                "intent": intent, "intent_confidence": confidence,
                "content_type": self.content_type(keyword, intent),
                "serp_features": self.serp_features(keyword, intent),
                **metrics,
                "priority_score": self.priority_score(
                    metrics["search_volume"], metrics["difficulty"], intent),
            })
        self.keywords = sorted(rows, key=lambda r: r["priority_score"], reverse=True)
        self.clusters = {}
        return self.keywords

    def _tokens(self, text):
        """Stemmed words without stop words or the seed (it is in every keyword)."""
        skip = set(clean(self.seed).split()) | set(ENGLISH_STOP_WORDS)
        return [self.stemmer.stem(w) for w in text.split() if w not in skip] or ["core"]

    def cluster(self, n_clusters=5):
        """TF-IDF on words plus intent, then K-Means."""
        if not self.keywords:
            return {}
        docs = [" ".join(self._tokens(r["keyword"]) + ["intent_" + r["intent"]] * 2)
                for r in self.keywords]
        matrix = TfidfVectorizer(token_pattern=r"\S+").fit_transform(docs)
        n = max(1, min(n_clusters, len(set(docs))))
        labels = KMeans(n_clusters=n, random_state=42, n_init=10).fit_predict(matrix)

        self.clusters = {}
        for number, label in enumerate(dict.fromkeys(labels), 1):
            members = [r for r, other in zip(self.keywords, labels) if other == label]
            for row in members:
                row["cluster"] = number
            main_intent = Counter(r["intent"] for r in members).most_common(1)[0][0]
            self.clusters[number] = {
                "name": f"{main_intent.title()}: {members[0]['keyword']}",
                "count": len(members),
                "avg_volume": round(sum(r["search_volume"] for r in members) / len(members)),
                "avg_difficulty": round(sum(r["difficulty"] for r in members) / len(members), 1),
                "keywords": [r["keyword"] for r in members],
            }
        return self.clusters

    def competitor_gap(self, competitor_keywords):
        """Compare a competitor's keyword list (supplied by you) with ours."""
        ours = {r["keyword"] for r in self.keywords}
        theirs = {clean(k) for k in competitor_keywords if clean(k)}
        gaps = []
        for keyword in theirs - ours:
            intent, _ = self.classify_intent(keyword)
            m = self.estimate_metrics(keyword, intent)
            gaps.append({"keyword": keyword, "intent": intent,
                         "priority_score": self.priority_score(
                             m["search_volume"], m["difficulty"], intent)})
        return {"gaps": sorted(gaps, key=lambda g: (-g["priority_score"], g["keyword"])),
                "shared": sorted(theirs & ours)}

    def report(self, top=10):
        if not self.keywords:
            return "No keywords researched yet"
        df = pd.DataFrame(self.keywords)
        lines = [
            "KEYWORD RESEARCH REPORT", "=" * 60,
            f"Seed keyword : {self.seed}",
            f"Generated    : {date.today():%d %B %Y}",
            "Metrics are simulated estimates, not real search data.", "",
            f"Total keywords     : {len(df)}",
            f"Average difficulty : {df.difficulty.mean():.1f}/100",
            f"Total volume       : {df.search_volume.sum():,}", "",
            "Intent distribution:",
        ]
        lines += [f"  {i.title():14} {c} ({c / len(df):.0%})"
                  for i, c in df.intent.value_counts().items()]
        lines += ["", f"Top {top} priority keywords:"]
        lines += [f"  {n:2}. {r['keyword']} | vol {r['search_volume']:,} | "
                  f"diff {r['difficulty']} | {r['intent']} | {r['content_type']} | "
                  f"score {r['priority_score']}"
                  for n, r in enumerate(self.keywords[:top], 1)]
        if self.clusters:
            lines += ["", "Clusters:"]
            lines += [f"  {n}. {c['name']} ({c['count']} keywords, avg difficulty "
                      f"{c['avg_difficulty']})" for n, c in self.clusters.items()]
        return "\n".join(lines)

    def to_dataframe(self):
        return pd.DataFrame(self.keywords)

    def export_csv(self, path="keywords.csv"):
        self.to_dataframe().to_csv(path, index=False)
        return path

    def export_excel(self, path="keywords.xlsx"):
        self.to_dataframe().to_excel(path, index=False)
        return path
