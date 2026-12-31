import pytest

from app import app
from keyword_assistant import KeywordResearchAssistant


@pytest.fixture
def assistant():
    a = KeywordResearchAssistant()
    a.research("machine learning")
    return a


@pytest.mark.parametrize("keyword,intent", [
    ("how to learn python", "informational"),
    ("best laptops", "commercial"),
    ("buy shoes online", "transactional"),
    ("gmail login", "navigational"),
    ("stop showing ads", "informational"),  # 'top'/'how' must not match inside words
])
def test_intent(assistant, keyword, intent):
    assert assistant.classify_intent(keyword)[0] == intent


def test_expansion_has_no_duplicates(assistant):
    names = [r["keyword"] for r in assistant.keywords]
    assert len(names) == len(set(names)) > 30


def test_results_are_repeatable(assistant):
    assert KeywordResearchAssistant().research("machine learning") == assistant.keywords


def test_scores_in_range(assistant):
    assert all(0 <= r["priority_score"] <= 100 for r in assistant.keywords)


def test_every_keyword_is_clustered(assistant):
    clusters = assistant.cluster(5)
    assert sum(c["count"] for c in clusters.values()) == len(assistant.keywords)


def test_empty_seed():
    with pytest.raises(ValueError):
        KeywordResearchAssistant().research("  !! ")


def test_web():
    client = app.test_client()
    page = client.post("/", data={"seed": "seo", "competitors": "seo audit"})
    assert page.status_code == 200 and b"Competitor gap" in page.data
    assert client.get("/export/csv?seed=seo").status_code == 200
    assert client.get("/export/xlsx?seed=seo").status_code == 200
