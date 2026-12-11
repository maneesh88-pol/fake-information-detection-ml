import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from fake_news_detector import clean_text, FakeNewsDetector

def test_clean_text():
    assert clean_text("Hello!!! Visit https://example.com NOW") == "hello visit now"

def test_predict_shape():
    texts = ["official report released by government", "secret miracle cure click now",
             "scientists publish study in journal", "aliens control government secret",
             "city council approves budget meeting", "shocking secret trick get rich",
             "hospital opens new emergency wing", "viral hoax celebrity death fake"]
    labels = [0,1,0,1,0,1,0,1]
    d = FakeNewsDetector().fit(texts, labels)
    out = d.predict("official government report")
    assert out["prediction"] in ("real", "fake")
