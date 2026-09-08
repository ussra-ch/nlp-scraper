import pandas as pd 
import spacy
import joblib
import nltk
import re
import unicodedata
nltk.download("vader_lexicon")
from nltk.sentiment import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
# python3 -m spacy download en_core_web_sm

TOPIC_MODEL_FILE = "./results/topic_classifier.pkl"
ENVIRONMENTAL_KEYWORDS = [
    "pollution",
    "oil spill",
    "toxic waste",
    "chemical leak",
    "deforestation",
    "contamination",
    "emissions",
    "environmental damage",
    "water pollution",
    "air pollution",
    "waste dumping",
    "carbon emissions",
    "industrial accident",
]
keyword_text = " ".join(ENVIRONMENTAL_KEYWORDS)
data = pd.read_csv("./data/news.csv")
topic_model = joblib.load(TOPIC_MODEL_FILE)
sia = SentimentIntensityAnalyzer()

nlp = spacy.load("en_core_web_sm")

COMPANY_SUFFIXES = {
    "ag", "corp", "corporation", "group", "holdings", "inc", "incorporated",
    "limited", "llc", "llp", "ltd", "plc", "sa", "se",
}
COMPANY_CONTEXT = {
    "airline", "bank", "brand", "business", "company", "developer", "firm",
    "manufacturer", "operator", "retailer", "startup", "supplier", "tech giant",
}
NON_COMPANY_TERMS = {
    "academy", "agency", "association", "bbc", "channel", "charity", "club",
    "committee", "council", "court", "department", "federation", "foundation",
    "government", "hospital", "institute", "league", "ministry", "nhs",
    "parliament", "police", "school", "team", "trust", "university",
}
KNOWN_COMPANIES = {
    "adobe", "air india", "airbus", "amazon", "apple", "argos", "binance",
    "birkenstock", "disney", "fitflop", "google", "instagram", "meta",
    "myspace", "neko health", "openai", "prenuvo", "sainsbury", "spotify",
    "stablepharma", "tesco", "thames water", "tiktok", "tiktok shop",
    "travelodge", "whatsapp",
}
MAX_ENTITY_TEXT_CHARS = 6000


def clean_entity_name(name):
    name = re.sub(r"[’']s$", "", name.strip(), flags=re.IGNORECASE)
    name = re.sub(r"\s+", " ", name).strip(" ,.;:()[]{}\"'")
    has_control_character = any(
        unicodedata.category(character).startswith("C") for character in name
    )
    if (
        len(name) < 2
        or not name[0].isalnum()
        or "â" in name.casefold()
        or "�" in name
        or has_control_character
    ):
        return ""
    if not any(character.isalpha() for character in name):
        return ""
    return name

def is_likely_company(entity, doc):
    name = clean_entity_name(entity.text)
    if not name:
        return False

    lowered = name.casefold()
    words = set(re.findall(r"[a-z]+", lowered))
    if lowered in KNOWN_COMPANIES:
        return True
    if words & NON_COMPANY_TERMS:
        return False
    if words & COMPANY_SUFFIXES:
        return True

    context_start = max(0, entity.start - 8)
    context_end = min(len(doc), entity.end + 8)
    context = doc[context_start:context_end].text.casefold()
    return any(hint in context for hint in COMPANY_CONTEXT)

def find_org(text):
    doc = nlp(text[:MAX_ENTITY_TEXT_CHARS])
    companies = []
    seen = set()
    for entity in doc.ents:
        if entity.label_ != "ORG" or not is_likely_company(entity, doc):
            continue
        company = clean_entity_name(entity.text)
        key = company.casefold()
        if key not in seen:
            seen.add(key)
            companies.append(company)
    return companies

def get_sentiment(text):
    scores = sia.polarity_scores(text)
    return scores["compound"]

def sentiment_label(score):
    if score >= 0.05:
        return "positive"
    if score <= -0.05:
        return "negative"
    return "neutral"

data["text"] = data["headline"] + " " + data["body"]
data["org"] = data["text"].apply(find_org)
data["topic"] = topic_model.predict(data["text"])
data["sentiment"] = data["text"].apply(get_sentiment)
data["sentiment_label"] = data["sentiment"].apply(sentiment_label)

texts = data["text"].fillna("").tolist()
all_texts = texts + [keyword_text]

vectorizer = TfidfVectorizer(stop_words="english")
vectors = vectorizer.fit_transform(all_texts)
article_vectors = vectors[:-1]
keyword_vector = vectors[-1]

similarities = cosine_similarity(article_vectors, keyword_vector)
data["scandal_distance"] = 1 - similarities.flatten()
data["scandal_similarity"] = similarities.flatten()
data["top_10"] = False
top_10_indexes = data["scandal_distance"].nsmallest(10).index
data.loc[top_10_indexes, "top_10"] = True

data.to_csv("./results/enhanced_news.csv", index=False, encoding="utf-8")

