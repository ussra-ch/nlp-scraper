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
    """Normalize a named entity and reject obvious encoding/parser noise."""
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
    """Use entity text and nearby wording to distinguish companies from ORGs."""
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
    """Return unique company-like ORG entities in first-appearance order."""
    # BBC pages can contain recommendation headlines after the article. Limiting
    # NER to the article-leading text prevents those unrelated names leaking in.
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
data["org"] = data.apply(
    lambda row: find_org(
        str(row["headline"]) + " " + str(row["body"])
    ),
    axis=1
)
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

# text = "How to do neon festival make-up without harming your skin,How to do neon festival make-up without harming your skin Festival season's here and neon make-up is everywhere. Bright graphic eyeliner, vampy lips and holographic highlighter are some of this year's biggest beauty trends for the main stage. But some of these make-up products, which are being sold by third-party sellers on online marketplaces such as TikTok Shop, can contain a host of toxic chemicals, warns the Chartered Trading Standards Institute , external . So here's what to look out for â and how to stay safe while serving festival glam. How to get the look: Dominic Skinner, make-up artist and judge on the hit BBC show Glow Up, came into the BBC's London offices to show us how to achieve the perfect festival look and make it dance and party-proof. If you want colours to ""pop"", he says use a white eye pencil on the skin first and then press bright eyeshadows on top. ""It will make bold colours more intense, and last all night."" How to get a festival look that isn't toxic What to be aware of: Banned ingredients can cause bad rashes and allergic reactions, so check the label and avoid products that say they're ""not for cosmetic use"" - even if they say they're for the skin. Also look out for banned colourants, like Solvent Yellow 172, CI 45161 (Basic Red 1:1) and CI 45174 (Basic Violet 11:1). Embrace the fun of festival make-up - the stuff you might not get away with wearing at your 9-to-5, says Skinner Be cautious of cheap products or sellers you've never heard of, says Skinner. ""There are some items that are UV reflective, glow-in-the-dark or neon that are made by cosmetics brands but are quietly labelled as a 'non-cosmetic paint',"" he adds. Skinner suggests using gems as they're bigger and more impactful How to get the look: Fairycore-inspired make-up is in, which means sparkles, face gems and glitter. Don't go for subtle, says Skinner. ""The 'no make-up look' is gone. Clean girl is out!"" There's a child-like quality to festival make-up, he says, so embrace it - think playful colour and crystals. To stand out, he suggests using glitter in hair partings or your shoulders. ""Personally, I say use gems as they're bigger and more impactful, plus you can peel them off at the end of night and reuse them in the morning."" What to be aware of: Skip near the eyes to avoid nasty scratches on your cornea, says the British Skin Foundation's Dr Emma Wedgeworth, and never use craft glitter. Use biodegradable, eco-friendly products that are better for the environment and softer on the skin. Safe adhesives, like lash glue, will keep it in place. Break away from summer-friendly pinks and peaches How to get the look: Vogue says 2026 is all about juicy and blurred lips , external that play with texture more than colour. Think ""your-lips-but-better"", using stains and glosses. InStyle magazine recommends dramatic, dark red vampy lips , external as a breakaway from summer-friendly pinks and peaches. Use a liquid lip product, Skinner says, because it won't budge. ""You can do some drinking, you can do some snogging."" And he says leave that lip liner until last - it'll just ""highlight how wonky your drawing skills are"". Colour first, liner later. What to be aware of: Whatever your look, don't share your balm or lipstick. That can spread nasty infections like cold sores. Cross-contamination is real, and why make-up artists sanitise everything in between clients. Before and after application is crucial - sunburn is not on trend Use high-protection sunscreen - at least SPF 30 - as a base before the make-up and let it soak in like any primer, says Wedgeworth. Skinner recommends matte or sweat-proof SPF to help your make-up last longer. Reapply throughout the day, at least every two hours. Don't forget your hairline and any partings to protect your scalp. Sprays let you layer over make-up, but can be difficult to apply thickly enough, so take shade breaks and bring a big hat for extra protection, says Wedgeworth. Dance and sweat-proof hair styles - sorted How to get the look: Who, What, Wear , external says think about accessories - scarfs, crochet beanie caps or eye-catching hair clips, charms or cuffs. InStyle , external suggests Mermaid waves or thin Baby Braids if your hair is long enough. What to be aware of: If you want a colour change with a spray or dye, do a patch test first to check you are not allergic. Put a small amount behind your ear or on your arm and wait 24 to 48 hours to check for a reaction, says Wedgeworth. Skinner says you probably already own products that can give you a festival look. ""You just have to think creatively about how to play with it. Copyright Â© 2026 BBC. The BBC is not responsible for the content of external sites. Read about our approach to external linking."
# doc = nlp(text)

# for entity in doc.ents:
#     print(entity.text, entity.label_)
