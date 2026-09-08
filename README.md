# NLP-Enriched BBC News

This project scrapes BBC News articles, trains a topic classifier, and enriches
the scraped articles with predicted topics, sentiment, likely companies, and
an environmental-scandal similarity score.

## Project structure

```text
project/
├── data/
│   ├── bbc_news_train.csv
│   ├── bbc_news_tests.csv
│   └── news.csv
├── nlp_enriched_news.py
├── requirements.txt
├── README.md
├── results/
│   ├── training_model.py
│   ├── topic_classifier.pkl
│   ├── enhanced_news.csv
│   └── learning_curves.png
└── scraper_news.py
```

## Setup

Python 3.10 or 3.11 is recommended. Create a virtual environment and install
the pinned dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

The requirements include the `en_core_web_sm` spaCy model. The enrichment
script also calls `nltk.download("vader_lexicon")`, so its first run may require
an internet connection.

## Pipeline

### 1. Scrape articles

Run:

```bash
python3 scraper_news.py
```

The scraper reads BBC RSS feeds for business, technology, sport,
entertainment, politics, health, UK, world, and science/environment. It removes
duplicate URLs, downloads each article, extracts its headline, publication
date, and paragraph text, and writes the result to `data/news.csv`.

The saved columns are:

- `id`: sequential article identifier
- `url`: BBC article URL
- `date`: publication timestamp when available
- `headline`: article headline
- `body`: cleaned article text
- `source_category`: category of the source RSS feed

The number of articles available from live RSS feeds varies. For an evaluation
requiring exactly 300 articles, stop or trim the collected dataset at 300
unique URLs before running enrichment.

### 2. Train the topic classifier

Run:

```bash
python3 results/training_model.py
```

The classifier is a scikit-learn pipeline with:

1. `TfidfVectorizer(stop_words="english")`, which transforms article text into
   weighted word-feature vectors.
2. `LogisticRegression(max_iter=1000)`, which predicts one of the BBC dataset
   categories: business, entertainment, politics, sport, or technology.

The script first removes test articles whose text appears exactly in the
training data. It then evaluates the classifier on this cleaned test set,
prints the number of remaining test rows, its accuracy, and a classification
report. Finally, it saves:

- the trained pipeline to `results/topic_classifier.pkl`;
- five-fold cross-validation learning curves to
  `results/learning_curves.png`.

The learning curves compare training and validation accuracy as the training
set grows. They should be reviewed for a persistent large gap or falling
validation performance. The saved curve approaches approximately 100% training
accuracy and 96% validation accuracy. The saved model obtains approximately
98% accuracy on the cleaned test data. Removing exact train/test overlap keeps
the reported test score from benefiting from duplicated articles.

### 3. Enrich scraped articles

Run:

```bash
python3 nlp_enriched_news.py
```

For every scraped row, the engine:

1. joins the headline and body into `text`;
2. applies spaCy named-entity recognition and filters `ORG` entities to likely
   companies, stored in `org`;
3. loads `topic_classifier.pkl` and predicts `topic`;
4. uses NLTK VADER to calculate a compound `sentiment` score;
5. maps that score to `positive`, `neutral`, or `negative` in
   `sentiment_label`;
6. computes environmental-scandal similarity and distance;
7. flags the ten smallest-distance articles with `top_10=True`;
8. saves the enriched rows to `results/enhanced_news.csv`.

## Enriched output

`results/enhanced_news.csv` contains the original scraped fields plus:

- `text`: headline and body used by the NLP models
- `org`: unique company-like `ORG` entities detected by spaCy and heuristic
  filtering
- `topic`: topic predicted by the classifier
- `sentiment`: VADER compound score from `-1` to `1`
- `sentiment_label`: negative below `-0.05`, positive above `0.05`, otherwise
  neutral
- `scandal_distance`: cosine distance from the environmental reference vector;
  smaller values mean greater similarity
- `scandal_similarity`: cosine similarity to the reference vector; larger
  values mean greater similarity
- `top_10`: whether the row is among the ten highest scandal-similarity results

## Environmental-scandal detection

The environmental reference consists of phrases such as `pollution`,
`oil spill`, `toxic waste`, `chemical leak`, `deforestation`, `contamination`,
and `emissions`. The engine fits a TF-IDF vectorizer to the article texts and
the combined reference text. These TF-IDF vectors are sparse lexical
embeddings: they emphasize informative terms and reduce the influence of very
common English words.

Cosine similarity was chosen because it compares vector direction instead of
raw document length. This is useful when comparing short and long articles.
Cosine distance is stored as:

```text
scandal_distance = 1 - scandal_similarity
```

The ten articles with the smallest distance are flagged. Saving both measures
makes the ranking auditable.

This method reduces accidental matches from common words through English
stop-word removal and TF-IDF weighting, and multi-word phrases make the
reference more specific than a single-keyword check. However, it does not fully
resolve ambiguity, negation, or responsibility. A `top_10` flag means “most
similar within this dataset,” not proof that a company committed a scandal.
The article text and detected organizations must therefore be reviewed by a
person before making that claim.

## Notes and limitations

- Company detection starts with spaCy's broad `ORG` label, then removes common
  public bodies, teams, publishers, malformed entities, and other non-company
  results. Entity extraction is limited to the article-leading text so company
  names from BBC recommendation links do not leak into the result. Because this
  is heuristic filtering, uncommon companies may still be missed and ambiguous
  names should be reviewed.
- VADER produces one score for the complete article and may miss mixed or
  domain-specific sentiment.
- RSS contents change over time, so live scraping is not perfectly
  reproducible.
- Topic labels are limited to the five categories in the classifier's training
  dataset.
- Scandal scores are relative lexical similarities and should not be treated as
  factual allegations.

## Vocabulary

- **TF (term frequency):** how often a word appears in one article.
- **IDF (inverse document frequency):** how rare that word is across all
  training articles.
