import feedparser
import requests
from bs4 import BeautifulSoup
import pandas as pd
import re

BBC_FEEDS = {
    "business": "https://feeds.bbci.co.uk/news/business/rss.xml",
    "technology": "https://feeds.bbci.co.uk/news/technology/rss.xml",
    "sport": "https://feeds.bbci.co.uk/sport/rss.xml",
    "entertainment": "https://feeds.bbci.co.uk/news/entertainment_and_arts/rss.xml",
    "politics": "https://feeds.bbci.co.uk/news/politics/rss.xml",
    "health": "https://feeds.bbci.co.uk/news/health/rss.xml",
    "uk": "https://feeds.bbci.co.uk/news/uk/rss.xml",
    "world": "https://feeds.bbci.co.uk/news/world/rss.xml",
    "science_environment": "https://feeds.bbci.co.uk/news/science_and_environment/rss.xml",
}

def collect_article_links():
    articles = []
    for category, feed_url in BBC_FEEDS.items():
        feed = feedparser.parse(feed_url)

        for entry in feed.entries:
            article = {
                "category": category,
                "title": entry.title,
                "url": entry.link,
            }
            articles.append(article)
    return articles

def clean_text(text):
    text = text.replace("\n", " ")
    text = text.replace("\r", " ")
    text = text.replace("\t", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def scrape_article(url):
    response = requests.get(url, timeout=10)
    response.raise_for_status()
    
    article = BeautifulSoup(response.text, "html.parser")
    headline_tag = article.find("h1")
    headline = headline_tag.get_text(strip=True) if headline_tag else ""
    # print(headline)
    time_tag = article.find("time")
    date = time_tag.get("datetime", "") if time_tag else ""
    paragraphs = article.find_all("p")
    body_parts = []
    for paragraph in paragraphs:
        text = paragraph.get_text(" ", strip=True)
        text = clean_text(text)
        if len(text) > 40:
            body_parts.append(text)
    body = " ".join(body_parts)
    return {
        "url": url,
        "date": date,
        "headline": headline,
        "body": body,
    }
    # print(article.find("h1"))


def scrape_all_articles():
    articles = collect_article_links() 
    scraped_articles = []
    visited = set()
    for article in articles:
        url = article["url"] 
        if url in visited:
            continue
        visited.add(url)
        scraped = scrape_article(url)
        scraped["source_category"] = article["category"]
        if scraped["headline"] and scraped["body"]:
                scraped_articles.append(scraped)
    df = pd.DataFrame(scraped_articles)
    print("Rows before saving:", len(df))
    # print("Saving to: ./data/news.csv")
    df.to_csv("./data/news.csv", index=False, encoding="utf-8")
    df.insert(0, "id", range(1, len(df) + 1))
    df.to_csv("./data/news", index=False, encoding="utf-8")
    df.to_csv("./data/news.csv", index=False, encoding="utf-8")


# articles = collect_article_links()
# first_article = articles[0]
# scraped = scrape_article(first_article["url"])
# for article in articles[:5]:
#         print(article)
# print("Headline:", scraped["headline"])
# print("Date:", scraped["date"])
# print("Body preview:", scraped["body"])
# print(len(articles))

scrape_all_articles()