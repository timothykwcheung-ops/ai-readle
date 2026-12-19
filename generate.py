import os
import time
import json
import datetime
import feedparser
from openai import OpenAI
from pydantic import BaseModel

class VocabItem(BaseModel):
    word: str
    pos: str
    meaning_zh: str
    example: str

class GrammarPoint(BaseModel):
    pattern: str
    explanation_zh: str

class QuizQuestion(BaseModel):
    question: str
    options: list[str]
    answer_index: int

class LevelContent(BaseModel):
    title: str
    paragraphs_en: list[str]
    paragraphs_zh: list[str]
    vocab: list[VocabItem]
    grammar: list[GrammarPoint]

class GradedArticle(BaseModel):
    id: str
    category: str
    published: str
    source_url: str
    B1: LevelContent
    B2: LevelContent
    C1: LevelContent
    quiz: list[QuizQuestion]

# 美國來源：偏重科技、環境科學、公共衛生與生物醫學（每日共 16 篇）
RSS_FEEDS = [
    ("Tech & AI", "https://techcrunch.com/feed/", 3),
    ("Science & Tech", "https://feeds.arstechnica.com/arstechnica/index", 3),
    ("Public Health", "https://www.statnews.com/feed/", 3),
    ("Biomed & Health", "https://www.sciencedaily.com/rss/health_medicine.xml", 3),
    ("Environment & Climate", "https://grist.org/feed/", 2),
    ("Earth & Ecology", "https://www.sciencedaily.com/rss/earth_climate.xml", 2),
]

raw_entries = []
for category, url, limit in RSS_FEEDS:
    feed = feedparser.parse(url)
    for entry in feed.entries[:limit]:
        raw_entries.append({
            "category": category,
            "title": entry.title,
            "summary": getattr(entry, "summary", ""),
            "link": entry.link,
            "published": getattr(entry, "published", str(datetime.date.today()))
        })

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ["OPENROUTER_API_KEY"].strip(),
)

articles_output = []
for idx, item in enumerate(raw_entries):
    prompt = f"""
    You are an expert English language educator (like Readle).
    Based on the following news item, create a comprehensive graded reading lesson:
    Title: {item['title']}
    Summary: {item['summary']}

    Requirements:
    1. Rewrite the news story into THREE CEFR levels: B1 (~200 words), B2 (~260 words), and C1 (~320 words), using natural American English spelling and usage.
    2. Split each version into 3-4 clear paragraphs, with accurate Traditional Chinese (繁體中文) translations matching paragraph-by-paragraph.
    3. For each level, extract 5 useful vocabulary words/phrases (including domain-specific academic or technical terms where appropriate) with part of speech, Traditional Chinese meaning in context, and an example sentence.
    4. For each level, explain 2 key grammar structures used in that text (in Traditional Chinese).
    5. Create 3 multiple-choice reading comprehension questions (in English) with 4 options each, and specify answer_index (0-3).
    6. Return ONLY valid JSON matching the schema.
    """

    max_attempts = int(os.environ.get("OPENROUTER_MAX_ATTEMPTS", "3"))
    model = os.environ.get("OPENROUTER_MODEL", "openrouter/free")
    article_data = None

    for attempt in range(1, max_attempts + 1):
        try:
            completion = client.beta.chat.completions.parse(
                model=model,
                messages=[
                    {"role": "system", "content": "Output strictly valid JSON matching the requested schema."},
                    {"role": "user", "content": prompt}
                ],
                response_format=GradedArticle,
            )
            article_data = completion.choices[0].message.parsed.model_dump()
            break
        except Exception as e:
            status_code = getattr(e, "status_code", None)
            if status_code != 429 or attempt == max_attempts:
                print(f"Error processing {item['title']} (attempt {attempt}/{max_attempts}): {e}")
                break

            retry_seconds = 15 * (2 ** (attempt - 1))
            print(
                f"Rate limited while processing {item['title']} "
                f"(attempt {attempt}/{max_attempts}); retrying in {retry_seconds}s"
            )
            time.sleep(retry_seconds)

    if article_data is not None:
        article_data["id"] = f"{datetime.date.today()}-{idx}"
        article_data["category"] = item["category"]
        article_data["source_url"] = item["link"]
        articles_output.append(article_data)
        print(f"[{idx+1}/{len(raw_entries)}] Processed: {item['title']}")

    time.sleep(3.5)

os.makedirs("data", exist_ok=True)
if not articles_output:
    raise RuntimeError(
        "No graded articles were generated. The existing data/articles.json was left unchanged."
    )

with open("data/articles.json", "w", encoding="utf-8") as f:
    json.dump({
        "updated_at": datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime("%Y-%m-%d %H:%M HKT"),
        "articles": articles_output
    }, f, ensure_ascii=False, indent=2)
