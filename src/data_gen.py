import json, random, os, time
from dotenv import load_dotenv
from groq import Groq, RateLimitError
from typing import List
from pydantic import BaseModel, ValidationError
from schema import Ticket

load_dotenv()

CATEGORIES = ["billing", "delivery", "technical", "account", "other"]
PRIORITIES = ["low", "medium", "high"]
SENTIMENTS = ["positive", "neutral", "negative", "angry"]
STYLES = [
    "short and casual, 1-2 sentences",
    "long and detailed, with background on what happened",
    "polite and formal",
    "informal with typos and lowercase, like a text message",
    "frustrated and rambling, with some capital letters",
    "very short, almost just keywords",
]

client = Groq(api_key=os.getenv("GROQ_API_KEY"))
LLM = "qwen/qwen3.8-27b"

class Gen(BaseModel):
  message: str
  summary: str

class GenBatch(BaseModel):
  items: List[Gen]

DOMAINS = ["telecom", "food delivery", "online shopping", "banking app",
           "ride hailing", "streaming service", "airline", "SaaS software"]

PROMPT = """Write {n} different customer support messages for a {domain} company.
Every message must match:
- Issue type: {category}
- Priority: {priority}
- Customer sentiment: {sentiment}
- Writing style: {style}
{order_line}
For each message also write a one-sentence English summary.
Make the messages differ in topic and wording.
Return JSON only in this format:
{{"items": [{{"message": "...", "summary": "..."}}]}}"""
def make_batch(llm, n=3):
  combo = dict(
    category=random.choice(CATEGORIES),
    priority=random.choice(PRIORITIES),
    sentiment=random.choice(SENTIMENTS),
    style=random.choice(STYLES),
    domain=random.choice(DOMAINS)
  )
  has_id = random.random() < 0.5
  order_line = "- Each message must include the text <ORDER_ID> in place of the order number" if has_id else "- Do not mention any order numbers"

  for attempt in range(3):
      try:
          completion = client.chat.completions.create(
              model=llm,
              messages=[{"role": "user",
                          "content": PROMPT.format(n=n, order_line=order_line, **combo)}],
              response_format={"type": "json_object"},
              temperature=1.0,
              max_completion_tokens=1500,
          )
          break
      except RateLimitError:
          print(f"Rate limit error, retrying in {10 * (attempt + 1)} seconds...")
          time.sleep(10 * (attempt + 1))
  else:
      return []

  try:
      batch = GenBatch.model_validate_json(completion.choices[0].message.content)
  except ValidationError:
      print("Validation error, returning empty batch...")
      return []                               

  rows = []
  for it in batch.items:
      msg, oid = it.message, None
      if has_id:
          if "<ORDER_ID>" not in msg:
              continue
          oid = f"EG{random.randint(10000, 99999)}"
          msg = msg.replace("<ORDER_ID>", oid)
      label = Ticket(category=combo["category"], priority=combo["priority"],
                      sentiment=combo["sentiment"], order_id=oid, summary=it.summary)
      rows.append({"message": msg, "label": label.model_dump()})
  return rows

def generate(llm, target=1500, path="data/raw.jsonl"):
    seen, count = set(), 0
    with open(path, "a", encoding="utf-8") as f:
        while count < target:
            for r in make_batch(llm):
                if r["message"] in seen:
                    continue
                seen.add(r["message"])
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                count += 1

if __name__ =="__main__":
    generate(LLM, target=500, path="data/raw.jsonl")