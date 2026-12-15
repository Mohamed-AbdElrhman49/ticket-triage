import json, random, os, time
from dotenv import load_dotenv
from groq import Groq, RateLimitError
from typing import List
from pydantic import BaseModel, ValidationError
from schema import Ticket
from rubric import *

load_dotenv()


client = Groq(api_key=os.getenv("GROQ_API_KEY"))
LLM = os.getenv("LLM_NAME")

class Gen(BaseModel):
  message: str
  summary: str

class GenBatch(BaseModel):
  items: List[Gen]


GEN_PROMPT = """You are creating training data for a customer-support triage model.

{rubric}

Write {n} different customer messages for a {domain} company. Each must clearly be:
- category: {category}
- priority: {priority}
- sentiment: {sentiment}
Writing format: {style}
{order_line}

Rules:
- Category, priority and sentiment must be recognizable from the message content and wording alone, following the definitions above.
- Do not name the labels explicitly (never write things like "this is high priority").
- The tone comes ONLY from the sentiment, regardless of the writing format.
- Each message must describe a different specific situation.
- summary: one neutral, third-person English sentence with no emotion words.

Return JSON only: {{"items": [{{"message": "...", "summary": "..."}}]}}"""
def make_batch(llm, n=3):
  combo = sample_combo()
  has_id = random.random() < 0.5
  order_line = "- Each message must include the text <ORDER_ID> in place of the order number" if has_id else "- Do not mention any order numbers"

  for attempt in range(3):
      try:
          completion = client.chat.completions.create(
              model=llm,
              messages=[{"role": "user",
                          "content": GEN_PROMPT.format(rubric=RUBRIC, n=n, order_line=order_line, **combo)}],
              response_format={"type": "json_object"},
              temperature=1.0,
              timeout=120.0
          )
          break
      except RateLimitError:
          print(f"Rate limit error, retrying in {10 * (attempt + 1)} seconds...")
          time.sleep(10 * (attempt + 1))
  else:
      print("Failed to generate batch after 3 attempts, returning empty batch...")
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

    if os.path.exists(path): 
        print(f"Loading file {path} ...")
        raws = [json.loads(l) for l in open(path, encoding="utf-8")]
        print(f"Loaded {len(raws)} messages ({len(raws)/target *100:.2f}%) successfully.")
    
    seen = set(r["message"] for r in raws) if os.path.exists(path) else set()
    count =  len(seen) if os.path.exists(path) else 0
    each100 = (count // 100) * 100
    
    with open(path, "a", encoding="utf-8") as f:
        while count < target:
            if count >= each100:
                print(f"Generated {count} ({count / target * 100:.1f}%) messages so far...")
                each100 += 100

            for r in make_batch(llm):
                if r["message"] in seen:
                    continue
                seen.add(r["message"])
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                count += 1
        else:
            print(f"Finished generating {count} messages.")

if __name__ =="__main__":
    generate(LLM, target=500, path="data/raw.jsonl")