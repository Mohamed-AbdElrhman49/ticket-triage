import json, random
from typing import List
from annotated_types import Ge
from pydantic import BaseModel
from schema import Ticket

CATEGORIES = ["billing", "delivery", "technical", "account", "other"]
PRIORITIES = ["low", "medium", "high"]
SENTIMENTS = ["positive", "neutral", "negative", "angry"]
STYLES = [
    "عامية مصرية قصيرة",
    "عامية مصرية طويلة فيها تفاصيل",
    "فصحى مبسطة",
    "عامية فيها أخطاء إملائية",
    "عربي مكتوب بحروف إنجليزي مخلوط بكلمات إنجليزي",
]

class Gen(BaseModel):
  message: str
  summary: str

class GenBatch(BaseModel):
  items: List[Gen]


PROMPT = """اكتب {n} رسائل مختلفة من عملاء لشركة (اتصالات أو توصيل أو فينتك).
كل رسالة لازم تطابق:
- نوع المشكلة: {category}
- الأهمية: {priority}
- مشاعر العميل: {sentiment}
- الأسلوب: {style}
{order_line}
ولكل رسالة اكتب summary من جملة واحدة بالعربي.
خلي الرسائل مختلفة في الموضوع والصياغة."""

def make_batch(llm, n=3):
  pass


if __name__ =="__main__":
  print(Ticket)