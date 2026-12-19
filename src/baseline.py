from evaluate import score
import os
from dotenv import load_dotenv
import json, time
from tqdm import tqdm
from langchain_groq import ChatGroq
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.exceptions import OutputParserException
from schema import Ticket
from rubric import RUBRIC

load_dotenv()
LLM_NAME = os.getenv("LLM_NAME")


parser = PydanticOutputParser(pydantic_object=Ticket)
prompt = ChatPromptTemplate.from_messages([
    ("system", "You triage customer support messages. Follow these definitions:\n"
           + RUBRIC + "\n{format_instructions}"),
    ("user","{message}")
]).partial(format_instructions=parser.get_format_instructions())

chain = prompt | ChatGroq(model=LLM_NAME,temperature=0.0,api_key=os.getenv("GROQ_API_KEY")) | parser

test = [json.loads(l) for l in open("data/test.jsonl",encoding="utf-8")]
preds, golds, latencies = [], [], []

for r in tqdm(test):
    t0 = time.time()
    try:
        preds.append(chain.invoke({"message":r["message"]}).model_dump())
        golds.append(r["label"])

    except OutputParserException:
        preds.append(None)
        golds.append(r["label"])

    except Exception as e:
        print(f" Error occurred while processing message:\n{e}")
        break
    latencies.append(time.time()-t0)
    time.sleep(1)


res = score(preds, golds)
res["Test set size"] = len(test)
res["Samples that Were Processed"] = len(golds)
try:
    res["latency"] = sum(latencies)/len(latencies)
except:
    res["latency"] = None
print(res)
json.dump({"metrics":res,"preds":preds},open("results/baseline.json","w",encoding="utf-8"),ensure_ascii=False,indent=2)    