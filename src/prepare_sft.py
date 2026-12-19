import json


_SYSTEM = ("You triage customer support messages. Reply with a JSON object with "
          "keys: category, priority, sentiment, order_id, summary.")

def _to_exampler(r):
    return{
        "prompt":[{"role":"system","content":_SYSTEM},
                  {"role":"user","content":r["message"]}],
        "completion":[{"role":"assistant",
                       "content":json.dumps(r["label"],ensure_ascii=False)}]
    }

def load(path):
    return [_to_exampler(json.loads(l)) for l in open(path,encoding="utf-8")]