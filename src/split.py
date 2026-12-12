import json, random

random.seed(42)
raws = [json.loads(l) for l in open("data/raw.jsonl", encoding="utf-8")]
random.shuffle(raws)

test, train = raws[:100], raws[100:]

if __name__ == "__main__":

    for name, data in [("test",test),("train",train)]:
        with open("data/{}.jsonl".format(name),"w", encoding="utf-8") as f:
            for d in data:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")

    print(f"""
    Test set size: {len(test)}
    Train set size: {len(train)}
    """)