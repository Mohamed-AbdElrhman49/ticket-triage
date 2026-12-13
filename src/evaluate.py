FIELDS = ["category","priority","sentiment","order_id"]

def score(preds, golds):
    """
    preds: list of dicts, each dict has keys in FIELDS
    """
    n = len(golds)
    res ={
        "valid_rate": sum(p is not None for p in preds)/ n
    }
    for f in FIELDS:
        res[f] = sum(p is not None and p[f]==g[f] for p,g in zip(preds,golds))/ n
    res["all_fields"] = sum(p is not None and all(p[f]==g[f] for f in FIELDS) for p,g in zip(preds,golds))/ n
    return res