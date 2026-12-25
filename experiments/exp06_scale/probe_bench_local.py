from datasets import load_dataset, __version__
print("datasets", __version__, flush=True)
ds = load_dataset("Rowan/hellaswag", split="validation")
ex = ds[0]
print("hs endings type", type(ex["endings"]), "label type", type(ex["label"]), str(ex["endings"])[:80])
ds = load_dataset("EleutherAI/lambada_openai", split="test")
ex = ds[0]
print("lambada keys", list(ex.keys()), "tail", ex["text"][-60:])
ds = load_dataset("lighteval/piqa", split="validation")
ex = ds[0]
print("piqa label", repr(ex["label"]), type(ex["label"]))
ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
ex = ds[0]
print("arc choices", type(ex["choices"]), ex["choices"].keys(), "answerKey", repr(ex["answerKey"]))
ds = load_dataset("allenai/winogrande", "winogrande_xl", split="validation")
ex = ds[0]
print("wg answer", repr(ex["answer"]), "sentence has _", "_" in ex["sentence"])
ds = load_dataset("allenai/openbookqa", "main", split="test")
ex = ds[0]
print("obqa answerKey", repr(ex["answerKey"]), type(ex["choices"]))
ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
print("wikitext rows", len(ds))
