# find_long_examples.py
import json

with open("train.jsonl") as f:
    examples = [json.loads(line) for line in f]

# Find indices of examples sorted by length (longest first)
lengths = [(i, len(ex["messages"])) for i, ex in enumerate(examples)]
lengths.sort(key=lambda x: -x[1])

print("Top 10 longest examples:")
for idx, length in lengths[:10]:
    last_role = examples[idx]["messages"][-1].get("role", "?")
    last_content = examples[idx]["messages"][-1].get("content", "")
    if isinstance(last_content, str):
        snippet = last_content[:80].replace("\n", " ")
    else:
        snippet = str(last_content)[:80]
    print(f"  Example #{idx}: {length} messages, ends with [{last_role}] '{snippet}...'")