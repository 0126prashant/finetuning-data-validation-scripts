"""
Check that system prompts are consistent across examples.
"""
import json
import sys
import hashlib
from collections import Counter

def get_text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            item.get("text", "") for item in content
            if isinstance(item, dict)
        )
    return str(content)

def analyze_prompts(filepath):
    print(f"\n{'='*60}")
    print(f"SYSTEM PROMPT CHECK: {filepath}")
    print('='*60)

    with open(filepath) as f:
        examples = [json.loads(line) for line in f]

    prompt_hashes = Counter()
    prompt_lengths = []
    prompt_samples = {}

    for idx, ex in enumerate(examples):
        system_msgs = [m for m in ex["messages"] if m.get("role") == "system"]
        if not system_msgs:
            continue
        prompt = get_text(system_msgs[0].get("content", ""))
        h = hashlib.md5(prompt.encode()).hexdigest()[:10]
        prompt_hashes[h] += 1
        prompt_lengths.append(len(prompt))
        if h not in prompt_samples:
            prompt_samples[h] = (idx, prompt[:120])

    print(f"\nTotal examples: {len(examples)}")
    print(f"Unique system prompts: {len(prompt_hashes)}")
    print(f"Prompt lengths: min={min(prompt_lengths)}, max={max(prompt_lengths)}")

    print(f"\nPrompt distribution:")
    for h, count in prompt_hashes.most_common():
        idx, sample = prompt_samples[h]
        print(f"  {count:>5}x  [{h}]  first seen at #{idx}: {sample!r}")

    if len(prompt_hashes) == 1:
        print(f"\n  ✅ All system prompts are byte-identical")
    elif len(prompt_hashes) <= 3:
        print(f"\n  ⚠️  {len(prompt_hashes)} variants — probably Rule vs Regulation, check if intentional")
    else:
        print(f"\n  ❌ {len(prompt_hashes)} variants — too much drift, likely a problem")

if __name__ == "__main__":
    files = sys.argv[1:] if len(sys.argv) > 1 else ["train.jsonl", "val.jsonl", "test.jsonl"]
    for f in files:
        try:
            analyze_prompts(f)
        except FileNotFoundError:
            print(f"\n✗ File not found: {f}")