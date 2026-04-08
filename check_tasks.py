"""
Task structure checker for the new extraction pipeline dataset.
Groups examples by system prompt and analyzes distribution.
"""
import json
import sys
import hashlib
from collections import Counter, defaultdict

def get_text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            item.get("text", "") for item in content
            if isinstance(item, dict)
        )
    return str(content)

def task_signature(ex):
    """Identify which sub-task an example belongs to based on system prompt."""
    msgs = ex["messages"]
    system_msgs = [m for m in msgs if m.get("role") == "system"]
    if not system_msgs:
        return "no_system_prompt"
    prompt = get_text(system_msgs[0].get("content", ""))
    # Use first 200 chars as a rough task identifier
    first_line = prompt.strip().split("\n")[0][:200]
    return first_line

def analyze_file(filepath):
    print(f"\n{'='*70}")
    print(f"TASK STRUCTURE: {filepath}")
    print('='*70)

    with open(filepath) as f:
        examples = [json.loads(line) for line in f]

    task_counts = Counter()
    task_msg_counts = defaultdict(list)
    task_lengths = defaultdict(list)
    final_assistant_has_json = defaultdict(lambda: [0, 0])  # [yes, no]

    for ex in examples:
        sig = task_signature(ex)
        task_counts[sig] += 1
        task_msg_counts[sig].append(len(ex["messages"]))
        task_lengths[sig].append(len(json.dumps(ex)))

        # Check if the last assistant message contains valid JSON
        assistant_msgs = [m for m in ex["messages"] if m.get("role") == "assistant"]
        if assistant_msgs:
            last_assistant = get_text(assistant_msgs[-1].get("content", ""))
            # Strip common wrappers
            cleaned = last_assistant.strip()
            if cleaned.startswith("```"):
                cleaned = cleaned.split("```", 2)[1]
                if cleaned.startswith("json"):
                    cleaned = cleaned[4:]
            cleaned = cleaned.strip()
            try:
                json.loads(cleaned)
                final_assistant_has_json[sig][0] += 1
            except:
                final_assistant_has_json[sig][1] += 1

    total = len(examples)
    print(f"\nTotal examples: {total}")
    print(f"Unique sub-tasks: {len(task_counts)}\n")

    for i, (sig, count) in enumerate(task_counts.most_common(), 1):
        msg_counts = task_msg_counts[sig]
        lengths = task_lengths[sig]
        json_yes, json_no = final_assistant_has_json[sig]

        print(f"[Task {i}] {count} examples ({100*count/total:.1f}%)")
        print(f"   Identifier: {sig[:120]!r}")
        print(f"   Messages: min={min(msg_counts)}, max={max(msg_counts)}, avg={sum(msg_counts)/len(msg_counts):.1f}")
        print(f"   Example chars: avg={int(sum(lengths)/len(lengths))}, max={max(lengths)}")
        print(f"   Valid JSON in final assistant: {json_yes}/{json_yes+json_no} ({100*json_yes/max(1,json_yes+json_no):.1f}%)")
        print()

if __name__ == "__main__":
    files = sys.argv[1:] if len(sys.argv) > 1 else ["train.jsonl", "val.jsonl", "test.jsonl"]
    for f in files:
        try:
            analyze_file(f)
        except FileNotFoundError:
            print(f"\n✗ File not found: {f}")
        except Exception as e:
            print(f"\n✗ Error processing {f}: {e}")
            import traceback
            traceback.print_exc()