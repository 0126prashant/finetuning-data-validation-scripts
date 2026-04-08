"""
Workflow completeness checker for Qwen3 agent training data.
Categorizes each example by where it stops in the agent workflow:
  render -> extract -> grade -> (fix -> grade)* -> approve
"""
import json
import sys

def get_text(content):
    """Extract text from content which may be string or list of dicts"""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            item.get("text", "") for item in content
            if isinstance(item, dict)
        )
    return str(content)

def categorize_example(ex):
    """Determine where this example stops in the workflow."""
    msgs = ex["messages"]
    last = msgs[-1]
    last_role = last.get("role", "?")
    last_content = get_text(last.get("content", "")).lower()

    # Check if fix_element was ever called
    has_fix = any(
        any(tc.get("function", {}).get("name") == "fix_element"
            for tc in m.get("tool_calls", []) or [])
        for m in msgs
    )

    if last_role != "tool":
        return "other"

    if "approved" in last_content:
        return "complete_approve"
    elif "fixed element" in last_content:
        return "stops_after_fix"
    elif "grade: fail" in last_content or "grade fail" in last_content:
        return "unresolved_fail" if has_fix else "stops_at_grade_fail"
    elif "grade: pass" in last_content or "grade pass" in last_content:
        return "stops_at_grade_pass"
    else:
        return "other"

def analyze_file(filepath):
    print(f"\n{'='*60}")
    print(f"WORKFLOW CHECK: {filepath}")
    print('='*60)

    with open(filepath) as f:
        examples = [json.loads(line) for line in f]

    categories = {
        "complete_approve": [],
        "stops_at_grade_pass": [],
        "stops_at_grade_fail": [],
        "stops_after_fix": [],
        "unresolved_fail": [],
        "other": [],
    }

    for idx, ex in enumerate(examples):
        cat = categorize_example(ex)
        categories[cat].append(idx)

    total = len(examples)

    print(f"\nTotal examples: {total}\n")

    labels = {
        "complete_approve": "✅ COMPLETE (ends with approve)",
        "stops_at_grade_pass": "⚠️  Stops at grade PASS (no approve)",
        "stops_at_grade_fail": "❌ Stops at grade FAIL (no fix)",
        "stops_after_fix": "❌ Stops after fix (no re-grade)",
        "unresolved_fail": "❌ Unresolved fail (abandoned)",
        "other": "❓ Other/unclassified",
    }

    for cat, label in labels.items():
        count = len(categories[cat])
        pct = 100 * count / total if total > 0 else 0
        print(f"  {label}: {count} ({pct:.1f}%)")
        if count > 0 and count <= 20:
            print(f"     indexes: {categories[cat]}")
        elif count > 20:
            print(f"     first 20 indexes: {categories[cat][:20]} ...")

    # The headline number
    complete = len(categories["complete_approve"])
    print(f"\n  ➜ Healthy ratio: {complete}/{total} = {100*complete/total:.1f}% complete")

    if complete / total >= 0.70:
        print(f"  ✅ PASSES threshold (≥70% complete)")
    elif complete / total >= 0.50:
        print(f"  ⚠️  BORDERLINE (50-70% complete) — usable but could be better")
    else:
        print(f"  ❌ FAILS threshold (<50% complete) — send back for fixes")

    return categories, total

if __name__ == "__main__":
    files = sys.argv[1:] if len(sys.argv) > 1 else ["train.jsonl", "val.jsonl", "test.jsonl"]
    for f in files:
        try:
            analyze_file(f)
        except FileNotFoundError:
            print(f"\n✗ File not found: {f}")
        except Exception as e:
            print(f"\n✗ Error processing {f}: {e}")