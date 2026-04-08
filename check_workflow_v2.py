"""
Multi-task workflow checker for Qwen3 fine-tuning dataset.
Recognizes multiple task types and their respective completion signals.
"""
import json
import sys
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

def identify_task(system_prompt):
    """Figure out which task this example belongs to."""
    sp = system_prompt.lower()
    if "pass 1 of a 3-pass body extraction" in sp:
        return "body_pass1"
    elif "pass 2 of a 3-pass body extraction" in sp:
        return "body_pass2"
    elif "pass 1 of a 3-pass toc extraction" in sp:
        return "toc_pass1"
    elif "pass 2 of a 3-pass toc extraction" in sp:
        return "toc_pass2"
    elif "visual content digitizer" in sp:
        return "visual_digitizer"
    elif "boundary detection agent" in sp:
        return "boundary_detection"
    elif "page agent" in sp and "regulation" in sp:
        return "page_agent_regulation"
    elif "page agent" in sp and "rule" in sp:
        return "page_agent_rule"
    else:
        return "unknown"

def check_completion(ex, task):
    """Check if this example completes cleanly for its task type."""
    msgs = ex["messages"]
    last = msgs[-1]
    last_role = last.get("role", "?")
    last_content = get_text(last.get("content", "")).lower()

    # Check for tool calls in the conversation
    has_tool_calls = any(
        m.get("tool_calls") for m in msgs
    )

    # Simple JSON-output tasks: should end with assistant producing JSON
    simple_json_tasks = {"body_pass1", "body_pass2", "toc_pass1", "toc_pass2", "visual_digitizer"}
    if task in simple_json_tasks:
        if has_tool_calls:
            return "unexpected_tool_use"
        if last_role != "assistant":
            return "wrong_last_role"
        last_text = get_text(last.get("content", ""))
        stripped = last_text.strip()
        if stripped.startswith("{") and stripped.rstrip().endswith("}"):
            return "complete_json"
        elif stripped.startswith("[") and stripped.rstrip().endswith("]"):
            return "complete_json"
        else:
            return "incomplete_json"

    # Boundary detection: should end after finish() tool call
    if task == "boundary_detection":
        if "done:" in last_content and "boundary" not in last_content:
            return "complete_finish"
        # Also accept if the assistant's last action was calling finish
        if last_role == "tool" and "done" in last_content:
            return "complete_finish"
        return "incomplete_boundary"

    # Page agents: old workflow with approve
    if task in {"page_agent_regulation", "page_agent_rule"}:
        if "approved" in last_content:
            return "complete_approve"
        elif "grade: fail" in last_content:
            return "stops_at_grade_fail"
        elif "grade: pass" in last_content:
            return "stops_at_grade_pass"
        elif "fixed element" in last_content:
            return "stops_after_fix"
        else:
            return "incomplete_page_agent"

    return "unknown_task_completion"

def analyze_file(filepath):
    print(f"\n{'='*70}")
    print(f"WORKFLOW v2 CHECK: {filepath}")
    print('='*70)

    with open(filepath) as f:
        examples = [json.loads(line) for line in f]

    task_stats = {}  # task -> {status: count}

    for idx, ex in enumerate(examples):
        system_msgs = [m for m in ex["messages"] if m.get("role") == "system"]
        sp = get_text(system_msgs[0].get("content", "")) if system_msgs else ""
        task = identify_task(sp)
        status = check_completion(ex, task)

        if task not in task_stats:
            task_stats[task] = Counter()
        task_stats[task][status] += 1

    # Define which statuses count as "complete"
    complete_statuses = {"complete_json", "complete_finish", "complete_approve"}

    total_examples = len(examples)
    total_complete = 0

    print(f"\nTotal examples: {total_examples}\n")
    print(f"{'Task':<28} {'Total':>7} {'Complete':>10} {'%':>7}")
    print("-" * 70)

    for task in sorted(task_stats.keys()):
        stats = task_stats[task]
        task_total = sum(stats.values())
        task_complete = sum(stats.get(s, 0) for s in complete_statuses)
        total_complete += task_complete
        pct = 100 * task_complete / task_total if task_total > 0 else 0
        print(f"{task:<28} {task_total:>7} {task_complete:>10} {pct:>6.1f}%")

        # Show breakdown if there are issues
        if task_complete < task_total:
            for status, count in stats.most_common():
                marker = "✅" if status in complete_statuses else "❌"
                print(f"    {marker} {status}: {count}")

    print("-" * 70)
    overall_pct = 100 * total_complete / total_examples if total_examples > 0 else 0
    print(f"{'OVERALL':<28} {total_examples:>7} {total_complete:>10} {overall_pct:>6.1f}%")

    if overall_pct >= 90:
        print(f"\n✅ EXCELLENT: {overall_pct:.1f}% of examples complete cleanly")
    elif overall_pct >= 75:
        print(f"\n✅ GOOD: {overall_pct:.1f}% complete — usable for training")
    elif overall_pct >= 50:
        print(f"\n⚠️  BORDERLINE: {overall_pct:.1f}% complete — consider fixes")
    else:
        print(f"\n❌ POOR: {overall_pct:.1f}% complete — send back for fixes")

if __name__ == "__main__":
    files = sys.argv[1:] if len(sys.argv) > 1 else ["train.jsonl", "val.jsonl", "test.jsonl"]
    for f in files:
        try:
            analyze_file(f)
        except FileNotFoundError:
            print(f"\n✗ File not found: {f}")
        except Exception as e:
            print(f"\n✗ Error: {e}")
            import traceback
            traceback.print_exc()