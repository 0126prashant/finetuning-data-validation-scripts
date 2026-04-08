import json
import sys
from collections import Counter

def validate_file(filepath):
    print(f"\n{'='*60}")
    print(f"VALIDATING: {filepath}")
    print('='*60)

    valid_examples = []
    issues = []

    # Level 1: JSON syntax
    with open(filepath, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            line = line.rstrip('\n')
            if not line.strip():
                issues.append(f"Line {line_num}: empty line")
                continue
            try:
                obj = json.loads(line)
                valid_examples.append((line_num, obj))
            except json.JSONDecodeError as e:
                issues.append(f"Line {line_num}: JSON parse error - {e}")

    print(f"✓ Lines parsed successfully: {len(valid_examples)}")
    if issues:
        print(f"✗ Lines with JSON errors: {len(issues)}")
        for issue in issues[:5]:
            print(f"   {issue}")
    else:
        print("✓ No JSON syntax errors")

    # Level 2: Schema
    schema_issues = []
    role_sequences = Counter()
    msg_counts = []
    allowed_roles = {"system", "user", "assistant", "tool"}

    for line_num, obj in valid_examples:
        if "messages" not in obj:
            schema_issues.append(f"Line {line_num}: missing 'messages' key")
            continue
        msgs = obj["messages"]
        if not isinstance(msgs, list):
            schema_issues.append(f"Line {line_num}: 'messages' is not a list")
            continue
        msg_counts.append(len(msgs))
        for i, m in enumerate(msgs):
            if "role" not in m:
                schema_issues.append(f"Line {line_num} msg {i}: missing 'role'")
            elif m["role"] not in allowed_roles:
                schema_issues.append(f"Line {line_num} msg {i}: unknown role '{m['role']}'")
            if "content" not in m and "tool_calls" not in m:
                schema_issues.append(f"Line {line_num} msg {i}: missing both 'content' and 'tool_calls'")
        roles = tuple(m.get("role", "?") for m in msgs)
        role_sequences[roles] += 1

    print(f"\n✓ Schema check:")
    if schema_issues:
        print(f"✗ Schema issues found: {len(schema_issues)}")
        for issue in schema_issues[:10]:
            print(f"   {issue}")
    else:
        print("  ✓ All examples have proper schema")
    if msg_counts:
        print(f"  Messages per example: min={min(msg_counts)}, max={max(msg_counts)}, avg={sum(msg_counts)/len(msg_counts):.1f}")

    # Distribution check
    print(f"\n✓ Found {len(role_sequences)} unique conversation patterns")
    for roles, count in role_sequences.most_common(5):
        short = ' → '.join(roles[:6]) + ('...' if len(roles) > 6 else '')
        print(f"   {count}x: {short}")

    # Approximate size check
    total_chars = sum(len(json.dumps(obj)) for _, obj in valid_examples)
    avg_chars = total_chars / max(1, len(valid_examples))
    # Rough rule of thumb: 1 token ≈ 4 characters for English text
    approx_tokens = avg_chars / 4
    print(f"\n✓ Average example size: ~{int(avg_chars)} chars (~{int(approx_tokens)} tokens)")
    if approx_tokens > 8000:
        print(f"   ⚠️  Warning: examples are long, may need bigger context window")

    return len(valid_examples), len(issues) + len(schema_issues)

if __name__ == "__main__":
    files = ["train.jsonl", "val.jsonl", "test.jsonl"]
    if len(sys.argv) > 1:
        files = sys.argv[1:]

    total_valid = 0
    total_issues = 0
    for f in files:
        try:
            valid, issues = validate_file(f)
            total_valid += valid
            total_issues += issues
        except FileNotFoundError:
            print(f"\n✗ File not found: {f}")

    print(f"\n{'='*60}")
    print(f"SUMMARY: {total_valid} valid examples across all files, {total_issues} total issues")
    print('='*60)