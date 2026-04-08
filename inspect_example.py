import json
import sys
import re

filepath = sys.argv[1] if len(sys.argv) > 1 else "train.jsonl"
index = int(sys.argv[2]) if len(sys.argv) > 2 else 0

def clean_text(text, max_len=800):
    """Remove base64 images and long garbage, truncate long text."""
    if not isinstance(text, str):
        return str(text)[:max_len]
    # Strip base64 image data (anything that looks like a huge blob of base64)
    text = re.sub(r"'url':\s*'data:image[^']*'", "'url': '[BASE64_IMAGE_STRIPPED]'", text)
    text = re.sub(r'"url":\s*"data:image[^"]*"', '"url": "[BASE64_IMAGE_STRIPPED]"', text)
    # Any remaining suspiciously long base64-looking blob (500+ chars of base64 alphabet)
    text = re.sub(r'[A-Za-z0-9+/=]{500,}', '[LONG_BASE64_STRIPPED]', text)
    if len(text) > max_len:
        return text[:max_len] + f"\n... [truncated, {len(text)} total chars]"
    return text

def extract_content(content):
    """Extract readable content from a message, handling list-of-dicts format."""
    if isinstance(content, str):
        return clean_text(content)
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                if "text" in item:
                    parts.append(clean_text(item["text"]))
                elif "image_url" in item:
                    parts.append("[IMAGE]")
                else:
                    parts.append(clean_text(str(item)))
            else:
                parts.append(clean_text(str(item)))
        return "\n".join(parts)
    return clean_text(str(content))

with open(filepath) as f:
    examples = [json.loads(line) for line in f]

print(f"File: {filepath} | Total: {len(examples)} | Showing #{index}")
print(f"Total messages in this example: {len(examples[index]['messages'])}")
print("=" * 70)

example = examples[index]
for i, msg in enumerate(example["messages"]):
    role = msg.get("role", "?")
    print(f"\n--- [{i}] {role.upper()} ---")
    if "content" in msg and msg["content"]:
        print(extract_content(msg["content"]))
    if "tool_calls" in msg:
        # Format tool calls compactly
        for tc in msg["tool_calls"]:
            fn = tc.get("function", {})
            name = fn.get("name", "?")
            args = fn.get("arguments", "")
            if len(args) > 200:
                args = args[:200] + "..."
            print(f"TOOL CALL: {name}({args})")

# Final summary
last = example["messages"][-1]
last_role = last.get("role", "?")
print("\n" + "=" * 70)
print(f"LAST MESSAGE: role=[{last_role}]")