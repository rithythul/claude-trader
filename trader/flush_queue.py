"""Flush notification queue — sends queued messages via openclaw CLI."""
import json
import subprocess
import sys
from pathlib import Path

QUEUE_FILE = Path(__file__).parent.parent / "trades" / ".notification_queue.jsonl"

if not QUEUE_FILE.exists():
    sys.exit(0)

lines = QUEUE_FILE.read_text().strip().split("\n")
sent = 0
remaining = []

for line in lines:
    if not line.strip():
        continue
    try:
        entry = json.loads(line)
        ch = entry["channel"]
        msg = entry["message"]
        result = subprocess.run(
            ["openclaw", "message", "send", "--channel", "discord",
             "--target", ch, "--message", msg],
            capture_output=True, text=True, timeout=30,
        )
        if result.returncode == 0:
            sent += 1
        else:
            remaining.append(line)
    except Exception:
        remaining.append(line)

QUEUE_FILE.write_text("\n".join(remaining) + "\n" if remaining else "")
print(f"Flushed {sent} notifications")
