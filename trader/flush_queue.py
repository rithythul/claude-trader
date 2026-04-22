"""Flush notification queue — wake the OpenClaw agent to post via message tool.

The openclaw message send CLI doesn't deliver visible messages to users.
Instead, we concatenate all pending messages and send a single system event
that wakes the agent. The agent then reads the queue and posts via message tool."""
import json
import subprocess
import sys
from pathlib import Path

QUEUE_FILE = Path(__file__).parent.parent / "trades" / ".notification_queue.jsonl"

if not QUEUE_FILE.exists():
    sys.exit(0)

content = QUEUE_FILE.read_text().strip()
if not content:
    sys.exit(0)

count = sum(1 for line in content.split("\n") if line.strip())

# Send a system event to wake the agent — it will read and flush the queue
result = subprocess.run(
    ["openclaw", "system", "event", "--text",
     f"trade-notify: {count} pending trade notification(s) in queue. Read ~/workspace/claude-trader/trades/.notification_queue.jsonl and post each to the target channel using the message tool. Then clear the file.",
     "--mode", "now"],
    capture_output=True, text=True, timeout=15,
)

if result.returncode == 0:
    print(f"Woke agent for {count} notification(s)")
else:
    # Fallback: try CLI send (may not be visible but better than nothing)
    print(f"Event failed (rc={result.returncode}), messages still in queue")
    sys.exit(1)
