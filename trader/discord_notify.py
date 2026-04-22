"""Discord notifier — writes notifications to a queue file.

The OpenClaw agent reads the queue and posts via the message tool.
CLI subprocess approach was unreliable."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

TRADE_CHANNEL = "1495630671635415111"  # #ai-trader
DEV_CHANNEL = "1495804866482667620"    # #troubleshooting
QUEUE_FILE = Path(__file__).parent.parent / "trades" / ".notification_queue.jsonl"

import brain
brain.init_db()  # Ensure DB exists on import


def _enqueue(channel_id: str, message: str) -> None:
    """Append notification to queue file for OpenClaw agent to pick up."""
    QUEUE_FILE.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "channel": channel_id,
        "message": message,
    }
    with open(QUEUE_FILE, "a") as f:
        f.write(json.dumps(entry) + "\n")

    # Audit log to brain
    brain.log_notification(
        channel=channel_id,
        message=message,
        method="message_tool",
        delivered=False,  # Will be updated when agent confirms
    )


def send_discord(message: str, channel_id: str = TRADE_CHANNEL) -> bool:
    _enqueue(channel_id, message)
    return True


def send_dev(message: str) -> bool:
    return send_discord(message, DEV_CHANNEL)


def notify_trade(action: str, pair: str, qty: float, price: float,
                  confidence: str, rationale: str, sl: float = 0, tp: float = 0,
                  source: str = "cron") -> bool:
    emoji = "🟢" if action == "buy" else "🔴"
    sl_line = f" | SL: ${sl:,.2f}" if sl else ""
    tp_line = f" | TP: ${tp:,.2f}" if tp else ""
    msg = f"{emoji} **{action.upper()}** {qty:,.4f} {pair} @ ${price:,.2f} (conf: {confidence}){sl_line}{tp_line}\n📊 {rationale} [{source}]"
    return send_discord(msg)


def notify_circuit_breaker(loss_usdt: float, capital_usdt: float) -> None:
    msg = f"🛑 **CIRCUIT BREAKER TRIGGERED**\nDaily loss: ${loss_usdt:,.2f} / ${capital_usdt:,.2f} ({loss_usdt/capital_usdt*100:.1f}%)\nTrading halted until next day."
    send_discord(msg)


def notify_sl_tp(pair: str, action: str, exit_price: float, entry_price: float,
                 pnl_pct: float) -> None:
    emoji = "🛡️" if action == "sl" else "🎯"
    msg = f"{emoji} **{action.upper()} HIT** {pair} @ ${exit_price:,.2f} ({pnl_pct:+.2%} from ${entry_price:,.2f})"
    send_discord(msg)


def notify_big_move(pair: str, move_pct: float, price: float, from_price: float) -> None:
    emoji = "📈" if move_pct > 0 else "📉"
    msg = f"{emoji} **{pair}** {move_pct:+.2%} move (${from_price:,.2f} → ${price:,.2f}) — analyzing..."
    send_discord(msg)


def notify_review(review_text: str) -> None:
    send_discord(review_text)


def notify_error(error: str, context: str = "") -> None:
    msg = f"⚠️ **Error** {context}: {error}"
    send_dev(msg)


def main() -> None:
    """ExecStartPost: read .last_notification and enqueue it."""
    notif_file = Path(__file__).parent.parent / "trades" / ".last_notification"
    if not notif_file.exists():
        return
    message = notif_file.read_text().strip()
    if not message or "HEARTBEAT_OK" in message:
        return
    send_discord(message)
    notif_file.write_text("")


if __name__ == "__main__":
    main()
