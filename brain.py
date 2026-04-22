"""SQLite brain for AI trader — trades, memories, notifications."""

from __future__ import annotations

import json
import sqlite3
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

DB_PATH = Path(__file__).parent / "brain.db"
TRADES_DIR = Path(__file__).parent / "trades"


def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    conn = _conn()
    conn.executescript("""
    CREATE TABLE IF NOT EXISTS trades (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT NOT NULL,
        pair TEXT NOT NULL,
        action TEXT NOT NULL,
        qty REAL,
        price REAL,
        usdt_value REAL,
        confidence REAL,
        composite_score REAL,
        regime TEXT,
        rationale TEXT,
        source TEXT,
        created_at TEXT DEFAULT CURRENT_TIMESTAMP
    );

    CREATE TABLE IF NOT EXISTS daily_summaries (
        date TEXT PRIMARY KEY,
        total_trades INTEGER,
        buys INTEGER,
        sells INTEGER,
        pnl REAL,
        best_pair TEXT,
        worst_pair TEXT,
        lessons TEXT,
        created_at TEXT DEFAULT CURRENT_TIMESTAMP
    );

    CREATE TABLE IF NOT EXISTS notifications (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        sent_at TEXT,
        channel TEXT,
        message TEXT,
        method TEXT,
        delivered INTEGER DEFAULT 0
    );

    CREATE TABLE IF NOT EXISTS memories (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        type TEXT NOT NULL,
        content TEXT NOT NULL,
        tags TEXT,
        source_file TEXT,
        created_at TEXT DEFAULT CURRENT_TIMESTAMP
    );

    CREATE TABLE IF NOT EXISTS kv (
        key TEXT PRIMARY KEY,
        value TEXT,
        updated_at TEXT DEFAULT CURRENT_TIMESTAMP
    );

    CREATE UNIQUE INDEX IF NOT EXISTS idx_trade_unique ON trades(timestamp, pair, action);
    """)
    conn.commit()
    conn.close()


def log_trade(entry: dict[str, Any]) -> int:
    conn = _conn()
    cursor = conn.cursor()
    usdt_value = (entry.get("qty", 0) or 0) * (entry.get("price", 0) or 0)
    cursor.execute("""
    INSERT OR IGNORE INTO trades
    (timestamp, pair, action, qty, price, usdt_value, confidence, composite_score, regime, rationale, source)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        entry.get("timestamp"),
        entry.get("pair"),
        entry.get("action"),
        entry.get("qty"),
        entry.get("price"),
        usdt_value,
        entry.get("confidence"),
        entry.get("composite_score"),
        entry.get("regime"),
        entry.get("rationale"),
        entry.get("source", "runner"),
    ))
    conn.commit()
    trade_id = cursor.lastrowid
    conn.close()
    return trade_id


def import_trade_log() -> int:
    count = 0
    for log_file in sorted(TRADES_DIR.glob("trade-log-*.jsonl")):
        for line in log_file.read_text().strip().split("\n"):
            if not line:
                continue
            entry = json.loads(line)
            if log_trade(entry) > 0:
                count += 1
    return count


def get_daily_pnl(dt: date | str | None = None) -> float:
    if dt is None:
        dt = date.today()
    if isinstance(dt, str):
        dt = date.fromisoformat(dt)
    conn = _conn()
    cursor = conn.cursor()
    cursor.execute("""
    SELECT pair, action, SUM(usdt_value) as total_value
    FROM trades
    WHERE DATE(timestamp) = ?
    GROUP BY pair, action
    """, (dt.isoformat(),))
    rows = cursor.fetchall()
    conn.close()

    pair_sums: dict[str, dict[str, float]] = {}
    for row in rows:
        pair = row["pair"]
        action = row["action"]
        val = row["total_value"] or 0
        if pair not in pair_sums:
            pair_sums[pair] = {"buy": 0.0, "sell": 0.0}
        pair_sums[pair][action] = val

    pnl = 0.0
    for pair, sums in pair_sums.items():
        bought = sums.get("buy", 0)
        sold = sums.get("sell", 0)
        pnl += sold - bought
    return pnl


def get_weekly_summary() -> dict[str, Any]:
    conn = _conn()
    cursor = conn.cursor()
    cursor.execute("""
    SELECT DATE(timestamp) as dt, COUNT(*) as trades,
           SUM(CASE WHEN action='buy' THEN 1 ELSE 0 END) as buys,
           SUM(CASE WHEN action='sell' THEN 1 ELSE 0 END) as sells,
           SUM(usdt_value) as volume
    FROM trades
    WHERE DATE(timestamp) >= DATE('now', '-7 days')
    GROUP BY DATE(timestamp)
    ORDER BY dt DESC
    """)
    rows = cursor.fetchall()
    conn.close()

    total_pnl = sum(get_daily_pnl(r["dt"]) for r in rows)
    return {
        "days": len(rows),
        "total_trades": sum(r["trades"] for r in rows),
        "total_buys": sum(r["buys"] for r in rows),
        "total_sells": sum(r["sells"] for r in rows),
        "total_volume": sum(r["volume"] or 0 for r in rows),
        "estimated_pnl": total_pnl,
    }


def get_open_positions() -> list[dict[str, Any]]:
    state_file = TRADES_DIR / "portfolio-state.json"
    if not state_file.exists():
        return []
    state = json.loads(state_file.read_text())
    return state.get("positions", [])


def store_memory(mem_type: str, content: str, tags: str = "", source_file: str = "") -> int:
    conn = _conn()
    cursor = conn.cursor()
    cursor.execute("""
    INSERT INTO memories (type, content, tags, source_file)
    VALUES (?, ?, ?, ?)
    """, (mem_type, content, tags, source_file))
    conn.commit()
    mem_id = cursor.lastrowid
    conn.close()
    return mem_id


def search_memories(query: str, mem_type: str = "", limit: int = 20) -> list[dict[str, Any]]:
    conn = _conn()
    cursor = conn.cursor()
    sql = "SELECT * FROM memories WHERE content LIKE ?"
    params = [f"%{query}%"]
    if mem_type:
        sql += " AND type = ?"
        params.append(mem_type)
    sql += " ORDER BY created_at DESC LIMIT ?"
    params.append(limit)
    cursor.execute(sql, params)
    rows = cursor.fetchall()
    conn.close()
    return [dict(r) for r in rows]


def log_notification(channel: str, message: str, method: str, delivered: bool = False) -> int:
    conn = _conn()
    cursor = conn.cursor()
    cursor.execute("""
    INSERT INTO notifications (sent_at, channel, message, method, delivered)
    VALUES (?, ?, ?, ?, ?)
    """, (datetime.now(timezone.utc).isoformat(), channel, message, method, int(delivered)))
    conn.commit()
    notif_id = cursor.lastrowid
    conn.close()
    return notif_id


def get_unnotified_trades(since: str | None = None) -> list[dict[str, Any]]:
    conn = _conn()
    cursor = conn.cursor()
    if since:
        cursor.execute("""
        SELECT t.* FROM trades t
        LEFT JOIN notifications n ON
          n.message LIKE '%' || t.pair || '%' AND
          n.message LIKE '%' || t.action || '%'
        WHERE t.timestamp >= ? AND n.id IS NULL
        ORDER BY t.timestamp DESC
        """, (since,))
    else:
        cursor.execute("""
        SELECT t.* FROM trades t
        LEFT JOIN notifications n ON
          n.message LIKE '%' || t.pair || '%' AND
          n.message LIKE '%' || t.action || '%'
        WHERE n.id IS NULL
        ORDER BY t.timestamp DESC
        """)
    rows = cursor.fetchall()
    conn.close()
    return [dict(r) for r in rows]


def kv_get(key: str, default: str | None = None) -> str | None:
    conn = _conn()
    cursor = conn.cursor()
    cursor.execute("SELECT value FROM kv WHERE key = ?", (key,))
    row = cursor.fetchone()
    conn.close()
    return row["value"] if row else default


def kv_set(key: str, value: str) -> None:
    conn = _conn()
    conn.execute("INSERT OR REPLACE INTO kv (key, value, updated_at) VALUES (?, ?, CURRENT_TIMESTAMP)", (key, value))
    conn.commit()
    conn.close()


if __name__ == "__main__":
    init_db()
    print(f"Brain initialized at {DB_PATH}")
    print(f"Imported {import_trade_log()} existing trades")
