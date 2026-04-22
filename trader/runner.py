"""Main trading runner — fetch data, run strategy, execute, log, manage SL/TP."""

from __future__ import annotations

import json
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path

from exchange_cli.bybit import get_client

from strategy.engine import StrategyEngine
from strategy.config import load_params
from strategy.opus import (
    apply_opus_changes,
    build_review_prompt,
    get_audit_trail,
    parse_opus_response,
)
from strategy.risk import Order, check_risk, check_daily_circuit_breaker
from strategy.review import generate_review, format_review_discord
from trader.log import TRADES_DIR, log_trade, save_portfolio_state
from trader.notify import format_summary, save_notification
from trader.discord_notify import notify_circuit_breaker, notify_trade, notify_review

import brain
brain.init_db()  # Ensure DB exists on import

PAIRS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "BNBUSDT", "SUIUSDT", "ADAUSDT", "DOTUSDT", "APTUSDT", "NEARUSDT"]
PAIR_ASSETS = {
    "BTCUSDT": "BTC", "ETHUSDT": "ETH", "SOLUSDT": "SOL",
    "XRPUSDT": "XRP", "BNBUSDT": "BNB", "SUIUSDT": "SUI",
    "ADAUSDT": "ADA", "DOTUSDT": "DOT", "APTUSDT": "APT", "NEARUSDT": "NEAR",
}
TIMEFRAME = "15m"
NUM_BARS = 200

# Track open SL/TP order IDs: {pair: {"sl": order_id, "tp": order_id}}
_open_sl_tp_orders: dict[str, dict[str, int]] = {}
SL_TP_FILE = TRADES_DIR / "sl_tp_orders.json"


def _load_sl_tp_orders() -> None:
    """Load SL/TP orders from disk."""
    global _open_sl_tp_orders
    if SL_TP_FILE.exists():
        try:
            with open(SL_TP_FILE) as f:
                _open_sl_tp_orders = json.load(f)
        except (json.JSONDecodeError, ValueError):
            _open_sl_tp_orders = {}


def _save_sl_tp_orders() -> None:
    """Save SL/TP orders to disk."""
    SL_TP_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(SL_TP_FILE, "w") as f:
        json.dump(_open_sl_tp_orders, f)


def cancel_sl_tp_orders(pair: str) -> None:
    """Cancel any open SL/TP orders for a pair."""
    global _open_sl_tp_orders
    if pair not in _open_sl_tp_orders:
        return
    client = get_client()
    for order_type in ("sl", "tp"):
        order_id = _open_sl_tp_orders[pair].get(order_type)
        if order_id:
            try:
                client.cancel_order(symbol=pair, orderId=order_id)
                print(f"  ↩️ Cancelled {order_type.upper()} order {order_id} for {pair}")
            except Exception as e:
                print(f"  ⚠️ Failed to cancel {order_type.upper()} order {order_id}: {type(e).__name__}")
    del _open_sl_tp_orders[pair]
    _save_sl_tp_orders()


def fetch_bars(symbol: str, tf: str = TIMEFRAME, n: int = NUM_BARS) -> list[dict]:
    """Fetch bars from mainnet (real market data)."""
    from exchange_cli.bybit import (
        KLINE_INTERVAL_1MINUTE, KLINE_INTERVAL_5MINUTE, KLINE_INTERVAL_15MINUTE,
        KLINE_INTERVAL_1HOUR, KLINE_INTERVAL_4HOUR, KLINE_INTERVAL_1DAY,
    )
    client = get_client(mainnet=True)
    tf_map = {
        "1m": KLINE_INTERVAL_1MINUTE,
        "5m": KLINE_INTERVAL_5MINUTE,
        "15m": KLINE_INTERVAL_15MINUTE,
        "1h": KLINE_INTERVAL_1HOUR,
        "4h": KLINE_INTERVAL_4HOUR,
        "1d": KLINE_INTERVAL_1DAY,
    }
    klines = client.get_klines(symbol=symbol, interval=tf_map[tf], limit=n)
    bars = []
    for k in klines:
        bars.append({
            "timestamp": k[0],
            "open": float(k[1]),
            "high": float(k[2]),
            "low": float(k[3]),
            "close": float(k[4]),
            "volume": float(k[5]),
            "close_time": k[6],
            "quote_volume": float(k[7]),
            "trades": int(k[8]),
        })

    # Stale data check: most recent bar should be within 45 minutes (15m candle + buffer)
    if bars:
        last_bar_time = datetime.fromtimestamp(bars[-1]["timestamp"] / 1000, tz=timezone.utc)
        now_utc = datetime.now(timezone.utc)
        age_min = (now_utc - last_bar_time).seconds // 60
        if age_min > 45:
            print(f"  ❌ Stale data: last bar {age_min}min old. Skipping {symbol}.")
            return []

    return bars


def get_account_info() -> dict:
    """Get account balance and USDT available."""
    client = get_client()
    account = client.get_account()

    balances = {}
    usdt_free = 0.0
    for b in account["balances"]:
        free = float(b["free"])
        locked = float(b["locked"])
        total = free + locked
        if total > 0:
            balances[b["asset"]] = {"free": free, "locked": locked, "total": total}
            if b["asset"] == "USDT":
                usdt_free = free

    return {"balances": balances, "usdt_available": usdt_free}


def get_current_price(symbol: str) -> float:
    """Get current price from mainnet."""
    client = get_client(mainnet=True)
    ticker = client.get_symbol_ticker(symbol=symbol)
    return float(ticker["price"])


def run(dry_run: bool = True) -> dict:
    """Main trading run.

    Args:
        dry_run: if True, don't execute trades

    Returns:
        Summary dict with all signals and actions
    """
    try:
        _run_impl(dry_run=dry_run)
    except Exception as e:
        # Log error to #troubleshooting and save notification for ExecStartPost
        import traceback
        error_msg = f"❌ **Runner Error**: {type(e).__name__}: {e}\n```\n{traceback.format_exc()[-500:]}\n```"
        from trader.discord_notify import send_dev
        send_dev(error_msg)
        save_notification(f"⚠️ Runner crashed: {type(e).__name__}: {e}")
        raise  # Re-raise so systemd sees the failure


def _run_impl(dry_run: bool = True) -> dict:
    """Implementation of run() — separated for top-level error handling.

    Args:
        dry_run: if True, don't execute trades

    Returns:
        Summary dict with all signals and actions
    """
    _load_sl_tp_orders()  # Load persisted SL/TP orders

    # Circuit breaker check
    if check_daily_circuit_breaker(TRADES_DIR):
        print("🛑 CIRCUIT BREAKER: Daily loss limit (3% of active capital) reached. Halting.")
        notify_circuit_breaker(0, load_params().get("active_capital_usdt", 10000))
        return {"total_value_usdt": 0, "usdt_available": 0, "positions": [], "signals": [], "trades_executed": [], "dry_run": dry_run, "circuit_breaker": True}

    # Mark all pairs as analyzed (lock for WebSocket dedup)
    lock_dir = TRADES_DIR / ".analysis_locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    for pair in PAIRS:
        (lock_dir / f"{pair}.lock").write_text(str(time.time()))

    engine = StrategyEngine()
    account = get_account_info()
    usdt_available = account["usdt_available"]

    # Calculate portfolio value (USDT + positions)
    prices: dict[str, float] = {}
    for pair in PAIRS:
        prices[pair] = get_current_price(pair)

    positions: list[dict] = []
    total_value = usdt_available

    pair_assets = PAIR_ASSETS
    for pair in PAIRS:
        asset = pair_assets[pair]
        bal = account["balances"].get(asset)
        if bal and bal["total"] > 0:
            val = bal["total"] * prices[pair]
            positions.append({
                "asset": asset,
                "pair": pair,
                "qty": bal["total"],
                "price": prices[pair],
                "value_usdt": val,
                "is_new": False,  # pre-existing holdings don't count against active_capital exposure
            })
            total_value += val

    print(f"Portfolio: {total_value:,.2f} USDT | Available: {usdt_available:,.2f} USDT")
    print(f"Positions: {len(positions)}")
    print("-" * 60)

    results = []
    executed_trades: list[dict] = []

    for pair in PAIRS:
        print(f"\n📊 Analyzing {pair}...")

        # Fetch bars
        bars = fetch_bars(pair)
        print(f"  Fetched {len(bars)} bars")

        if len(bars) < 50:
            print(f"  ⚠️ Insufficient bars: {len(bars)} < 50, skipping")
            results.append({"pair": pair, "action": "hold", "rationale": "insufficient_data", "executed": False})
            continue

        # Run strategy
        signal = engine.analyze(pair, bars, usdt_available)
        kronos_line = ""
        if signal.get("kronos_predicted_close"):
            kronos_line = f" | Kronos: {signal['kronos_predicted_close']}"
        regime_line = signal.get("regime", "")
        print(f"  Signal: {signal['action']} (confidence: {signal['confidence']}) regime={regime_line}")
        print(f"  CRSI: {signal['rsi']} | Composite: {signal['raw_score']}{kronos_line}")
        print(f"  Rationale: {signal['rationale']}")

        result = {**signal, "executed": False, "order_result": None}

        # ── Signal reversal exit: if holding and composite flips sign ──
        asset = PAIR_ASSETS.get(pair)
        if asset and account["balances"].get(asset, {}).get("total", 0) > 0:
            composite = signal.get("composite_score", 0)
            # If we hold and composite strongly reversed
            if signal["action"] == "sell" or composite < -0.35:
                if not dry_run:
                    held_qty = account["balances"][asset]["free"]
                    if held_qty > 0:
                        print(f"  🔄 Signal reversal exit: selling {held_qty} {pair}")
                        signal["action"] = "sell"
                        signal["suggested_qty"] = held_qty
                        signal["rationale"] = f"signal_reversal_exit(composite={composite:.3f})"

            # ── Time exit: held >24h and unrealized PnL < 0.5% ──
            if signal["action"] == "hold":
                try:
                    time_exit_h = load_params().get("time_exit_hours", 24)
                    held_qty = account["balances"][asset]["total"]
                    # Check if position exists in recent trades
                    today_log = TRADES_DIR / f"trade-log-{date.today().isoformat()}.jsonl"
                    if today_log.exists():
                        for line in reversed(list(today_log.open())):
                            t = json.loads(line.strip())
                            if t.get("pair") == pair and t.get("action") == "buy":
                                entry_ts = datetime.fromisoformat(t.get("timestamp", ""))
                                hours_held = (datetime.now(timezone.utc) - entry_ts).total_seconds() / 3600
                                if hours_held > time_exit_h:
                                    unrealized_pct = abs(signal["current_price"] - t.get("price", 0)) / t.get("price", 1)
                                    if unrealized_pct < 0.005:
                                        print(f"  ⏰ Time exit: {hours_held:.0f}h held, PnL < 0.5%, selling {held_qty} {pair}")
                                        signal["action"] = "sell"
                                        signal["suggested_qty"] = held_qty
                                        signal["rationale"] = f"time_exit({hours_held:.0f}h,pnl={unrealized_pct:.2%})"
                                break
                except Exception:
                    pass  # non-critical, skip

        if signal["action"] in ("buy", "sell") and not dry_run:
            qty = signal["suggested_qty"]
            price = signal["current_price"]
            side = signal["action"]

            # Get exchange info for lot size and min notional (testnet)
            step_size = 0.001
            decimals = 3
            min_notional = 5.0
            max_qty = 0
            try:
                import requests as _req
                _resp = _req.get('https://api-demo-testnet.bybit.com/v5/market/instruments-info',
                                params={'category': 'spot', 'symbol': pair}, timeout=10)
                _inst = _resp.json().get('result', {}).get('list', [{}])[0]
                _lot = _inst.get('lotSizeFilter', {})
                step_size = float(_lot.get('basePrecision', '0.001'))
                min_notional = float(_lot.get('minOrderAmt', '5'))
                max_qty = float(_lot.get('maxMarketOrderQty', _lot.get('maxOrderQty', '0')))
                # Calculate decimals from step_size
                step_str = f"{step_size:.10f}".rstrip('0').rstrip('.')
                decimals = len(step_str.split('.')[-1]) if '.' in step_str else 0
            except Exception as e:
                print(f"  ⚠️ Could not get symbol info: {e}")

            # Sell: adjust qty to actual held balance FIRST
            if side == "sell":
                asset = PAIR_ASSETS.get(pair)
                if asset:
                    held = account["balances"].get(asset, {}).get("free", 0)
                    if qty > held:
                        qty = held
                    if qty <= 0:
                        print(f"  ❌ No {asset} to sell")
                        result["risk_reason"] = "no_position"
                        results.append(result)
                        continue

            # NOW round qty to lot step size (after balance adjustment)
            # Round DOWN for sells to avoid insufficient balance
            if side == "sell":
                qty = int(qty / step_size) * step_size
            else:
                qty = round(qty / step_size) * step_size
            qty = float(f"{qty:.{decimals}f}")

            # Dust check: skip tiny residuals
            if qty < step_size:
                print(f"  ❌ Quantity {qty} below minimum lot size {step_size} (dust)")
                result["risk_reason"] = "qty_below_lot_minimum"
                results.append(result)
                continue

            # Min notional check
            order_value = qty * price
            if order_value < min_notional:
                print(f"  ❌ Order value ${order_value:.2f} below minimum ${min_notional}")
                result["risk_reason"] = "below_min_notional"
                results.append(result)
                continue

            # Split into chunks if exceeds max qty per order
            extra_chunks = []
            if max_qty > 0 and qty > max_qty:
                remaining = qty
                chunk_orders = []
                while remaining > step_size:
                    chunk = min(remaining, max_qty)
                    chunk = float(f"{chunk:.{decimals}f}")
                    chunk_orders.append(chunk)
                    remaining = round(remaining - chunk, 10)
                if not chunk_orders:
                    print(f"  ❌ Quantity {qty} too small after capping")
                    result["risk_reason"] = "qty_below_lot_minimum"
                    results.append(result)
                    continue
                qty = chunk_orders[0]
                extra_chunks = chunk_orders[1:] if len(chunk_orders) > 1 else []
                if extra_chunks:
                    print(f"  ⚠️ Qty {qty + sum(extra_chunks):.{decimals}f} split into {len(chunk_orders)} orders (max {max_qty})")

            atr_val = signal.get("atr_value", 0.0)
            order = Order(pair=pair, side=side, qty=qty, price=price, atr=atr_val)
            risk = check_risk(positions, order, total_value, usdt_available)

            if not risk["allowed"]:
                print(f"  ❌ Risk blocked: {risk['reason']}")
                result["risk_reason"] = risk["reason"]
            else:
                print(f"  ✅ Risk ok | SL: {risk['stop_loss']} | TP: {risk['take_profit']}")
                try:
                    client = get_client()
                    all_chunks = [qty] + (extra_chunks if 'extra_chunks' in dir() else [])
                    total_executed_qty = 0
                    first_order_res = None

                    for i, chunk_qty in enumerate(all_chunks):
                        if side == "buy":
                            order_res = client.order_market_buy(symbol=pair, quantity=chunk_qty)
                        else:
                            order_res = client.order_market_sell(symbol=pair, quantity=chunk_qty)
                        total_executed_qty += chunk_qty
                        if i == 0:
                            first_order_res = order_res
                        else:
                            print(f"  ✅ Chunk {i+1}: {side} {chunk_qty} {pair}")

                    qty = total_executed_qty
                    order_res = first_order_res

                    trade_entry = {
                        "pair": pair,
                        "action": side,
                        "qty": qty,
                        "price": price,
                        "confidence": signal["confidence"],
                        "signal_details": signal["signal_details"],
                        "stop_loss": risk["stop_loss"],
                        "take_profit": risk["take_profit"],
                        "rationale": signal["rationale"],
                        "order_id": order_res["orderId"],
                        "status": order_res["status"],
                    }

                    # Fix #1: Place SL/TP as conditional orders (triggerPrice/triggerDirection)
                    sl_order_id = None
                    tp_order_id = None
                    if side == "buy":
                        sl_price = risk["stop_loss"]
                        tp_price = risk["take_profit"]

                        try:
                            sl_order = client.create_order(
                                symbol=pair, side="SELL", type="STOP_MARKET",
                                quantity=qty, stopPrice=sl_price,
                            )
                            sl_order_id = sl_order["orderId"]
                            print(f"  🛡️ SL order placed @ {sl_price:.2f} (id: {sl_order_id})")
                        except Exception as e:
                            print(f"  ⚠️ SL order failed: {type(e).__name__}: {e}")
                            trade_entry["sl_error"] = f"{type(e).__name__}: {e}"

                        try:
                            tp_order = client.create_order(
                                symbol=pair, side="SELL", type="TAKE_PROFIT_MARKET",
                                quantity=qty, stopPrice=tp_price,
                            )
                            tp_order_id = tp_order["orderId"]
                            print(f"  🎯 TP order placed @ {tp_price:.2f} (id: {tp_order_id})")
                        except Exception as e:
                            print(f"  ⚠️ TP order failed: {type(e).__name__}: {e}")
                            trade_entry["tp_error"] = f"{type(e).__name__}: {e}"

                        if sl_order_id or tp_order_id:
                            _open_sl_tp_orders[pair] = {
                                "sl": sl_order_id,
                                "tp": tp_order_id,
                            }
                            _save_sl_tp_orders()

                    elif side == "sell":
                        # Cancel SL/TP orders before selling
                        cancel_sl_tp_orders(pair)

                    trade_entry["sl_order_id"] = sl_order_id
                    trade_entry["tp_order_id"] = tp_order_id

                    log_trade(trade_entry)
                    brain.log_trade(trade_entry)  # Also log to SQLite brain
                    executed_trades.append(trade_entry)

                    # Discord notification for individual trade
                    try:
                        _notif_ok = notify_trade(
                            side, pair, qty, price,
                            signal.get("confidence", ""),
                            signal.get("rationale", ""),
                            trade_entry.get("stop_loss", 0) if side == "buy" else 0,
                            trade_entry.get("take_profit", 0) if side == "buy" else 0,
                            source=trade_entry.get("source", "cron"),
                        )
                        print(f"  📤 Notification sent: {_notif_ok}")
                    except Exception as _ne:
                        print(f"  ⚠️ Notification failed: {_ne}")

                    if side == "buy":
                        engine.record_entry(pair)
                        usdt_available -= qty * price
                    else:
                        # Clear entry time on sell to allow re-entry after legitimate exit
                        engine.clear_entry_time(pair)
                        usdt_available += qty * price

                    # Fix #4: re-fetch actual balance after trade
                    account = get_account_info()
                    usdt_available = account["usdt_available"]

                    print(f"  ✅ Executed: {side} {qty} {pair} @ {price}")
                    result["executed"] = True
                    result["order_result"] = {"order_id": order_res["orderId"]}
                except Exception as e:
                    print(f"  ❌ Order failed: {e}")
                    result["order_result"] = {"error": str(e)}
        elif dry_run and signal["action"] != "hold":
            print(f"  🔍 DRY RUN — would {signal['action']} {signal['suggested_qty']} {pair}")

        results.append(result)

    # --- Opus review for executed trades ---
    opus_results = []
    if executed_trades:
        print("\n🧠 Claude Opus reviewing trades...")
        params = load_params()
        for trade in executed_trades:
            # Build market context from bars
            pair = trade["pair"]
            try:
                bars = fetch_bars(pair)
                last_5 = bars[-5:] if len(bars) >= 5 else bars
                market_ctx = {
                    "pair": pair,
                    "recent_closes": [b["close"] for b in last_5],
                    "recent_volumes": [b["volume"] for b in last_5],
                    "current_params": params,
                }
                prompt = build_review_prompt(trade, market_ctx)
                # Note: actual Opus call happens in the cron session via sessions_spawn
                # Here we log the review request for the cron session to pick up
                review_request = {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "trade": trade,
                    "market_context": market_ctx,
                    "review_prompt": prompt,
                    "status": "pending_opus_review",
                }
                opus_results.append(review_request)
            except Exception as e:
                print(f"  ⚠️ Could not build review for {pair}: {e}")

        # Save review requests for cron session
        if opus_results:
            review_file = TRADES_DIR / f"opus-review-{datetime.now().strftime('%Y%m%d-%H%M%S')}.json"
            with open(review_file, "w") as f:
                json.dump(opus_results, f, indent=2)
            print(f"  📝 {len(opus_results)} review(s) queued for Opus")

    # Save portfolio state
    portfolio_state = {
        "total_value_usdt": total_value,
        "usdt_available": usdt_available,
        "positions": positions,
        "signals": results,
        "trades_executed": executed_trades,
        "dry_run": dry_run,
    }
    save_portfolio_state(portfolio_state)

    # Save Discord notification
    save_notification(format_summary(portfolio_state))

    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    buys = [r for r in results if r["action"] == "buy"]
    sells = [r for r in results if r["action"] == "sell"]
    holds = [r for r in results if r["action"] == "hold"]
    print(f"  Buy signals:  {len(buys)}")
    print(f"  Sell signals: {len(sells)}")
    print(f"  Hold:         {len(holds)}")
    print(f"  Trades executed: {len(executed_trades)}")
    print(f"  Mode: {'DRY RUN' if dry_run else 'LIVE'}")

    # Write summary notification for ExecStartPost
    if executed_trades:
        lines = [f"📋 **Cycle Summary** ({datetime.now(timezone.utc).strftime('%H:%M UTC')})"]
        for t in executed_trades:
            emoji = "🟢" if t["action"] == "buy" else "🔴"
            lines.append(f"{emoji} {t['action'].upper()} {t['qty']:,.4f} {t['pair']} @ ${t['price']:,.2f} — {t.get('rationale', '')[:50]}")
        save_notification("\n".join(lines))

    # ── Daily review (once per day at end of cycle) ─────────────────────
    current_hour_utc = datetime.now(timezone.utc).hour
    if current_hour_utc >= 1:  # Run review once after 01:00 UTC (8:00 AM Cambodia)
        _review_flag = TRADES_DIR / f".review_sent_{datetime.now(timezone.utc).strftime('%Y-%m-%d')}"
        if not _review_flag.exists():
            try:
                review = generate_review()
                review_text = format_review_discord(review)
                print(f"\n📋 Daily Review:\n{review_text}")
                notify_review(review_text)
                _review_flag.touch()
            except Exception as e:
                print(f"  ⚠️ Review failed: {e}")

    return portfolio_state


def check_sl_tp(
    entry_price: float,
    current_high: float,
    current_low: float,
    sl_pct: float = 0.03,
    tp_pct: float = 0.06,
) -> dict:
    """Check if SL or TP would be triggered for a position.

    For backtester: call this on each new candle to simulate SL/TP hits.

    Args:
        entry_price: Position entry price
        current_high: Candle's high price
        current_low: Candle's low price
        sl_pct: Stop loss percentage (default 3% = 0.03)
        tp_pct: Take profit percentage (default 6% = 0.06)

    Returns:
        dict with:
            - triggered: True if SL or TP hit
            - action: "sl" | "tp" | None
            - exit_price: Price at which SL/TP was hit
    """
    sl_price = entry_price * (1 - sl_pct)
    tp_price = entry_price * (1 + tp_pct)

    # Check if TP was hit (check high)
    if current_high >= tp_price:
        return {"triggered": True, "action": "tp", "exit_price": tp_price}

    # Check if SL was hit (check low)
    if current_low <= sl_price:
        return {"triggered": True, "action": "sl", "exit_price": sl_price}

    return {"triggered": False, "action": None, "exit_price": None}


def main() -> None:
    """CLI entry point."""
    dry = "--live" not in sys.argv
    run(dry_run=dry)


if __name__ == "__main__":
    main()
