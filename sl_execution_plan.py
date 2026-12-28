"""
sl_execution_plan.py
====================
Separate SL watchdog / execution plan for the NIFTY option bot.

Implements the escalation flowchart exactly. Runs inside the position
monitor loop (~1s) and works identically in PAPER and LIVE modes (all
broker calls go through KiteAPI, which simulates fills in PAPER).

SL order state   | Price vs stop        | Action
-----------------|----------------------|--------------------------------------------------------------
FILLED / COMPLETE| —                    | Normal close; exit_reason = TRAILING_PROFIT_LOCK if
                 |                      | trailing_sl_active else SL_FILLED; state=CLOSED
MISSING/REJECTED | breached (ltp<=stop) | Immediate emergency exit — no repair
/UNKNOWN/CANCELLED|                     |
MISSING/REJECTED | not breached         | Repair SL (max 3 attempts); if exhausted → emergency exit
/UNKNOWN/CANCELLED|                     |
ACTIVE / PENDING | breached             | Start breach timer; emergency exit if >= sl_escalation_watchdog_sec
                 |                      | OR ltp <= stop − 1.0
ACTIVE / PENDING | price back above stop| Reset breach timer; keep monitoring

Emergency exit path:
  _cancel_sl_and_market_exit → cancels SL then fires a near-market exit.
  In order_manager.py the exit order is a LIMIT ~exit_limit_buffer_pct
  below LTP with exit_limit_timeout_sec; on timeout it re-fires a fresh
  near-market LIMIT until filled/reconciled. _can_send_exit() guards
  against double-selling (no second exit if one is open / position closed).

Does NOT touch strategy.py.
"""

from __future__ import annotations

import threading
import time as _time
from typing import Callable, Optional

from config import CONFIG
from logger import get_logger
from utils import PositionState, TradeSide

_log = get_logger("sl_execution_plan")

_SL_FILLED_STATUSES = {"COMPLETE", "FILLED"}
_SL_ALIVE_STATUSES = {"TRIGGER PENDING", "OPEN", "ACCEPTED", "PENDING"}

_SL_BREACH_BUFFER_POINTS = 1.0
_MAX_SL_REPAIR_ATTEMPTS = 3


class SLExecutionPlan:
    """SL watchdog / escalation plan. Call tick() once per position per
    monitor cycle (~1s)."""

    def __init__(
        self,
        kite,
        place_sl_order: Callable[[str, object], None],
        cancel_sl_order: Callable[[str, object], None],
        cancel_sl_and_market_exit: Callable[[str, object, str], None],
        finalize_closed_position: Callable[[str, object], None],
        get_order_status: Callable[[str], Optional[str]],
        paper_mode: bool = False,
    ) -> None:
        self.kite = kite
        self._place_sl_order = place_sl_order
        self._cancel_sl_order = cancel_sl_order
        self._cancel_sl_and_market_exit = cancel_sl_and_market_exit
        self._finalize_closed_position = finalize_closed_position
        self._get_order_status = get_order_status
        self._paper_mode = paper_mode

        self._lock = threading.Lock()
        self._breach_timers: dict[str, float] = {}
        self._repair_counts: dict[str, int] = {}

    # ----------------------------------------------------------------
    # MAIN TICK — once per position per monitor cycle (~1s)
    # ----------------------------------------------------------------
    def tick(self, symbol: str, position, ltp: Optional[float]) -> None:
        if ltp is None or ltp <= 0:
            return

        sl_order_id = position.sl_order_id

        # SL missing entirely → treat as broken/missing
        if sl_order_id is None:
            self._handle_broken_sl(symbol, position, ltp, "MISSING")
            return

        try:
            sl_status = self._get_order_status(sl_order_id)
        except Exception:
            _log.exception("Failed to fetch SL status for %s order_id=%s", symbol, sl_order_id)
            return

        if sl_status is None:
            sl_status = "UNKNOWN"

        sl_status_upper = (sl_status or "").upper().strip()

        if sl_status_upper in {s.upper() for s in _SL_FILLED_STATUSES}:
            self._on_sl_filled(symbol, position)
            return

        if sl_status_upper in {s.upper() for s in _SL_ALIVE_STATUSES}:
            self._handle_alive_sl(symbol, position, ltp)
            return

        # REJECTED / UNKNOWN / CANCELLED / anything else
        self._handle_broken_sl(symbol, position, ltp, sl_status)

    # ----------------------------------------------------------------
    # SL FILLED / COMPLETE — normal close
    # ----------------------------------------------------------------
    def _on_sl_filled(self, symbol: str, position) -> None:
        _log.info(
            "SL_FILLED | symbol=%s | order_id=%s | closing position",
            symbol, position.sl_order_id,
        )
        self._clear_breach_timer(symbol)
        self._clear_repair_count(symbol)

        exit_price = 0.0
        try:
            history = self.kite.order_history(position.sl_order_id) or []
            for h in history:
                avg = float(h.get("average_price", 0.0) or 0.0)
                if avg > 0:
                    exit_price = avg
                    break
        except Exception:
            _log.exception("Failed to recover SL fill price for %s", symbol)

        with self._lock:
            position.exit_avg_price = exit_price if exit_price > 0 else position.entry_price
            position.exit_reason = (
                "TRAILING_PROFIT_LOCK" if position.trailing_sl_active else "SL_FILLED"
            )
            position.state = PositionState.CLOSED

        self._finalize_closed_position(symbol, position)

    # ----------------------------------------------------------------
    # SL ALIVE — check price breach, manage breach timer
    # ----------------------------------------------------------------
    def _handle_alive_sl(self, symbol: str, position, ltp: float) -> None:
        if self._is_sl_breached(position, ltp):
            self._start_breach_timer(symbol)
            if self._should_emergency_exit_on_breach(symbol, position, ltp):
                self._emergency_exit(symbol, position, "SL_BREACH_EMERGENCY")
        else:
            # Price back above stop → reset timer, keep monitoring
            self._clear_breach_timer(symbol)

    # ----------------------------------------------------------------
    # SL BROKEN / MISSING — immediate exit if breached, else repair
    # ----------------------------------------------------------------
    def _handle_broken_sl(self, symbol: str, position, ltp: float, sl_status: str) -> None:
        if self._is_sl_breached(position, ltp):
            _log.warning(
                "SL_BROKEN_AND_BREACHED | symbol=%s | sl_status=%s | immediate emergency exit (no repair)",
                symbol, sl_status,
            )
            self._clear_breach_timer(symbol)
            self._clear_repair_count(symbol)
            self._emergency_exit(symbol, position, f"SL_{sl_status}_BREACHED_IMMEDIATE")
            return

        # Not breached → attempt repair (max 3), else emergency exit
        self._clear_breach_timer(symbol)
        self._repair_sl(symbol, position, sl_status)

    # ----------------------------------------------------------------
    # Breach timer
    # ----------------------------------------------------------------
    def _is_sl_breached(self, position, ltp: float) -> bool:
        if position.side == TradeSide.LONG:
            return ltp <= position.stop_loss
        return ltp >= position.stop_loss

    def _start_breach_timer(self, symbol: str) -> None:
        with self._lock:
            if symbol not in self._breach_timers:
                self._breach_timers[symbol] = _time.time()

    def _clear_breach_timer(self, symbol: str) -> None:
        with self._lock:
            self._breach_timers.pop(symbol, None)

    def _breach_elapsed(self, symbol: str) -> float:
        with self._lock:
            start = self._breach_timers.get(symbol)
            if start is None:
                return 0.0
            return _time.time() - start

    def _should_emergency_exit_on_breach(self, symbol: str, position, ltp: float) -> bool:
        watchdog_sec = float(getattr(CONFIG.trade_mgmt, "sl_escalation_watchdog_sec", 5.0))
        elapsed = self._breach_elapsed(symbol)
        if elapsed >= watchdog_sec:
            _log.warning(
                "SL_BREACH_TIMER_EXPIRED | symbol=%s | elapsed=%.1fs watchdog=%.1fs | emergency exit",
                symbol, elapsed, watchdog_sec,
            )
            return True
        buffer = _SL_BREACH_BUFFER_POINTS
        if position.side == TradeSide.LONG and ltp <= position.stop_loss - buffer:
            _log.warning(
                "SL_BREACH_BUFFER_HIT | symbol=%s | ltp=%.2f stop=%.2f | emergency exit",
                symbol, ltp, position.stop_loss,
            )
            return True
        if position.side == TradeSide.SHORT and ltp >= position.stop_loss + buffer:
            _log.warning(
                "SL_BREACH_BUFFER_HIT | symbol=%s | ltp=%.2f stop=%.2f | emergency exit",
                symbol, ltp, position.stop_loss,
            )
            return True
        return False

    # ----------------------------------------------------------------
    # SL repair (max 3 attempts)
    # ----------------------------------------------------------------
    def _repair_sl(self, symbol: str, position, sl_status: str) -> None:
        with self._lock:
            count = self._repair_counts.get(symbol, 0)

        if count >= _MAX_SL_REPAIR_ATTEMPTS:
            _log.warning(
                "SL_REPAIR_EXHAUSTED | symbol=%s | attempts=%d | emergency exit",
                symbol, count,
            )
            self._clear_repair_count(symbol)
            self._emergency_exit(symbol, position, f"SL_REPAIR_EXHAUSTED_{sl_status}")
            return

        _log.warning(
            "SL_REPAIR_ATTEMPT | symbol=%s | sl_status=%s | attempt=%d/%d",
            symbol, sl_status, count + 1, _MAX_SL_REPAIR_ATTEMPTS,
        )

        if position.sl_order_id:
            try:
                self._cancel_sl_order(symbol, position)
            except Exception:
                _log.exception("Failed to cancel old SL during repair for %s", symbol)

        try:
            self._place_sl_order(symbol, position)
        except Exception:
            _log.exception("Failed to place SL during repair for %s", symbol)

        with self._lock:
            self._repair_counts[symbol] = count + 1

    def _clear_repair_count(self, symbol: str) -> None:
        with self._lock:
            self._repair_counts.pop(symbol, None)

    # ----------------------------------------------------------------
    # Emergency exit (market exit via order_manager's LIMIT fallback)
    # ----------------------------------------------------------------
    def _emergency_exit(self, symbol: str, position, reason: str) -> None:
        _log.warning("EMERGENCY_EXIT | symbol=%s | reason=%s", symbol, reason)
        self._clear_breach_timer(symbol)
        self._clear_repair_count(symbol)
        try:
            self._cancel_sl_and_market_exit(symbol, position, reason)
        except Exception:
            _log.exception("Emergency exit failed for %s", symbol)

    # ----------------------------------------------------------------
    # Lifecycle
    # ----------------------------------------------------------------
    def reset_symbol(self, symbol: str) -> None:
        self._clear_breach_timer(symbol)
        self._clear_repair_count(symbol)
