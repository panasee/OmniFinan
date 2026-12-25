"""Research modules for quant, fundamental and report analysis."""

from .alignment import macro_at_open
from .composite import composite_factor
from .cross_asset import lead_lag
from .crypto import funding_history, open_interest_changes, perp_basis, perp_crowding
from .factors import apply_factor, mean, rank, ref, std
from .financials import earnings_trends, financial_ratios, quarterly_flows
from .liquidity import liquidity_comparison, us_liquidity
from .macro import macro_changes, macro_snapshot, rate_spread
from .market import breadth, event_returns, event_study, relative_strength, returns
from .monitor import MonitorResult, market_monitor
from .regimes import RegimeResult, regime_performance
from .report_parser import ParsedReport, parse_pdf_report
from .screening import screen_market, sector_breadth, sector_rotation
from .signal_study import SignalStudyResult, signal_study
from .technicals import price_structure, technical_indicators
from .us_macro import us_cycle, us_transmission
from .validation import ValidationResult, validate_factor
from .valuation import (
    dcf_intrinsic_value,
    ev_ebitda_equity,
    owner_earnings,
    residual_income_value,
    valuation_signal,
)
from .walk_forward import WalkForwardResult, walk_forward

__all__ = [
    "technical_indicators",
    "price_structure",
    "market_monitor",
    "MonitorResult",
    "perp_basis",
    "perp_crowding",
    "funding_history",
    "open_interest_changes",
    "us_liquidity",
    "us_cycle",
    "us_transmission",
    "liquidity_comparison",
    "quarterly_flows",
    "financial_ratios",
    "earnings_trends",
    "macro_snapshot",
    "macro_changes",
    "rate_spread",
    "macro_at_open",
    "screen_market",
    "sector_rotation",
    "sector_breadth",
    "composite_factor",
    "walk_forward",
    "WalkForwardResult",
    "regime_performance",
    "RegimeResult",
    "signal_study",
    "SignalStudyResult",
    "lead_lag",
    "validate_factor",
    "ValidationResult",
    "breadth",
    "event_returns",
    "event_study",
    "relative_strength",
    "returns",
    "ref",
    "mean",
    "std",
    "rank",
    "apply_factor",
    "dcf_intrinsic_value",
    "owner_earnings",
    "ev_ebitda_equity",
    "residual_income_value",
    "valuation_signal",
    "parse_pdf_report",
    "ParsedReport",
]
