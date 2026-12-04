"""Rupee-optimal pre-dispatch decision policy based on Operations Policy v4.1."""

from __future__ import annotations

from dataclasses import dataclass

# Policy constants from ops-policy.pdf §4 and §7
RETURN_COST_INR = 1150.0
CALL_COST_INR = 45.0
CALL_PREVENTION_RATE = 0.35
HOLD_CANCELLATION_RATE = 0.12
DEFAULT_GROSS_MARGIN_PCT = 0.25

# Tier thresholds (validated on Apr-Jun 2026 OOT holdout)
CALL_THRESHOLD = 0.15
HOLD_THRESHOLD_NON_SHIELD = 0.45


@dataclass(frozen=True)
class PolicyDecision:
    action: str
    risk_tier: str
    expected_return_cost_ship_inr: float
    expected_intervention_cost_inr: float
    expected_net_savings_inr: float
    action_reason: str


def recommend_action(
    return_prob: float,
    order_value_inr: float,
    shield_member: str = "N",
    margin_pct: float = DEFAULT_GROSS_MARGIN_PCT,
) -> PolicyDecision:
    """Choose the rupee-optimal, Shield-safe dispatch action for one order."""
    is_shield = str(shield_member).upper() == "Y"
    ship_cost = return_prob * RETURN_COST_INR
    call_expected_cost = CALL_COST_INR + (1.0 - CALL_PREVENTION_RATE) * ship_cost
    call_savings = ship_cost - call_expected_cost

    # Net value of holding (avoids return on prevented/cancelled orders, loses margin on 12% cancellations)
    cancel_margin_loss = HOLD_CANCELLATION_RATE * margin_pct * max(order_value_inr, 0.0)
    # Conservative hold return reduction: 12% cancelled + ~45% deterred/verified = ~50% return avoidance
    hold_expected_cost = cancel_margin_loss + 0.50 * ship_cost
    hold_savings = ship_cost - hold_expected_cost

    if return_prob < CALL_THRESHOLD:
        return PolicyDecision(
            action="SHIP_NORMALLY",
            risk_tier="LOW",
            expected_return_cost_ship_inr=round(ship_cost, 2),
            expected_intervention_cost_inr=0.0,
            expected_net_savings_inr=0.0,
            action_reason=(
                f"Low return risk ({return_prob:.1%}). Expected return cost (Rs {ship_cost:.0f}) "
                f"is below confirmation-call break-even; dispatch immediately."
            ),
        )

    if is_shield:
        # Guardrail per Meenal (Service Desk) & Policy §6: never auto-hold high-LTV Shield members
        return PolicyDecision(
            action="PRE_DISPATCH_CALL",
            risk_tier="ELEVATED_SHIELD" if return_prob >= HOLD_THRESHOLD_NON_SHIELD else "MEDIUM",
            expected_return_cost_ship_inr=round(ship_cost, 2),
            expected_intervention_cost_inr=CALL_COST_INR,
            expected_net_savings_inr=round(call_savings, 2),
            action_reason=(
                f"Shield member with {return_prob:.1%} return risk. Protected from dispatch hold to safeguard "
                f"high-LTV retention; place Rs 45 confirmation call (expected net savings Rs {call_savings:.0f})."
            ),
        )

    if return_prob >= HOLD_THRESHOLD_NON_SHIELD and hold_savings > call_savings:
        return PolicyDecision(
            action="HOLD_AND_VERIFY",
            risk_tier="HIGH",
            expected_return_cost_ship_inr=round(ship_cost, 2),
            expected_intervention_cost_inr=round(cancel_margin_loss, 2),
            expected_net_savings_inr=round(hold_savings, 2),
            action_reason=(
                f"Very high return risk ({return_prob:.1%}) on non-Shield order. Hold dispatch for manual/COD "
                f"verification (expected net savings Rs {hold_savings:.0f} even after 12% cancellation risk)."
            ),
        )

    return PolicyDecision(
        action="PRE_DISPATCH_CALL",
        risk_tier="HIGH" if return_prob >= HOLD_THRESHOLD_NON_SHIELD else "MEDIUM",
        expected_return_cost_ship_inr=round(ship_cost, 2),
        expected_intervention_cost_inr=CALL_COST_INR,
        expected_net_savings_inr=round(call_savings, 2),
        action_reason=(
            f"Elevated return risk ({return_prob:.1%}). Place Rs 45 pre-dispatch confirmation call "
            f"(prevents ~35% of returns without triggering 12% hold cancellations; net savings Rs {call_savings:.0f})."
        ),
    )
