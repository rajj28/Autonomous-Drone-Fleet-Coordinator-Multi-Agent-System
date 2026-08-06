"""Variable-rate spray planning and serpentine coverage-path generation."""
from typing import List, Dict

FULL_RATE_L_PER_HA = 100.0      # stressed zones
MODERATE_RATE_L_PER_HA = 50.0   # borderline zones
HEALTHY_CUTOFF = 0.65           # health above this -> no spray
STRESSED_CUTOFF = 0.45          # health below this -> full rate
CRUISE_SPEED_MPS = 8.0


# Rank-based policy, used when health is a RELATIVE proxy (e.g. RGB
# greenness from satellite imagery) rather than a calibrated index:
# fully treat the worst quarter, half-treat the next third, skip the rest.
WORST_FRACTION_FULL = 0.25
NEXT_FRACTION_MODERATE = 0.35


def dose_rate_for(health: float) -> float:
    if health < STRESSED_CUTOFF:
        return FULL_RATE_L_PER_HA
    if health < HEALTHY_CUTOFF:
        return MODERATE_RATE_L_PER_HA
    return 0.0


def build_spray_plan(cells: List[Dict], mode: str = "absolute") -> Dict:
    """Assign a per-cell dose and compute totals + savings vs uniform spraying.

    mode="absolute"   -- health is a calibrated 0-1 index; apply fixed
                         agronomic thresholds.
    mode="percentile" -- health is only a RELATIVE proxy (RGB greenness),
                         so rank cells within the field and treat by need
                         ranking. Savings then follow from the dosing
                         POLICY, not from a discovered agronomic fact --
                         validating yield impact needs field trials.
    """
    if mode == "percentile":
        ranked = sorted(cells, key=lambda c: c["health"])
        n = len(ranked)
        n_full = int(round(n * WORST_FRACTION_FULL))
        n_moderate = int(round(n * NEXT_FRACTION_MODERATE))
        for i, cell in enumerate(ranked):
            if i < n_full:
                cell["rate_l_ha"] = FULL_RATE_L_PER_HA
            elif i < n_full + n_moderate:
                cell["rate_l_ha"] = MODERATE_RATE_L_PER_HA
            else:
                cell["rate_l_ha"] = 0.0
    else:
        for cell in cells:
            cell["rate_l_ha"] = dose_rate_for(cell["health"])

    for cell in cells:
        cell_ha = (cell["cell_m"] ** 2) / 10_000.0
        cell["dose_l"] = round(cell["rate_l_ha"] * cell_ha, 3)

    variable_total = sum(c["dose_l"] for c in cells)
    uniform_total = sum(
        FULL_RATE_L_PER_HA * (c["cell_m"] ** 2) / 10_000.0 for c in cells
    )
    treated = sum(1 for c in cells if c["dose_l"] > 0)
    return {
        "cells_total": len(cells),
        "cells_treated": treated,
        "variable_rate_litres": round(variable_total, 1),
        "uniform_litres": round(uniform_total, 1),
        "savings_pct": round(100 * (1 - variable_total / uniform_total), 1)
        if uniform_total
        else 0.0,
    }


def plan_coverage_path(cells: List[Dict]) -> Dict:
    """Serpentine (boustrophedon) path over the field grid.

    The drone flies every in-field row back-and-forth; the sprayer toggles
    on only over cells whose plan carries a non-zero dose.
    """
    rows: Dict[int, List[Dict]] = {}
    for cell in cells:
        rows.setdefault(cell["row"], []).append(cell)

    waypoints = []
    for i, row_idx in enumerate(sorted(rows)):
        row_cells = sorted(rows[row_idx], key=lambda c: c["col"], reverse=(i % 2 == 1))
        for cell in row_cells:
            waypoints.append({
                "xy": cell["center_xy"],
                "gps": cell["center_gps"],
                "spray_on": cell["dose_l"] > 0,
            })

    length_m = 0.0
    for a, b in zip(waypoints, waypoints[1:]):
        (x1, y1), (x2, y2) = a["xy"], b["xy"]
        length_m += math_hypot(x2 - x1, y2 - y1)

    return {
        "waypoints": waypoints,
        "path_km": round(length_m / 1000.0, 2),
        "est_flight_min": round(length_m / CRUISE_SPEED_MPS / 60.0, 1),
    }


def math_hypot(dx: float, dy: float) -> float:
    return (dx * dx + dy * dy) ** 0.5
