"""Tests for image-based fields: calibration accuracy and real-pixel health."""
from drone_fleet_coordinator.spraying.imagery import load_farmer_fields, M2_PER_ACRE
from drone_fleet_coordinator.spraying.planner import build_spray_plan


def test_calibrated_area_matches_record():
    for field in load_farmer_fields():
        assert abs(field.area_m2() - 3 * M2_PER_ACRE) / (3 * M2_PER_ACRE) < 0.001


def test_health_sampled_from_pixels_within_bounds():
    for field in load_farmer_fields():
        cells = field.grid(cell_m=10.0)
        assert len(cells) >= 20  # a 3-acre plot should yield a real grid
        field.sample_health(cells)
        healths = [c["health"] for c in cells]
        assert all(0.0 <= h <= 1.0 for h in healths)
        assert max(healths) > min(healths)  # real variation, not a constant


def test_zoning_is_relative_to_each_plot():
    """Every plot must yield real zone variation, whatever surrounds it.

    Regression test: normalising greenness against the whole image made a
    plot ringed by dense vegetation read as uniformly stressed (0% savings).
    """
    for field in load_farmer_fields():
        cells = field.grid(cell_m=10.0)
        field.sample_health(cells)
        build_spray_plan(cells, mode="percentile")
        rates = {c["rate_l_ha"] for c in cells}
        assert len(rates) > 1, f"{field.name} collapsed into a single zone"


def test_spray_plan_valid_for_both_farms():
    for field in load_farmer_fields():
        cells = field.grid(cell_m=10.0)
        field.sample_health(cells)
        spray = build_spray_plan(cells, mode="percentile")
        assert 0 <= spray["savings_pct"] < 100
        assert spray["variable_rate_litres"] <= spray["uniform_litres"]
