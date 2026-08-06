"""Real-imagery spray missions for two actual farmer plots (3 acres each).

Run: python farm_demo.py

For each plot: calibrates scale from the recorded area, grids the field,
samples crop health from the image's own pixels (ExG greenness), builds a
variable-rate spray plan + serpentine path, and renders the plan overlaid
on the real satellite image (spray_map_farmer1.png / spray_map_farmer2.png).
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

from drone_fleet_coordinator.spraying.imagery import load_farmer_fields
from drone_fleet_coordinator.spraying.planner import build_spray_plan, plan_coverage_path

ZONE_COLOURS = {0.0: "#7fbf7f", 50.0: "#f2c14e", 100.0: "#d1495b"}


def render(field, cells, spray, path, out_path):
    fig, ax = plt.subplots(figsize=(9, 8))
    w_m = field.img_w * field.m_per_px
    h_m = field.img_h * field.m_per_px
    ax.imshow(field.pixels.astype("uint8"), extent=[0, w_m, 0, h_m])

    for cell in cells:
        x, y = cell["center_xy"]
        s = cell["cell_m"]
        ax.add_patch(
            plt.Rectangle(
                (x - s / 2, y - s / 2), s, s,
                facecolor=ZONE_COLOURS[cell["rate_l_ha"]],
                edgecolor="white", linewidth=0.3, alpha=0.45,
            )
        )

    bx = [p[0] for p in field.boundary_xy] + [field.boundary_xy[0][0]]
    by = [p[1] for p in field.boundary_xy] + [field.boundary_xy[0][1]]
    ax.plot(bx, by, color="#08a4bd", linewidth=2)

    wx = [w["xy"][0] for w in path["waypoints"]]
    wy = [w["xy"][1] for w in path["waypoints"]]
    ax.plot(wx, wy, color="#ffffff", linewidth=1, alpha=0.9)
    sx = [w["xy"][0] for w in path["waypoints"] if w["spray_on"]]
    sy = [w["xy"][1] for w in path["waypoints"] if w["spray_on"]]
    ax.scatter(sx, sy, s=6, color="#1d3557", zorder=5)

    # Frame the plot, not the whole satellite tile: the imagery extends far
    # past the field, and an unzoomed view renders the zones unreadably small.
    fx = [p[0] for p in field.boundary_xy]
    fy = [p[1] for p in field.boundary_xy]
    pad = 0.18 * max(max(fx) - min(fx), max(fy) - min(fy))
    ax.set_xlim(min(fx) - pad, max(fx) + pad)
    ax.set_ylim(min(fy) - pad, max(fy) + pad)
    ax.set_aspect("equal")

    area = field.area_report()
    ax.set_title(
        f"{field.name} — {area['acres']} acres ({area['acre_guntha']}, calibrated to record)\n"
        f"variable-rate {spray['variable_rate_litres']} L vs uniform {spray['uniform_litres']} L "
        f"→ {spray['savings_pct']}% saved"
    )
    ax.legend(
        handles=[
            mpatches.Patch(color=ZONE_COLOURS[0.0], label="healthy — no spray"),
            mpatches.Patch(color=ZONE_COLOURS[50.0], label="moderate — 50 L/ha"),
            mpatches.Patch(color=ZONE_COLOURS[100.0], label="stressed — 100 L/ha"),
            Line2D([0], [0], color="white", label="flight path"),
        ],
        loc="upper right", fontsize=8,
    )
    ax.set_xlabel("metres (east)")
    ax.set_ylabel("metres (north)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def main():
    for i, field in enumerate(load_farmer_fields(), start=1):
        cells = field.grid(cell_m=10.0)
        field.sample_health(cells)
        # Greenness is a relative proxy, so zone by need-ranking within the
        # plot rather than by absolute thresholds.
        spray = build_spray_plan(cells, mode="percentile")
        path = plan_coverage_path(cells)

        healthy = sum(1 for c in cells if c["rate_l_ha"] == 0)
        moderate = sum(1 for c in cells if c["rate_l_ha"] == 50)
        stressed = sum(1 for c in cells if c["rate_l_ha"] == 100)
        area = field.area_report()

        print("=" * 66)
        print(f"Plot        : {field.name}")
        print(f"Scale       : {field.m_per_px:.2f} m/pixel (calibrated to recorded area)")
        print(
            f"Area        : {area['m2']:,} m2 = {area['hectares']} ha = "
            f"{area['acres']} acres ({area['acre_guntha']})"
        )
        print(f"Grid        : {spray['cells_total']} cells @ 10 m")
        print(
            f"Greenness   : ExG spread {field.exg_spread:.1f} — "
            + ("UNIFORM, zones are noise; use a flat rate" if field.is_uniform
               else "real variation, zoning is meaningful")
        )
        print(f"Zones       : {healthy} healthy / {moderate} moderate / {stressed} stressed")
        print(
            f"Spray plan  : {spray['variable_rate_litres']} L variable-rate vs "
            f"{spray['uniform_litres']} L uniform -> {spray['savings_pct']}% saved"
        )
        print(f"Flight      : {path['path_km']} km serpentine, ~{path['est_flight_min']} min at 8 m/s")
        out = render(field, cells, spray, path, f"spray_map_farmer{i}.png")
        print(f"Map saved   : {out}")


if __name__ == "__main__":
    main()
