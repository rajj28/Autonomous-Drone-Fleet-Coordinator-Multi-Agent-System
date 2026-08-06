"""Precision-spray mission demo: farm mapping -> health zones -> spray plan.

Run: python spray_demo.py

Fully offline and deterministic -- no API keys, no network. Prints the
mission report and writes spray_map.png (field grid coloured by spray
dose, boundary, and serpentine flight path).
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

from drone_fleet_coordinator.spraying.mission import DEMO_FIELD, build_default_spray_mission

ZONE_COLOURS = {0.0: "#7fbf7f", 50.0: "#f2c14e", 100.0: "#d1495b"}


def render(mission, out_path="spray_map.png"):
    fig, ax = plt.subplots(figsize=(9, 8))

    for cell in mission["cells"]:
        x, y = cell["center_xy"]
        s = cell["cell_m"]
        ax.add_patch(
            plt.Rectangle(
                (x - s / 2, y - s / 2), s, s,
                facecolor=ZONE_COLOURS[cell["rate_l_ha"]],
                edgecolor="white", linewidth=0.4,
            )
        )

    bx = [p[0] for p in DEMO_FIELD.boundary_xy] + [DEMO_FIELD.boundary_xy[0][0]]
    by = [p[1] for p in DEMO_FIELD.boundary_xy] + [DEMO_FIELD.boundary_xy[0][1]]
    ax.plot(bx, by, color="#22333b", linewidth=2)

    wx = [w["xy"][0] for w in mission["waypoints"]]
    wy = [w["xy"][1] for w in mission["waypoints"]]
    ax.plot(wx, wy, color="#3a6ea5", linewidth=1, alpha=0.85)
    sx = [w["xy"][0] for w in mission["waypoints"] if w["spray_on"]]
    sy = [w["xy"][1] for w in mission["waypoints"] if w["spray_on"]]
    ax.scatter(sx, sy, s=7, color="#1d3557", zorder=5)
    ax.scatter([wx[0]], [wy[0]], marker="^", s=90, color="#22333b", zorder=6)

    area = mission["area"]
    spray = mission["spray"]
    ax.set_title(
        f"{mission['field']} — {area['acres']} acres ({area['acre_guntha']})\n"
        f"variable-rate {spray['variable_rate_litres']} L vs uniform "
        f"{spray['uniform_litres']} L → {spray['savings_pct']}% chemical saved"
    )
    ax.legend(
        handles=[
            mpatches.Patch(color=ZONE_COLOURS[0.0], label="healthy — no spray"),
            mpatches.Patch(color=ZONE_COLOURS[50.0], label="moderate — 50 L/ha"),
            mpatches.Patch(color=ZONE_COLOURS[100.0], label="stressed — 100 L/ha"),
            Line2D([0], [0], color="#3a6ea5", label="flight path"),
        ],
        loc="upper right", fontsize=8,
    )
    ax.set_xlabel("metres (east)")
    ax.set_ylabel("metres (north)")
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    return out_path


def main():
    mission = build_default_spray_mission()
    area = mission["area"]
    spray = mission["spray"]
    healthy = sum(1 for c in mission["cells"] if c["rate_l_ha"] == 0)
    moderate = sum(1 for c in mission["cells"] if c["rate_l_ha"] == 50)
    stressed = sum(1 for c in mission["cells"] if c["rate_l_ha"] == 100)

    print(f"Field       : {mission['field']}")
    print(
        f"Mapped area : {area['m2']:,} m2 = {area['hectares']} ha = "
        f"{area['acres']} acres ({area['acre_guntha']})"
    )
    print(f"Grid        : {spray['cells_total']} cells @ {mission['cells'][0]['cell_m']:.0f} m")
    print(f"Zones       : {healthy} healthy / {moderate} moderate / {stressed} stressed")
    print(
        f"Spray plan  : {spray['variable_rate_litres']} L variable-rate vs "
        f"{spray['uniform_litres']} L uniform -> {spray['savings_pct']}% saved"
    )
    print(f"Flight      : {mission['path_km']} km serpentine, ~{mission['est_flight_min']} min at 8 m/s")
    out = render(mission)
    print(f"Map saved   : {out}")


if __name__ == "__main__":
    main()
