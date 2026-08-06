"""Web console for the drone fleet coordinator.

Serves a dashboard that runs real missions through the LangGraph agent
graph and renders precision-spray plans for the mapped farm plots. Every
number shown is computed live by the same code paths `demo.py` and
`farm_demo.py` use -- nothing here is pre-baked.
"""
import io
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from flask import Flask, jsonify, request, send_from_directory, send_file

from drone_fleet_coordinator import langsmith_integration
from drone_fleet_coordinator.graph import run_mission, CONFIDENCE_THRESHOLD
from drone_fleet_coordinator.spraying.imagery import load_farmer_fields
from drone_fleet_coordinator.spraying.planner import build_spray_plan, plan_coverage_path

BASE_DIR = Path(__file__).parent
app = Flask(__name__, static_folder="static")

SCENARIOS = {
    "routine": {
        "name": "Routine solar farm patrol",
        "telemetry": {"location": "solar-farm-north-block-4", "battery_pct": 85,
                      "anomaly_detected": False, "near_restricted_zone": False},
    },
    "low_battery": {
        "name": "Low battery mid-mission",
        "telemetry": {"location": "solar-farm-south-block-1", "battery_pct": 14,
                      "anomaly_detected": False, "near_restricted_zone": False},
    },
    "anomaly": {
        "name": "Thermal anomaly near restricted zone",
        "telemetry": {"location": "substation-perimeter-east", "battery_pct": 62,
                      "anomaly_detected": True, "near_restricted_zone": True},
    },
    "spray": {
        "name": "Precision spray over mapped farm",
        "telemetry": {"mission_type": "precision_spray", "location": "demo-farm-pune-satara-road",
                      "battery_pct": 96, "anomaly_detected": False, "near_restricted_zone": False},
    },
}

ZONE_COLOURS = {0.0: "#7fbf7f", 50.0: "#f2c14e", 100.0: "#d1495b"}
_field_cache = {}


def _farms():
    """Load and plan both farmer plots once, then reuse."""
    if not _field_cache:
        for i, field in enumerate(load_farmer_fields(), start=1):
            cells = field.grid(cell_m=10.0)
            field.sample_health(cells)
            spray = build_spray_plan(cells, mode="percentile")
            path = plan_coverage_path(cells)
            _field_cache[f"farmer{i}"] = {
                "field": field, "cells": cells, "spray": spray, "path": path,
            }
    return _field_cache


@app.route("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.route("/health")
def health():
    from drone_fleet_coordinator.graph import _planning
    return jsonify({
        "status": "ok",
        "system": "drone-fleet-coordinator",
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "llm_planner": _planning.provider != "heuristic",
        "planner_provider": _planning.provider,
        "planner_model": _planning.model,
        "scenarios": list(SCENARIOS),
        "farms": list(_farms()),
    })


@app.route("/scenarios")
def scenarios():
    return jsonify({
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "scenarios": [{"id": k, "name": v["name"], "telemetry": v["telemetry"]}
                      for k, v in SCENARIOS.items()],
    })


@app.route("/mission/<scenario_id>", methods=["POST"])
def mission(scenario_id):
    """Run a scenario through the real LangGraph and return its agent trace."""
    scenario = SCENARIOS.get(scenario_id)
    if scenario is None:
        return jsonify({"error": f"unknown scenario '{scenario_id}'"}), 404

    before = len(langsmith_integration.get_event_log())
    state = run_mission(dict(scenario["telemetry"]))
    trace = langsmith_integration.get_event_log()[before:]

    return jsonify({
        "scenario": scenario["name"],
        "telemetry": scenario["telemetry"],
        "confidence": state.get("confidence"),
        "requires_human_review": state.get("requires_human_review"),
        "human_decision": state.get("human_decision"),
        "plan": state.get("plan"),
        "context": [{"id": c["id"], "score": round(c["score"], 3)}
                    for c in state.get("context", [])],
        "result": state.get("result"),
        "trace": [{"agent": e["agent"], "event": e["event"]} for e in trace],
    })


@app.route("/farms")
def farms():
    out = []
    for key, f in _farms().items():
        cells, spray = f["cells"], f["spray"]
        out.append({
            "id": key,
            "name": f["field"].name,
            "area": f["field"].area_report(),
            "m_per_px": round(f["field"].m_per_px, 3),
            "exg_spread": round(f["field"].exg_spread, 1),
            "is_uniform": f["field"].is_uniform,
            "zones": {
                "healthy": sum(1 for c in cells if c["rate_l_ha"] == 0),
                "moderate": sum(1 for c in cells if c["rate_l_ha"] == 50),
                "stressed": sum(1 for c in cells if c["rate_l_ha"] == 100),
            },
            "spray": spray,
            "path_km": f["path"]["path_km"],
            "est_flight_min": f["path"]["est_flight_min"],
        })
    return jsonify({"farms": out})


@app.route("/farms/<farm_id>/map.png")
def farm_map(farm_id):
    """Render the spray plan over the real satellite imagery, on demand."""
    f = _farms().get(farm_id)
    if f is None:
        return jsonify({"error": f"unknown farm '{farm_id}'"}), 404

    field, cells, spray, path = f["field"], f["cells"], f["spray"], f["path"]
    fig, ax = plt.subplots(figsize=(9, 8))
    w_m = field.img_w * field.m_per_px
    h_m = field.img_h * field.m_per_px
    ax.imshow(field.pixels.astype("uint8"), extent=[0, w_m, 0, h_m])

    for cell in cells:
        x, y = cell["center_xy"]
        s = cell["cell_m"]
        ax.add_patch(plt.Rectangle((x - s / 2, y - s / 2), s, s,
                                   facecolor=ZONE_COLOURS[cell["rate_l_ha"]],
                                   edgecolor="white", linewidth=0.3, alpha=0.45))

    bx = [p[0] for p in field.boundary_xy] + [field.boundary_xy[0][0]]
    by = [p[1] for p in field.boundary_xy] + [field.boundary_xy[0][1]]
    ax.plot(bx, by, color="#08a4bd", linewidth=2)

    wx = [w["xy"][0] for w in path["waypoints"]]
    wy = [w["xy"][1] for w in path["waypoints"]]
    ax.plot(wx, wy, color="#ffffff", linewidth=1, alpha=0.9)
    sx = [w["xy"][0] for w in path["waypoints"] if w["spray_on"]]
    sy = [w["xy"][1] for w in path["waypoints"] if w["spray_on"]]
    ax.scatter(sx, sy, s=6, color="#1d3557", zorder=5)

    fx = [p[0] for p in field.boundary_xy]
    fy = [p[1] for p in field.boundary_xy]
    pad = 0.18 * max(max(fx) - min(fx), max(fy) - min(fy))
    ax.set_xlim(min(fx) - pad, max(fx) + pad)
    ax.set_ylim(min(fy) - pad, max(fy) + pad)
    ax.set_aspect("equal")

    area = field.area_report()
    ax.set_title(
        f"{field.name} — {area['acres']} acres ({area['acre_guntha']})\n"
        f"variable-rate {spray['variable_rate_litres']} L vs uniform "
        f"{spray['uniform_litres']} L → {spray['savings_pct']}% saved"
    )
    ax.legend(handles=[
        mpatches.Patch(color=ZONE_COLOURS[0.0], label="healthy — no spray"),
        mpatches.Patch(color=ZONE_COLOURS[50.0], label="moderate — 50 L/ha"),
        mpatches.Patch(color=ZONE_COLOURS[100.0], label="stressed — 100 L/ha"),
        Line2D([0], [0], color="white", label="flight path"),
    ], loc="upper right", fontsize=8)
    ax.set_xlabel("metres (east)")
    ax.set_ylabel("metres (north)")
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130)
    plt.close(fig)
    buf.seek(0)
    return send_file(buf, mimetype="image/png")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 8080)))
