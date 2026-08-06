# Autonomous Drone Fleet Coordinator

A working prototype of a multi-agent system for autonomous drone fleet
mission coordination, built with LangGraph.

## Web console

```bash
pip install -r requirements-web.txt
python webapp.py          # http://localhost:8080
```

Two views. **Fleet missions** runs any of four scenarios through the real
agent graph and shows the resulting trace — including which ones escalate
to human review and why. **Precision spray** renders the variable-rate
plan for both mapped farm plots.

Nothing is pre-baked: every number and every map is computed per request
by the same code paths `demo.py` and `farm_demo.py` use.

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Confidence threshold, planner mode, available scenarios |
| `GET` | `/scenarios` | Scenario list with telemetry |
| `POST` | `/mission/<id>` | Run a scenario, return plan + confidence + agent trace |
| `GET` | `/farms` | Area, zones, spray plan and flight path per plot |
| `GET` | `/farms/<id>/map.png` | Spray plan rendered over the satellite imagery |

Deploy with `fly deploy` (`Dockerfile` and `fly.toml` included).

## What's real here

- **Real multi-agent orchestration**: perception, planning, and execution
  are separate LangGraph nodes sharing state through the graph, not just
  sequential function calls. See `drone_fleet_coordinator/graph.py`.
- **Real human-in-the-loop routing**: the planning agent outputs a
  confidence score; anything below 0.6 is routed to a `human_review` node
  instead of auto-executing. See the conditional edge in `graph.py` and
  `tests/test_graph.py::test_low_battery_triggers_human_review`.
- **Real RAG retrieval**: TF-IDF + cosine similarity over a seeded set of
  site SOPs (`vectorstore.py`) -- genuinely returns relevant documents for
  a query, it's just a local index rather than a live Pinecone one.
- **Real LLM planning**: set `GROQ_API_KEY` (Llama 3.3 70B via Groq's
  OpenAI-compatible endpoint) or `OPENAI_API_KEY` (gpt-4o-mini) and the
  planning agent reasons over telemetry + retrieved SOPs; `/health` reports
  which provider is live.
  Without a key, it falls back to a deterministic heuristic planner so the
  whole thing still runs fully offline.
- **Tests that check the interesting behavior**, not just imports -- the
  human-in-the-loop routing and retrieval relevance are both covered.

## What's intentionally simplified, and why

- **Vector store is local (TF-IDF), not live Pinecone.** Swapping it is a
  ~20-line change in `vectorstore.py` -- the `query()` signature the rest
  of the system depends on doesn't change. Kept local so this repo runs
  with zero API keys and zero external services.
- **Drone control is simulated (`drone_api.py`).** There's no physical
  drone or fleet-management connection here -- `execute_mission()` returns
  a simulated acknowledgement. The interface matches what a real
  authenticated fleet-control client would expose.
- **Not deployed to AWS Lambda.** `lambda_handler.py` is the intended
  production entrypoint and calls the same `run_mission()` graph the demo
  uses, but it isn't currently live on AWS -- running it requires
  packaging and IAM setup that wasn't the focus of this prototype.

## Run it

```bash
pip install -r requirements.txt
cp .env.example .env   # optional -- add GROQ_API_KEY or OPENAI_API_KEY for LLM planning
python demo.py
```

Runs three scenarios (routine patrol, low-battery, thermal-anomaly-near-
restricted-zone) through the graph and prints the full agent trace,
including which ones get escalated to human review and why.

Run the tests with `pytest`.

## Architecture

```
telemetry -> [Perception] -> [Planning] -> [Safety envelope] -- >= 0.6? --+
                                                  |                        |
                                                 no                       yes
                                                  |                        |
                                                  v                        v
                                           [Human Review] --------> [Execution]
```

## Why the safety envelope exists

Wiring in a real LLM planner (Groq / Llama 3.3 70B) exposed a hole in the
original design. The model returned well-formed, confident JSON for missions
that are plainly unsafe:

| Scenario | LLM confidence | Escalated? |
|---|---|---|
| Routine patrol | 0.90 | no — correct |
| **Battery at 14%** | **0.80** | **no — wrong** |
| **Anomaly near restricted zone** | **0.70** | **no — wrong** |

Both sat above the 0.6 threshold, so the human-in-the-loop path never fired.
The failure is not that the model was uncertain — it is that it was
*confidently wrong in well-formed JSON*, which no schema check catches.

So model confidence can't be what gates autonomy. `SAFETY_RULES` in
`graph.py` evaluate telemetry deterministically, outside the planner, and can
only ever clamp confidence **downward**:

| Rule | Trigger | Ceiling |
|---|---|---|
| `battery_critical` | battery < 20% | 0.30 |
| `restricted_zone` | within restricted-zone margin | 0.35 |
| `anomaly_detected` | anomaly present | 0.40 |

Most restrictive rule wins. State carries both the raw planner confidence and
the rules that fired, so a trace shows where the decision was actually made:

```
perception -> planning -> safety -> planning -> human_review -> execution
```

Unparseable LLM output fails to 0.0 confidence — toward a human, never toward
execution. `tests/test_safety.py` asserts that unsafe telemetry escalates even
when the planner claims 1.0 certainty.

State (telemetry, retrieved SOP context, plan, confidence) is shared
across every node via LangGraph's state channel -- that's the "shared
memory" the agents coordinate through.

## Precision spray mission — farm mapping (`spray_demo.py`)

A second, fully-offline mission type on the same platform: map a farm
boundary, compute its acreage, zone it by crop health, and generate a
variable-rate fertilizer spray plan with a serpentine flight path.

```bash
python spray_demo.py
```

Prints the mission report and writes `spray_map.png` — the field grid
coloured by spray dose, with boundary and flight path.

**What's real:** area from the GPS boundary polygon (shoelace formula
over a local projection — sub-0.1% error at field scale; reported in
m² / hectares / acres / acre-guntha, the units a Maharashtra 7/12 land
record uses); grid decomposition with point-in-polygon tests;
variable-rate dosing with computed chemical savings vs uniform spraying;
serpentine coverage path with distance and flight-time estimates. The
coordinator's planning agent dispatches this as a `precision_spray`
mission type through the same LangGraph graph — `demo.py` scenario 4.

**What's simplified:** the per-cell crop-health index is a deterministic
synthetic NDVI stand-in (a real pipeline would sample NDVI/NDRE from
multispectral imagery per cell — the planner interface doesn't change);
no spray-hardware control; the path is grid-serpentine, not
headland-optimized. Measuring area needs no land document — geometry
does it once you have the GPS boundary; a 7/12 extract is the legal
record you'd cross-check against, not a measurement input.

## Real farmer plots from satellite imagery (`farm_demo.py`)

Two actual 3-acre plots (ISRO Bhuvan and satellite imagery), traced,
zoned, and planned:

```bash
python farm_demo.py
```

Writes `spray_map_farmer1.png` / `spray_map_farmer2.png` — the spray plan
and flight path overlaid on the real imagery.

| Plot | Area | Zones (healthy/moderate/stressed) | Plan |
|---|---|---|---|
| farmer-1-kolhapur-bhuvan | 3.0 acres | 51 / 45 / 32 | 54.5 L vs 128.0 L uniform → 57.4% saved |
| farmer-2-riverside-sugarcane | 3.0 acres | 49 / 43 / 30 | 51.5 L vs 122.0 L uniform → 57.8% saved |

Boundaries are traced by hand against the plot outline already measured in
the source imagery, so shape fidelity is limited by that tracing — see the
scale note below for why the *area* is unaffected.

**Scale calibration.** The images carry no georeference, so metres-per-pixel
is recovered from the plot's *recorded* area (the 7/12 figure):
`mpp = sqrt(area_m2 / polygon_pixel_area)`. One consequence worth being
explicit about: tracing imprecision then cannot change the reported area —
it is pinned to the record — it only affects shape fidelity. A
georeferenced export or a drone survey makes the measurement independent
of the record instead.

**Zoning is relative, and the savings figure is a policy choice.** Crop
health here is Excess Green (`ExG = 2G − R − B`) from the visible bands —
a proxy for vigour, not calibrated NDVI. It is normalised against *the
plot's own pixels*, not the whole frame: normalising against the frame
made a plot ringed by dense vegetation read as uniformly stressed (a
regression now covered by `test_zoning_is_relative_to_each_plot`). Because
the index is relative, cells are dosed by **need ranking** within the field
— fully treat the worst 25%, half-treat the next 35%, skip the rest — so
the ~58% saving follows from that dosing policy rather than from a
discovered agronomic fact. Whether it holds yield needs field trials.
Each field also reports `exg_spread` / `is_uniform`, because relative
zoning would otherwise manufacture zones out of noise on a genuinely
uniform plot.

## Roadmap to production

- Swap `vectorstore.py` for a real Pinecone index over embedded site maps
  and SOP documents.
- Swap `drone_api.py` for an authenticated client against a real fleet
  control API.
- Package `lambda_handler.py` for AWS Lambda, add batching for
  GPU-optimized inference under real mission load.
- Add persistent mission-history memory (currently in-process only) so
  agents can reason over past missions at a site, not just the current one.
