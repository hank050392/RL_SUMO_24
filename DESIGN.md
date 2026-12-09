# C04 Traffic Operations Agent

## Problem and requirements

An operator managing post-game demand at Chongde Road and Chongde 19th Road must balance queue spillback on the venue side and pedestrian waiting. The prototype lets the operator choose an operational objective, inspect evidence and feasible alternatives, approve a signal recommendation, and see what the simulator observes after execution. It runs against a local SUMO model.

Operator inputs are three structured tasks: balanced service, venue-side dispersal, and pedestrian waiting reduction. Switching tasks while paused re-plans at the same simulation time. The operator can approve, skip, or switch to manual mode. Automatic demo mode repeatedly approves recommendations in the simulator.

## System architecture

```mermaid
flowchart TD
  A["① Event traffic operator"] --> B["② Scenario and task input"]
  B --> C["③ Task planner"]
  C --> D["④ SUMO observations"]
  D --> E["⑤ Queue analysis and RL votes"]
  E --> F["⑥ Signal constraints"]
  F --> G["⑦ Ranked recommendation"]
  G --> H["⑧ Operator console and feedback"]
  H -->|"Approved simulated action"| D
```

| Module | Responsibility | Implementation |
|---|---|---|
| ① Use case | Support the operator at a single event-area junction | `README.md`, `web/index.html` |
| ② Input | Select a demand scenario and one of three task objectives | `Console.start`, `Console.mode`, `GOALS` |
| ③ Planner | Compare all three phase targets using current evidence, the task, and RL policy votes | `TrafficAgent.plan` |
| ④ Acquisition | Generate repeatable demand from scenario inputs and read the live simulated queue and signal state | `simulation.demand`, `Junction`, `TrafficAgent.observe` |
| ⑤ Analytics | Compute phase pressures and obtain DQN and PPO preferences from the shared observation vector | `Junction.pressures`, `DQN.choose`, `PPO.choose` |
| ⑥ Domain knowledge | Filter feasible phases and enforce transition and clearance rules | `Junction.allowed`, `Junction._command`, `Junction._advance_phase` |
| ⑦ Recommendation | Publish the selected phase, the component scores, supporting observations, and qualitative trade-off | `TrafficAgent.plan`, `Console.advice` |
| ⑧ Interaction | Confirm or decline, monitor the next observation, export the trace, and view paired results | `Console.step`, `web/ui.js`, `evaluate_agent.py` |

## Data and domain knowledge

- `data/c04_turns.csv` transcribes the 2019-07-13 morning and evening turning counts, in PCU/h, from the municipal traffic impact assessment, Figure 2.4-3. Demand is generated from those rates. Release demand adds an assumed venue-side peak and simulated pedestrian arrival patterns. See the source links in [README.md](README.md).
- During execution, the planner reads SUMO observations at each decision step. Evidence includes the west queue, pedestrian queue and oldest observed pedestrian waiting time. DQN and PPO use the 25-element normalized observation in `Junction.observation`.
- The simulation checks minimum and maximum green, yellow and all-red transitions, and occupation of the junction interior and crossings. A pedestrian wait of 100 seconds triggers a mandatory pedestrian target after minimum green, when the traffic phase is eligible to switch. Timing constants and task weights are prototype settings. They do not represent the official C04 timing plan.
- A phase target is a request to the simulator. A switch can remain in yellow or all-red beyond one five-second decision step. The console shows the actual phase and transition status after each action.

## Scoring and models

For a feasible target, the final score adds queue pressure, a 6-point bonus for maintaining the current phase, a task bonus, and 2 points per supporting model. Queue pressure uses per-direction stopped and oldest-wait data, penalizes receiving lane occupation for vehicle phases, and considers pedestrian count and oldest wait for the pedestrian phase. Two learned models each contribute one preference over the legal choices. Their outputs have different units, so the combined score uses votes.

Imported MP4 and CSV demand uses the same road network with shorter, 30-metre entry approaches and two vehicle phases. In these replays the Agent uses vehicle pressure, moving inbound vehicles and task weights. It adds a 4-point hold bonus only when the current approach still contains vehicles. The learned models were fitted to the original C04 scenarios and do not vote on the imported replays. The console benchmarks both controllers on identical arrivals and reports junction-exit time and average stopped time.

| Task | East–west bonus per queued west-side vehicle | Pedestrian bonus per second of oldest wait |
|---|---:|---:|
| Balanced | 0.9 | 0.25 |
| Venue-side dispersal | 4.0 | 0.18 |
| Pedestrian waiting reduction | 0.2 | 1.8 |

These weights are explicit design choices. The score expresses the priority of an action at the current decision point. The displayed trade-off describes which road users receive service and which must wait. During a forced phase or transition the planner follows the required target. After simulation advances, the next recommendation uses the updated observation. The before-and-after panel reports observations over that interval. Other arrivals and departures can also affect the change.

## Decision flow

```mermaid
flowchart TD
  Start["Choose scenario and task"] --> Read["Read current simulation state"]
  Read --> Legal{"Multiple phases allowed?"}
  Legal -->|Yes| Rank["Score feasible phases"]
  Legal -->|No| Wait["Show required phase or transition"]
  Rank --> Show["Show evidence and trade-off"]
  Wait --> Show
  Show --> Confirm{"Operator response"}
  Confirm -->|Approve or skip| Sim["Advance up to five simulation seconds"]
  Confirm -->|Change task| Read
  Sim --> Review["Record and compare observations"]
  Review --> End{"Simulation finished?"}
  End -->|No| Read
  End -->|Yes| Report["Show clearance and remaining users"]
```

### Algorithm 1. Recommend and review a signal action

```text
01  Receive a scenario and an operator task.
02  Read the latest SUMO observation and available phase targets.
03  Obtain DQN and PPO preferences when multiple targets are feasible.
04  For each feasible target, compute pressure and current-phase bonus.
05  Add the task-specific score and model votes.
06  Select the highest scoring feasible target, preferring the current phase on a tie.
07  Present the observed queues, alternatives, and trade-off.
08  If the task changes, return to line 02 without advancing time.
09  On operator action, verify the session, time, strategy, and current task.
10  Submit the approved or fallback target to the SUMO transition controller.
11  Advance up to five simulation seconds and record the new observation.
12  If the episode continues, return to line 02. Otherwise show the outcome.
```

## Implementation and execution

See [README.md](README.md) for Python 3.12 setup and browser launch. Run `python -m unittest discover -s tests -v` for automated checks and `python evaluate_agent.py` for paired task evaluation. The application loads the packaged DQN and PPO checkpoints and the saved result tables. `results/agent_runs.csv` records per-seed results, and `results/agent_summary.json` supplies the task assessment view.

## Validation and limitations

The Agent runs each task against the same eight simulated release demand seeds 981–988 and uses the existing event rules as the baseline. Evaluation automatically approves the recommended target. Complete clearance requires all modeled vehicles and pedestrians to finish before the end of the 450-second drain period.

| Policy | Avg. west peak queue | Avg. vehicle stop | Avg. pedestrian stop | Complete clearance |
|---|---:|---:|---:|---:|
| Event rules | 52.25 | 125.36 s | 38.72 s | 8/8 |
| Balanced | 56.88 | 125.40 s | 32.76 s | 7/8 |
| Venue-side dispersal | 40.62 | 143.40 s | 40.65 s | 8/8 |
| Pedestrian waiting reduction | 62.75 | 172.10 s | 19.91 s | 1/8 |

All 32 episodes recorded zero clearance-rule violations. At sim time 02:05 in seed 981 while following the venue task, both tasks see a west queue of three and oldest pedestrian wait of 15 seconds. The venue task recommends east–west, and changing to the pedestrian task without advancing the simulation recommends the pedestrian phase.

Results describe one modeled junction and one simulated event-demand profile with eight replications. The experiments do not measure field outcomes or operator usability. The planner uses structured input and deterministic scoring with pretrained policy votes. Calibration against current signal plans, neighboring-junction spillback, task-weight sensitivity, and field trials remain future work.


## Single-camera perception

The optional `--camera` mode reads the public TC00264 MJPEG stream. The original SUMO-only mode is available without additional dependencies. The camera reader keeps the latest decoded frame in memory. An independent worker uses OpenCV DNN and the OpenCV Zoo YOLOX-S model to detect cars, motorcycles, buses, and trucks. The detector uses the full frame plus a magnified crop around the selected polygon. It applies a 0.23 confidence threshold to motorcycles and 0.35 to other vehicle classes, then merges overlapping detections. Out-of-region detections are shown in gray. Box bottom centers define membership in the configured approach polygon. Nearest-bottom-center association tracks detections across frames. A track counts as stopped after at least two seconds within a position tolerance of 10% of its box width or 0.005 of the normalized image dimensions, whichever is larger. A frame gap longer than three seconds resets tracking.

The camera observation contains an estimated queue, source type, sequence, and receipt time. It adds an east–west score contribution equal to the observed queue times the task weight, capped at 20 points. Camera weights are 0.9 for balanced, 2.0 for venue dispersal, and 0.2 for pedestrian priority. SUMO continues to supply simulated queues, pedestrian waits, phase state, and permissible actions. The app keeps a snapshot for the current recommendation, displays the contribution, and logs the estimate and receipt time on execution. Stale observations (older than eight seconds), missing frames, and calibration intervals supply no camera bonus. The browser refreshes the paused recommendation on new observations without advancing simulated time. The application affects the simulated controller only.

The initial polygon follows one visible approach in the tested view. Camera repositioning requires recalibration. Counts may vary with shadows, perspective, occlusion, detector recall, and the speed of the source stream. A zero count is the algorithm's current estimate for the selected region. Validation checks live ingestion and decision wiring separately from counting accuracy. A manual benchmark of stopped vehicles remains to be collected.
