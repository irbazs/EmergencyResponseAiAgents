# Emergency Response Coordination with AI Agents

A multi-agent AI system that coordinates ambulances, hospitals, and medical staff during a large emergency in Boston. Four AI agents built with the OpenAI Agents SDK talk to each other through structured messages and negotiate when their goals conflict. To check that this actually helps, the same emergency is also run with a simple baseline that never negotiates, and the results are compared.

**Model:** gpt-5-mini · **Main seed:** 20 · **All data is synthetic** (hospital names and locations are real, everything else is made up)

## How it works

The simulation runs one minute at a time over 90 minutes, with 12 incidents, 3 hospitals, 5 ambulances, and 4 response teams. A Python engine keeps the true state of the world. The agents can only act through tools, and the engine checks every action before it happens. Everything is written to an event log.

The four agents:

- **Incident Assessment** reads each incident and sorts victims with START triage (red, yellow, green).
- **Dispatch** decides which ambulance and response team go to each incident.
- **Hospital Coordination** picks hospitals for patients and asks for doctors or nurses to be moved between hospitals.
- **Resource Allocation** acts as the referee when agents disagree, and approves or rejects staff moves.

Agents send messages with a sender, recipient, incident, proposed action, and a type: PROPOSE, ACCEPT, REJECT, COUNTER, or ESCALATE.

The **baseline** never negotiates. It always sends the nearest free ambulance, serves incidents first come first served, and takes patients to the nearest hospital.

## Results

**What was run:** On the main emergency (seed 20), I ran the baseline and three versions of the agents, improving the system after each run. Then I tested the final version (V3) against the baseline on three new emergencies (seeds 21, 22, and 23) to check that the results hold up.

### Main emergency (seed 20)

| Version | Avg response time | Critical patients in time | ER overflow |
|---|---|---|---|
| Baseline (no negotiation) | 20.3 min | 16 / 24 | 0 |
| V1: first agent run | 11.8 min | 21 / 24 | 7 |
| V2: shift planning | 15.1 min | 21 / 24 | 7 |
| V3: staff sharing (final) | 14.0 min | 23 / 24 | 7 |

V1 was much faster, but 7 patients ended up in ER overflow because the hospital agent could not see that staff shifts change at minute 60. V2 gave the agent shift information, and V3 added staff sharing between hospitals, which got 23 of 24 critical patients to a hospital in time. ER overflow stayed at 7, because after minute 60 all three hospitals were out of room for critical patients. This is the main weakness left to work on.

### Four different emergencies (seeds 20–23)

| | Baseline | AI agents (V3) |
|---|---|---|
| Critical patients in time | 54 / 73 (74%) | 67 / 73 (92%) |
| Critical patients never served | 18 | 3 |
| Avg response time | 17.9 min | 15.2 min |
| Patients turned away from a full hospital | 25 | 16 |
| ER overflow | 2 | 13 |

The agents got more critical patients to a hospital in time in three of the four emergencies. In the easiest one (seed 22, only 11 critical patients), they were worse than the baseline: one fewer critical patient in time and a slower response. The agents also caused more ER overflow than the baseline, so they still need better planning for hospital capacity.

## Dashboard

An interactive Streamlit and Plotly dashboard replays the emergency minute by minute: the incident map, hospital beds and staff, ambulances and teams, the agents' messages and negotiations, and the final results. It reads `results.json`, so it does not call the AI again.

## How to run

**Notebook:** open `EmergencyResponse.ipynb` in Google Colab and run the cells in order. When asked, paste your OpenAI API key into the hidden box. The key is never saved in the notebook.

**Dashboard:** put `app.py` and `results.json` in the same folder, then run:

```
pip install -r requirements.txt
streamlit run app.py
```

## Files

- `EmergencyResponse.ipynb`: the full project (data, engine, baseline, agents, results)
- `app.py`: the Streamlit dashboard
- `results.json`: saved results from all runs, used by the dashboard
- `requirements.txt`: Python packages

## Assumptions

- Ambulances drive at 40 km/h on straight-line distance, with a random traffic factor of 1.0 to 1.5.
- Red patients should reach a hospital within 60 minutes, yellow within 120. Green patients are treated at the scene.
- An ambulance carries up to 2 patients from the same incident.
- Each doctor can handle 2 critical patients at once, and each nurse can handle 3 patients.
- Staff shifts end at minute 60 or 90. A doctor or nurse can be moved to another hospital once, only if their shift has more than 30 minutes left.
- Hospital specialties are simplified for the simulation. In real life, all three hospitals are major trauma centers.

The full list of assumptions is at the top of the notebook.
