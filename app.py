import json
import streamlit.components.v1 as components
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Emergency Response Dashboard", page_icon="🚑", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 1.2rem;}
.banner {background: linear-gradient(90deg, #b3122e 0%, #1f4e9c 100%); color: white;
         padding: 18px 24px; border-radius: 14px; margin-bottom: 14px;}
.banner h1 {color: white; font-size: 1.9rem; margin: 0;}
.banner p {color: #f1f1f1; margin: 4px 0 0 0; font-size: 0.95rem;}
[data-testid="stMetric"] {background: rgba(31, 78, 156, 0.06); border: 1px solid rgba(31, 78, 156, 0.18);
         border-radius: 12px; padding: 12px 16px;}
[data-testid="stMetricLabel"] p {font-weight: 600;}
.msg {border-left: 4px solid #1f4e9c; background: rgba(127, 127, 127, 0.07); border-radius: 8px;
      padding: 8px 12px; margin-bottom: 8px;}
.tag {display: inline-block; padding: 1px 8px; border-radius: 10px; color: white; font-size: 0.75rem;
      font-weight: 700; margin-right: 6px;}
</style>
""", unsafe_allow_html=True)

TAG_COLORS = {"PRIORITY": "#6c757d", "PROPOSE": "#1f4e9c", "ACCEPT": "#2ca02c", "REJECT": "#d62728",
              "COUNTER": "#f28e00", "ESCALATE": "#9c27b0", "DECISION": "#00897b", "FALLBACK": "#555555"}

TREATMENT_MIN = {"red": 45, "yellow": 30}
COLORS = {"red": "#d62728", "yellow": "#f2b200", "green": "#2ca02c", "done": "#9e9e9e"}
ESRI = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}"


# ---------- loading ----------
@st.cache_data
def load_results(path="results.json"):
    with open(path) as f:
        return json.load(f)

def show_chart(fig):
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:
        st.plotly_chart(fig, use_container_width=True)

def show_table(df, column_config=None):
    try:
        st.dataframe(df, hide_index=True, width="stretch", column_config=column_config)
    except TypeError:
        st.dataframe(df, hide_index=True, use_container_width=True, column_config=column_config)


# ---------- rebuilding the state at any minute from the event log ----------
def victim_triage(sc, vid):
    inc_id, v = vid.rsplit("-V", 1)
    inc = next(i for i in sc["incidents"] if i["id"] == inc_id)
    return inc["victims"][int(v) - 1]

def lerp(a, b, f):
    f = max(0.0, min(1.0, f))
    return a + (b - a) * f

def state_at(sc, log, t):
    incidents = {i["id"]: i for i in sc["incidents"]}
    hospitals = {h["id"]: h for h in sc["hospitals"]}
    ev = [e for e in log if e["min"] <= t]

    # victims
    reported = {e["incident"] for e in ev if e["event"] == "incident_reported"}
    picked_up, admitted, treated_inc = set(), {}, set()
    for e in ev:
        if e["event"] == "ambulance_dispatched":
            picked_up.update(e["victims"])
        elif e["event"] in ("patient_admitted", "er_overflow"):
            admitted[e["victim"]] = (e["hospital"], e["min"])
        elif e["event"] == "team_on_scene":
            treated_inc.add(e["incident"])

    inc_rows = []
    for iid in sorted(reported):
        inc = incidents[iid]
        waiting = []
        for k, color in enumerate(inc["victims"]):
            vid = f"{iid}-V{k+1}"
            if color == "green":
                if iid not in treated_inc:
                    waiting.append(color)
            elif vid not in picked_up:
                waiting.append(color)
        worst = "red" if "red" in waiting else "yellow" if "yellow" in waiting else "green" if waiting else "done"
        inc_rows.append({"id": iid, "type": inc["type"], "neighborhood": inc["neighborhood"],
                         "lat": inc["lat"], "lon": inc["lon"], "waiting": len(waiting),
                         "waiting_red": waiting.count("red"), "status": worst})

    # ambulances: where they are and what they're doing
    amb = {a["id"]: {"id": a["id"], "lat": a["lat"], "lon": a["lon"], "status": "free", "target": None}
           for a in sc["ambulances"]}
    for e in [e for e in log if e["event"] == "ambulance_dispatched"]:
        a = amb[e["amb"]]
        inc, h = incidents[e["incident"]], hospitals[e["hospital"]]
        if e["min"] > t:
            continue
        start = (a["lat"], a["lon"])
        if t < e["eta_scene"]:
            f = (t - e["min"]) / max(e["eta_scene"] - e["min"], 0.1)
            a.update(lat=lerp(start[0], inc["lat"], f), lon=lerp(start[1], inc["lon"], f),
                     status="to scene", target=e["incident"])
        elif t < e["eta_hospital"]:
            f = (t - e["eta_scene"]) / max(e["eta_hospital"] - e["eta_scene"], 0.1)
            a.update(lat=lerp(inc["lat"], h["lat"], f), lon=lerp(inc["lon"], h["lon"], f),
                     status=f"to {h['short']}", target=e["incident"])
        elif t < e["eta_hospital"] + 5:
            a.update(lat=h["lat"], lon=h["lon"], status=f"handover at {h['short']}", target=None)
        else:
            a.update(lat=h["lat"], lon=h["lon"], status="free", target=None)

    # response teams
    teams = {x["id"]: {"id": x["id"], "type": x["type"], "lat": x["lat"], "lon": x["lon"], "status": "free"}
             for x in sc["responder_teams"]}
    for e in ev:
        if e["event"] == "team_dispatched":
            teams[e["team"]]["status"] = f"heading to {e['incident']}"
        elif e["event"] == "team_on_scene":
            inc = incidents[e["incident"]]
            busy = t < e["min"] + 20
            teams[e["team"]].update(lat=inc["lat"], lon=inc["lon"],
                                    status=f"at {e['incident']}" if busy else "free")

    # hospital beds (existing patients leave at the same times the engine used)
    rng = np.random.default_rng(sc["seed"] + 1)
    beds = {}
    for h in sc["hospitals"]:
        leaves = [int(rng.integers(10, 51)) for _ in range(h["beds_in_use"])]
        beds[h["id"]] = sum(1 for m in leaves if m > t)
    for vid, (hid, m) in admitted.items():
        if t < m + TREATMENT_MIN[victim_triage(sc, vid)]:
            beds[hid] += 1

    # staff on shift (including moves between hospitals)
    staff = {s["id"]: dict(s, available_from=0) for s in sc["staff"]}
    for e in ev:
        if e["event"] == "staff_transferred":
            staff[e["staff"]].update(hospital=e["to_hospital"], available_from=e["ready_at"])
    hosp_rows = []
    for h in sc["hospitals"]:
        on = [s for s in staff.values() if s["hospital"] == h["id"] and s["available_from"] <= t
              and (s["on_shift_until"] > t or s["on_shift_until"] >= sc["sim_minutes"])]
        hosp_rows.append({"hospital": h["short"], "ER beds used": min(beds[h["id"]], h["er_beds"]),
                          "ER beds total": h["er_beds"], "hallway patients": max(0, beds[h["id"]] - h["er_beds"]),
                          "doctors on shift": sum(s["role"] == "doctor" for s in on),
                          "nurses on shift": sum(s["role"] == "nurse" for s in on),
                          "lat": h["lat"], "lon": h["lon"]})

    return pd.DataFrame(inc_rows), list(amb.values()), list(teams.values()), pd.DataFrame(hosp_rows), admitted




# ---------- story moments (taken from the saved runs in results.json) ----------
STORY = {
    "ai": [
        (6, "🚨 First call", "Fall from scaffolding in Fenway with 3 critical patients. Dispatch sends red patients first and keeps 2 ambulances in reserve."),
        (13, "🤝 First negotiation", "Fire in Charlestown. Dispatch proposes MGH for both ambulances, but MGH only has room for 1 more critical patient. Hospital Coordination counters with Brigham and the referee agrees."),
        (25, "⚠️ Planted conflict", "A bus crash in Dorchester and a fire in Charlestown are reported at the same minute. Critical patients are served first."),
        (30, "🙅 Staff request refused", "Hospital Coordination asks to move a doctor and a nurse to MGH. Resource Allocation refuses: MGH has no room anyway, so it wouldn't help."),
        (50, "👩‍⚕️ Staff sharing approved", "MGH's burn doctor and a BMC nurse move to Brigham to prepare for the critical patients on the way."),
        (60, "🔁 Shift change", "BMC loses both doctors and MGH loses most of its nurses. Capacity for critical patients drops across the city."),
        (78, "🛏️ Every hospital is full", "No hospital has room for critical patients, so the last ones get hallway beds instead of waiting at the scene."),
        (90, "🏁 End of the emergency", "23 of 24 critical patients reached a hospital within 60 minutes, and no ambulance was turned away. The baseline managed 16 of 24."),
    ],
    "baseline": [
        (6, "🚨 First call", "The baseline sends 3 of its 5 ambulances to the first incident, all to Brigham, which has no trauma specialty."),
        (25, "⚠️ Planted conflict", "Two serious incidents arrive at once, but the free ambulance goes to the oldest incident (2 yellow patients) while 5 critical patients wait."),
        (52, "🚫 Turned away", "Ambulances with critical burn patients reach a full MGH and are turned away to BMC, losing precious minutes."),
        (60, "🔁 Shift change", "BMC loses both doctors and MGH loses most of its nurses."),
        (90, "🏁 End of the emergency", "16 of 24 critical patients reached a hospital within 60 minutes, and 8 ambulances were turned away at full hospitals."),
    ],
}


# ---------- everything the replay needs, worked out once ----------
@st.cache_data(show_spinner="Preparing the replay...")
def build_payload(run_key, step=0.25):
    log = R["agent_log"] if run_key == "ai" else R["baseline_log"]
    deadline = SC["deadlines_min"]["red"]
    arrival = {i["id"]: i["arrival_min"] for i in SC["incidents"]}
    n_red = sum(i["victims"].count("red") for i in SC["incidents"])
    frames, minutes = [], []
    for t in [round(x, 2) for x in np.arange(0, END + step, step)]:
        incs, ambs, teams, hosps, admitted = state_at(SC, log, t)
        target = {r["id"]: (r["lat"], r["lon"]) for _, r in incs.iterrows()} if not incs.empty else {}
        frames.append({
            "amb": [[round(a["lat"], 5), round(a["lon"], 5), a["status"],
                     *(target.get(a["target"], (None, None)))] for a in ambs],
            "team": [[round(x["lat"], 5), round(x["lon"], 5), x["type"]] for x in teams],
        })
        if t == int(t):
            m = int(t)
            reds = [v for v in admitted if victim_triage(SC, v) == "red"]
            in_time = sum(1 for v in reds if admitted[v][1] - arrival[v.rsplit("-V", 1)[0]] <= deadline)
            minutes.append({
                "inc": [] if incs.empty else [
                    [r["id"], r["lat"], r["lon"], r["status"], int(r["waiting"]), int(r["waiting_red"]),
                     f"{r['type']} · {r['neighborhood']}"] for _, r in incs.iterrows()],
                "hosp": [[r["hospital"], int(r["ER beds used"]), int(r["ER beds total"]), int(r["hallway patients"]),
                          int(r["doctors on shift"]), int(r["nurses on shift"])] for _, r in hosps.iterrows()],
                "amb": [[a["id"], a["status"]] for a in ambs],
                "team": [[x["id"], x["type"], x["status"]] for x in teams],
                "kpi": {"active": int((incs["status"] != "done").sum()) if not incs.empty else 0,
                        "in_time": in_time, "reds": n_red, "admitted": len(admitted),
                        "turned": sum(1 for e in log if e["event"] == "ambulance_diverted" and e["min"] <= m),
                        "hallway": sum(1 for e in log if e["event"] == "er_overflow" and e["min"] <= m)},
            })

    short = {h["id"]: h["short"] for h in SC["hospitals"]}
    feed = []
    if run_key == "ai":
        for x in R["agent_messages"]:
            feed.append([x["min"], x["msg_type"], f"{x['sender']} → {x['recipient']}", x["proposed_action"]])
    for e in log:
        if e["event"] == "incident_reported":
            feed.append([e["min"], "NEW", "911 call", f"{e['incident']} {e['type']}: {e['victims'].count('red')} red, "
                                                       f"{e['victims'].count('yellow')} yellow, {e['victims'].count('green')} green"])
        elif e["event"] == "ambulance_diverted":
            feed.append([e["min"], "TURNED AWAY", "Hospital",
                         f"{e['victim']} turned away at full {short[e['from_hospital']]}, sent on to {short[e['to_hospital']]}"])
        elif e["event"] == "er_overflow":
            feed.append([e["min"], "HALLWAY", "Hospital", f"{e['victim']} put in a hallway bed at {short[e['hospital']]} (every ER full)"])
        elif e["event"] == "staff_transferred":
            feed.append([e["min"], "STAFF MOVE", "Hospitals",
                         f"{e['staff']} moves {short[e['from_hospital']]} → {short[e['to_hospital']]}, ready at minute {e['ready_at']}"])
        elif run_key == "baseline" and e["event"] == "ambulance_dispatched":
            feed.append([e["min"], "DISPATCH", "Baseline rule",
                         f"{e['amb']} → {e['incident']} with {len(e['victims'])} patient(s), to {short[e['hospital']]} (nearest)"])
    feed.sort(key=lambda f: f[0])

    return {"has_agents": run_key == "ai", "step": step, "end": END, "frames": frames, "minutes": minutes, "feed": feed,
            "story": [list(c) for c in STORY[run_key]],
            "hospitals": [[h["short"], h["lat"], h["lon"]] for h in SC["hospitals"]]}


HTML = r"""
<!DOCTYPE html><html><head><meta charset="utf-8">
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
*{box-sizing:border-box} body{margin:0;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;color:#1d2433;background:transparent}
.player{display:flex;align-items:center;gap:10px;background:#fff;border:1px solid #e3e7ef;border-radius:14px;padding:10px 14px;box-shadow:0 2px 8px rgba(20,30,60,.06)}
.btn{border:none;border-radius:10px;padding:9px 14px;font-weight:700;cursor:pointer;background:#eef2f9;color:#1f4e9c;font-size:14px}
.btn.main{background:#1f4e9c;color:#fff;min-width:96px}
.btn.on{background:#1f4e9c;color:#fff}
.time{font-size:22px;font-weight:800;min-width:118px;text-align:center;color:#b3122e}
.track{flex:1;position:relative;height:34px;display:flex;align-items:center}
.track input{width:100%;accent-color:#b3122e}
.mark{position:absolute;top:-2px;width:10px;height:10px;border-radius:50%;background:#f28e00;border:2px solid #fff;transform:translateX(-50%);cursor:pointer;box-shadow:0 0 0 1px #f28e00}
.story{margin:10px 0;background:linear-gradient(90deg,#fff4e5,#eef3ff);border-left:5px solid #f28e00;border-radius:12px;padding:10px 14px;min-height:62px;transition:all .3s}
.story b{font-size:15px} .story div{font-size:14px;color:#3a4458;margin-top:2px}
.grid{display:grid;grid-template-columns:1.7fr 1fr;gap:12px}
#map{height:560px;border-radius:14px;border:1px solid #e3e7ef}
.kpis{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-bottom:10px}
.kpi{background:#fff;border:1px solid #e3e7ef;border-radius:12px;padding:10px 12px}
.kpi .l{font-size:12px;color:#6b7487;font-weight:600} .kpi .v{font-size:24px;font-weight:800}
.card{background:#fff;border:1px solid #e3e7ef;border-radius:12px;padding:10px 12px;margin-bottom:10px}
.card h4{margin:0 0 8px 0;font-size:14px}
.hrow{margin-bottom:8px;font-size:13px}
.bar{height:9px;background:#eef1f6;border-radius:6px;overflow:hidden;margin-top:3px}
.fill{height:100%;border-radius:6px;transition:width .4s}
.chips{display:flex;flex-wrap:wrap;gap:6px}
.chip{font-size:12px;padding:4px 8px;border-radius:999px;background:#eef1f6}
.chip.busy{background:#fff1e0;color:#a65300} .chip.free{background:#e3f6f5;color:#00706e}
.bottom{display:grid;grid-template-columns:1fr 2fr;gap:12px}
.agent{padding:7px 0;border-bottom:1px solid #f1f3f7;font-size:13px}
.agent b{display:block;font-size:13px;margin-bottom:2px}
.agent .idle{color:#8a93a6}
.feedwrap{margin-top:12px;background:#fff;border:1px solid #e3e7ef;border-radius:14px;padding:10px 14px}
#feed{height:300px;overflow-y:auto} #agents{height:300px;overflow-y:auto}
.msg{display:flex;gap:10px;padding:6px 4px;border-bottom:1px solid #f1f3f7;font-size:13px;animation:fade .4s}
.msg .m{color:#8a93a6;min-width:46px;font-weight:600}
.tag{color:#fff;border-radius:8px;padding:1px 7px;font-size:11px;font-weight:800;white-space:nowrap;height:fit-content}
.who{font-weight:700;white-space:nowrap}
@keyframes fade{from{opacity:0;transform:translateY(-4px)}to{opacity:1}}
.legend{font-size:12px;color:#5a6378;margin-top:6px}
.amb-icon{font-size:20px;filter:drop-shadow(0 1px 1px rgba(0,0,0,.4))}
.amb-ring{width:30px;height:30px;border-radius:50%;display:flex;align-items:center;justify-content:center;border:3px solid #00a6a6;background:#fff}
.hosp-icon{font-size:22px;background:#1f4e9c;border-radius:8px;width:34px;height:34px;display:flex;align-items:center;justify-content:center;border:2px solid #fff;box-shadow:0 1px 4px rgba(0,0,0,.4)}
</style></head><body>
<div class="player">
  <button class="btn" id="restart" title="Back to minute 0">⏮</button>
  <button class="btn main" id="play">▶ Play</button>
  <div class="time" id="clock">Minute 0</div>
  <div class="track" id="track"><input type="range" id="slider" min="0" max="90" step="0.25" value="0"></div>
  <button class="btn on" data-speed="1">1×</button><button class="btn" data-speed="2">2×</button><button class="btn" data-speed="4">4×</button>
</div>
<div class="story" id="story"><b>Press ▶ Play to start the emergency</b><div>Orange dots on the timeline are key moments. Click one to jump there.</div></div>
<div class="grid">
  <div><div id="map"></div>
    <div class="legend">🔴 critical waiting · 🟡 serious waiting · 🟢 minor only · ⚪ all patients moved · 🚑 orange ring = on a job, teal = free · response teams: 🚒 fire, 🛟 rescue, ⛑️ medical · 🏥 hospital</div></div>
  <div>
    <div class="kpis">
      <div class="kpi"><div class="l">🚨 Active incidents</div><div class="v" id="k_active">0</div></div>
      <div class="kpi"><div class="l">❤️‍🩹 Critical in time</div><div class="v" id="k_time">0</div></div>
      <div class="kpi"><div class="l">🏥 In hospital</div><div class="v" id="k_adm">0</div></div>
      <div class="kpi"><div class="l">🚫 Turned away</div><div class="v" id="k_turn">0</div></div>
    </div>
    <div class="card"><h4>🏥 Hospitals</h4><div id="hosp"></div></div>
    <div class="card"><h4>🚑 Ambulances</h4><div class="chips" id="ambs"></div></div>
    <div class="card"><h4>🚒 Response teams</h4><div class="chips" id="teams"></div></div>
  </div>
</div>
<div class="bottom">
  <div class="feedwrap"><h4 style="margin:4px 0 8px 0">🤖 What each agent is doing</h4><div id="agents"></div></div>
  <div class="feedwrap"><h4 style="margin:4px 0 8px 0">💬 Live feed: messages, proposals and decisions</h4><div id="feed"></div></div>
</div>

<script>
const D = __DATA__;
const TAG = {PRIORITY:"#6c757d",PROPOSE:"#1f4e9c",ACCEPT:"#2ca02c",REJECT:"#d62728",COUNTER:"#f28e00",ESCALATE:"#9c27b0",
             DECISION:"#00897b",FALLBACK:"#555","NEW":"#b3122e","TURNED AWAY":"#d62728","HALLWAY":"#8e24aa",
             "STAFF MOVE":"#3949ab","DISPATCH":"#546e7a"};
const INC = {red:"#d62728",yellow:"#f2b200",green:"#2ca02c",done:"#9e9e9e"};

const map = L.map("map",{zoomControl:true}).setView([42.335,-71.085],12);
L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}",
            {attribution:"Tiles © Esri",maxZoom:17}).addTo(map);
D.hospitals.forEach(h=>L.marker([h[1],h[2]],{icon:L.divIcon({className:"",html:'<div class="hosp-icon">🏥</div>',iconSize:[34,34],iconAnchor:[17,17]})})
  .bindTooltip("<b>"+h[0]+"</b>",{permanent:true,direction:"top",offset:[0,-16]}).addTo(map));
const incLayer = L.layerGroup().addTo(map);
const routes = D.frames[0].amb.map(()=>L.polyline([],{color:"#ff7f0e",weight:3,dashArray:"6 6"}).addTo(map));
const ambIcon = c=>L.divIcon({className:"",html:'<div class="amb-ring" style="border-color:'+c+'"><span class="amb-icon">🚑</span></div>',iconSize:[30,30],iconAnchor:[15,15]});
const ambs = D.frames[0].amb.map(a=>L.marker([a[0],a[1]],{icon:ambIcon("#00a6a6"),zIndexOffset:1000}).addTo(map));
const TEAM_ICON = {fire:"🚒", rescue:"🛟", medical:"⛑️"};
const teams = D.frames[0].team.map(t=>L.marker([t[0],t[1]],{icon:L.divIcon({className:"",html:'<span style="font-size:19px">'+(TEAM_ICON[t[2]]||"🚒")+'</span>',iconSize:[22,22],iconAnchor:[11,11]})}).addTo(map));

const slider = document.getElementById("slider");
const track = document.getElementById("track");
D.story.forEach(c=>{const m=document.createElement("div");m.className="mark";m.style.left=(c[0]/D.end*100)+"%";
  m.title="Minute "+c[0]+": "+c[1];m.onclick=()=>{setTime(c[0]);};track.appendChild(m);});

let t=0, playing=false, speed=1, lastMinute=-1, lastTs=null;
const lerp=(a,b,f)=>a+(b-a)*f;

function drawPositions(time){
  const i=Math.min(Math.floor(time/D.step),D.frames.length-1), j=Math.min(i+1,D.frames.length-1);
  const f=(time-i*D.step)/D.step, A=D.frames[i], B=D.frames[j];
  A.amb.forEach((a,k)=>{
    const b=B.amb[k]; const lat=lerp(a[0],b[0],f), lon=lerp(a[1],b[1],f);
    ambs[k].setLatLng([lat,lon]);
    const busy=a[2]!=="free";
    if(ambs[k]._busy!==busy){ambs[k].setIcon(ambIcon(busy?"#ff7f0e":"#00a6a6"));ambs[k]._busy=busy;}
    ambs[k].bindTooltip("AMB-"+(k+1)+": "+a[2]);
    routes[k].setLatLngs(a[3]!==null?[[lat,lon],[a[3],a[4]]]:[]);
  });
  A.team.forEach((x,k)=>{const y=B.team[k];teams[k].setLatLng([lerp(x[0],y[0],f),lerp(x[1],y[1],f)]);});
}

function drawMinute(m){
  const S=D.minutes[m];
  incLayer.clearLayers();
  S.inc.forEach(r=>{
    L.circleMarker([r[1],r[2]],{radius:8+r[4]*2.2,color:"#fff",weight:2,fillColor:INC[r[3]],fillOpacity:.88})
      .bindTooltip("<b>"+r[0]+"</b> "+r[6]+"<br>waiting: "+r[4]+" ("+r[5]+" critical)").addTo(incLayer);
  });
  const K=S.kpi;
  document.getElementById("k_active").textContent=K.active;
  document.getElementById("k_time").textContent=K.in_time+" / "+K.reds;
  document.getElementById("k_adm").textContent=K.admitted;
  document.getElementById("k_turn").textContent=K.turned;
  document.getElementById("hosp").innerHTML=S.hosp.map(h=>{
    const load=(h[1]+h[3])/h[2], pct=Math.min(load,1)*100;
    const col=load>=1?"#d62728":load>=.75?"#f28e00":"#2ca02c";
    return '<div class="hrow"><b>'+h[0]+'</b> · '+h[1]+'/'+h[2]+' beds'+(h[3]?' <span style="color:#d62728">+'+h[3]+' hallway</span>':'')+
           ' · 👨‍⚕️ '+h[4]+' · 👩‍⚕️ '+h[5]+'<div class="bar"><div class="fill" style="width:'+pct+'%;background:'+col+'"></div></div></div>';}).join("");
  document.getElementById("ambs").innerHTML=S.amb.map(a=>'<span class="chip '+(a[1]==="free"?"free":"busy")+'">'+a[0]+' · '+a[1]+'</span>').join("");
  document.getElementById("teams").innerHTML=S.team.map(x=>'<span class="chip '+(x[2]==="free"?"free":"busy")+'">'+x[0]+' · '+x[2]+'</span>').join("");
  const items=D.feed.filter(f=>f[0]<=m).slice(-60).reverse();
  document.getElementById("feed").innerHTML=items.map(f=>'<div class="msg"><span class="m">min '+f[0]+'</span><span class="tag" style="background:'+(TAG[f[1]]||"#555")+'">'+f[1]+
     '</span><span class="who">'+f[2]+'</span><span>'+f[3]+'</span></div>').join("");
  const AG=[["Incident Assessment","rates how urgent each incident is"],["Dispatch","sends ambulances and teams"],
            ["Hospital Coordination","checks beds and staff, accepts or pushes back"],["Resource Allocation","referee when they disagree"]];
  if(D.has_agents){
    document.getElementById("agents").innerHTML=AG.map(a=>{
      let last=null; D.feed.forEach(f=>{if(f[0]<=m && f[2].startsWith(a[0]+" →"))last=f;});
      return '<div class="agent"><b>'+a[0]+'</b>'+(last?'<span class="tag" style="background:'+(TAG[last[1]]||"#555")+'">'+last[1]+
             '</span> min '+last[0]+' · '+last[3]:'<span class="idle">Waiting · '+a[1]+'</span>')+'</div>';}).join("");
  } else {
    document.getElementById("agents").innerHTML='<div class="agent"><b>No agents in the baseline</b><span class="idle">'+
      'Fixed rules only: oldest incident first, nearest ambulance, nearest hospital, no negotiation.</span></div>';
  }
  let c=null; D.story.forEach(s=>{if(s[0]<=m)c=s;});
  document.getElementById("story").innerHTML=c?'<b>Minute '+c[0]+' · '+c[1]+'</b><div>'+c[2]+'</div>':
     '<b>Press ▶ Play to start the emergency</b><div>Orange dots on the timeline are key moments. Click one to jump there.</div>';
}

function setTime(x){
  t=Math.max(0,Math.min(D.end,x)); slider.value=t;
  document.getElementById("clock").textContent="Minute "+Math.floor(t);
  drawPositions(t);
  const m=Math.floor(t); if(m!==lastMinute){lastMinute=m;drawMinute(m);}
}
function loop(ts){
  if(!playing){lastTs=null;return;}
  if(lastTs!==null){setTime(t+(ts-lastTs)/1000*1.6*speed);}
  lastTs=ts;
  if(t>=D.end){playing=false;document.getElementById("play").textContent="▶ Play";return;}
  requestAnimationFrame(loop);
}
document.getElementById("play").onclick=()=>{
  if(t>=D.end)setTime(0);
  playing=!playing; document.getElementById("play").textContent=playing?"⏸ Pause":"▶ Play";
  if(playing)requestAnimationFrame(loop);
};
document.getElementById("restart").onclick=()=>{setTime(0);};
slider.oninput=()=>setTime(parseFloat(slider.value));
document.querySelectorAll("[data-speed]").forEach(b=>b.onclick=()=>{
  speed=parseFloat(b.dataset.speed);
  document.querySelectorAll("[data-speed]").forEach(x=>x.classList.remove("on")); b.classList.add("on");});
setTime(0);
</script></body></html>
"""


# ---------- page ----------
R = load_results()
SC = R["scenario"]
END = SC["sim_minutes"]

st.markdown(f"""<div class="banner"><h1>🚑 Emergency Response Coordination</h1>
<p>A 90-minute emergency in Boston · 12 incidents · 3 hospitals · 5 ambulances · 4 AI agents negotiating
ambulances, beds and staff · model {R['model']} · seed {R['seed']} · synthetic data, real hospital locations</p></div>""",
            unsafe_allow_html=True)

run = st.segmented_control("Which version to watch", ["🤖 AI agents", "📏 Baseline (no negotiation)"],
                           default="🤖 AI agents") if hasattr(st, "segmented_control") else \
      st.radio("Which version to watch", ["🤖 AI agents", "📏 Baseline (no negotiation)"], horizontal=True)
run_key = "baseline" if run and run.startswith("📏") else "ai"

payload = build_payload(run_key)
components.html(HTML.replace("__DATA__", json.dumps(payload)), height=1150, scrolling=False)

st.markdown("### 📊 Final results (seed 20)")
st.caption("Each version of the agents came from testing the one before it and fixing a weakness.")
names = list(R["metrics"].keys())
c1, c2, c3 = st.columns(3)
c4, c5, c6 = st.columns(3)
base, best = R["metrics"][names[0]], R["metrics"][names[-1]]
c1.metric("❤️‍🩹 Critical patients in time", f"{best['critical_saved_in_time']} / 24",
          f"+{best['critical_saved_in_time'] - base['critical_saved_in_time']} vs baseline")
c2.metric("⏱️ Average response time", f"{best['avg_response_min']} min",
          f"{round(best['avg_response_min'] - base['avg_response_min'], 1)} min vs baseline", delta_color="inverse")
c3.metric("🚫 Ambulances turned away", best["diversions"],
          f"{best['diversions'] - base['diversions']} vs baseline", delta_color="inverse")
c4.metric("🆘 Critical patients never reached a hospital", best["unserved_critical"],
          f"{best['unserved_critical'] - base['unserved_critical']} vs baseline", delta_color="inverse")
c5.metric("🤝 Conflicts negotiated", best["conflicts_negotiated"],
          f"{best['staff_transfers']} staff moves approved", delta_color="off")
c6.metric("🚑 Ambulance utilization", f"{best['ambulance_utilization_pct']}%",
          f"{best['victims_served']} of {best['victims_total']} victims served", delta_color="off")

col_a, col_b = st.columns(2)
with col_a:
    fig = go.Figure(go.Bar(x=names, y=[R["metrics"][n]["critical_saved_in_time"] for n in names],
                           marker_color=["#9e9e9e"] + ["#1f4e9c"] * (len(names) - 1),
                           text=[f"{R['metrics'][n]['critical_saved_in_time']} / 24" for n in names],
                           textposition="outside"))
    fig.update_layout(title="Critical patients reaching a hospital within 60 minutes",
                      height=380, yaxis_range=[0, 26], margin=dict(l=0, r=0, t=50, b=0))
    show_chart(fig)
with col_b:
    fig = go.Figure(go.Bar(x=names, y=[R["metrics"][n]["avg_response_min"] for n in names],
                           marker_color=["#9e9e9e"] + ["#1f4e9c"] * (len(names) - 1),
                           text=[R["metrics"][n]["avg_response_min"] for n in names], textposition="outside"))
    fig.update_layout(title="Average response time (minutes, lower is better)",
                      height=380, margin=dict(l=0, r=0, t=50, b=0))
    show_chart(fig)

with st.expander("See every number for every version"):
    show_table(pd.DataFrame(R["metrics"]).reset_index().rename(columns={"index": "metric"}).fillna("-"))
