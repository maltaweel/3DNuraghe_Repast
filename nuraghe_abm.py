"""Block-level agent-based model of ONE nuraghe being built (Repast4py, single process).

Agents: Worker (repast4py core.Agent), grouped in households of 5; crews are formed each time a task starts
(whole households first). Each block goes quarry -> haul -> dress -> build (lift + set), the stage order of
SCOPE_v0 rule 2 (dressing at the site, after the haul). Every stage change is an event in the CSV log; the
"placed" event carries the block's course and 3D position.

Run:  .venv/bin/python nuraghe_abm.py --scenario webster
      .venv/bin/python nuraghe_abm.py --site-gid 123      (inputs from the island model, see README)

Status labels in comments: SOURCED (with reference), DERIVED, FREE (authors' choice, in the spec),
ASSUMPTION (prototype-only choice, not in the spec).
"""
from __future__ import annotations
import argparse, csv, gzip, json, math, os, sys, time
from collections import deque

import numpy as np
from mpi4py import MPI
from repast4py import core, context, schedule

import geometry as geo

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)  # nuraghe-build-abm/
ISLAND_RUN = os.path.join(ROOT, "runs/2026-11-13-help-started/identity/parts_off/"
                          "alliance_MOST_REALISTIC_AUDITED_LIT_P10/ab2056235a88")
SITES_HAUL = os.path.join(ROOT, "cache/sites_haul.csv")

# ---------------------------------------------------------------------------------------------------------
# Shared rules (all scenarios)
BASE = dict(
    tonnes=1350.0,            # SOURCED Webster 1991 (~3,000 x ~450 kg), single tower; SCOPE rule 1, spec A4.3
    twr_n=1,
    block_median_kg=450.0,    # SOURCED Webster 1991; 0.19 m3 x 2,386 kg/m3 (NUR 155); spec A4.3
    block_sigma=0.6,          # PLAN (spec A4.3)
    block_min_kg=60.0, block_max_kg=2400.0,   # ASSUMPTION in the spec (A4.3)
    household_size=5,         # SOURCED-ish: Webster 2015: 51 (5-6 per household); SCOPE rule 4
    pull_kg=100.0,            # SCOPE rule 5: 100 kg per person (UCL 2016 sledge); crew = ceil(mass / pull)
    v_loaded=0.6, v_empty=1.4,  # SCOPE rule 5 (m/s)
    haul_m=200.0,             # SCOPE rule 5: Webster's Borore case, flat ground
    load_unload_h=0.25,       # spec B16.6 `load_unload_h`
    # Stage labour per site, person-hours. SOURCED Webster 1991: 852, Table 1 (500 / 1,300 / 700 man-days per
    # tower) at the spec's hours per Webster man-day: quarry 5 h (Erasmus 1965 via Boswinkel 2021: 145),
    # dress 8 h and build 8 h (Abrams 1984 via Boswinkel 2021) -> 2,500 / 10,400 / 5,600 ph (spec B16.5).
    # Build = walling + lift (spec: half of Webster's build is lift, FREE); we keep it as one stage.
    ph_quarry=500 * 5.0, ph_dress=1300 * 8.0, ph_build=700 * 8.0,
    team_quarry=2, team_dress=2,   # ASSUMPTION: two people per block at the quarry face and the dressing yard
    front_m=3.0,              # ASSUMPTION: one setting crew per 3 m of outer wall face per course
    heaviest_first=True,      # spec switch.lift_graded mode `order` (heaviest blocks lowest); FREE there
    hours_per_day=8.0,        # SCOPE rule 7; spec 13 (ASSUMPTION there)
    season_days=90,           # SCOPE rule 7; NUR 185: Renfrew 1973 via Webster 1991
    course_h=0.5,             # FREE (spec key stages.geometry.course_height_m alternative; default 0.9)
    dt_h=0.1,                 # ASSUMPTION: 6-minute ticks
    seed=1,
    quarry_bearing_deg=135.0,  # visual only: quarry to the NW of the site (ASSUMPTION)
)

SCENARIOS = {
    # Webster baseline: one work party of 50 (SCOPE rule 4 = the island model's engine-B base work party for one
    # tower, B = 50 + 25 (TWR - 1), S1 "Work party"); Webster Table 1 rates; 200 m haul.
    "webster": dict(label="Webster baseline (50 builders)", builders=50),
    # Cooperative / large-crew reading: H3 village plus neighbours (Araque Gonzalez 2021; Schirru & Vanzetti 2023;
    # Rothenberg 2024 in S1 Table hyp). 100 = the SCOPE cell "work party 100". ASSUMPTION: that the neighbours
    # double the home work party; same Webster rates.
    "coop_h3": dict(label="H3 cooperating villages (100 builders)", builders=100),
    # Ugas-style mobilised workforce: H6 tribal-cantonal hierarchy with tribute (Ugas 2005), read as H5
    # (Lo Schiavo 2009; Perra 2009): "a workforce of 500 builds a single tower within one season" (S1 Table hyp).
    # 500 is that reading's value; same Webster rates (the model has no command or tribute).
    "ugas_h6": dict(label="H6 Ugas mobilised canton (500 builders)", builders=500),
}


# ---------------------------------------------------------------------------------------------------------
def site_scenario(gid: int, seed: int = 1) -> dict:
    """Inputs for a block-level re-run of one site of the island run (Nurnet's data via the island model)."""
    import pandas as pd
    s = pd.read_csv(os.path.join(ISLAND_RUN, f"seed_{seed:04d}.sites.csv.gz"))
    row = s[s.gid == gid].iloc[0]
    h = pd.read_csv(SITES_HAUL)   # gid = row index of sites_haul.csv (UID order; TWR_N agrees 100%)
    hrow = h.iloc[gid]
    assert int(hrow.TWR_N) == int(row.TWR_N)
    builders = int(row.builders)
    # ASSUMPTION: help received is turned into a constant number of extra workers in the same proportion to
    # the home party as the island run's man-hours (received / own).
    helpers = int(round(builders * float(row.mh_received) / max(float(row.mh_own), 1.0)))
    bearing = math.degrees(math.atan2(hrow.quarry_y - hrow.y, hrow.quarry_x - hrow.x)) \
        if float(hrow.haul_m) > 0 else 135.0
    return dict(
        label=f"Site {hrow.UID} (gid {gid}, TWR_N {int(row.TWR_N)}), island seed {seed}",
        builders=builders + helpers, home_builders=builders, helpers=helpers,
        twr_n=int(row.TWR_N), tonnes=float(row.tonnes),
        # stage budgets = the island run's own per-site stage man-hours (MOST_REALISTIC_AUDITED_LIT_P10)
        ph_quarry=float(row.mh_quarry), ph_dress=float(row.mh_dress),
        ph_build=float(row.mh_build) + float(row.mh_lift),
        haul_m=float(hrow.haul_m), quarry_bearing_deg=bearing, match_transport_mh=float(row.mh_transport),
        island=dict(uid=str(hrow.UID), gid=gid, seed=seed, days=int(row.days), years=int(row.years),
                    mh_total=float(row.mh_total), mh_transport=float(row.mh_transport),
                    mh_received=float(row.mh_received), builders=builders,
                    quarry_stone=str(hrow.quarry_stone), x=float(hrow.x), y=float(hrow.y)),
        seed=seed,
    )


# ---------------------------------------------------------------------------------------------------------
class Worker(core.Agent):
    TYPE = 0

    def __init__(self, wid: int, rank: int, household: int):
        super().__init__(id=wid, type=Worker.TYPE, rank=rank)
        self.household = household
        self.busy_until = -1      # tick
        self.task = None
        self.hours = {"quarry": 0.0, "haul": 0.0, "dress": 0.0, "build": 0.0}


class Block:
    __slots__ = ("bid", "tower", "mass", "vol", "state", "ph_q", "ph_d", "ph_b", "slot")

    def __init__(self, bid, tower, mass):
        self.bid, self.tower, self.mass = bid, tower, mass
        self.vol = mass / geo.DENSITY
        self.state = "queued"
        self.slot = None


def draw_blocks(rng, target_kg, P):
    """Spec A4.3: lognormal(ln median, sigma), clipped; chunks of int(target / median) + 16 draws,
    cut at the first cumulative mass >= target."""
    out, tot = [], 0.0
    while tot < target_kg:
        n = int(target_kg / P["block_median_kg"]) + 16
        m = np.clip(rng.lognormal(math.log(P["block_median_kg"]), P["block_sigma"], n),
                    P["block_min_kg"], P["block_max_kg"])
        for x in m:
            out.append(float(x)); tot += x
            if tot >= target_kg:
                break
    return out


class Model:
    def __init__(self, comm, P: dict, name: str, outdir: str):
        self.P, self.name, self.outdir = P, name, outdir
        self.rank = comm.Get_rank()
        self.ctx = context.SharedContext(comm)
        self.runner = schedule.init_schedule_runner(comm)
        self.dt = P["dt_h"]
        self.rng = np.random.default_rng(P["seed"])

        # geometry
        self.towers = geo.make_layout(P["twr_n"], P["course_h"])
        self.v_blocks, self.v_wall, self.fill = geo.assign_fill(self.towers, P["tonnes"])
        vw = [t.wall_volume() for t in self.towers]

        # blocks first (one seeded stream; SCOPE rule 8): per tower in tower order
        self.blocks = []
        for t, w in zip(self.towers, vw):
            masses = draw_blocks(self.rng, P["tonnes"] * 1000.0 * w / sum(vw), P)
            # spec A4.5 land split: a block too heavy for the whole work party is cut into the fewest k pieces
            # with ceil(m / k / pull) <= builders
            B = int(P["builders"])
            split = []
            for m in masses:
                k = max(1, math.ceil(m / (P["pull_kg"] * B)))
                while math.ceil(m / k / P["pull_kg"]) > B:
                    k += 1
                split.extend([m / k] * k)
            masses = split
            if P["heaviest_first"]:
                masses.sort(reverse=True)
            for m in masses:
                self.blocks.append(Block(len(self.blocks), t.tid, m))
        M = sum(b.mass for b in self.blocks)
        for b in self.blocks:   # SCOPE rule 6: stage labour proportional to mass
            b.ph_q = P["ph_quarry"] * b.mass / M
            b.ph_d = P["ph_dress"] * b.mass / M
            b.ph_b = P["ph_build"] * b.mass / M

        # quarry order: keep first, then lateral towers interleaved (ASSUMPTION: staged complex, keep first)
        keep = [b.bid for b in self.blocks if b.tower == 0]
        lat = [[b.bid for b in self.blocks if b.tower == t.tid] for t in self.towers[1:]]
        order = keep[:]
        for i in range(max((len(l) for l in lat), default=0)):
            for l in lat:
                if i < len(l):
                    order.append(l[i])
        self.q_quarry = deque(order)
        self.q_haul, self.q_dress, self.q_build = deque(), deque(), deque()

        # per-tower course state
        self.tstate = {}
        for t in self.towers:
            edges = t.course_edges()
            self.tstate[t.tid] = dict(tower=t, edges=edges, k=0,
                                      cur=geo.CourseCursor(t, 0, *edges[0]), pending=0, active=0,
                                      courses_done=[], remaining=sum(1 for b in self.blocks if b.tower == t.tid))
        # lateral towers wait for the keep (ASSUMPTION: the keep is built first)
        self.keep_done = False

        # workers
        nb = int(P["builders"])
        hs = int(P["household_size"])
        for i in range(nb):
            self.ctx.add(Worker(i, self.rank, i // hs))
        self.workers = list(self.ctx.agents())
        self.n_house = math.ceil(nb / hs)

        L = max(P["haul_m"], 15.0)   # spec B16.6: 15 m floor on haul distance
        self.trip_h = L / P["v_loaded"] / 3600 + L / P["v_empty"] / 3600 + P["load_unload_h"]
        self.trip_factor = 1.0
        if P.get("match_transport_mh"):
            # DERIVED (site mode): stretch every trip so the simulated haul man-hours equal the island run's
            # mh_transport for this site (the island model drags at mu-dependent speeds on least-cost routes).
            base = sum(self.crew_size(b) * self.trip_h for b in self.blocks)
            self.trip_factor = P["match_transport_mh"] / base
            self.trip_h *= self.trip_factor
        self.ends = {}         # tick -> list of tasks
        self.crew_seq = 0
        self.mh = {"quarry": 0.0, "haul": 0.0, "dress": 0.0, "build": 0.0}
        self.idle_h = 0.0
        self.largest_crew = 0
        self.n_placed = 0
        self.events = []
        self.course_rows = []
        self.busy_series = []   # per day: busy worker-hours by stage
        self._day_busy = {"quarry": 0.0, "haul": 0.0, "dress": 0.0, "build": 0.0, "idle": 0.0}
        self.tick = 0
        self.runner.schedule_repeating_event(1, 1, self.step)
        self.runner.schedule_stop(10_000_000)

    # -----------------------------------------------------------------------------------------------------
    def t_h(self, tick):
        return tick * self.dt

    def log(self, tick, b, ev, crew=None, extra=None):
        th = self.t_h(tick)
        day = int(th // self.P["hours_per_day"])
        r = dict(scenario=self.name, block_id=b.bid, tower=b.tower, event=ev, t_h=round(th, 3), day=day + 1,
                 season=day // self.P["season_days"] + 1, mass_kg=round(b.mass, 1),
                 crew_id=crew["id"] if crew else "", crew_size=crew["n"] if crew else "",
                 lead_household=crew["hh"] if crew else "")
        if extra:
            r.update(extra)
        self.events.append(r)

    def idle_workers(self, tick):
        return [w for w in self.workers if w.busy_until <= tick]

    def form_crew(self, idle, n):
        """Whole households first: take idle workers from the households with most idle members."""
        by_h = {}
        for w in idle:
            by_h.setdefault(w.household, []).append(w)
        hs = sorted(by_h.values(), key=lambda l: (-len(l), l[0].household))
        crew = []
        for l in hs:
            crew.extend(l[: n - len(crew)])
            if len(crew) >= n:
                break
        return crew

    def start(self, tick, idle, n, stage, ph_total, b, extra_start=None):
        crew = self.form_crew(idle, n)
        dur_h = ph_total / n
        nt = max(1, math.ceil(dur_h / self.dt - 1e-9))
        end = tick + nt
        self.crew_seq += 1
        c = dict(id=self.crew_seq, n=n, hh=crew[0].household, stage=stage, block=b, workers=crew, end=end)
        for w in crew:
            w.busy_until = end
            w.task = stage
            idle.remove(w)
        self.ends.setdefault(end, []).append(c)
        self.mh[stage] += ph_total
        self.largest_crew = max(self.largest_crew, n)
        return c

    def crew_size(self, b):
        return int(math.ceil(b.mass / self.P["pull_kg"]))   # SCOPE rule 5

    # -----------------------------------------------------------------------------------------------------
    def finish(self, tick, c):
        b, st = c["block"], c["stage"]
        for w in c["workers"]:
            w.task = None
        if st == "quarry":
            b.state = "quarried"; self.q_haul.append(b.bid); self.log(tick, b, "quarried", c)
        elif st == "haul":
            b.state = "at_site"; self.log(tick, b, "arrived", c)
            if b.ph_d > 0:
                self.q_dress.append(b.bid)
            else:                        # undressed masonry (island REALISTIC single towers): no dressing stage
                b.state = "dressed"; self.q_build.append(b.bid); self.log(tick, b, "dressed", None)
        elif st == "dress":
            b.state = "dressed"; self.q_build.append(b.bid); self.log(tick, b, "dressed", c)
        elif st == "build":
            b.state = "placed"
            ts = self.tstate[b.tower]
            ts["pending"] -= 1; ts["active"] -= 1; ts["remaining"] -= 1
            self.n_placed += 1
            rc, th, L, d, ring, k, z0, h = b.slot
            t = ts["tower"]
            self.log(tick, b, "placed", c, dict(
                course=k, ring=ring, x=round(t.cx + rc * math.cos(th), 3), y=round(t.cy + rc * math.sin(th), 3),
                z0=round(z0, 3), h=round(h, 3), rc=round(rc, 3), theta=round(th, 5), length=round(L, 3),
                depth=round(d, 3), vol_m3=round(b.vol, 4)))
            self.maybe_close_course(tick, ts)

    def maybe_close_course(self, tick, ts):
        cur = ts["cur"]
        last = ts["k"] == len(ts["edges"]) - 1
        if ts["pending"] == 0 and ((cur.full() and not last) or ts["remaining"] == 0):
            t = ts["tower"]
            self.course_rows.append(dict(scenario=self.name, tower=t.tid, course=cur.k, z0=cur.z0, z1=cur.z1,
                                         r_out=cur.ro, r_in=cur.ri, core_r_out=cur.core_r_out,
                                         core_r_in=cur.core_r_in, n_blocks=cur.n_blocks,
                                         quota_m3=cur.quota, used_m3=cur.used, done_t_h=self.t_h(tick)))
            if ts["k"] + 1 < len(ts["edges"]) and ts["remaining"] > 0:
                ts["k"] += 1
                ts["cur"] = geo.CourseCursor(t, ts["k"], *ts["edges"][ts["k"]])
            else:
                ts["cur"] = None
                if t.tid == 0:
                    self.keep_done = True

    def can_build(self, b):
        ts = self.tstate[b.tower]
        cur = ts["cur"]
        if cur is None:
            return False
        if b.tower != 0 and not self.keep_done:
            return False
        is_last_course = ts["k"] == len(ts["edges"]) - 1
        if cur.full() and not is_last_course:
            return False
        cap = max(1, int(2 * math.pi * cur.ro / self.P["front_m"]))
        return ts["active"] < cap

    # -----------------------------------------------------------------------------------------------------
    def step(self):
        tick = self.tick
        for c in self.ends.pop(tick, []):
            self.finish(tick, c)
        if self.n_placed == len(self.blocks):
            self.end_tick = tick
            self.runner.stop()
            return
        idle = self.idle_workers(tick)
        P = self.P
        # priority: build > haul > dress > quarry (pull the pipeline forward; ASSUMPTION)
        if idle and self.q_build:
            keep = deque()
            while self.q_build and idle:
                b = self.blocks[self.q_build.popleft()]
                n = self.crew_size(b)
                if self.can_build(b) and len(idle) >= n:
                    ts = self.tstate[b.tower]
                    cur = ts["cur"]
                    rc, th, L, d, ring = cur.place(b.vol)
                    b.slot = (rc, th, L, d, ring, cur.k, cur.z0, cur.h)
                    ts["pending"] += 1; ts["active"] += 1
                    c = self.start(tick, idle, n, "build", b.ph_b, b)
                    b.state = "building"
                    self.log(tick, b, "build_start", c, dict(course=cur.k))
                else:
                    keep.append(b.bid)
            keep.extend(self.q_build); self.q_build = keep
        if idle and self.q_haul:
            keep = deque()
            while self.q_haul and idle:
                b = self.blocks[self.q_haul.popleft()]
                n = self.crew_size(b)
                if len(idle) >= n:
                    c = self.start(tick, idle, n, "haul", n * self.trip_h, b)
                    b.state = "hauling"; self.log(tick, b, "haul_start", c)
                else:
                    keep.append(b.bid)
            keep.extend(self.q_haul); self.q_haul = keep
        while idle and self.q_dress and len(idle) >= 1:
            b = self.blocks[self.q_dress.popleft()]
            n = min(P["team_dress"], len(idle))
            c = self.start(tick, idle, n, "dress", b.ph_d, b)
            b.state = "dressing"; self.log(tick, b, "dress_start", c)
        while idle and self.q_quarry:
            b = self.blocks[self.q_quarry.popleft()]
            n = min(P["team_quarry"], len(idle))
            c = self.start(tick, idle, n, "quarry", b.ph_q, b)
            b.state = "quarrying"; self.log(tick, b, "quarry_start", c)
        self.idle_h += len(idle) * self.dt
        # daily busy split (for the renderer's bar)
        for w in self.workers:
            self._day_busy[w.task if w.busy_until > tick and w.task else "idle"] += self.dt
        if (tick + 1) % int(round(P["hours_per_day"] / self.dt)) == 0:
            self.busy_series.append(dict(day=len(self.busy_series) + 1, **{k: round(v, 2) for k, v in self._day_busy.items()}))
            self._day_busy = {k: 0.0 for k in self._day_busy}
        self.tick += 1

    def run(self):
        self.runner.execute()

    # -----------------------------------------------------------------------------------------------------
    def write(self):
        os.makedirs(self.outdir, exist_ok=True)
        cols = ["scenario", "block_id", "tower", "event", "t_h", "day", "season", "mass_kg", "crew_id",
                "crew_size", "lead_household", "course", "ring", "x", "y", "z0", "h", "rc", "theta", "length",
                "depth", "vol_m3"]
        with open(os.path.join(self.outdir, "events.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for r in self.events:
                w.writerow(r)
        with open(os.path.join(self.outdir, "courses.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(self.course_rows[0].keys()))
            w.writeheader(); w.writerows(self.course_rows)
        with open(os.path.join(self.outdir, "daily_labour.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(self.busy_series[0].keys()))
            w.writeheader(); w.writerows(self.busy_series)
        end_h = self.t_h(self.end_tick)
        days = math.ceil(end_h / self.P["hours_per_day"] - 1e-9)
        summary = dict(
            scenario=self.name, label=self.P["label"], builders=self.P["builders"], seed=self.P["seed"],
            n_blocks=len(self.blocks), tonnes=round(sum(b.mass for b in self.blocks) / 1000, 2),
            towers=len(self.towers), working_hours=round(end_h, 1), working_days=days,
            seasons=math.ceil(days / self.P["season_days"]),
            mh_by_stage={k: round(v, 1) for k, v in self.mh.items()}, mh_total=round(sum(self.mh.values()), 1),
            idle_builder_hours=round(self.idle_h, 1), largest_crew=self.largest_crew,
            fill_fraction=round(self.fill, 3), v_blocks_m3=round(self.v_blocks, 1), v_wall_m3=round(self.v_wall, 1),
            courses=sum(len(ts["edges"]) for ts in self.tstate.values()),
            trip_h=round(self.trip_h, 4), trip_factor=round(self.trip_factor, 3),
        )
        meta = dict(summary=summary, params={k: v for k, v in self.P.items() if k != "island"},
                    island=self.P.get("island"),
                    towers=[dict(tid=t.tid, cx=t.cx, cy=t.cy, R0=t.R0, R1=t.R1, H=t.H, rc0=t.rc0, hc=t.hc,
                                 door_angle=t.door_angle, course_h=t.course_h, ring_d=t.ring_d) for t in self.towers])
        with open(os.path.join(self.outdir, "meta.json"), "w") as f:
            json.dump(meta, f, indent=1)
        return summary


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", choices=sorted(SCENARIOS))
    ap.add_argument("--site-gid", type=int, help="block-level re-run of one site of the island run")
    ap.add_argument("--island-seed", type=int, default=1)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=os.path.join(HERE, "output"))
    a = ap.parse_args(argv)
    P = dict(BASE)
    if a.site_gid is not None:
        P.update(site_scenario(a.site_gid, a.island_seed))
        name = f"site_gid{a.site_gid}"
    else:
        P.update(SCENARIOS[a.scenario or "webster"])
        name = a.scenario or "webster"
    P["seed"] = a.seed
    t0 = time.time()
    m = Model(MPI.COMM_WORLD, P, name, os.path.join(a.out, name))
    m.run()
    s = m.write()
    s["wall_s"] = round(time.time() - t0, 1)
    print(json.dumps(s))


if __name__ == "__main__":
    main()
