# FJSP_Spanish_Pilot/rl/env_fjsp.py

from __future__ import annotations
from typing import Tuple, Any, Optional, Dict, List
import math
import random

from FJSP_Spanish_Pilot.environment.nodes import Time, OpStatus, Part
from FJSP_Spanish_Pilot.environment.calendar_slots import SlotRefresher
from FJSP_Spanish_Pilot.environment.masks import MaskBuilder
from FJSP_Spanish_Pilot.graph.obs_builder import ObservationBuilder, ObsPack
from FJSP_Spanish_Pilot.environment.action_applier import ActionApplier
from FJSP_Spanish_Pilot.environment.dynamicGraph import DynamicGraph
from FJSP_Spanish_Pilot.data.io_json import load_from_json, InstanceSource
from FJSP_Spanish_Pilot.utils.logging_utils import fmt_ts, Verbose


# -----------------------------
# Online Poison generator
# -----------------------------

class SimpleRequestGenerator:
    def __init__(
        self,
        services_catalog: List[str] | None = None,
        lam_per_hour: float = 6.0,
        parts_range: Tuple[int,int] = (1, 500),     
        seq_len_choices: Tuple[int, ...] = (2, 3),
        multiplier_range: Tuple[float,float] = (0.0, 1.0),  
        due_days_range: Tuple[int,int] | None = (2, 7),
        due_margin_days: int = 2,
        customer_tt_range: Tuple[int,int] = (0, 240),       
        rng_seed: int | None = None
    ):
        self.services_catalog = services_catalog or []
        self.lam_per_min = float(lam_per_hour) / 60.0
        self.parts_range = parts_range
        self.seq_len_choices = seq_len_choices
        self.multiplier_range = multiplier_range
        self.due_days_range = due_days_range
        self.due_margin_days = due_margin_days
        self.customer_tt_range = customer_tt_range
        self._next_arrival: Optional[Time] = None
        self._rng = random.Random(rng_seed) if rng_seed is not None else random
        self._providers: List[str] = []

    

    def _exp_sample(self) -> Time:
        u = 1.0 - self._rng.random()
        rate = max(self.lam_per_min, 1e-9)
        return -math.log(u) / rate

    def reset(self, now: Time, g: DynamicGraph):

        if not self.services_catalog:
            caps = set()
            for M in g.machines.values():
                caps |= set(M.capabilities.keys())
            self.services_catalog = sorted(list(caps))
        self._providers = sorted(list(g.providers.keys()))
        self._next_arrival = now + self._exp_sample()

    def maybe_inject(self, g: DynamicGraph, now: Time, verbose: bool = False) -> int:
        if self._next_arrival is None or now < self._next_arrival:
            return 0

        N = self._rng.randint(self.parts_range[0], self.parts_range[1])
        seq_len = self._rng.choice(self.seq_len_choices)
        k = min(seq_len, len(self.services_catalog)) if self.services_catalog else 0
        seq = self._rng.sample(self.services_catalog, k=k) if k>0 else []

        lo, hi = self.multiplier_range
        multipliers = [self._rng.uniform(lo, hi) for _ in seq] if seq else None

        due_min = due_max = None
        if self.due_days_range is not None:
            a,b = self.due_days_range
            add_min = self._rng.randint(a, b) * 24 * 60
            due_min = now + add_min
            due_max = due_min + max(1, self.due_margin_days) * 24 * 60

        # customer_tt per provider
        c_lo, c_hi = self.customer_tt_range
        customer_tt = {prov: float(self._rng.randint(c_lo, c_hi)) for prov in self._providers}

        req_id = f"Rdyn_{int(now)}_{self._rng.randint(100,999)}"
        injected = 0
        for i in range(N):
            pid = f"{req_id}#P{i}"
            p = Part(pid=pid, request_id=req_id, sequence=seq, N=1, due_min=due_min, due_max=due_max, priority=1.0)
            setattr(p, "customer_tt", customer_tt) 
            g.add_part_and_ops(p)
            for oid in g.part_ops[p.pid]:
                g.operations[oid].earliest_start = now
                if multipliers is not None:
                    g.operations[oid].proc_multiplier = multipliers[g.operations[oid].step_idx]
            injected += 1

        self._next_arrival = now + self._exp_sample()

        if injected and verbose and hasattr(g, "t0"):
            print(f"[{fmt_ts(g.t0, now)}] NEW REQUEST {req_id}: N={N} seq={seq} "
                f"due=[{fmt_ts(g.t0, due_min) if due_min else '–'}..{fmt_ts(g.t0, due_max) if due_max else '–'}]")

        return injected

    def has_future(self) -> bool:
        return True

    def next_release(self) -> Optional[Time]:
        return self._next_arrival



# -------------
# FJSP Env (with NOOP, rolling horizon & arrivals)
# -------------
class FJSPEnv:
    """
    Env for FJSP with:
      - automatic handling of now + refresh_all,
      - multiple instances via InstanceSource,
      - online arrivals via request_gen (e.g. RequestGenerator),
      - transition_matrix for locality (provider-to-provider),
      - NOOP action when there are no valid actions,
      - rolling-horizon termination criterion.

    Action space: flat (op_idx, slot_idx) from ObsBuilder.
    """

    # action id for NOOP (used also from rollout_many) when there is no operation to do
    NOOP_ID = -1

    def __init__(
        self,
        g: DynamicGraph | None,
        obs_builder: ObservationBuilder,
        *,
        start_now: Time = 10.5 * 60,          
        advance_policy: str = "event",      
        fixed_dt: Time = 1.0,                 
        instance_source: InstanceSource | None = None,
        request_gen: Any | None = None,       
        transition_matrix: Dict[str, Dict[str, float]] | None = None,
        t0_iso: str = "2024-12-01 00:00",
        horizon_minutes: int = 30*24*60,      # 30 days
        max_episode_minutes: Optional[int] = None,
        horizon_step_minutes: float = 15.0,    
        verbose: bool = True,
        log_jsonl_path: Optional[str] = None
    ):
        self.v = Verbose(verbose)
        self.log_jsonl_path = log_jsonl_path
        self.stats_epoch = {"arrivals": 0, "assignments": 0, "noops": 0}

        self.g = g
        self.instance_source = instance_source
        self.t0_iso = t0_iso

        self.now0 = start_now
        self.now = start_now
        self.episode_start_now = start_now

        self.refresher = SlotRefresher(self.g) if self.g is not None else None
        self.mb = MaskBuilder()
        self.obs_builder = obs_builder
        self.applier = ActionApplier()
        self.advance_policy = advance_policy
        self.fixed_dt = fixed_dt
        self._done = False

        self.request_gen = request_gen
        self.transition_matrix = transition_matrix or {}
        self.horizon_minutes = float(horizon_minutes)
        self.max_episode_minutes = float(max_episode_minutes) if max_episode_minutes is not None else float(horizon_minutes)
        self.horizon_step = float(horizon_step_minutes)

        if self.g is None and self.instance_source is None:
            raise ValueError("FJSPEnv: Provide either an initial graph 'g' or an InstanceSource.")

    # -------------------------
    # Instance management
    # -------------------------
    def _load_new_instance_if_needed(self):
        if self.instance_source is not None:
            path = self.instance_source.next_path()
            self.g = load_from_json(path, t0=self.t0_iso)
            self.refresher = SlotRefresher(self.g)

    
    def _log_jsonl(self, record: dict):
        if not self.log_jsonl_path: 
            return
        try:
            import json
            with open(self.log_jsonl_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception as e:
            self.v.print(f"[LOG JSONL ERROR] {e}")

    def set_graph(self, g_new: DynamicGraph, start_now: Time):
        self.g = g_new
        self.now0 = start_now
        self.now = start_now
        self.episode_start_now = start_now
        self.refresher = SlotRefresher(self.g)
        self._done = False

    # -------------------------
    # Helpers
    # -------------------------
    def _next_slot_start(self) -> Optional[Time]:
        fut = [s.start for s in self.g.slots.values() if s.start > self.now]
        return min(fut) if fut else None

    def _next_waiting_earliest(self) -> Optional[Time]:
        fut = []
        for o in self.g.operations.values():
            if o.status == OpStatus.WAITING and o.earliest_start > self.now:
                fut.append(o.earliest_start)
        return min(fut) if fut else None

    def _next_request_release(self) -> Optional[Time]:
        
        rg = self.request_gen
        if rg is None:
            return None
     
        if hasattr(rg, "next_release"):
            try:
                return getattr(rg, "next_release")()
            except Exception:
                pass
    
        if hasattr(rg, "events") and hasattr(rg, "_cursor"):
            try:
                evs = getattr(rg, "events")
                cur = getattr(rg, "_cursor")
                if cur < len(evs):
                    return float(evs[cur]["release"])
            except Exception:
                pass
        # fallback: if has_future() ”
        if hasattr(rg, "has_future") and rg.has_future():
            return math.inf
        return None

    def _smart_advance_target(self) -> Time:
        """min(next slot.start, next waiting earliest, now + horizon_step)."""

        candidates = []
        t_slot = self._next_slot_start()
        t_op   = self._next_waiting_earliest()
        if t_slot is not None and not math.isinf(t_slot) and t_slot > self.now:
            candidates.append(t_slot)
        if t_op is not None and not math.isinf(t_op) and t_op > self.now:
            candidates.append(t_op)
        candidates.append(self.now + self.horizon_step)
        return min(candidates)

    # -------------------------
    # RL API
    # -------------------------
    def reset(self) -> ObsPack:
        
        self._load_new_instance_if_needed()

        # 1) init episode clock/state
        self.now = self.now0
        self.episode_start_now = self.now0
        self._done = False

        self.stats_epoch = {"arrivals": 0, "assignments": 0, "noops": 0}

        # 1) inject first arrivals (release<=now)

        if self.request_gen is not None and hasattr(self.request_gen, "maybe_inject"):
            added = self.request_gen.maybe_inject(self.g, self.now, verbose=self.v.enabled)
            if added:
                self.stats_epoch["arrivals"] += added
                self.v.print(f"[{fmt_ts(self.g.t0, self.now)}] +{added} requests arrived at reset")

        # 2) reset request generator and immediate inject (release <= now)
        if self.request_gen is not None:
           
            self.request_gen.reset(self.now, self.g)

        # 3) refresh slots 
        self.refresher.refresh_all(self.now)

        # 4) creat obs
        return self.obs_builder.build(self.g, self.now)


    def _advance_time(self, target_time: Optional[Time]) -> None:
        if self.advance_policy == "event":
            if target_time is not None and not math.isinf(target_time):
                self.now = max(self.now, target_time)
            else:
                self.now += self.fixed_dt
        else:
            self.now += self.fixed_dt

    def _episode_time_exceeded(self) -> bool:
        return (self.now - self.episode_start_now) >= self.max_episode_minutes

    def _no_more_work_soon(self) -> bool:
        """True for no more WAITING ops and there is no arrivals in  horizon."""
        any_waiting = any(o.status == OpStatus.WAITING for o in self.g.operations.values())
        if any_waiting:
            return False
        t_next_req = self._next_request_release()
        if t_next_req is None:
            return True 
        return (t_next_req - self.now) > self.horizon_minutes

    def step(self, action_id: int, prev_obs: ObsPack):
        # --- NOOP
        if action_id == self.NOOP_ID:
            t_target = self._smart_advance_target()
            before = self.now
            self._advance_time(t_target)

            self.stats_epoch["noops"] += 1
            self.v.print(f"[{fmt_ts(self.g.t0, before)} → {fmt_ts(self.g.t0, self.now)}] NOOP advance",
                         f"(next_slot={fmt_ts(self.g.t0, self._next_slot_start()) if self._next_slot_start() else '–'},",
                         f"next_waiting={fmt_ts(self.g.t0, self._next_waiting_earliest()) if self._next_waiting_earliest() else '–'})")

            # arrivals → refresh
            added = 0
            if self.request_gen is not None and hasattr(self.request_gen, "maybe_inject"):
                added = self.request_gen.maybe_inject(self.g, self.now, verbose=self.v.enabled)
                if added:
                    self.stats_epoch["arrivals"] += added
                    self.v.print(f"[{fmt_ts(self.g.t0, self.now)}] +{added} requests arrived")

            self.refresher.refresh_all(self.now)
            self._done = self._episode_time_exceeded() or self._no_more_work_soon()
            next_obs = self.obs_builder.build(self.g, self.now)
            info = {"noop": True, "now": self.now}
           
            self._log_jsonl({"type": "noop", "from": before, "to": self.now})
            return next_obs, 0.0, self._done, info

        # --- action (op,slot)
        i, j = prev_obs.action_ids[action_id].tolist()
        op_id   = prev_obs.op_ids[i]
        slot_id = prev_obs.slot_ids[j]

       
        o = self.g.operations[op_id]
        prev_prov = None
        if o.step_idx > 0:
            prev_oid = self.g.part_ops[o.part_id][o.step_idx - 1]
            prev_m = self.g.operations[prev_oid].assigned_machine
            if prev_m:
                prev_prov = self.g.machines[prev_m].provider_id

        dur, (start, end), extras = self.applier.apply(
            self.g, self.refresher, op_id, slot_id,
            earliest_start=self.now,
            transition_matrix=self.transition_matrix
        )

        extra_customer = extras.get("extra_customer", 0.0)
        extra_transition = extras.get("extra_transition", 0.0)

        self.stats_epoch["assignments"] += 1

        m_id = self.g.slots[slot_id].machine_id
        prov = self.g.machines[m_id].provider_id
        self.v.print(
        f"[{fmt_ts(self.g.t0, start)}] ASSIGN part={o.part_id} op#{o.step_idx}({o.op_type}) "
        f"→ {prov}/{m_id} [{fmt_ts(self.g.t0, start)}–{fmt_ts(self.g.t0, end)}] dur={dur:.1f}m "
        f"{'(cust+' + str(int(extra_customer)) + 'm, transit+' + str(int(extra_transition)) + 'm)' if (extra_customer or extra_transition) else ''}"
            )

        # αν γράφεις και στο JSONL:
        self._log_jsonl({
            "type": "assign",
            "now": self.now,
            "part": o.part_id,
            "op_id": op_id,
            "op_type": o.op_type,
            "machine": m_id,
            "provider": prov,
            "start": start, "end": end, "dur": float(dur),
            "extra_customer": float(extra_customer),
            "extra_transition": float(extra_transition)
        })

        reward = -float(dur)

        # advance στο τέλος του slot/booking
        self._advance_time(end)

        # arrivals → refresh
        if self.request_gen is not None and hasattr(self.request_gen, "maybe_inject"):
            _ = self.request_gen.maybe_inject(self.g, self.now)
        self.refresher.refresh_all(self.now)

        # terminate?
        self._done = self._episode_time_exceeded() or self._no_more_work_soon()

        next_obs = self.obs_builder.build(self.g, self.now)
        info = {"assigned": (op_id, slot_id), "interval": (start, end), "now": self.now}
        return next_obs, reward, self._done, info

    
    def noop_step(self, prev_obs: ObsPack, penalty: float = 0.0):
        
        t_target = self._smart_advance_target()
        self._advance_time(t_target)
        if self.request_gen is not None and hasattr(self.request_gen, "maybe_inject"):
            _ = self.request_gen.maybe_inject(self.g, self.now)
        self.refresher.refresh_all(self.now)
        self._done = self._episode_time_exceeded() or self._no_more_work_soon()
        next_obs = self.obs_builder.build(self.g, self.now)
        info = {"noop": True, "now": self.now}
        return next_obs, float(penalty), self._done, info
