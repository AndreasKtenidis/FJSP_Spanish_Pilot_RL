# FJSP_Spanish_Pilot/environment/masks.py

from typing import Dict, Tuple
from FJSP_Spanish_Pilot.environment.nodes import Operation, OpStatus, Slot, Time
from FJSP_Spanish_Pilot.environment.dynamicGraph import DynamicGraph


class Feasibility:
    @staticmethod
    def _norm(label: str) -> str:
        return str(label).strip().lower()

    @staticmethod
    def predecessors_done(g: DynamicGraph, oid: str) -> bool:
        o = g.operations[oid]
        if o.step_idx == 0:
            return True
        prev_oid = g.part_ops[o.part_id][o.step_idx - 1]
        return g.operations[prev_oid].status == OpStatus.DONE

    @staticmethod
    def eligible(g: DynamicGraph, o: Operation, s: Slot) -> bool:
        m = g.machines[s.machine_id]
        caps = {Feasibility._norm(k): v for k, v in m.capabilities.items()}
        return Feasibility._norm(o.op_type) in caps

    @staticmethod
    def proc_time(graph, o, s) -> float:
        m = graph.machines[s.machine_id]
        base = float(m.capabilities[o.op_type])  
        mult = float(getattr(o, "proc_multiplier", 1.0))
        return base * mult

    @staticmethod
    def time_fit(o: Operation, s: Slot, dur: float, est: float) -> bool:
        start = max(s.start, est)
        return (start + dur) <= s.end


class MaskBuilder:
    def build(self, g: DynamicGraph, now: Time):
        ops = [oid for oid, o in g.operations.items() if o.status == OpStatus.WAITING]
        slots = list(g.slots.keys())

        prec_mask: Dict[str, bool] = {oid: Feasibility.predecessors_done(g, oid) for oid in ops}
        elig_mask: Dict[Tuple[str, str], bool] = {}
        timefit_mask: Dict[Tuple[str, str], bool] = {}

        for oid in ops:
            o = g.operations[oid]
            if not prec_mask[oid]:
                for sid in slots:
                    elig_mask[(oid, sid)] = False
                    timefit_mask[(oid, sid)] = False
                continue

            est = o.earliest_start  
            for sid in slots:
                s = g.slots[sid]
                el = Feasibility.eligible(g, o, s)
                elig_mask[(oid, sid)] = el
                if not el:
                    timefit_mask[(oid, sid)] = False
                else:
                    dur = Feasibility.proc_time(g, o, s)
                    timefit_mask[(oid, sid)] = Feasibility.time_fit(o, s, dur, est)

        return ops, slots, prec_mask, elig_mask, timefit_mask
