# FJSP_Spanish_Pilot/graph/obs_builder.py
from dataclasses import dataclass
from typing import Dict, List
import torch

from FJSP_Spanish_Pilot.environment.nodes import OpStatus, Time
from FJSP_Spanish_Pilot.environment.dynamicGraph import DynamicGraph


@dataclass
class ObsPack:
    now: Time
    # action space for WAITING ops
    op_ids: List[str]
    slot_ids: List[str]
    op_feats: torch.Tensor      # [O, d_op]
    slot_feats: torch.Tensor    # [S, d_slot]
    action_ids: torch.Tensor    # [A,2] (op_idx, slot_idx)
    valid_mask: torch.Tensor    # [A] bool
    O: int
    S: int
    # meta for HeteroData building
    all_op_ids: List[str]       # all ops (waiting/scheduled/running/done)
    machine_ids: List[str]
    provider_ids: List[str]
    part_ids: List[str]
    # maps for quick indexing
    idx_maps: Dict[str, Dict[str, int]]


class ObservationBuilder:
    """
    1) build() -> ObsPack with flat action map (WAITING ops x S slots).
    2) build_heterodata() -> HeteroData with 5 node-types & and edges.
    """
    def __init__(self, mask_builder):
        self.mb = mask_builder

    # -----------------------
    # Feature helpers 
    # -----------------------
    def _op_feature(self, g: DynamicGraph, oid: str, now: Time) -> torch.Tensor:
        o = g.operations[oid]
        part = g.parts[o.part_id]
        total_steps = len(g.part_ops[o.part_id])
        remaining = total_steps - o.step_idx
        priority = float(getattr(part, "priority", 1.0))
        due_min = getattr(part, "due_min", None)
        slack = (due_min - now) if (due_min is not None) else 0.0
        return torch.tensor(
            [o.earliest_start, float(o.step_idx), float(remaining), priority, float(slack)],
            dtype=torch.float32,
        )

    def _slot_feature(self, g: DynamicGraph, sid: str, now: Time) -> torch.Tensor:
        s = g.slots[sid]
        dist = max(0.0, s.start - now)
        return torch.tensor([s.start, s.end, s.length, dist], dtype=torch.float32)

    def _machine_feature(self, g: DynamicGraph, mid: str) -> torch.Tensor:
        m = g.machines[mid]
        cap_count = float(len(m.capabilities))
        util = 0.0  # TODO: real utilization from calendar
        return torch.tensor([cap_count, util], dtype=torch.float32)

    def _provider_feature(self, g: DynamicGraph, pid: str) -> torch.Tensor:
        count = sum(1 for m in g.machines.values() if m.provider_id == pid)
        return torch.tensor([float(count)], dtype=torch.float32)

    def _part_feature(self, g: DynamicGraph, pid: str, now: Time) -> torch.Tensor:
        p = g.parts[pid]
        nops = len(g.part_ops[pid])
        slack = (p.due_min - now) if (getattr(p, "due_min", None) is not None) else 0.0
        return torch.tensor([float(nops), float(p.priority), float(slack)], dtype=torch.float32)

    # -----------------------
    # Main: build ObsPack (flat action space)
    # -----------------------
    def build(self, g: DynamicGraph, now: Time) -> ObsPack:
        # IDs
        waiting_op_ids = [oid for oid, o in g.operations.items() if o.status == OpStatus.WAITING]
        slot_ids = list(g.slots.keys())
        all_op_ids = list(g.operations.keys())
        machine_ids = list(g.machines.keys())
        provider_ids = list(g.providers.keys())
        part_ids = list(g.parts.keys())

        # masks for  WAITING ops
        ops_m, slots_m, prec, elig, timefit = self.mb.build(g, now)
       
        assert ops_m == waiting_op_ids and slots_m == slot_ids, "ID ordering mismatch in ObservationBuilder.build"

        # flat action map
        action_ids, valid = [], []
        for i, oid in enumerate(waiting_op_ids):
            for j, sid in enumerate(slot_ids):
                action_ids.append((i, j))
                v = 1 if (prec[oid] and elig[(oid, sid)] and timefit[(oid, sid)]) else 0
                valid.append(v)

        action_ids = torch.tensor(action_ids, dtype=torch.long)
        valid_mask = torch.tensor(valid, dtype=torch.bool)

        # features
        op_feats = torch.stack([self._op_feature(g, oid, now) for oid in waiting_op_ids]) if waiting_op_ids else torch.zeros(0,5)
        slot_feats = torch.stack([self._slot_feature(g, sid, now) for sid in slot_ids]) if slot_ids else torch.zeros(0,4)

        # index maps for HeteroData build
        idx_maps = {
            "op": {oid: i for i, oid in enumerate(all_op_ids)},
            "op_waiting": {oid: i for i, oid in enumerate(waiting_op_ids)},
            "slot": {sid: i for i, sid in enumerate(slot_ids)},
            "machine": {mid: i for i, mid in enumerate(machine_ids)},
            "provider": {pid: i for i, pid in enumerate(provider_ids)},
            "part": {pid: i for i, pid in enumerate(part_ids)},
        }

        return ObsPack(
            now=now,
            op_ids=waiting_op_ids,
            slot_ids=slot_ids,
            op_feats=op_feats,
            slot_feats=slot_feats,
            action_ids=action_ids.view(-1,2),
            valid_mask=valid_mask.view(-1),
            O=len(waiting_op_ids), S=len(slot_ids),
            all_op_ids=all_op_ids,
            machine_ids=machine_ids,
            provider_ids=provider_ids,
            part_ids=part_ids,
            idx_maps=idx_maps
        )

    # -----------------------
    # Build full HeteroData 
    # -----------------------
    def build_heterodata(self, g: DynamicGraph, obs: ObsPack):
        from torch_geometric.data import HeteroData
        data = HeteroData()

        # ----- node features -----
        op_all_feats = torch.stack([self._op_feature(g, oid, obs.now) for oid in obs.all_op_ids]) if obs.all_op_ids else torch.zeros(0,5)
        data['op'].x = op_all_feats
        data['slot'].x = obs.slot_feats

        mach_feats = torch.stack([self._machine_feature(g, mid) for mid in obs.machine_ids]) if obs.machine_ids else torch.zeros(0,2)
        prov_feats = torch.stack([self._provider_feature(g, pid) for pid in obs.provider_ids]) if obs.provider_ids else torch.zeros(0,1)
        part_feats = torch.stack([self._part_feature(g, pid, obs.now) for pid in obs.part_ids]) if obs.part_ids else torch.zeros(0,3)

        data['machine'].x  = mach_feats
        data['provider'].x = prov_feats
        data['part'].x     = part_feats

        idx = obs.idx_maps

        # 1) precedence: op -> op
        prec_src, prec_dst = [], []
        for oid in obs.all_op_ids:
            o = g.operations[oid]
            if o.step_idx > 0:
                prev_oid = g.part_ops[o.part_id][o.step_idx - 1]
                i = idx['op'][prev_oid]; j = idx['op'][oid]
                prec_src.append(i); prec_dst.append(j)
        data['op','prec','op'].edge_index = torch.tensor([prec_src, prec_dst], dtype=torch.long) if prec_src else torch.empty(2,0, dtype=torch.long)

        # 2) candidate: op <-> slot (only valid )
        cand_src, cand_dst = [], []
        for a, (i_wait, j) in enumerate(obs.action_ids.tolist()):
            if obs.valid_mask[a].item():
                oid = obs.op_ids[i_wait]
                i_global = idx['op'][oid]
                cand_src.append(i_global); cand_dst.append(j)
        data['op','cand','slot'].edge_index = torch.tensor([cand_src, cand_dst], dtype=torch.long) if cand_src else torch.empty(2,0, dtype=torch.long)

        # 3) slot next (per machine)
        ss_src, ss_dst = [], []
        for mid, sids in g.machine_slots.items():
            ordered = sorted(sids, key=lambda s: g.slots[s].start)
            for a, b in zip(ordered, ordered[1:]):
                if a in idx['slot'] and b in idx['slot']:
                    ss_src.append(idx['slot'][a]); ss_dst.append(idx['slot'][b])
        data['slot','next','slot'].edge_index = torch.tensor([ss_src, ss_dst], dtype=torch.long) if ss_src else torch.empty(2,0, dtype=torch.long)

        # 4) slot -> machine (of)
        so_src, so_dst = [], []
        for sid in obs.slot_ids:
            mid = g.slots[sid].machine_id
            so_src.append(idx['slot'][sid]); so_dst.append(idx['machine'][mid])
        data['slot','of','machine'].edge_index = torch.tensor([so_src, so_dst], dtype=torch.long) if so_src else torch.empty(2,0, dtype=torch.long)

        # 5) machine -> provider (owned_by)
        mp_src, mp_dst = [], []
        for mid in obs.machine_ids:
            pid = g.machines[mid].provider_id
            mp_src.append(idx['machine'][mid]); mp_dst.append(idx['provider'][pid])
        data['machine','owned_by','provider'].edge_index = torch.tensor([mp_src, mp_dst], dtype=torch.long) if mp_src else torch.empty(2,0, dtype=torch.long)

        # 6) part -> op (has)
        po_src, po_dst = [], []
        for pid, oids in g.part_ops.items():
            for oid in oids:
                po_src.append(idx['part'][pid]); po_dst.append(idx['op'][oid])
        data['part','has','op'].edge_index = torch.tensor([po_src, po_dst], dtype=torch.long) if po_src else torch.empty(2,0, dtype=torch.long)
        
        # 7)reverse: op -> part
        op2part_src, op2part_dst = po_dst, po_src
        data['op','of_part','part'].edge_index = torch.tensor([op2part_src, op2part_dst], dtype=torch.long) \
            if len(op2part_src) else torch.empty(2,0, dtype=torch.long)

        # 8)reverse: machine -> slot (has_slot) from slot->machine (of)
        data['machine','has_slot','slot'].edge_index = torch.tensor([so_dst, so_src], dtype=torch.long) \
            if len(so_src) else torch.empty(2,0, dtype=torch.long)

        # 9)reverse: provider -> machine (owns) from machine->provider (owned_by)
        data['provider','owns','machine'].edge_index = torch.tensor([mp_dst, mp_src], dtype=torch.long) \
            if len(mp_src) else torch.empty(2,0, dtype=torch.long)
        
        for nt in data.node_types:
            N = int(data[nt].x.size(0))
            data[nt].batch = torch.zeros(N, dtype=torch.long)
            
        data.meta = {
            "now": obs.now,
            "idx_maps": idx,
            "ids": {
                "op_all": obs.all_op_ids, "op_waiting": obs.op_ids,
                "slot": obs.slot_ids, "machine": obs.machine_ids,
                "provider": obs.provider_ids, "part": obs.part_ids
            }
        }
        return data
