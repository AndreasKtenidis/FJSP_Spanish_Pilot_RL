from typing import List, Tuple, Dict
from FJSP_Spanish_Pilot.environment.nodes import Time, Slot, Machine
from FJSP_Spanish_Pilot.environment.dynamicGraph import DynamicGraph


class Calendar:
    def __init__(self, windows: List[Tuple[Time, Time]]):
        # assume windows already in minutes from t0; sorted
        self.windows = sorted(windows, key=lambda w: w[0])
        self.bookings: List[Tuple[Time, Time]] = []

    def add_booking(self, start: Time, end: Time):
    # check for overlap of time windows:
        if start >= end:
            raise ValueError(f"Bad interval: start>=end ({start}, {end})")
        # check for already existing bookings:
        for bl, br in self.bookings:
            if not (end <= bl or start >= br):
                raise RuntimeError(f"Overlap booking [{start},{end}] with existing [{bl},{br}]")
        self.bookings.append((start, end))
        self.bookings.sort(key=lambda x: x[0])

    def free_gaps(self, now: Time) -> List[Tuple[Time, Time]]:
        gaps: List[Tuple[Time, Time]] = []
        for wl, wu in self.windows:
            l = max(wl, now)
            r = wu
            if l >= r:
                continue
            cursor = l
            for bl, br in self.bookings:
                if br <= cursor or bl >= r:
                    continue
                if bl > cursor:
                    gaps.append((cursor, bl))
                cursor = max(cursor, br)
                if cursor >= r:
                    break
            if cursor < r:
                gaps.append((cursor, r))
        return gaps

class SlotManager:
    def __init__(self, machine: Machine):
        self.machine = machine
        self.calendar = Calendar(machine.windows)
        self.slots: Dict[str, Slot] = {}

    def refresh_slots(self, now: Time) -> List[Slot]:
        self.slots.clear()
        gaps = self.calendar.free_gaps(now)
        out: List[Slot] = []
        for i, (l, u) in enumerate(gaps):
            sid = f"{self.machine.mid}#S{i}"
            s = Slot(sid=sid, machine_id=self.machine.mid, start=l, end=u)
            self.slots[sid] = s
            out.append(s)
        return out

    def book(self, start: Time, end: Time):
        self.calendar.add_booking(start, end)

class SlotRefresher:
    """
    Keeps a SlotManager per machine and updates graph.slots & graph.machine_slots.
    """
    def __init__(self, graph: DynamicGraph):
        self.graph = graph
        self.managers: Dict[str, SlotManager] = { mid: SlotManager(m) for mid, m in graph.machines.items() }

    def ensure_manager(self, mid: str):
        if mid not in self.managers:
            self.managers[mid] = SlotManager(self.graph.machines[mid])

    def refresh_all(self, now: Time):
        self.graph.slots.clear()
        self.graph.machine_slots.clear()
        for mid, m in self.graph.machines.items():
            self.ensure_manager(mid)
            slots = self.managers[mid].refresh_slots(now)
            self.graph.machine_slots[mid] = [s.sid for s in slots]
            for s in slots:
                self.graph.slots[s.sid] = s

    def book_and_refresh_machine(self, mid: str, start: Time, end: Time):
        self.ensure_manager(mid)
        mgr = self.managers[mid]
        mgr.book(start, end)
        slots = mgr.refresh_slots(end)
        self.graph.machine_slots[mid] = [s.sid for s in slots]
        # replace slots of this machine
        to_drop = [sid for sid, s in list(self.graph.slots.items()) if s.machine_id == mid]
        for sid in to_drop:
            self.graph.slots.pop(sid, None)
        for s in slots:
            self.graph.slots[s.sid] = s