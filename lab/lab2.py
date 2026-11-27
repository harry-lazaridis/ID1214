"""
Lab 2B: A* search for exam scheduling (ID1214).

State: tuple of slots assigned so far, in the fixed order A, B, C, D.
       e.g. (1, 3) means A -> slot 1, B -> slot 3.
"""

import heapq
from itertools import product

EXAMS = ["A", "B", "C", "D"]
SLOTS = [1, 2, 3]

CONFLICTS = {("A", "B"), ("A", "C"), ("B", "D")}

COST = {
    "A": {1: 1, 2: 3, 3: 4},
    "B": {1: 2, 2: 4, 3: 3},
    "C": {1: 3, 2: 1, 3: 2},
    "D": {1: 2, 2: 1, 3: 4},
}


def in_conflict(e1, e2):
    return (e1, e2) in CONFLICTS or (e2, e1) in CONFLICTS


def as_dict(state):
    """(1, 3) -> {'A': 1, 'B': 3}"""
    return dict(zip(EXAMS, state))


def available_slots(exam, state):
    """Slots for `exam` that do not clash with any already scheduled exam."""
    assigned = as_dict(state)
    return [
        s for s in SLOTS
        if all(not (in_conflict(exam, other) and slot == s)
               for other, slot in assigned.items())
    ]


def g_cost(state):
    """Path cost: sum of assignment costs so far."""
    return sum(COST[e][s] for e, s in zip(EXAMS, state))


def heuristic(state):
    """
    Sum over unscheduled exams of the cheapest slot that does not clash
    with exams already scheduled. Conflicts between two unscheduled exams
    are ignored, so this is a lower bound (admissible).
    Returns None if some unscheduled exam has no slot left (dead end).
    """
    h = 0
    for exam in EXAMS[len(state):]:
        slots = available_slots(exam, state)
        if not slots:
            return None
        h += min(COST[exam][s] for s in slots)
    return h


def is_goal(state):
    return len(state) == len(EXAMS)


def successors(state):
    """Assign the next unscheduled exam to each valid slot."""
    exam = EXAMS[len(state)]
    for s in available_slots(exam, state):
        yield state + (s,)


def a_star(verbose=True):
    start = ()
    h0 = heuristic(start)
    open_set = [(h0, 0, start)]          # (f, g, state)
    best_g = {start: 0}                  # best known g for each state
    parent = {start: None}
    closed = set()
    expanded = 0

    while open_set:
        f, g, state = heapq.heappop(open_set)

        if state in closed or g > best_g[state]:
            continue                     # stale queue entry

        if is_goal(state):
            path = []
            s = state
            while s is not None:
                path.append(s)
                s = parent[s]
            return state, g, expanded, path[::-1]

        closed.add(state)
        expanded += 1
        if verbose:
            print(f"Expand {as_dict(state)!s:<28} g={g:<2} "
                  f"h={f - g:<2} f={f}")

        for child in successors(state):
            h = heuristic(child)
            if h is None:                # unscheduled exam has no slot
                continue
            new_g = g_cost(child)
            if child not in best_g or new_g < best_g[child]:
                best_g[child] = new_g
                parent[child] = state
                heapq.heappush(open_set, (new_g + h, new_g, child))

    return None, None, expanded, []


def is_valid(schedule):
    return all(schedule[a] != schedule[b] for a, b in CONFLICTS)


def brute_force():
    """Check every one of the 3^4 = 81 full assignments."""
    valid = []
    for slots in product(SLOTS, repeat=len(EXAMS)):
        sched = as_dict(slots)
        if is_valid(sched):
            valid.append((g_cost(slots), sched))
    valid.sort(key=lambda x: x[0])
    return valid


if __name__ == "__main__":
    print("=== A* search ===")
    goal, cost, expanded, path = a_star()

    schedule = as_dict(goal)
    print("\nFinal schedule:")
    for exam in EXAMS:
        print(f"  {exam}: slot {schedule[exam]}  (cost {COST[exam][schedule[exam]]})")
    print(f"Total cost: {cost}")
    print(f"States expanded: {expanded}")

    print("\nPath:", " -> ".join(str(as_dict(s)) for s in path))

    print("\n=== Task 3 checks ===")
    print("All exams assigned:", len(schedule) == 4)
    for a, b in sorted(CONFLICTS):
        print(f"{a} and {b} in different slots:", schedule[a] != schedule[b])
    print("Cost recomputed:", sum(COST[e][schedule[e]] for e in EXAMS) == cost)

    print("\n=== Task 4: brute-force verification ===")
    valid = brute_force()
    print(f"Valid schedules: {len(valid)} of {len(SLOTS) ** len(EXAMS)}")
    for c, sched in valid[:5]:
        print(f"  cost {c}: {sched}")
    best = valid[0][0]
    optimal = [s for c, s in valid if c == best]
    print(f"Minimum cost by brute force: {best} ({len(optimal)} schedule(s))")
    print("A* is optimal:", cost == best)
