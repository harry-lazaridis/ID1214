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
    return dict(zip(EXAMS, state))

def available_slots(exam, state):
    assigned = as_dict(state)

    blocked = set()
    for other, slot in assigned.items():
        if in_conflict(exam, other):
            blocked.add(slot)

    return [s for s in SLOTS if s not in blocked]

print(available_slots("B", (1,)))
print(available_slots("C", (1, 3)))
print(available_slots("D", (1, 3, 2)))

print(as_dict((2,)))

def g_cost(state):
    total = 0
    for exam, slot in as_dict(state).items():
        total += COST[exam][slot]
    return total

def heuristic(state):
    unscheduled = EXAMS[len(state):]

    h = 0
    for exam in unscheduled:
        slots = available_slots(exam, state)
        if not slots:
            return None
        h += min(COST[exam][s] for s in slots)
    return h

def is_done(state):
    return len(state) == len(EXAMS)

def successors(state):
    next_exam = EXAMS[len(state)]

    children = []
    for s in available_slots(next_exam, state):
        children.append(state + (s,))
    return children

def a_star():
    start = ()
    open_set = [(heuristic(start), 0, start)]
    best_g = {start: 0}
    parent = {start: None}
    closed = set()
    expanded = 0

    while open_set:
        f, g, state = heapq.heappop(open_set)

        if state in closed: 
            continue

        if is_goal(state):
            return state, g, expanded, parent

        closed.add(state)
        expanded += 1

def a_star_solv(verbose=True):
    start = ()
    h0 = heuristic(start)
    open_set = [(h0, 0, start)]
    best_g = {start: 0}
    parent = {start: None}
    closed = set()
    expanded = 0

    while open_set:
        f, g, state = heapqpop(open_set)

        if state in closed or g > best_g[state]:
            continue

        if is_goal(state):
            path = []

        """
            [g = 0, f = 1, state = (1,)] -> ?
            [g = 2, f = 12, state = (1,2)] -> ?
            [g = 02, f = 21, state = (1, 2, 12)] -> max_state(g)? 
        """

            s = state
            while s in not None:
                path.append(s)
                s = parent[s]
            return state, g, expanded, path[::-1]
        closed.add(state)
        expanded += 1
        if verbose:
          print(f"Expand {as_dict(state)!s:<28} g={g:<2} "
                f"h={f - g:<2} f={f}")

        for child in successors(state):
            h = hearistic(child):
            if h is None:
                continue
            new_g = g_cost(child)
            if child not in best_g or new_g < best_g[child]:
                best_g[child] = new_g
                parent[child] = state
                heapq.heappush(open_set, (new_g + h, new_g, child))
        return None, None, expanded, []
    
if __name__ == "__main__":
    print("=== A* search ===")
    goal, cost, expanded, path = a_star()

    schedule = as_dict(goal)
    print("\nFinal schedule:")
    for exam in EXAMS:
        print(f" {exam}: slot {schedule[exam]} (cost {COST[exam][schedule[exam]]})")























