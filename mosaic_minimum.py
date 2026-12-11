"""Find a small set of tile colors that satisfies single- and two-color matches."""

from functools import reduce
from operator import and_, or_
from time import monotonic


_GREEDY_SECONDS = 0.3
_SEARCH_SECONDS = 3.0


def _essential_options(options):
    """Keep a single-color match in place of pairs containing that color."""
    singles = reduce(or_, (mask for mask in options if mask.bit_count() == 1), 0)
    return tuple(sorted(
        (mask for mask in options if mask.bit_count() == 1 or not mask & singles),
        key=lambda mask: (mask.bit_count(), mask),
    ))


def _greedy_cover(rules, palette, deadline):
    selected = palette
    while palette and monotonic() < deadline:
        # Try dropping lower-priority colors first.
        bit = 1 << (palette.bit_length() - 1)
        palette ^= bit
        candidate = selected ^ bit
        if all(any(mask & candidate == mask for mask in options) for options in rules):
            selected = candidate
    return selected


def _completions(options, selected, capacity):
    """Return the distinct additions for a rule, or an empty tuple if covered."""
    missing = set()
    for mask in options:
        addition = mask & ~selected
        if not addition:
            return ()
        if addition.bit_count() <= capacity:
            missing.add(addition)
    if not missing:
        return None
    return _essential_options(missing)


def _can_improve(pending, capacity):
    # Disjoint groups of eligible colors must each pay their own minimum cost.
    used = 0
    cost = 0
    for options in pending:
        available = reduce(or_, options, 0)
        if not available & used:
            used |= available
            cost += options[0].bit_count()
            if cost > capacity:
                return False
    return True


def _search(rules, best, deadline):
    pending_states = [0]
    visited = set()
    while pending_states:
        if monotonic() >= deadline:
            return best, False
        selected = pending_states.pop()
        capacity = best.bit_count() - selected.bit_count() - 1
        if capacity < 0 or selected in visited:
            continue
        visited.add(selected)

        pending = []
        forced = 0
        for rule in rules:
            additions = _completions(rule, selected, capacity)
            if additions is None:
                break
            if additions:
                pending.append(additions)
                forced |= reduce(and_, additions)
        else:
            if not pending:
                best = selected
            elif forced:
                pending_states.append(selected | forced)
            else:
                pending.sort(key=lambda options: (len(options), -options[0].bit_count()))
                if _can_improve(pending, capacity):
                    pending_states.extend(selected | mask for mask in reversed(pending[0]))
    return best, True


def minimum_cover(rules):
    """Return selected indices and whether their minimum count was proved.

    Each rule lists sufficient palette choices as bit masks with one or two set
    bits. The result always satisfies every rule, including when the bounded
    search returns its best feasible palette before proving optimality.
    """
    if not rules:
        return [], True

    rules = sorted((_essential_options(set(rule)) for rule in rules), key=len)
    if not rules[0]:
        raise ValueError("Every color needs at least one palette match.")
    palette = reduce(or_, (mask for rule in rules for mask in rule), 0)
    best = _greedy_cover(rules, palette, monotonic() + _GREEDY_SECONDS)
    best, optimal = _search(rules, best, monotonic() + _SEARCH_SECONDS)
    indices = []
    while best:
        bit = best & -best
        indices.append(bit.bit_length() - 1)
        best ^= bit
    return indices, optimal
