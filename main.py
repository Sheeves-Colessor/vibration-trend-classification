#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads <id>.in (a JSON line with "timestamps" and "values") from MAKEFUN_INPUT_DIR
(default /input) and writes <id>.out (a JSON line with "label" and "onset_time")
into MAKEFUN_OUTPUT_DIR (default /output).

Standard library only, Python 3.13.
"""

import bisect
import json
import os


def med(xs):
    """Median of a list."""
    n = len(xs)
    if n == 0:
        return 0.0
    s = sorted(xs)
    h = n // 2
    return s[h] if n % 2 else 0.5 * (s[h - 1] + s[h])


def mad(xs, c):
    """Median absolute deviation around c."""
    return med([abs(x - c) for x in xs])


def segment(v):
    """Split the readings into inactive periods, glitches and usable readings.

    A reading far below the operating level that sits in a long low run is an
    inactive period and is dropped outright.  A lone low reading is a glitch:
    its timestamp still counts as an active reading, but its value is ignored.
    """
    n = len(v)
    m = med(v)
    upper = [x for x in v if x >= m]
    g = med(upper) if upper else m
    thr = 0.3 * g
    cand = [x < thr for x in v]
    inactive = [False] * n
    i = 0
    while i < n:
        if not cand[i]:
            i += 1
            continue
        j = i
        while j < n and cand[j]:
            j += 1
        if j - i >= 2:
            ctx = [v[k] for k in range(max(0, i - 5), i)]
            ctx += [v[k] for k in range(j, min(n, j + 5))]
            # a floor period sits far below its surroundings and below the level
            # of the series as a whole; a low regime before a big step does not
            lvl = med(v[i:j])
            if ctx and lvl < 0.15 * med(ctx) and lvl < 0.2 * m:
                for k in range(i, j):
                    inactive[k] = True
        i = j
    glitch = [False] * n
    for k in range(n):
        if inactive[k] or not cand[k]:
            continue
        nb = []
        for d in (-3, -2, -1, 1, 2, 3):
            j = k + d
            if 0 <= j < n and not inactive[j] and not cand[j]:
                nb.append(v[j])
        if len(nb) >= 2 and v[k] < 0.5 * med(nb):
            glitch[k] = True
    usable = [k for k in range(n) if not inactive[k] and not glitch[k]]
    return inactive, usable


def smooth(v, idx):
    """Rolling median (five readings) over the usable readings."""
    S = []
    n = len(idx)
    for i in range(n):
        lo = i - 2
        if lo < 0:
            lo = 0
        hi = i + 3
        if hi > n:
            hi = n
        S.append(med([v[idx[j]] for j in range(lo, hi)]))
    return S


def baseline(S, k):
    """Robust level and noise scale of the first k smoothed readings."""
    seg = S[:k]
    b = med(seg)
    noise = mad(seg, b)
    return b, max(3 * noise, 0.10 * b), noise


def detect(S, lvl):
    """Indices where the smoothed series departs from the baseline for good."""
    m = len(S)
    out = []
    for i in range(m):
        if S[i] <= lvl:
            continue
        nxt = S[i + 1:min(m, i + 9)]
        # a departure has to hold: the level stays up for a while after it
        if len(nxt) >= 4 and med(nxt) <= lvl:
            continue
        out.append(i)
    return out


def shape(S, c, b, lvl, noise):
    """Label of a confirmed change, from the shape after the onset."""
    post = S[c:]
    n = len(post)
    third = max(1, n // 3)
    m1 = med(post[:third])
    m2 = med(post[third:2 * third])
    tail = post[2 * third:] if n > 2 * third else post[-third:]
    m3 = med(tail)
    tnoise = mad(tail, m3)
    peak = max(m1, m2, m3)
    # an elevation that comes back towards the earlier baseline is a spike
    if peak > lvl and (peak - m3) > max(0.5 * (peak - b), 2.5 * tnoise):
        return "spike_recovery"
    # a baseline that keeps climbing through the end is a sustained rise
    if (m3 - m2) > max(0.15 * (m2 - b), 3 * noise):
        return "sustained_rise"
    return "step_stable"


def tail_departure(t, v, usable, active):
    """A clear upward departure in the last readings only (rule C).

    Two to five elevated readings at the very end, close enough to the last
    reading for the departure to be a tail effect rather than a change.
    """
    n = len(usable)
    if n < 8:
        return False
    prev = med([v[usable[i]] for i in range(max(0, n - 12), n - 2)])
    if prev <= 0:
        return False
    k = n - 1
    while k > 0 and v[usable[k]] > 1.2 * prev:
        k -= 1
    first = k + 1
    count = n - first
    if count < 2 or count > 5:
        return False
    # a restart transient decays back down, it is not an upward departure
    if v[usable[n - 1]] < 0.8 * v[usable[first]]:
        return False
    # the last active reading before the departure
    before = [x for x in active if x < usable[first]]
    if not before:
        return False
    mid = 0.5 * (t[before[-1]] + t[usable[first]])
    return t[active[-1]] - mid < 7


def classify(t, v):
    """The label and the onset time of one case."""
    n = len(t)
    inactive, usable = segment(v)
    active = [k for k in range(n) if not inactive[k]]
    if len(active) < 15:
        return "insufficient_data", None
    if t[active[-1]] - t[active[0]] < 14:
        return "insufficient_data", None
    if len(usable) < 3:
        return "insufficient_data", None

    S = smooth(v, usable)
    m = len(S)
    b, thr, noise = baseline(S, max(8, min(30, m // 3)))
    cands = detect(S, b + thr)
    # A departure in the last stretch may be a slow drift rather than a change:
    # re-derive the baseline from the readings before it and see whether it holds.
    for _ in range(2):
        if not cands:
            break
        c = cands[0]
        if c < m - max(4, m // 5):
            break
        b2, thr2, noise = baseline(S, max(4, c - 2))
        cands2 = detect(S, b2 + thr2)
        if not cands2:
            b, thr, cands = b2, thr2, cands2
            break
        if cands2[0] > c:
            b, thr, cands = b2, thr2, cands2
        else:
            break
    lvl = b + thr
    if not cands:
        return "no_change", None

    # blocks of elevated smoothed values, and the raw readings inside them
    bstart = [0] * m
    for k in range(m):
        if k > 0 and S[k] > lvl and S[k - 1] > lvl:
            bstart[k] = bstart[k - 1]
        else:
            bstart[k] = k
    above = [-1] * m
    nxt = -1
    for k in range(m - 1, -1, -1):
        if v[usable[k]] > lvl:
            nxt = k
        above[k] = nxt
    below = [-1] * m
    prv = -1
    for k in range(m):
        below[k] = prv
        if v[usable[k]] <= lvl:
            prv = k

    pos = {}
    for p, k in enumerate(active):
        pos[k] = p
    active_t = [t[k] for k in active]
    for c in cands:
        j0 = bstart[c]
        # the first raw reading that is clearly above the level, close to where
        # the smoothed series left the baseline
        first = above[j0]
        if first < 0 or first > c + 3:
            first = j0
        last = below[first]
        p = pos[usable[first]]
        # the onset is only known to within a few days, so the readings after it
        # are read with that slack
        i0 = bisect.bisect_left(active_t, t[usable[first]] - 4.0)
        pre_ok = p >= 6 and active_t[p - 1] - active_t[0] >= 10
        post_ok = (len(active) - i0 >= 7 and active_t[-1] - active_t[i0] >= 14)
        if pre_ok and post_ok:
            if last >= 0:
                onset = 0.5 * (t[usable[last]] + t[usable[first]])
            else:
                onset = t[usable[first]]
            return shape(S, c, b, lvl, noise), onset
        if post_ok:
            # the readings before the onset are too few: a transient, keep looking
            continue
        return "insufficient_data", None
    if tail_departure(t, v, usable, active):
        return "insufficient_data", None
    return "no_change", None


def main():
    ind = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    outd = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        os.makedirs(outd, exist_ok=True)
    except OSError:
        pass
    try:
        names = sorted(os.listdir(ind))
    except OSError:
        return
    for name in names:
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        try:
            with open(os.path.join(ind, name), "r", encoding="utf-8") as f:
                case = json.load(f)
            t = case["timestamps"]
            v = case["values"]
            label, onset = classify(t, v)
        except Exception:
            label, onset = "no_change", None
        out = {"label": label, "onset_time": onset}
        try:
            with open(os.path.join(outd, stem + ".out"), "w", encoding="utf-8") as f:
                f.write(json.dumps(out, ensure_ascii=False) + "\n")
        except OSError:
            pass


if __name__ == "__main__":
    main()
