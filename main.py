#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads <id>.in (a JSON line with "timestamps" and "values") from MAKEFUN_INPUT_DIR
(default /input) and writes <id>.out (a JSON line with "label" and "onset_time")
into MAKEFUN_OUTPUT_DIR (default /output).

Standard library only, Python 3.13.
"""

import json
import os

LABELS = ("sustained_rise", "step_stable", "spike_recovery", "no_change", "insufficient_data")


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
            if ctx and med(v[i:j]) < 0.25 * med(ctx):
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
    return b, max(3 * mad(seg, b), 0.10 * b)


def detect(S, lvl):
    """Indices where the smoothed series departs from the baseline for good."""
    m = len(S)
    out = []
    for i in range(m):
        if S[i] <= lvl:
            continue
        nxt = S[i + 1:min(m, i + 4)]
        if nxt and med(nxt) <= lvl:
            continue
        out.append(i)
    return out


def shape(t, v, usable, S, c, b, noise):
    """Label of a confirmed change, from the shape after the onset."""
    m = len(usable)
    post = S[c:]
    peak = max(post)
    end = med(post[-min(5, len(post)):])
    if end <= b + 0.5 * (peak - b):
        return "spike_recovery"
    half = c + (m - c) // 2
    xs = [(t[usable[i]], S[i]) for i in range(half, m)]
    rise = 0.0
    if len(xs) >= 4:
        n = len(xs)
        mx = sum(p[0] for p in xs) / n
        my = sum(p[1] for p in xs) / n
        den = sum((p[0] - mx) ** 2 for p in xs)
        if den > 0:
            rise = (sum((p[0] - mx) * (p[1] - my) for p in xs) / den) * (xs[-1][0] - xs[0][0])
    lvl = med(S[c:min(m, c + max(1, (m - c) // 3))])
    if rise > max(0.15 * (lvl - b), 3 * noise):
        return "sustained_rise"
    return "step_stable"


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
    b, thr = baseline(S, max(8, min(30, m // 3)))
    cands = detect(S, b + thr)
    # A candidate near the start may be a transient: re-derive the baseline from
    # the readings before it.  A candidate at the end may be a slow drift.
    for _ in range(4):
        if not cands or cands[0] < 5:
            break
        b2, thr2 = baseline(S, max(4, cands[0] - 2))
        cands2 = detect(S, b2 + thr2)
        if not cands2:
            b, thr, cands = b2, thr2, cands2
            break
        if cands2[0] < cands[0]:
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
    for c in cands:
        j0 = bstart[c]
        first = above[j0]
        if first < 0 or first > c:
            first = j0
        last = below[first]
        p = pos[usable[first]]
        pre = active[:p]
        post = active[p:]
        pre_ok = len(pre) >= 6 and t[pre[-1]] - t[pre[0]] >= 10
        post_ok = len(post) >= 7 and t[post[-1]] - t[post[0]] >= 14
        if pre_ok and post_ok:
            if last >= 0:
                onset = 0.5 * (t[usable[last]] + t[usable[first]])
            else:
                onset = t[usable[first]]
            return shape(t, v, usable, S, c, b, mad(S[:c], b)), onset
        if post_ok:
            # the readings before the onset are too few: a transient, keep looking
            continue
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
