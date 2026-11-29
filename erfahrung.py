"""erfahrung.py - Eigene Erfahrung jedes Modells (fuer Tab 🧩 Modelle: Modell gegen seine eigenen Quoten)

Aus den ehrlichen Backtests (jede Woche neu gelernt, jedes Spiel nur mit Daten VOR dem Spiel, seit 07/2025):
je Modell, Markt, Ausgang und Bereich der eigenen Wahrscheinlichkeit (0-10 %, 10-20 % ...):
  [Anzahl, Summe der eigenen %, Treffer]
Nur Spiele VOR der Grenze (= erster angezeigter Tag) - die Seite zaehlt die Tage danach aus dem Archiv dazu,
so wird nichts doppelt gezaehlt und kein Tag sieht sein eigenes Ergebnis.
Die Rechenregeln sind 1:1 dieselben wie auf der Seite (msVec / msWin / torVec / torWin)."""
import math

import pandas as pd

BIN = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 101]
MK = {"x1": 3, "x": 3, "ou": 2, "h2": 2, "bts": 2, "bts2": 2, "w1": 3, "w2": 3, "ht": 3, "ht2a": 3, "fg": 2, "ng2": 2}


def prog_aus_bt(sp):
    """Backtest-Prognose der engine -> gleiches Format wie prog auf der Seite."""
    p = sp.get("p") or {}
    try:
        out = {"p1": p["1"] * 100, "px": p["X"] * 100, "p2": p["2"] * 100, "ue25": p["Ü2.5"] * 100, "bts": p["BTS"] * 100}
    except Exception:
        return None
    out["ht"] = [x * 100 for x in p["HT"]] if p.get("HT") else None
    out["ht2"] = [x * 100 for x in p["HT2"]] if p.get("HT2") else None
    if p.get("CSH"):
        out["h1o05"] = (1 - p["CSH"].get("0:0", 0)) * 100
    if p.get("CS2"):
        out["h2o05"] = (1 - p["CS2"].get("0:0", 0)) * 100
    out["xg"] = sp.get("xg")
    return out


def _dc(v):
    return [v[0] + v[1], v[1] + v[2], v[0] + v[2]] if v else None


def _n3(v):
    return v if v and all(x is not None for x in v) else None


def tor_vec(mk, p):
    xg = p.get("xg")
    if not xg or xg[0] is None:
        return None
    h, a = xg
    if mk == "ng2":
        if p.get("h2o05") is None:
            return None
        t = -math.log(max(1e-6, 1 - p["h2o05"] / 100))
        sh = (h + a) or 1
        h, a = t * h / sh, t * a / sh
    l = h + a
    if l <= 0:
        return None
    g = 1 - math.exp(-l)
    return [h / l * g * 100, a / l * g * 100]


def ms_vec(mk, p):
    if mk == "x1":
        return _n3([p.get("p1"), p.get("px"), p.get("p2")])
    if mk == "x":
        return _dc(_n3([p.get("p1"), p.get("px"), p.get("p2")]))
    if mk == "ou":
        return None if p.get("ue25") is None else [p["ue25"], 100 - p["ue25"]]
    if mk == "h2":
        return None if p.get("h2o05") is None else [p["h2o05"], 100 - p["h2o05"]]
    if mk == "bts":
        return None if p.get("bts") is None else [p["bts"], 100 - p["bts"]]
    if mk == "bts2":
        if p.get("h2o05") is None or not p.get("xg"):
            return None
        t = -math.log(max(1e-6, 1 - p["h2o05"] / 100))
        sh = (p["xg"][0] + p["xg"][1]) or 1
        v = (1 - math.exp(-t * p["xg"][0] / sh)) * (1 - math.exp(-t * p["xg"][1] / sh)) * 100
        return [v, 100 - v]
    if mk == "w1":
        return list(p["ht"]) if p.get("ht") else None
    if mk == "w2":
        return list(p["ht2"]) if p.get("ht2") else None
    if mk == "ht":
        return _dc(_n3(p.get("ht") or [None]))
    if mk == "ht2a":
        return _dc(_n3(p.get("ht2") or [None]))
    if mk in ("fg", "ng2"):
        return tor_vec(mk, p)
    return None


def _sg(a, b):
    return "1" if a > b else "X" if a == b else "2"


def tor_win(mk, k, r):
    want = "a" if k else "h"
    h, a, hh, ha = r
    if mk == "fg":
        if h + a == 0:
            return False
        if a == 0:
            return want == "h"
        if h == 0:
            return want == "a"
        if hh is None:
            return None
        if hh + ha > 0:
            if ha == 0:
                return want == "h"
            if hh == 0:
                return want == "a"
            return None
        h2, a2 = h - hh, a - ha
        if a2 == 0:
            return want == "h"
        if h2 == 0:
            return want == "a"
        return None
    if hh is None:
        return None
    h2, a2 = h - hh, a - ha
    if h2 + a2 == 0:
        return False
    if a2 == 0:
        return want == "h"
    if h2 == 0:
        return want == "a"
    return None


def ms_win(mk, k, r):
    h, a, hh, ha = r
    e = _sg(h, a)
    if mk in ("fg", "ng2"):
        return tor_win(mk, k, r)
    if mk == "x1":
        return e == ["1", "X", "2"][k]
    if mk == "x":
        return e != "2" if k == 0 else e != "1" if k == 1 else e != "X"
    if mk == "ou":
        return (h + a > 2) == (k == 0)
    if mk == "bts":
        return (h > 0 and a > 0) == (k == 0)
    if hh is None:
        return None
    h1 = _sg(hh, ha)
    h2, a2 = h - hh, a - ha
    e2 = _sg(h2, a2)
    if mk == "h2":
        return (h2 + a2 > 0) == (k == 0)
    if mk == "bts2":
        return (h2 > 0 and a2 > 0) == (k == 0)
    if mk == "w1":
        return h1 == ["1", "X", "2"][k]
    if mk == "w2":
        return e2 == ["1", "X", "2"][k]
    if mk == "ht":
        return h1 != "2" if k == 0 else h1 != "1" if k == 1 else h1 != "X"
    if mk == "ht2a":
        return e2 != "2" if k == 0 else e2 != "1" if k == 1 else e2 != "X"
    return None


def zaehle(spiele_progs):
    """[(prog, (h, a, hh, ha))] -> {mk: [[[n, psum, hits] je Bereich] je Ausgang]}"""
    C = {mk: [[[0, 0.0, 0] for _ in BIN[:-1]] for _ in range(n)] for mk, n in MK.items()}
    for p, r in spiele_progs:
        for mk, n in MK.items():
            try:
                v = ms_vec(mk, p)
            except Exception:
                v = None
            if not v or any(x is None for x in v) or len(v) != n:
                continue
            for k in range(n):
                w = ms_win(mk, k, r)
                if w is None:
                    continue
                x = v[k]
                b = next((i for i in range(len(BIN) - 1) if BIN[i] <= x < BIN[i + 1]), None)
                if b is None:
                    continue
                c = C[mk][k][b]
                c[0] += 1
                c[1] += x
                c[2] += 1 if w else 0
    for mk in C:
        for k in range(len(C[mk])):
            C[mk][k] = [[c[0], round(c[1], 1), c[2]] for c in C[mk][k]]
    return C


def berechne(bt, grenze, log=print):
    """bt: {modell_id: [Backtest-Spiele der engine]} -> {modell_id: Zaehlung} (nur Spiele vor grenze)"""
    g = pd.Timestamp(grenze)
    out = {}
    for mid, spiele in bt.items():
        L = []
        for sp in spiele or []:
            if pd.Timestamp(sp["Date"]) >= g:
                continue
            p = prog_aus_bt(sp)
            if not p:
                continue
            hh = ha = None
            if sp.get("HT"):
                try:
                    hh, ha = (int(x) for x in str(sp["HT"]).split(":"))
                except Exception:
                    pass
            L.append((p, (int(sp["HG"]), int(sp["AG"]), hh, ha)))
        if L:
            out[mid] = {"n": len(L), "c": zaehle(L)}
    log(f"   Erfahrung: {len(out)} Modelle, je bis zu {max((v['n'] for v in out.values()), default=0)} Spiele vor {g.date()}")
    return out
