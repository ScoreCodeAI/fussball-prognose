# ===== LSTM PRO2 · ein eigenes LSTM je Wettmarkt =====
# Jeder Markt hat sein eigenes Netz, eigene Einstellungen und eigene Dateien. Kein Markt sieht einen anderen.
# Das LSTM liest je Team die letzten Spiele der Reihe nach (Tore, Halbzeit, Schuesse, Ecken, Karten, Gegner, Ort).
# KEINE Buchmacher-Quoten, KEINE anderen Modelle als Eingabe.
#
#   python lstm.py lernen "ou;seq=10;neu=64;ep=30;sa=10;sch=1;lr=0.0005;dr=20;ba=128;tp=4"   (oder "alle;...")
#   python lstm.py tippen        -> nur neue Tipps mit den schon gelernten Netzen
#
# Zeitliche Trennung:  Lernen -> Einstell-Pruefung (180 Tage) -> End-Pruefung (letzte 365 Tage)
#   - Einstell-Pruefung: stoppt das Lernen rechtzeitig, zum Vergleichen von Einstellungen
#   - End-Pruefung: Spiele, die das Netz nie gesehen hat = ehrliche Trefferquote
#   - Danach lernt dasselbe Netz mit allen Spielen neu und macht die Tipps fuer kommende Spiele.
import gzip
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

HIER = os.path.dirname(os.path.abspath(__file__))
AUS = os.path.join(HIER, "docs", "lstm")
NETZE = os.path.join(HIER, "lstm_netze")
VAL_TAGE, TEST_TAGE, ZEIGE_TAGE, GEDULD = 180, 365, 45, 6

MAERKTE = {   # Name, Ausgaenge, genau ein Ausgang richtig?
    "x1": ("1X2", ["1", "X", "2"], True), "x": ("Doppelte Chance", ["1X", "X2", "12"], False),
    "ou": ("O/U 2,5", ["OVER 2,5", "UNDER 2,5"], True), "bts": ("Beide treffen", ["JA", "NEIN"], True),
    "bts2": ("Beide treffen 2. HZ", ["JA", "NEIN"], True), "w1": ("1. HZ 1X2", ["1", "X", "2"], True),
    "w2": ("2. HZ 1X2", ["1", "X", "2"], True), "ht": ("1. HZ Doppelte Chance", ["1X", "X2", "12"], False),
    "ht2a": ("2. HZ Doppelte Chance", ["1X", "X2", "12"], False), "h2": ("2. HZ O/U 0,5", ["OVER 0,5", "UNDER 0,5"], True),
    "fg": ("1. Tor", ["HEIM", "GAST"], False), "ng2": ("2. HZ nächstes Tor", ["HEIM", "GAST"], False)}
ERLAUBT = {"seq": [5, 8, 10, 15, 20, 30], "neu": [16, 32, 64, 128, 256], "ep": [10, 20, 30, 50, 80, 100],
           "sa": [1, 2, 3, 5, 7, 10], "sch": [1, 2, 3], "lr": [0.0001, 0.0005, 0.001, 0.003, 0.01],
           "dr": [0, 10, 20, 30, 40, 50], "ba": [32, 64, 128, 256, 512], "tp": [4, 8, 16, 32]}
STANDARD = {"seq": 10, "neu": 64, "ep": 30, "sa": 10, "sch": 1, "lr": 0.0005, "dr": 20, "ba": 128, "tp": 4}


def log(*a):
    print(*a, flush=True)


def werte_lesen(text):
    """'ou;seq=10;...' -> (Liste der Maerkte, Einstellungen). Nur erlaubte Werte."""
    teile = [t.strip() for t in text.strip().split(";") if t.strip()]
    markt = teile[0] if teile else "alle"
    if markt != "alle" and markt not in MAERKTE:
        sys.exit(f"❌ Unbekannter Markt: {markt[:20]!r}. Erlaubt: alle, {', '.join(MAERKTE)}")
    p = dict(STANDARD)
    for t in teile[1:]:
        k, _, v = t.partition("=")
        try:
            v = float(v) if k == "lr" else int(v)
        except ValueError:
            sys.exit(f"❌ Wert nicht lesbar: {t[:30]!r}")
        if k not in ERLAUBT or v not in ERLAUBT[k]:
            sys.exit(f"❌ Wert nicht erlaubt: {t[:30]!r}. Erlaubt fuer {k[:5]}: {ERLAUBT.get(k)}")
        p[k] = v
    return (list(MAERKTE) if markt == "alle" else [markt]), p


# ---------------- Daten ----------------
ROH = ["HG", "AG", "HTHG", "HTAG", "HS", "AS", "HST", "AST", "HC", "AC", "HF", "AF", "HY", "AY", "HR", "AR"]
TAUSCH = [1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14]     # dieselben Zahlen aus Sicht des Gastes


def historie():
    import daten
    H = daten.alle_spiele()
    H["Date"] = pd.to_datetime(H["Date"]).dt.normalize()
    return H


def aufbereiten(H, ab="2012-07-01"):
    H = H[H["Date"] >= pd.Timestamp(ab)].sort_values(["Date", "Div", "Home"], kind="stable").reset_index(drop=True)
    for c in ROH:
        H[c] = pd.to_numeric(H[c], errors="coerce") if c in H else np.nan
    return H


class Daten:
    """Alle Spiele als Zahlen + je Spiel die Zeilen der frueheren Spiele beider Teams.
    ziele = kommende Spiele (haengen hinten dran, haben kein Ergebnis und werden nie gelernt)."""

    def __init__(self, H, ziele=None, seq_max=30):
        self.nH = len(H)
        if ziele is not None and len(ziele):
            H = pd.concat([H, ziele], ignore_index=True)
        self.H = H
        n = len(H)
        heim, gast = H["Home"].values, H["Away"].values
        R = H[ROH].to_numpy(dtype=np.float32)
        tag = (H["Date"].values.astype("datetime64[D]").astype(np.int64)).astype(np.float32)
        saison = (H["Date"].dt.year - (H["Date"].dt.month < 7)).values
        # Zeile 2*i = Heimteam, 2*i+1 = Gastteam. Tabellenstand der Saison VOR dem Spiel: Punkte, Spiele, Tordifferenz
        tab, letzte, folge = {}, {}, {}
        Z = np.zeros((2 * n, 2 * len(ROH) + 9), np.float32)
        self.seq = np.zeros((2 * n, seq_max), np.int64)              # 0 = leer (Zeilen sind um 1 verschoben)
        puffer, akt = [], None

        def eintragen():
            for i in puffer:
                if i >= self.nH:
                    continue
                hg, ag = R[i, 0], R[i, 1]
                for j, (t, f, g) in enumerate(((heim[i], hg, ag), (gast[i], ag, hg))):
                    e = tab.setdefault((t, saison[i]), [0, 0, 0])
                    e[0] += 3 if f > g else 1 if f == g else 0
                    e[1] += 1
                    e[2] += f - g
                    folge.setdefault(t, []).append(2 * i + j + 1)
                    letzte[t] = tag[i]
        for i in range(n):
            if tag[i] != akt:                                       # erst nach dem Spieltag eintragen -> kein Blick voraus
                eintragen()
                puffer, akt = [], tag[i]
            puffer.append(i)
            st = [tab.get((t, saison[i]), [0, 0, 0]) for t in (heim[i], gast[i])]
            for j, t in enumerate((heim[i], gast[i])):
                r = R[i] if j == 0 else R[i, TAUSCH]
                ok = np.isfinite(r)
                pause = min(30.0, tag[i] - letzte[t]) if t in letzte else 30.0
                ich, er = st[j], st[1 - j]
                Z[2 * i + j] = [*np.where(ok, r, 0), *ok, 1 - j, pause / 10, *(v / s for v, s in zip(ich, (30, 20, 20))),
                                *(v / s for v, s in zip(er, (30, 20, 20))), 1]
                f = folge.get(t, [])[-seq_max:]
                if f:
                    self.seq[2 * i + j, -len(f):] = f
        self.Z, self.tag = Z, tag
        self.kontext = np.concatenate([Z[0::2, 2 * len(ROH):-1], Z[1::2, 2 * len(ROH):-1]], 1)
        self.anz = (self.seq > 0).sum(1).reshape(-1, 2).min(1)

    def labels(self, mk):
        """Ergebnis je Ausgang (1 richtig, 0 falsch) und Maske, ob das Ergebnis bekannt ist."""
        R = self.H[ROH[:4]].to_numpy(dtype=float)
        h, a, h1, a1 = R.T
        h2, a2 = h - h1, a - a1
        sieg = lambda x, y: np.stack([x > y, x == y, x < y], 1)
        dc = lambda x, y: np.stack([x >= y, x <= y, x != y], 1)
        jn = lambda b: np.stack([b, ~b], 1)
        ok, hz = np.isfinite(h), np.isfinite(h) & np.isfinite(h1)
        if mk in ("x1", "x", "ou", "bts"):
            return {"x1": sieg(h, a), "x": dc(h, a), "ou": jn(h + a > 2), "bts": jn((h > 0) & (a > 0))}[mk], ok
        if mk in ("w1", "w2", "ht", "ht2a", "h2", "bts2"):
            return {"w1": sieg(h1, a1), "w2": sieg(h2, a2), "ht": dc(h1, a1), "ht2a": dc(h2, a2),
                    "h2": jn(h2 + a2 > 0), "bts2": jn((h2 > 0) & (a2 > 0))}[mk], hz
        # 1. Tor: nur Spiele, bei denen es aus Halbzeit/Endstand eindeutig ist (sonst unbekannt -> nicht gelernt)
        klar2 = (h2 == 0) | (a2 == 0)
        n2 = np.stack([(h2 > 0) & (a2 == 0), (a2 > 0) & (h2 == 0)], 1)
        if mk == "ng2":
            return n2, hz & klar2
        t1 = h1 + a1 > 0
        klar1 = (h1 == 0) | (a1 == 0)
        n1 = np.stack([(h1 > 0) & (a1 == 0), (a1 > 0) & (h1 == 0)], 1)
        return np.where(t1[:, None], n1, n2), hz & np.where(t1, klar1, klar2)


# ---------------- Das Netz ----------------
class Netz(nn.Module):
    def __init__(self, n_team, n_liga, n_ein, n_kon, aus, p):
        super().__init__()
        self.team = nn.Embedding(n_team, p["tp"], padding_idx=0)     # lernbares Profil je Team
        self.liga = nn.Embedding(n_liga, 4)
        nn.init.normal_(self.team.weight, 0, 0.05)
        self.team.weight.data[0] = 0
        dr = p["dr"] / 100
        self.lstm = nn.LSTM(n_ein + p["tp"], p["neu"], num_layers=p["sch"], batch_first=True, dropout=dr if p["sch"] > 1 else 0)
        self.kopf = nn.Sequential(nn.Dropout(dr), nn.Linear(2 * p["neu"] + 2 * p["tp"] + 4 + n_kon, p["neu"]), nn.ReLU(),
                                  nn.Dropout(dr), nn.Linear(p["neu"], aus))

    def forward(self, xh, gh, xa, ga, th, ta, li, ko):
        lies = lambda x, g: self.lstm(torch.cat([x, self.team(g)], -1))[0][:, -1]
        return self.kopf(torch.cat([lies(xh, gh), lies(xa, ga), self.team(th), self.team(ta), self.liga(li), ko], -1))


class Lerner:
    """Ein Markt: lernt, prueft, rechnet Prognosen."""

    def __init__(self, D, mk, p, meta=None):
        self.D, self.mk, self.p = D, mk, p
        self.eins = MAERKTE[mk][2]
        self.meta = meta

    def _vorb(self, idx=None):
        D = self.D
        if self.meta is None:                                      # Team-Liste und Skala nur aus Lern-Spielen
            H = D.H.iloc[idx]
            Z = D.Z[np.concatenate([2 * idx, 2 * idx + 1])]
            z = len(ROH)
            ok = Z[:, z:2 * z] > 0
            mw = (Z[:, :z] * ok).sum(0) / np.maximum(ok.sum(0), 1)
            sd = np.sqrt((((Z[:, :z] - mw) * ok) ** 2).sum(0) / np.maximum(ok.sum(0), 1)) + 1e-3
            self.meta = {"teams": sorted(set(H["Home"]) | set(H["Away"])), "ligen": sorted(set(H["Div"])),
                         "mw": mw.tolist(), "sd": sd.tolist()}
        m = self.meta
        tn, ln = {t: i + 1 for i, t in enumerate(m["teams"])}, {t: i + 1 for i, t in enumerate(m["ligen"])}
        z = len(ROH)
        Z = D.Z.copy()
        Z[:, :z] = (Z[:, :z] - np.array(m["mw"], np.float32)) / np.array(m["sd"], np.float32) * Z[:, z:2 * z]
        self.Z = torch.from_numpy(np.vstack([np.zeros((1, Z.shape[1]), np.float32), Z]))
        th = D.H["Home"].map(tn).fillna(0).to_numpy(np.int64, copy=True)
        ta = D.H["Away"].map(tn).fillna(0).to_numpy(np.int64, copy=True)
        geg = np.zeros(2 * len(th) + 1, np.int64)
        geg[1::2], geg[2::2] = ta, th
        self.geg, self.th, self.ta = map(torch.from_numpy, (geg, th, ta))
        self.li = torch.from_numpy(D.H["Div"].map(ln).fillna(0).to_numpy(np.int64, copy=True))
        self.ko = torch.from_numpy(D.kontext)
        self.seq = torch.from_numpy(D.seq[:, -self.p["seq"]:].copy())
        self.arg = (len(tn) + 1, len(ln) + 1, Z.shape[1], self.ko.shape[1], len(MAERKTE[self.mk][1]), self.p)

    def _ein(self, i):
        sh, sa = self.seq[2 * i], self.seq[2 * i + 1]
        return self.Z[sh], self.geg[sh], self.Z[sa], self.geg[sa], self.th[i], self.ta[i], self.li[i], self.ko[i]

    def _verlust(self, o, y):
        if self.eins:
            return -(torch.log_softmax(o, -1) * y).sum(-1).mean()
        return nn.functional.binary_cross_entropy_with_logits(o, y)

    def lernen(self, tr, va=None, epochen=None, zeile=None):
        """mit va: stoppt, wenn die Pruefung nicht mehr besser wird. ohne va: feste Epochenzahl."""
        torch.manual_seed(7)
        self._vorb(tr)
        Y = torch.from_numpy(self.D.labels(self.mk)[0].astype(np.float32))
        net = self.net = Netz(*self.arg)
        opt = torch.optim.Adam(net.parameters(), lr=self.p["lr"], weight_decay=1e-5)
        tr, kurve, best = torch.from_numpy(tr), [], (9e9, 0, None)
        for ep in range(1, (epochen or self.p["ep"]) + 1):
            net.train()
            summe = 0.0
            for i in tr[torch.randperm(len(tr))].split(self.p["ba"]):
                opt.zero_grad()
                l = self._verlust(net(*self._ein(i)), Y[i])
                l.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                summe += l.item() * len(i)
            if va is None:
                continue
            with torch.no_grad():
                net.eval()
                vi = torch.from_numpy(va)
                v = sum(self._verlust(net(*self._ein(i)), Y[i]).item() * len(i) for i in vi.split(2048)) / len(vi)
            kurve.append([round(summe / len(tr), 4), round(v, 4)])
            if zeile:
                log(f"   Epoche {ep:3d} | Lernen {summe / len(tr):.4f} | Pruefung {v:.4f}{'  ⭐' if v < best[0] - 1e-5 else ''}")
            if v < best[0] - 1e-5:
                best = (v, ep, {k: w.clone() for k, w in net.state_dict().items()})
            elif ep - best[1] >= GEDULD:
                break
        if va is not None:
            net.load_state_dict(best[2])
        return best[1], kurve

    def prognose(self, idx):
        self.net.eval()
        with torch.no_grad():
            o = torch.cat([self.net(*self._ein(i)) for i in torch.from_numpy(np.asarray(idx)).split(2048)])
        return (torch.softmax(o, -1) if self.eins else torch.sigmoid(o)).numpy()

    def speichern(self, pfad):
        torch.save({"netz": self.net.state_dict(), "meta": self.meta, "p": self.p, "mk": self.mk}, pfad)

    @classmethod
    def laden(cls, D, pfad):
        s = torch.load(pfad, weights_only=True)
        L = cls(D, s["mk"], s["p"], s["meta"])
        L._vorb()
        L.net = Netz(*L.arg)
        L.net.load_state_dict(s["netz"])
        return L


def zeitraeume(D, mk, sa, bis):
    """Lernen | Einstell-Pruefung | End-Pruefung | alles - streng nach Datum, bis = Ende (heute)."""
    ok = D.labels(mk)[1] & (D.anz >= 3) & (np.arange(len(D.H)) < D.nH)
    d = D.H["Date"]
    bis = pd.Timestamp(bis)
    t0 = bis - pd.Timedelta(days=TEST_TAGE)
    v0 = t0 - pd.Timedelta(days=VAL_TAGE)
    f = lambda a, b: np.flatnonzero(ok & (d >= a).values & (d < b).values)
    j = pd.DateOffset(years=sa)
    return f(v0 - j, v0), f(v0, t0), f(t0, bis), f(bis - j, bis)


# ---------------- Ablauf ----------------
def ziel_spiele(H):
    """Kommende und offene Spiele aus docs/daten.json, die noch nicht in der Historie stehen."""
    d = json.load(open(os.path.join(HIER, "docs", "daten.json"), encoding="utf-8"))
    da = set(zip(H["Date"].dt.strftime("%Y-%m-%d"), H["Home"], H["Away"]))
    z = [{"Div": s["liga"], "Date": pd.Timestamp(s["datum"]), "Home": s["heim"], "Away": s["gast"], "zeit": s.get("zeit", "")}
         for s in d["spiele"] if (s["datum"], s["heim"], s["gast"]) not in da]
    return pd.DataFrame(z)


def schluessel(r):
    return f"{r.Date.strftime('%Y-%m-%d')}|{r.Div}|{r.Home}|{r.Away}"


def tipps_kommend(L, D, spiele):
    """Neue Tipps dazuschreiben. Nach dem Spieltag bleibt ein Tipp stehen (erst neues Lernen ersetzt ihn durch das Pruef-Netz)."""
    heute = pd.Timestamp.today().normalize()
    idx = [i for i in range(D.nH, len(D.H)) if D.anz[i] >= 3 and D.H["Date"].iloc[i] >= heute]
    if idx:
        for i, w in zip(idx, L.prognose(idx)):
            spiele[schluessel(D.H.iloc[i])] = [round(float(x) * 100, 1) for x in w]
    grenze = (heute - pd.Timedelta(days=ZEIGE_TAGE)).strftime("%Y-%m-%d")
    return {k: v for k, v in sorted(spiele.items()) if k[:10] >= grenze}, len(idx)


def schreiben(mk, e):
    os.makedirs(AUS, exist_ok=True)
    with open(os.path.join(AUS, mk + ".json"), "w", encoding="utf-8") as f:
        json.dump(e, f, ensure_ascii=False, separators=(",", ":"))


def spiele_schreiben(H):
    """docs/lstm/spiele.json: Spiele und Ergebnisse der letzten Tage fuer die Datumsleiste der Seite."""
    pfad = os.path.join(AUS, "spiele.json")
    alt = json.load(open(pfad, encoding="utf-8")) if os.path.exists(pfad) else {}
    ab = pd.Timestamp.today().normalize() - pd.Timedelta(days=ZEIGE_TAGE)
    neu = {k: v for k, v in alt.items() if k[:10] >= ab.strftime("%Y-%m-%d")}
    for r in H[H["Date"] >= ab].itertuples():
        hz = "" if pd.isna(r.HTHG) or pd.isna(r.HTAG) else f"{int(r.HTHG)}:{int(r.HTAG)}"
        neu[schluessel(r)] = [neu.get(schluessel(r), [""])[0], f"{int(r.HG)}:{int(r.AG)}", hz]
    try:                                            # Uhrzeiten vergangener Spiele stehen nur im Archiv der Seite
        for x in json.load(open(os.path.join(HIER, "docs", "archiv_spiele.json"), encoding="utf-8")):
            k = f"{x['datum']}|{x['liga']}|{x['heim']}|{x['gast']}"
            if k in neu and not neu[k][0]:
                neu[k][0] = x.get("zeit") or ""
    except Exception as ex:
        log("ℹ️ Uhrzeiten aus dem Archiv nicht geladen:", ex)
    for s in json.load(open(os.path.join(HIER, "docs", "daten.json"), encoding="utf-8"))["spiele"]:
        k = f"{s['datum']}|{s['liga']}|{s['heim']}|{s['gast']}"
        a = neu.get(k, ["", "", ""])
        neu[k] = [s.get("zeit") or a[0], s.get("ergebnis") or a[1], s.get("ergebnis_ht") or a[2]]
    schreiben("spiele", dict(sorted(neu.items())))
    handy_daten(H)


def handy_daten(H, ab="2014-07-01"):
    """Alle Spiele klein verpackt, damit START auf dem Handy selbst lernen kann.
    Zwei Dateien: fertige Saisons (aendern sich fast nie) und die laufende Saison (taeglich neu)."""
    heute = pd.Timestamp.today()
    schnitt = pd.Timestamp(heute.year - (heute.month < 7), 7, 1)
    os.makedirs(AUS, exist_ok=True)
    for name, h in (("handy_alt", H[(H["Date"] >= pd.Timestamp(ab)) & (H["Date"] < schnitt)]), ("handy_neu", H[H["Date"] >= schnitt])):
        teams, ligen = sorted(set(h["Home"]) | set(h["Away"])), sorted(set(h["Div"]))
        tn, ln = {t: i for i, t in enumerate(teams)}, {t: i for i, t in enumerate(ligen)}
        kopf = json.dumps({"n": len(h), "teams": teams, "ligen": ligen}, ensure_ascii=True).encode()
        tage = (h["Date"] - pd.Timestamp("2010-01-01")).dt.days.to_numpy("<u2")
        roh = np.where(np.isfinite(h[ROH]), np.clip(h[ROH].fillna(0), 0, 254), 255).astype(np.uint8)
        inhalt = len(kopf).to_bytes(4, "little") + kopf + tage.tobytes() + h["Home"].map(tn).to_numpy("<u2").tobytes() + \
            h["Away"].map(tn).to_numpy("<u2").tobytes() + h["Div"].map(ln).to_numpy("u1").tobytes() + roh.T.tobytes()
        with open(os.path.join(AUS, name + ".gz"), "wb") as f:
            f.write(gzip.compress(inhalt, 9, mtime=0))


def treffer(P, Y):
    k = P.argmax(1)
    return round(float(Y[np.arange(len(k)), k].mean() * 100), 1)


def lernen(text):
    if text.strip() == "tippen":
        return tippen()
    maerkte, p = werte_lesen(text)
    H = aufbereiten(historie())
    D = Daten(H, ziel_spiele(H))
    heute = pd.Timestamp.today().normalize()
    log(f"⚽ {D.nH} Spiele geladen (bis {H['Date'].max().date()}), {len(D.H) - D.nH} kommende")
    log("🎛 " + " · ".join(f"{k}={v}" for k, v in p.items()))
    os.makedirs(NETZE, exist_ok=True)
    spiele_schreiben(H)
    for mk in maerkte:
        t = time.time()
        log(f"\n🧠 {MAERKTE[mk][0]}")
        tr, va, te, alle = zeitraeume(D, mk, p["sa"], heute)
        L = Lerner(D, mk, p)
        ep, kurve = L.lernen(tr, va, zeile=True)
        Y = D.labels(mk)[0]
        pv, pt = L.prognose(va), L.prognose(te)
        tv, tt = treffer(pv, Y[va]), treffer(pt, Y[te])
        spiele = {}
        zeig = D.H["Date"].iloc[te] >= heute - pd.Timedelta(days=ZEIGE_TAGE)
        for i, w in zip(te[zeig.values], pt[zeig.values]):             # vergangene Tage: Tipps vom Pruef-Netz (kennt sie nicht)
            spiele[schluessel(D.H.iloc[i])] = [round(float(x) * 100, 1) for x in w]
        F = Lerner(D, mk, p)
        F.lernen(alle, epochen=ep)                                     # Tipp-Netz: alle Spiele, gleiche Epochenzahl
        spiele, n = tipps_kommend(F, D, spiele)
        F.speichern(os.path.join(NETZE, mk + ".pt"))
        k = pt.argmax(1)
        schreiben(mk, {"stand": heute.strftime("%Y-%m-%d"), "gelernt": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"), "p": p,
                       "epoche": ep, "kurve": kurve, "n": [len(tr), len(va), len(te)], "treffer": [tv, tt],
                       "von": str(D.H["Date"].iloc[te].min().date()), "bis": str(D.H["Date"].iloc[te].max().date()),
                       "tipps": [[int((k == j).sum()), int(Y[te][k == j, j].sum())] for j in range(pt.shape[1])], "spiele": spiele})
        log(f"✅ beste Epoche {ep} | Einstell-Pruefung {tv} % ({len(va)}) | END-PRUEFUNG {tt} % ({len(te)} Spiele) | "
            f"{n} neue Tipps | {time.time() - t:.0f} s")


def tippen():
    da = [mk for mk in MAERKTE if os.path.exists(os.path.join(NETZE, mk + ".pt")) and os.path.exists(os.path.join(AUS, mk + ".json"))]
    if not da:
        log("ℹ️ Noch kein Markt gelernt - nichts zu tun.")
        return
    H = aufbereiten(historie())
    D = Daten(H, ziel_spiele(H))
    spiele_schreiben(H)
    for mk in da:
        with open(os.path.join(AUS, mk + ".json"), encoding="utf-8") as f:
            e = json.load(f)
        e["spiele"], n = tipps_kommend(Lerner.laden(D, os.path.join(NETZE, mk + ".pt")), D, e["spiele"])
        e["stand"] = pd.Timestamp.today().strftime("%Y-%m-%d")
        schreiben(mk, e)
        log(f"✅ {MAERKTE[mk][0]}: {n} Tipps")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "tippen":
        tippen()
    else:
        lernen(sys.argv[2] if len(sys.argv) > 2 else "alle")
