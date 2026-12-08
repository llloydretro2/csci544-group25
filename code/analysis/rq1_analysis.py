"""RQ1: human labels vs the model, by the pre-spec project/topic/2026-11-09-rq1-annotation-prespec.md.

E12 (100 tweets, 5 annotators) and H2c (40 stock-days, 3 raters). One main comparison each, read once:
  E12 §4.1  differ items where single call and debate give opposite sides, human majority (≥ 3) bullish/bearish:
            single right vs debate right, two-sided exact sign test
  H2c §4.2  20 differ days, seed 0 (the tweets the raters read): mean |debate − human| − |plain − human|,
            95% bootstrap CI over days (10,000 draws, seed 0); read only if ICC(2,k) ≥ 0.50
Plus the human ceiling (§3), secondary descriptions (§5), without TSLA (§6), leave-one-annotator-out (§7).

    python rq1_analysis.py                  → results/rq1.txt           real data — run once
    python rq1_analysis.py --shuffle 200    → results/rq1_SHUFFLED.txt  human labels permuted across items
                                              (the same permutation for every annotator, so human agreement is kept)
    --h2c <folder>   use another folder of H2C_*.xlsx + key.csv (e.g. fake raters for the shuffled check)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, spearmanr

HERE = Path(__file__).resolve().parent
ANN = HERE.parents[1] / "annotation"
sys.path.insert(0, str(HERE.parent / "carc"))
import e15_run as e15  # noqa: E402
import e16_run as e16  # noqa: E402
import pilot_v2 as v2  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--e12", default=str(ANN / "2026-10-21-e12-100"))
ap.add_argument("--h2c", default=str(ANN / "2026-10-23-h2c-40"))
ap.add_argument("--shuffle", type=int, default=0, help="number of label permutations; 0 = real data")
ap.add_argument("--n-boot", type=int, default=10_000)
ap.add_argument("--n-perm", type=int, default=10_000, help="permutations for the §12 permutation test")
args = ap.parse_args()
OUT = HERE / "results" / ("rq1_SHUFFLED.txt" if args.shuffle else "rq1.txt")
SIDES = ["bullish", "bearish"]
CATS = SIDES + ["no view"]
pp = lambda x: v2.parse_prob(x) if isinstance(x, str) else np.nan
jl = lambda p: [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
fmt_p = lambda p: "—" if pd.isna(p) else f"{p:.3f}"

# ============================ E12: data ============================
E = Path(args.e12)
key = pd.read_csv(E / "key.csv").set_index("item")
lab = {}
for f in sorted(E.glob("E12_*.xlsx")):
    if "TEMPLATE" in f.name:
        continue
    df = pd.read_excel(f, sheet_name="Label")
    lab[f.stem.split("_", 1)[1]] = df.set_index("Item")["Label"].astype(str).str.strip().str.lower()
LAB = pd.DataFrame(lab).reindex(key.index)
if not LAB.isin(CATS).all().all():
    sys.exit("E12: blank or invalid labels")
key["tsla"] = key.ticker == "TSLA"
key["opp"] = (key.stratum == "differ") & (key.single_side != "tie") & (key.debate_side != "tie")
key["tie"] = (key.stratum == "differ") & ~key.opp


def majority(lab):
    """Label chosen by ≥ 3 annotators (unique with 4 or 5 annotators), else NaN."""
    cnt = pd.DataFrame({c: (lab == c).sum(1) for c in CATS})
    return cnt.idxmax(axis=1).where(cnt.max(axis=1) >= 3)


def e12_main(lab, k):
    m = majority(lab.loc[k.index])
    g = k[k.opp]
    mg = m[g.index]
    use = g[mg.isin(SIDES)]
    s = int((use.single_side == mg[use.index]).sum())
    d = int((use.debate_side == mg[use.index]).sum())
    assert s + d == len(use)  # opposite sides: exactly one of the two is right
    p = binomtest(s, len(use), 0.5).pvalue if len(use) else np.nan
    return dict(n_opp=len(g), n=len(use), single=s, debate=d, p=p,
                noview=int((mg == "no view").sum()), nomaj=int(mg.isna().sum()))


CODE = {"bullish": 0, "bearish": 1, "no view": 2}


def perm_p(obs, null):
    """§12: two-sided, centred on the permutation mean (the 'overall leaning only' level)."""
    null = null[~np.isnan(null)]
    c = null.mean()
    return float(np.mean(np.abs(null - c) >= abs(obs - c) - 1e-12))


def e12_stat(cnt, opp, sgl):
    """Share of usable opposite items where the single call is right; cnt (..., items, 3) label counts."""
    top, arg = cnt.max(-1), cnt.argmax(-1)
    m = np.where(top >= 3, arg, -1)[..., opp]
    use = m <= 1
    n = use.sum(-1)
    return np.where(n > 0, ((m == sgl[opp]) & use).sum(-1) / np.maximum(n, 1), np.nan)


def e12_perm(lab, k, n_perm, seed=0):
    cnt = np.stack([(lab.loc[k.index] == c).sum(1).values for c in CATS], 1)
    opp, sgl = k.opp.values, k.single_side.map(CODE).fillna(-9).values
    obs = float(e12_stat(cnt, opp, sgl))
    rng = np.random.default_rng(seed)
    idx = rng.permuted(np.tile(np.arange(len(k)), (n_perm, 1)), axis=1)
    return perm_p(obs, e12_stat(cnt[idx], opp, sgl))


def verdict(main_sig, pp, winner):
    if not main_sig:
        return "cannot tell"
    if pp < 0.05:
        return f"{winner} reads these items better (beyond overall leaning)"
    return f"{winner} closer, but mainly through overall leaning / level"


def main_line(r):
    if r["n"] == 0:
        return f"no usable items (of {r['n_opp']})"
    win = "single" if r["single"] > r["debate"] else "debate"
    v = verdict(r["p"] < 0.05, r["pp"], win) if "pp" in r else ""
    return (f"n {r['n']} (of {r['n_opp']} opposite; human majority no view {r['noview']}, no majority {r['nomaj']}): "
            f"single right {r['single']} ({r['single'] / r['n']:.0%}), debate right {r['debate']} "
            f"({r['debate'] / r['n']:.0%}), sign test p {fmt_p(r['p'])}"
            + (f", permutation p {fmt_p(r['pp'])} → {v}" if "pp" in r else ""))


def e12_full(lab, k):
    r = e12_main(lab, k)
    if r["n"]:
        r["pp"] = e12_perm(lab, k, args.n_perm)
    return r


def wacc(pred, truth, k):
    """Direction accuracy on items where both pred and truth take a side; per stratum and re-weighted by population."""
    out, num, den = {}, 0.0, 0.0
    for st, g in k[k.stratum.isin(["agree", "differ"])].groupby("stratum"):
        ok = truth[g.index].isin(SIDES) & pred[g.index].isin(SIDES)
        if ok.sum() == 0:
            continue
        acc = (pred[g.index][ok] == truth[g.index][ok]).mean()
        out[st] = (acc, int(ok.sum()))
        num += g.population.iloc[0] * acc
        den += g.population.iloc[0]
    out["weighted"] = (num / den if den else np.nan, None)
    return out


def e12_report(lab, k, title):
    L = [f"-- {title}: {len(k)} tweets, {lab.shape[1]} annotators"]
    L.append("  MAIN §4.1  " + main_line(e12_full(lab, k)))
    # §3 ceiling: each annotator vs the majority of the others; the model scored against the same truths
    hum, sgl, deb = [], [], []
    for a in lab.columns:
        t = majority(lab.loc[k.index].drop(columns=a))
        hum.append(wacc(lab.loc[k.index, a], t, k))
        sgl.append(wacc(k.single_side, t, k))
        deb.append(wacc(k.debate_side, t, k))
    show = lambda rs, st: [r[st][0] for r in rs if st in r]
    L.append("  ceiling §3 (direction accuracy where both take a side; truth = majority of the other annotators)")
    for st in ["agree", "differ", "weighted"]:
        h = show(hum, st)
        if not h:
            continue
        L.append(f"    {st:8s} annotators {min(h):.0%}–{max(h):.0%} (mean {np.mean(h):.0%})   "
                 f"single {np.mean(show(sgl, st)):.0%}   debate {np.mean(show(deb, st)):.0%}")
    # §5 secondary
    m = majority(lab.loc[k.index])
    mk = k[m.notna()]
    hv = m[mk.index].isin(SIDES)
    L.append(f"  stance filter: model has_view vs human majority agree on {(mk.has_view == hv).mean():.0%} of {len(mk)}"
             f" (model view / human none {int((mk.has_view & ~hv).sum())}, model none / human view {int((~mk.has_view & hv).sum())})")
    full = wacc(k.single_side, m, k), wacc(k.debate_side, m, k)
    L.append("  direction vs 5-annotator majority (tie = no side, left out): " + "; ".join(
        f"{st} single {full[0][st][0]:.0%} debate {full[1][st][0]:.0%}" for st in ["agree", "differ", "weighted"] if st in full[0] and st in full[1]))
    dirn = k[k.has_view & m.reindex(k.index).isin(SIDES)]
    num = {"single": 0.0, "debate": 0.0}
    den = 0.0
    for st, g in dirn.groupby("stratum"):
        for arm in num:
            num[arm] += g.population.iloc[0] * (g[f"{arm}_side"] == m[g.index]).mean()
        den += g.population.iloc[0]
    if den:
        L.append(f"  e12_score.py convention (tie = wrong), re-weighted: single {num['single'] / den:.1%}, debate {num['debate'] / den:.1%}")
    t = k[k.tie]
    if len(t):
        mt = m[t.index]
        dt = t[t.debate_side == "tie"]
        L.append(f"  one side tied ({len(t)}): human majority " + ", ".join(f"{c} {int((mt == c).sum())}" for c in CATS)
                 + f", none {int(mt.isna().sum())}; debate-tied {len(dt)}: majority = single's side on "
                 f"{int((m[dt.index] == dt.single_side).sum())}")
    cnt = pd.DataFrame({c: (lab.loc[k.index] == c).sum(1) for c in SIDES})
    side_n = cnt.sum(1)
    hd = pd.Series(np.where(side_n >= 2, 1 - (2 * cnt.bullish / side_n.replace(0, np.nan) - 1).abs(), np.nan), index=k.index)
    for arm in ["single", "debate"]:
        dm = 1 - (2 * k[f"c_{arm}"] - 1).abs()
        ok = hd.notna() & dm.notna()
        rho, p = spearmanr(dm[ok], hd[ok]) if ok.sum() > 2 else (np.nan, np.nan)
        L.append(f"  Spearman(d_{arm}, human_d) {rho:.2f} (p {fmt_p(p)}, n {int(ok.sum())})")
    return L


def e12_all(lab):
    L = ["================ E12 (tweets) ================"]
    L += e12_report(lab, key, "all")
    L += e12_report(lab, key[~key.tsla], "without TSLA §6")
    L.append("-- leave one annotator out §7 (main comparison)")
    for a in lab.columns:
        L.append(f"  without {a:6s} " + main_line(e12_full(lab.drop(columns=a), key)))
    return L


# ============================ H2c: data ============================
H2 = Path(args.h2c)
hkey = pd.read_csv(H2 / "key.csv")
hkey["day"] = hkey.ticker + "|" + hkey.date
hkey = hkey.set_index("day")
files = [f for f in sorted(H2.glob("H2C_*.xlsx")) if f.name != "H2C_TEMPLATE.xlsx"]
rat = []
for f in files:
    from openpyxl import load_workbook
    for row in load_workbook(f, data_only=True)["Rate"].iter_rows(values_only=True):
        if row[1] == "RATE":
            rat.append({"rater": f.stem[4:], "day_no": int(row[0]), "divided": row[3]})
HW = None
if rat:
    R = pd.DataFrame(rat)
    R["divided"] = pd.to_numeric(R.divided, errors="coerce") / 100
    day_of = hkey.reset_index().set_index("day_no")["day"]
    R["day"] = R.day_no.map(day_of)
    HW = R.pivot(index="day", columns="rater", values="divided").reindex(hkey.index)

# model SPLIT on the same days (same definitions as e16_analysis.py)
RUN16, RUN15 = e16.out_dir(), e15.out_dir()
e16r = {r["uid"]: r for r in jl(RUN16 / "e16.jsonl")}
if {r["e16_hash"] for r in e16r.values()} != {e16.E16_HASH}:
    sys.exit("e16.jsonl prompt version mismatch")
v1 = {r["uid"]: r for r in jl(RUN15 / "v1.jsonl")}
v2r = {r["uid"]: r for r in jl(RUN15 / "v2.jsonl")}
mod = []
for d in hkey.index:
    tk, dt = d.split("|")
    q, a2, a3, e = v1[f"{tk}|{dt}|v1"], v2r[f"{tk}|{dt}|s2"], v2r[f"{tk}|{dt}|s3"], e16r[f"{tk}|{dt}|s0"]
    mod.append({"day": d, "both": pp(q["debate_split_bullfirst"]), "plain": pp(q["plain_split_fwd"]),
                "bearonly": pp(e["bearonly_split"]), "bullonly": pp(e["bullonly_split"]), "argsonly": pp(e["argsonly_split"]),
                "both_v2": ((pp(q["debate_split_bullfirst"]) + pp(q["debate_split_bearfirst"])) / 2
                            + pp(a2["debate_split"]) + pp(a3["debate_split"])) / 3,
                "plain_v2": ((pp(q["plain_split_fwd"]) + pp(q["plain_split_rev"])) / 2
                             + pp(a2["plain_split"]) + pp(a3["plain_split"])) / 3})
MOD = pd.DataFrame(mod).set_index("day").join(hkey[["stratum", "ticker"]])
MOD["tsla"] = MOD.ticker == "TSLA"
MCOLS = ["both", "plain", "bearonly", "bullonly", "argsonly", "both_v2", "plain_v2"]


def icc(X):
    n, k = X.shape
    ms_r = k * X.mean(1).var(ddof=1)
    ms_c = n * X.mean(0).var(ddof=1)
    ms_e = ((X - X.mean(1, keepdims=True) - X.mean(0, keepdims=True) + X.mean()) ** 2).sum() / ((n - 1) * (k - 1))
    return (ms_r - ms_e) / (ms_r + (k - 1) * ms_e + k * (ms_c - ms_e) / n), (ms_r - ms_e) / (ms_r + (ms_c - ms_e) / n)


def h2c_stat(H, a, b):
    """Mean over differ days of |a − human| − |b − human|; H (..., 40 days) human means in MOD order."""
    dif = (MOD.stratum == "h2c_differ").values
    return np.nanmean(np.abs(MOD[a].values[dif] - H[..., dif]) - np.abs(MOD[b].values[dif] - H[..., dif]), axis=-1)


def h2c_main(hmean, a="both", b="plain", n_perm=None, n_boot=None):
    dm = MOD[MOD.stratum == "h2c_differ"]
    err = ((dm[a] - hmean[dm.index]).abs() - (dm[b] - hmean[dm.index]).abs()).dropna()
    rng = np.random.default_rng(0)
    bs = err.values[rng.integers(0, len(err), (n_boot or args.n_boot, len(err)))].mean(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    h = hmean.reindex(MOD.index).values
    prng = np.random.default_rng(0)
    idx = prng.permuted(np.tile(np.arange(len(h)), (n_perm or args.n_perm, 1)), axis=1)
    pp = perm_p(float(h2c_stat(h, a, b)), h2c_stat(h[idx], a, b))
    return dict(mean=err.mean(), lo=lo, hi=hi, pp=pp, closer=int((err < 0).sum()), n=len(err))


def h2c_line(r, a="debate", b="plain"):
    sig = r["hi"] < 0 or r["lo"] > 0
    v = verdict(sig, r["pp"], a if r["mean"] < 0 else b)
    return (f"mean |{a} − human| − |{b} − human| = {r['mean']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}], "
            f"permutation p {r['pp']:.3f} → {v}; {a} closer on {r['closer']} of {r['n']} days")


def h2c_all(hw):
    L = ["================ H2c (stock-days) ================"]
    if hw is None or hw.shape[1] < 3:
        return L + [f"waiting: {0 if hw is None else hw.shape[1]} of 3 raters' sheets"]
    miss = int(hw.isna().sum().sum())
    L.append(f"raters {list(hw.columns)}; missing ratings {miss}")
    X = hw.dropna().values
    i1, ik = icc(X)
    pair = [float(round(spearmanr(hw[a], hw[b], nan_policy="omit")[0], 2)) for i, a in enumerate(hw) for b in list(hw)[i + 1:]]
    gate = "UNRELIABLE (< 0.50): no method verdict" if ik < 0.5 else "moderate (0.50–0.75)" if ik < 0.75 else "good (≥ 0.75)"
    L.append(f"ceiling §3: ICC(2,1) {i1:.2f}, ICC(2,{X.shape[1]}) {ik:.2f} → {gate}; pairwise Spearman {pair}")
    hmean = hw.mean(1)
    r = h2c_main(hmean)
    L.append("MAIN §4.2 (differ 20, seed 0)  " + (h2c_line(r) if ik >= 0.5 else "not read: " + h2c_line(r)))
    L.append("  supplement v2 (3 samples)      " + h2c_line(h2c_main(hmean, "both_v2", "plain_v2"), "debate_v2", "plain_v2"))
    for scope, m in [("random 20", MOD[MOD.stratum == "h2c_random"]), ("all 40", MOD),
                     ("random, no TSLA", MOD[(MOD.stratum == "h2c_random") & ~MOD.tsla]), ("all, no TSLA", MOD[~MOD.tsla])]:
        L.append(f"  Spearman with human mean, {scope} (n {len(m)}): " +
                 "  ".join(f"{c} {spearmanr(m[c], hmean[m.index], nan_policy='omit')[0]:.2f}" for c in MCOLS))
    nd = int(((MOD.stratum == "h2c_differ") & ~MOD.tsla).sum())
    L.append(f"  without TSLA §6: differ stratum keeps {nd} days → not compared")
    L.append("-- leave one rater out §7 (main comparison)")
    for a in hw.columns:
        L.append(f"  without {a:6s} " + h2c_line(h2c_main(hw.drop(columns=a).mean(1))))
    return L


# ============================ run ============================
if not args.shuffle:
    L = [f"RQ1 — human labels vs model (pre-spec 2026-11-09). REAL DATA. E12 {E}  H2c {H2}", ""]
    L += e12_all(LAB) + [""] + h2c_all(HW)
else:
    rng = np.random.default_rng(12345)
    perm_e = lambda: LAB.iloc[rng.permutation(len(LAB))].set_axis(LAB.index)
    perm_h = lambda: None if HW is None else HW.iloc[rng.permutation(len(HW))].set_axis(HW.index)
    L = [f"RQ1 — SHUFFLED CHECK: human labels permuted across items ({args.shuffle} permutations). "
         f"E12 {E}  H2c {H2}", "", "######## permutation 1, full output ########"]
    L += e12_all(perm_e()) + [""] + h2c_all(perm_h())
    inner = min(1000, args.n_perm)  # inner permutations / bootstrap draws per shuffle, to keep the check fast
    E_ = {"main": 0, "perm": 0, "both": 0}
    H_ = {"main": 0, "perm": 0, "both": 0}
    h_n = 0
    for _ in range(args.shuffle):
        le = perm_e()
        m_sig = e12_main(le, key)["p"] < 0.05
        p_sig = e12_perm(le, key, inner) < 0.05
        E_["main"] += m_sig
        E_["perm"] += p_sig
        E_["both"] += m_sig and p_sig
        hw = perm_h()
        if hw is not None and hw.shape[1] >= 3:
            r = h2c_main(hw.mean(1), n_perm=inner, n_boot=inner)
            m_sig, p_sig = (r["hi"] < 0) or (r["lo"] > 0), r["pp"] < 0.05
            H_["main"] += m_sig
            H_["perm"] += p_sig
            H_["both"] += m_sig and p_sig
            h_n += 1
    pct = lambda D, n: f"main alone {D['main'] / n:.1%} · permutation alone {D['perm'] / n:.1%} · " \
                       f"both (= 'reads these items better') {D['both'] / n:.1%}"
    L += ["", f"######## over {args.shuffle} shuffles ({inner} inner permutations each); "
              "the permutation test should be about 5% ########",
          "E12: " + pct(E_, args.shuffle),
          ("H2c: " + pct(H_, h_n)) if h_n else "H2c: fewer than 3 raters, not checked"]

txt = "\n".join(L)
print(txt)
OUT.write_text(txt + "\n")
