#!/usr/bin/env python3
"""Post-plan analysis R4 (plan amendment 10, review follow-up): five seeds for the OOD-gate
comparison (amendment 8), the external HealthRouter-vs-neighbourhood-router comparison
(amendment 7) and the grouped re-run (amendment 9), plus shift-detection AUROC per gate score.

What a seed controls
  in-source split seed s (0..4): the outer 5-fold test assignment (1000+s), the 80/20
      inner-train/validation hold-out (2000+10s+fold) and the candidates' inner out-of-fold folds
      (3000+10s+fold). Routers are fitted on inner-train; configurations, gate thresholds, q and
      the entropy temperature come from validation. s0-s2 reuse cache/router/final_main.pkl,
      s3-s4 are new.
  external training split s (0..4): the 80/20 train/validation hold-out of the in-source pool
      (4000+s) and the candidates' out-of-fold folds (3000+777+s). The external images are fixed.
      s0 reuses cache/router/final_external.pkl, s1-s4 are new.

The gate code is imported unchanged from router_review_oodgate.py. Existing result files are not
touched: per-run files go to cache/router/review/seeds5_<run>.{pkl,json}, aggregates to
results/*_5seed.json.

  python scripts/router_review_seeds5.py --run ins_s3     # in-source split seed 3
  python scripts/router_review_seeds5.py --run ext_s1     # external training split 1
  python scripts/router_review_seeds5.py --aggregate
  python scripts/router_review_seeds5.py --aggregate-grouped
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import router_review_oodgate as ood  # noqa: E402
from router_aggregate import r, summarize  # noqa: E402
from router_experiment import choose, families, load_run, text_embeddings  # noqa: E402
from router_external import CONDITIONS, build_run  # noqa: E402

from healthrouter.collection import candidates, data, methods, metrics, router  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (0, 1, 2, 3, 4)
OLD_SEEDS = tuple(data.SPLIT_SEEDS)          # (0, 1, 2): stored in final_main.pkl
REFS = ["healthrouter", "healthrouter_fallback", "uniform_ensemble", "knn_router", "healthrouter_harness"]
VARIANTS = [f"{s}_{f}" for s in ood.SCORES for f in ood.FALLBACKS]
SCORE_NAMES = ("maha", "entropy", "distance")
SHIFTS = [c for c in CONDITIONS if c != "standard"]
TASKS = data.MED_TASKS


def rd() -> Path:
    return ood.review_dir()


# ----------------------------------------------------------------------------- per-run
def distance_scores(run, splits, K=50, Zkey="Z"):
    """The distance fallback's score (methods.with_fallback): mean cosine distance of the
    standardised router features to the K nearest meta-training neighbours."""
    Ztr = methods.pooled(run, "tr", Zkey)
    std = router.Standardizer().fit(Ztr)
    A = std(Ztr)
    A /= np.linalg.norm(A, axis=1, keepdims=True)
    out = {}
    for sp in splits:
        B = std(methods.pooled(run, sp, Zkey))
        B /= np.linalg.norm(B, axis=1, keepdims=True)
        sims = np.sort(B @ A.T, 1)[:, -K:]
        out[sp] = methods.split_by_task(run, sp, 1.0 - sims.mean(1))
    return out


def raw_scores(run, hr, splits):
    ent, _ = ood.entropy_scores(run, hr, splits)
    return {"maha": ood.maha_scores(run, splits), "entropy": ent, "distance": distance_scores(run, splits)}


def pack(run, out, cfg, sc):
    return {"cfg": cfg, "val_macro": sc,
            "test": {t: (run[t]["idx_te"], out["te"][t][0].astype(np.float32), out["te"][t][1]) for t in run["tasks"]}}


def slim(ev):
    return {k: ({"cfg": v["cfg"], "val_macro": v["val_macro"], "test": v["test"], "flags": v["flags"]}
                if not k.startswith("_") else v) for k, v in ev.items()}


def check_old(ev, old):
    """The recomputed gate outputs must equal the stored amendment-8 outputs."""
    for k in VARIANTS:
        assert ev[k]["cfg"]["q"] == old[k]["cfg"]["q"], k
        for t in TASKS:
            assert np.array_equal(ev[k]["flags"][t], old[k]["flags"][t]), (k, t)
            assert np.allclose(ev[k]["test"][t], old[k]["test"][t], atol=1e-6), (k, t)


def run_ins(seed):
    main = pickle.loads((data.cache_dir() / "router" / "final_main.pkl").read_bytes())
    old = None
    if seed in OLD_SEEDS and (rd() / f"oodgate_ins_s{seed}.pkl").exists():
        old = pickle.loads((rd() / f"oodgate_ins_s{seed}.pkl").read_bytes())
    text_emb, cost = text_embeddings(TASKS), data.costs_ms()
    res = {"refs": {}, "folds": {}}
    for fold in range(data.N_OUTER):
        t0 = time.time()
        run = load_run(seed, fold, TASKS)
        if seed in OLD_SEEDS:
            refs = {n: main[(n, seed, fold)] for n in REFS}
        else:
            fams = families(run, ["va", "te"], text_emb, cost)
            refs = {}
            for n in REFS:
                _, cfg, out, sc, per, inv = choose(run, fams[n]())
                refs[n] = pack(run, out, cfg, sc)
            res["refs"].update({(n, seed, fold): refs[n] for n in REFS})
        cfg = refs["healthrouter"]["cfg"]
        hr = ood.hr_outputs(run, cfg, ["va", "te"])
        for t in TASKS:
            idx, P, _ = refs["healthrouter"]["test"][t]
            assert np.array_equal(idx, run[t]["idx_te"]) and np.allclose(hr["te"][t][0], P, atol=1e-5), (fold, t)
        ev = ood.evaluate(run, hr, ["va", "te"])
        if old is not None:
            check_old(ev, old[fold])
        sc = raw_scores(run, hr, ["va", "te"])
        res["folds"][fold] = {**slim(ev), "_idx": {t: run[t]["idx_te"] for t in TASKS},
                              "_scores_te": {s: sc[s]["te"] for s in SCORE_NAMES}}
        print(f"ins seed {seed} fold {fold}: q", {k: ev[k]["cfg"]["q"] for k in VARIANTS},
              f"HR cfg {cfg} ({time.time() - t0:.0f}s)", flush=True)
    res["checked_against_amendment8"] = old is not None
    return res


def run_ext(seed):
    store = pickle.loads((data.cache_dir() / "router" / "final_external.pkl").read_bytes())
    text_emb, cost = text_embeddings(TASKS), data.costs_ms()
    res = {"refs": {}, "conds": {}, "checked_against_amendment8": seed == 0}
    for cond in CONDITIONS:
        t0 = time.time()
        run = build_run(TASKS, cond, seed)
        if seed == 0:
            refs = {n: store[(n, cond)] for n in REFS}
        else:
            fams = families(run, ["va", "te"], text_emb, cost)
            refs = {}
            for n in REFS:
                _, cfg, out, sc, per, inv = choose(run, fams[n]())
                refs[n] = {"cfg": cfg, "val_macro": sc,
                           "test": {t: (out["te"][t][0].astype(np.float32), out["te"][t][1]) for t in TASKS}}
            res["refs"].update({(n, cond, seed): refs[n] for n in REFS})
        cfg = refs["healthrouter"]["cfg"]
        hr = ood.hr_outputs(run, cfg, ["va", "te"])
        for t in TASKS:
            assert np.allclose(hr["te"][t][0], refs["healthrouter"]["test"][t][0], atol=1e-5), (cond, t)
        ev = ood.evaluate(run, hr, ["va", "te"])
        if seed == 0:
            check_old(ev, pickle.loads((rd() / f"oodgate_ext_{cond}.pkl").read_bytes()))
        sc = raw_scores(run, hr, ["va", "te"])
        res["conds"][cond] = {**slim(ev), "_scores_te": {s: sc[s]["te"] for s in SCORE_NAMES},
                              "_scores_va": {s: sc[s]["va"] for s in SCORE_NAMES}}
        print(f"ext split {seed} {cond}: q", {k: ev[k]["cfg"]["q"] for k in VARIANTS},
              f"HR cfg {cfg} ({time.time() - t0:.0f}s)", flush=True)
    return res


def run_one(name):
    base = rd() / f"seeds5_{name}"
    if base.with_suffix(".json").exists():
        print("exists, skipped:", name)
        return
    t0 = time.time()
    kind, seed = name.split("_s")
    seed = int(seed)
    assert seed in SEEDS and kind in ("ins", "ext"), name
    res = run_ins(seed) if kind == "ins" else run_ext(seed)
    base.with_suffix(".pkl").write_bytes(pickle.dumps(res))
    base.with_suffix(".json").write_text(json.dumps({"run": name, "seconds": round(time.time() - t0, 1),
                                                     "checked_against_amendment8": res["checked_against_amendment8"]},
                                                    indent=1) + "\n")
    print("wrote", base.with_suffix(".json"), f"{time.time() - t0:.0f}s", flush=True)


# ----------------------------------------------------------------------------- aggregate helpers
def tci(x):
    """Mean, 95% t-interval across seeds, min, max."""
    x = np.asarray(x, float)
    m = float(x.mean())
    if len(x) < 2 or np.allclose(x, x[0]):
        return {"mean": r(m), "t_ci": [r(m), r(m)], "min": r(x.min()), "max": r(x.max()), "n": int(len(x))}
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return {"mean": r(m), "t_ci": [r(m - h), r(m + h)], "min": r(x.min()), "max": r(x.max()), "n": int(len(x))}


def auroc_pos_neg(pos, neg):
    s = np.concatenate([pos, neg])
    y = np.r_[np.ones(len(pos), int), np.zeros(len(neg), int)]
    return metrics.auroc(y, s)


def score_block(preds, ys, boots, names, seeds_n, diffs):
    """Seed-averaged per-task and macro scores with paired bootstrap; per-seed macro values."""
    rep = {k: {t: np.array([metrics.seed_mean_metric(t, ys[t], preds[k][t], b) for b in boots[t]]) for t in TASKS}
           for k in names}
    val = {k: {t: metrics.seed_mean_metric(t, ys[t], preds[k][t]) for t in TASKS} for k in names}
    per_seed = {k: [float(np.mean([metrics.primary(t, ys[t], preds[k][t][i]) for t in TASKS])) for i in range(seeds_n)]
                for k in names}
    out = {"scores": {}, "diffs": {}}
    for k in names:
        out["scores"][k] = {**{t: r(val[k][t]) for t in TASKS}, "macro": r(np.mean(list(val[k].values()))),
                            "macro_ci": [r(x) for x in metrics.ci(np.mean([rep[k][t] for t in TASKS], 0))],
                            "macro_per_seed": [r(x) for x in per_seed[k]], "macro_across_seeds": tci(per_seed[k])}
    for a, b in diffs:
        d = {}
        for t in TASKS:
            d[t] = {"value": r(val[a][t] - val[b][t]), "ci": [r(x) for x in metrics.ci(rep[a][t] - rep[b][t])]}
        md = np.mean([rep[a][t] for t in TASKS], 0) - np.mean([rep[b][t] for t in TASKS], 0)
        ps = np.array(per_seed[a]) - np.array(per_seed[b])
        d["macro"] = {"value": r(np.mean([val[a][t] - val[b][t] for t in TASKS])), "ci": [r(x) for x in metrics.ci(md)],
                      "excludes_zero": bool(metrics.ci(md)[0] > 0 or metrics.ci(md)[1] < 0),
                      "per_seed": [r(x) for x in ps], "across_seeds": tci(ps), "seeds_positive": int((ps > 0).sum())}
        out["diffs"][f"{a}_minus_{b}"] = d
    return out


def flag_block(flags_by_seed):
    """flags_by_seed: list over seeds of {task: bool array}. Rates in %."""
    out = {}
    for t in TASKS + ["all"]:
        per = [100 * (np.concatenate([f[x] for x in TASKS]).mean() if t == "all" else f[t].mean()) for f in flags_by_seed]
        out[t] = {"pooled": r(np.mean(per), 2), "per_seed": [r(x, 2) for x in per], **{k: v for k, v in tci(per).items() if k != "mean"}}
    return out


# ----------------------------------------------------------------------------- aggregate: external
def aggregate_external(seeds):
    runs = {s: pickle.loads((rd() / f"seeds5_ext_s{s}.pkl").read_bytes()) for s in seeds}
    old = pickle.loads((data.cache_dir() / "router" / "final_external.pkl").read_bytes())
    ref = {}
    for s in seeds:
        for cond in CONDITIONS:
            for n in REFS:
                ref[(n, cond, s)] = old[(n, cond)] if s == 0 else runs[s]["refs"][(n, cond, s)]
    ys = {t: candidates.external(t, CONDITIONS)["y_ext"] for t in TASKS}
    boots = {t: metrics.strat_boot_indices(ys[t], 2000, 31 + i) for i, t in enumerate(TASKS)}
    names_ref = {"healthrouter": "healthrouter", "distance_fallback": "healthrouter_fallback",
                 "uniform": "uniform_ensemble", "neighbourhood_router": "knn_router"}
    ext, nr = {}, {}
    for cond in CONDITIONS:
        preds = {k: {t: [runs[s]["conds"][cond][k]["test"][t] for s in seeds] for t in TASKS} for k in VARIANTS}
        preds.update({k: {t: [ref[(v, cond, s)]["test"][t][0] for s in seeds] for t in TASKS} for k, v in names_ref.items()})
        diffs = [(k, b) for k in VARIANTS for b in ("distance_fallback", "uniform", "healthrouter")] + \
                [("distance_fallback", "uniform"), ("healthrouter", "uniform"), ("healthrouter", "neighbourhood_router")]
        c = score_block(preds, ys, boots, list(preds), len(seeds), diffs)
        c["q_per_seed"] = {k: [runs[s]["conds"][cond][k]["cfg"]["q"] for s in seeds] for k in VARIANTS}
        c["q_per_seed"]["distance_fallback"] = [ref[("healthrouter_fallback", cond, s)]["cfg"]["fallback_q"] for s in seeds]
        c["healthrouter_cfg_per_seed"] = [ref[("healthrouter", cond, s)]["cfg"] for s in seeds]
        fl = {k: flag_block([runs[s]["conds"][cond][k]["flags"] for s in seeds]) for k in VARIANTS}
        fl["distance_fallback"] = flag_block([{t: ref[("healthrouter_fallback", cond, s)]["test"][t][1].all(1) for t in TASKS}
                                              for s in seeds])
        c["flag_rate_pct"] = fl
        # AUROC of the continuous scores
        au = {}
        for sc in SCORE_NAMES:
            au[sc] = {"vs_insource_validation": {}}
            for t in TASKS:
                v = [auroc_pos_neg(runs[s]["conds"][cond]["_scores_te"][sc][t], runs[s]["conds"][cond]["_scores_va"][sc][t])
                     for s in seeds]
                au[sc]["vs_insource_validation"][t] = {"per_seed": [r(x) for x in v], **tci(v)}
            mac = [np.mean([au[sc]["vs_insource_validation"][t]["per_seed"][i] for t in TASKS]) for i in range(len(seeds))]
            au[sc]["vs_insource_validation"]["mean_of_cohorts"] = {"per_seed": [r(x) for x in mac], **tci(mac)}
            if cond != "standard":
                au[sc]["vs_same_cohort_clean"] = {}
                for t in TASKS:
                    v = [auroc_pos_neg(runs[s]["conds"][cond]["_scores_te"][sc][t],
                                       runs[s]["conds"]["standard"]["_scores_te"][sc][t]) for s in seeds]
                    au[sc]["vs_same_cohort_clean"][t] = {"per_seed": [r(x) for x in v], **tci(v)}
                mac = [np.mean([au[sc]["vs_same_cohort_clean"][t]["per_seed"][i] for t in TASKS]) for i in range(len(seeds))]
                au[sc]["vs_same_cohort_clean"]["mean_of_cohorts"] = {"per_seed": [r(x) for x in mac], **tci(mac)}
        c["auroc"] = au
        ext[cond] = c
        # amendment-7 comparison over splits
        nr[cond] = {t: c["diffs"]["healthrouter_minus_neighbourhood_router"][t] for t in TASKS + ["macro"]}
        nr[cond]["healthrouter"] = c["scores"]["healthrouter"]["macro"]
        nr[cond]["neighbourhood_router"] = c["scores"]["neighbourhood_router"]["macro"]
        print("external", cond, "done", flush=True)
    return ext, nr


# ----------------------------------------------------------------------------- aggregate: in-source
def aggregate_insource(seeds):
    runs = {s: pickle.loads((rd() / f"seeds5_ins_s{s}.pkl").read_bytes()) for s in seeds}
    main = pickle.loads((data.cache_dir() / "router" / "final_main.pkl").read_bytes())
    store = {}
    for s in seeds:
        for f in range(data.N_OUTER):
            for n in REFS:
                store[(n, s, f)] = main[(n, s, f)] if s in OLD_SEEDS else runs[s]["refs"][(n, s, f)]
    ys = {t: data.load(t, data.ENCODERS[0], 224)[1] for t in TASKS}
    bo = {t: metrics.strat_boot_indices(ys[t], 2000, 17 + i) for i, t in enumerate(TASKS)}

    def assemble(get):
        P = {t: [] for t in TASKS}
        for s in seeds:
            for t in TASKS:
                K = int(ys[t].max()) + 1
                full = np.full((len(ys[t]), K), np.nan, np.float32)
                for f in range(data.N_OUTER):
                    full[runs[s]["folds"][f]["_idx"][t]] = get(s, f, t)
                assert not np.isnan(full).any()
                P[t].append(full)
        return P
    preds = {k: assemble(lambda s, f, t, k=k: runs[s]["folds"][f][k]["test"][t]) for k in VARIANTS}
    for k, v in {"healthrouter": "healthrouter", "distance_fallback": "healthrouter_fallback",
                 "uniform": "uniform_ensemble"}.items():
        for s in seeds:  # reference outputs must sit on the same test indices
            for f in range(data.N_OUTER):
                for t in TASKS:
                    assert np.array_equal(store[(v, s, f)]["test"][t][0], runs[s]["folds"][f]["_idx"][t])
        preds[k] = assemble(lambda s, f, t, v=v: store[(v, s, f)]["test"][t][1])
    diffs = [(k, "healthrouter") for k in VARIANTS + ["distance_fallback", "uniform"]] + [(k, "uniform") for k in VARIANTS]
    ins = score_block(preds, ys, bo, list(preds), len(seeds), diffs)
    ins["seeds"] = list(seeds)
    ins["q_per_seed_fold"] = {k: [runs[s]["folds"][f][k]["cfg"]["q"] for s in seeds for f in range(data.N_OUTER)] for k in VARIANTS}
    fl = {k: flag_block([{t: np.concatenate([runs[s]["folds"][f][k]["flags"][t] for f in range(data.N_OUTER)]) for t in TASKS}
                         for s in seeds]) for k in VARIANTS}
    fl["distance_fallback"] = flag_block([{t: np.concatenate([store[("healthrouter_fallback", s, f)]["test"][t][2].all(1)
                                                              for f in range(data.N_OUTER)]) for t in TASKS} for s in seeds])
    ins["flag_rate_pct"] = fl
    sub = {k: v for k, v in store.items() if k[0] in ("healthrouter_harness", "knn_router")}
    res = summarize(sub, TASKS, (224,), ours="healthrouter_harness")
    m = res["methods"]
    hnr = {"seeds": list(seeds),
           "harness": {"macro": m["healthrouter_harness"]["macro"], "calls": m["healthrouter_harness"]["invoked_mean"],
                       "ms": m["healthrouter_harness"]["latency_ms_mean"]},
           "neighbourhood_router": {"macro": m["knn_router"]["macro"], "calls": m["knn_router"]["invoked_mean"],
                                    "ms": m["knn_router"]["latency_ms_mean"]},
           "diff_harness_minus_neighbourhood_router": res["differences_vs_healthrouter_harness"]["knn_router"]}
    # amendment 11 (R4d): main in-distribution comparisons over the same seeds
    sub = {k: v for k, v in store.items() if k[0] in ("healthrouter", "healthrouter_harness", "knn_router",
                                                       "uniform_ensemble", "healthrouter_fallback")}
    r_hr = summarize(sub, TASKS, (224,), ours="healthrouter")
    r_h = summarize(sub, TASKS, (224,), ours="healthrouter_harness")
    hnr["main_methods"] = {
        "seeds": list(seeds),
        "methods": {n: {"macro": v["macro"], "calls": v["invoked_mean"], "ms": v["latency_ms_mean"],
                        "per_task": {t: v["per_task"][t]["value"] for t in TASKS}} for n, v in r_hr["methods"].items()},
        "healthrouter_minus": {n: r_hr["differences_vs_healthrouter"][n]
                               for n in ("knn_router", "uniform_ensemble", "healthrouter_fallback")},
        "harness_minus": {n: r_h["differences_vs_healthrouter_harness"][n] for n in ("uniform_ensemble", "knn_router")}}
    return ins, hnr


def aggregate():
    ext_seeds = [s for s in SEEDS if (rd() / f"seeds5_ext_s{s}.pkl").exists()]
    ins_seeds = [s for s in SEEDS if (rd() / f"seeds5_ins_s{s}.pkl").exists()]
    missing = [f"ext_s{s}" for s in SEEDS if s not in ext_seeds] + [f"ins_s{s}" for s in SEEDS if s not in ins_seeds]
    status = "complete" if not missing else "partial"
    seconds = {p.stem[len("seeds5_"):]: json.loads(p.read_text())["seconds"] for p in sorted(rd().glob("seeds5_*.json"))}
    common = {"amendment": "router_plan.json amendment 10, R4 (post-plan, review follow-up 2026-11-17)",
              "provenance": "scripts/router_review_seeds5.py", "status": status, "missing_runs": missing,
              "run_seconds": seconds,
              "seed_semantics": {
                  "in_source": "split seed s: outer 5-fold test assignment (1000+s), inner-train/validation hold-out "
                               "(2000+10s+fold), candidate inner OOF folds (3000+10s+fold); s0-s2 from final_main.pkl, s3-s4 new",
                  "external": "training split s: 80/20 train/validation hold-out of the in-source pool (4000+s) and candidate "
                              "OOF folds (3000+777+s); external images fixed; s0 from final_external.pkl, s1-s4 new"},
              "intervals": "scores: seed-averaged metric, 95% paired stratified image bootstrap (2,000 replicates; external "
                           "seeds 31+task index, in-source 17+task index); across_seeds: mean and 95% t-interval over seeds "
                           "(t with n-1 df), min, max; flag rates in %"}
    out = dict(common, variants=VARIANTS, q_grid=list(ood.QS), external_seeds=ext_seeds, in_source_seeds=ins_seeds)
    nr_out = dict(common)
    if ext_seeds:
        out["external"], nr_out["external_hr_minus_nr"] = aggregate_external(ext_seeds)
        if len(ext_seeds) > 1 and 0 in ext_seeds:
            e0, _ = aggregate_external([0])
            out["external_split0_only"] = {c: {"scores_macro": {k: v["macro"] for k, v in e0[c]["scores"].items()},
                                               "flag_rate_all_pct": {k: v["all"]["pooled"] for k, v in e0[c]["flag_rate_pct"].items()}}
                                           for c in CONDITIONS}
    if ins_seeds:
        out["in_source"], nr_out["in_distribution"] = aggregate_insource(ins_seeds)
        three = [s for s in ins_seeds if s in OLD_SEEDS]
        if len(three) == len(OLD_SEEDS) and len(ins_seeds) > len(three):
            i3, h3 = aggregate_insource(three)
            out["in_source_3seed_check"] = {"scores_macro": {k: v["macro"] for k, v in i3["scores"].items()},
                                            "flag_rate_all_pct": {k: v["all"]["pooled"] for k, v in i3["flag_rate_pct"].items()}}
            nr_out["in_distribution_3seed_check"] = h3
    (ROOT / "results" / "router_review_oodgate_5seed.json").write_text(json.dumps(out, indent=1) + "\n")
    (ROOT / "results" / "router_review_ext_nr_5seed.json").write_text(json.dumps(nr_out, indent=1) + "\n")
    print("wrote results/router_review_oodgate_5seed.json and router_review_ext_nr_5seed.json;", status, missing)


def aggregate_grouped():
    import router_review_grouped as grp
    seeds = [s for s in SEEDS if (rd() / f"grouped_s{s}.pkl").exists()]
    store = {}
    for s in seeds:
        store.update(pickle.loads((rd() / f"grouped_s{s}.pkl").read_bytes()))
    res = summarize(store, TASKS, (224,))
    meta = json.loads((ROOT / "results" / "router_review_groups.json").read_text())
    out = {"amendment": "router_plan.json amendment 10, R4c (amendment 9 R3b with split seeds 3 and 4 added)",
           "provenance": "scripts/router_review_grouped.py --seed s (unchanged); aggregated by scripts/router_review_seeds5.py",
           "seeds": seeds, "status": "complete" if len(seeds) == len(SEEDS) else "partial",
           "groups": {"mammography": meta["mammography_cbis_ddsm"]["patients"], "pathology": meta["pathology_pcam"]["slides"]},
           "shared_groups_train_test": sum(json.loads((rd() / f"grouped_s{s}.json").read_text())["shared_groups_train_test"]
                                           for s in seeds),
           "methods": {n: {"per_task": {t: v["per_task"][t]["value"] for t in TASKS}, "macro": v["macro"],
                           "invoked_mean": v["invoked_mean"], "latency_ms_mean": v["latency_ms_mean"]}
                       for n, v in res["methods"].items()},
           "differences_vs_healthrouter": res["differences_vs_healthrouter"]}
    assert grp.METHODS
    (ROOT / "results" / "router_review_grouped_5seed.json").write_text(json.dumps(out, indent=1) + "\n")
    for n, d in out["differences_vs_healthrouter"].items():
        print(f"HR - {n:24s}", {k: (v["value"], v["ci"]) for k, v in d.items() if k in ("mammography", "pathology", "macro")})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default=None, help="ins_s<seed> or ext_s<seed>, seed in 0..4")
    p.add_argument("--aggregate", action="store_true")
    p.add_argument("--aggregate-grouped", action="store_true")
    a = p.parse_args()
    if a.run:
        run_one(a.run)
    if a.aggregate:
        aggregate()
    if a.aggregate_grouped:
        aggregate_grouped()


if __name__ == "__main__":
    main()
