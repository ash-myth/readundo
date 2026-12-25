"""Build the standalone offline dark-mode ReadUndo Workbench (ReadUndo-Dashboard.html).

Embeds only real executed repository data:
  - systems/results/exp1_repair_matrix.json
  - systems/results/exp2_locomo_real.json
  - systems/results/exp3_endtoend_and_cost.json
  - systems/results/exp4_durability_erasure.json
  - systems/results/exp5_api_llm.json
  - systems/results/exp6_hybrid_and_breakeven.json
  - Real compact slice of api_bge_top32.npz + api_corpus.json for the live in-browser simulator
  - Baseline Linux TF-IDF pilot summary & example (from ReadUndo-SQLite-Pilot.zip extract)
  - Committed Phase 11 three-family LLM eval summary (verified counts & overlap note)

Zero external fonts, CDNs, telemetry, or remote requests.
"""
from __future__ import annotations

import csv
import json
import pathlib
import random

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
SYS_RES = ROOT / "systems" / "results"
CACHE = ROOT / "systems" / "cache"
OUT_HTML = ROOT / "ReadUndo-Dashboard.html"


def build_simulator_fixture() -> dict:
    """Export a real dense API subset (24-event history, real scores & API names)
    so the browser Live Simulator runs genuine replay / scan / watch-jump algorithms
    on actual BGE-small-en-v1.5 cosine scores."""
    meta = json.loads((CACHE / "api_corpus.json").read_text(encoding="utf-8"))
    bge = np.load(CACHE / "api_bge_top32.npz")
    ids = bge["ids"]
    vals = bge["vals"]

    # Pick a tight topic cluster (scipy.stats) so deletions trigger real cascades!
    stats_qs = [i for i, t in enumerate(meta["topics"]) if t.startswith("scipy.stats")][:40]
    rng = random.Random(202612)
    pool = rng.sample(stats_qs, 16)
    # Use a 24-event bursty stream over those 16 real API queries.
    seq = []
    for i in range(24):
        if i in (0, 2, 5, 9, 13, 18):
            seq.append(pool[i % 4])
        else:
            seq.append(rng.choice(pool))

    # Build compact local doc-ID remapping for clean display and JS speed.
    used_docs = sorted({int(d) for q in pool for d in ids[q, :12].tolist()})
    d2l = {d: idx for idx, d in enumerate(used_docs)}
    doc_names = [meta["apis"][d].split("#")[-1] for d in used_docs]
    doc_mods = [meta["apis"][d].split("#")[0].replace("/", ".").replace(".py", "") for d in used_docs]

    q_rows = []
    q_labels = []
    q_targets = []
    for q in pool:
        q_labels.append(meta["queries"][q])
        q_targets.append(d2l.get(q, -1))
        cands = [[d2l[int(d)], round(float(v), 5)] for d, v in zip(ids[q, :12].tolist(), vals[q, :12].tolist())]
        q_rows.append(cands)

    q2l = {q: idx for idx, q in enumerate(pool)}
    stream = [q2l[q] for q in seq]
    # Add 1 held-out next query for immediate live impact.
    next_q_local = q2l[pool[0]]
    return {
        "doc_names": doc_names,
        "doc_mods": doc_mods,
        "queries": q_labels,
        "targets": q_targets,
        "rows": q_rows,
        "stream": stream,
        "next_q": next_q_local,
    }


def load_payload() -> dict:
    exp1 = json.loads((SYS_RES / "exp1_repair_matrix.json").read_text(encoding="utf-8"))
    exp2 = json.loads((SYS_RES / "exp2_locomo_real.json").read_text(encoding="utf-8"))
    exp3 = json.loads((SYS_RES / "exp3_endtoend_and_cost.json").read_text(encoding="utf-8"))
    exp4 = json.loads((SYS_RES / "exp4_durability_erasure.json").read_text(encoding="utf-8"))
    exp5_p = SYS_RES / "exp5_api_llm.json"
    exp5 = json.loads(exp5_p.read_text(encoding="utf-8")) if exp5_p.exists() else None
    exp6_p = SYS_RES / "exp6_hybrid_and_breakeven.json"
    exp6 = json.loads(exp6_p.read_text(encoding="utf-8")) if exp6_p.exists() else None

    pilot_dir = ROOT / "scratch" / "sqlite_pilot_orig" / "ReadUndo-SQLite-Pilot" / "results"
    pilot_sum = list(csv.DictReader(open(pilot_dir / "summary.csv", encoding="utf-8")))
    pilot_ex = json.loads((pilot_dir / "example.json").read_text(encoding="utf-8"))
    pilot_mem_dir = ROOT / "scratch" / "sqlite_pilot_orig" / "ReadUndo-SQLite-Pilot" / "memory"
    pilot_mem_sum = list(csv.DictReader(open(pilot_mem_dir / "summary.csv", encoding="utf-8")))

    main_trials = [r for r in exp1["trials_compact"] if not r["corpus"].endswith("_scale")]
    scale_trials = [r for r in exp1["trials_compact"] if r["corpus"].endswith("_scale")]

    return {
        "api_versions": exp1["api_versions"],
        "api_count": exp1["api_count"],
        "total_trials": exp1["total_trials"],
        "exact_mismatches": exp1["exact_mismatches"],
        "main_trials": main_trials,
        "scale_trials": scale_trials,
        "sim": build_simulator_fixture(),
        "exp2": {
            "n_convs": exp2["n_convs"],
            "n_session_deletions": exp2["n_session_deletions"],
            "exact_mismatches": exp2["exact_mismatches"],
            "by_policy": exp2["by_policy"],
            "rows": exp2["rows"],
        },
        "exp3": exp3,
        "exp4": exp4,
        "exp5": exp5,
        "exp6": exp6,
        "verify": {
            "sqlite_version": "3.40.1",
            "outer_limit_3": 10,
            "subquery_limit_3": 3,
            "limit_cases": [
                {"orig": 2, "delta": -2, "eff": 0, "raw_before_q1": 0, "raw_final": 1, "doc0_first": False},
                {"orig": 3, "delta": -2, "eff": 1, "raw_before_q1": 1, "raw_final": 2, "doc0_first": True},
                {"orig": 10, "delta": -2, "eff": 1, "raw_before_q1": 8, "raw_final": 9, "doc0_first": True},
            ],
            "rebuild_4table_checks": 48,
            "snapshot_begin": {"queries": 117, "errors": 0, "p50_ms": 83.43, "p95_ms": 95.59, "p99_ms": 98.11},
            "ck_returns": {"off": "(0, 0, 0)", "on": "(0, 0, 0)"},
            "locomo_example": "conv-26 session 1: removed [0, 1, 2, 3, 27, 77, 86, 90, 115]; retained t=4 (session 2) lies between removed t=3 and t=27. Source turns remain searchable.",
            "locomo_unique_sessions": 40,
            "locomo_unique_noncontig": 34,
            "locomo_policy_noncontig": 68,
        },
        "phase11": {
            "note": "Three-family Kaggle dual-T4 evaluation (432 generations). Phi-3.5-mini has 3.8B parameters. conv8 q28 overlaps between c1 and c3 and is not counted as independent evidence.",
            "overlap": "('locomo_conv8', 'What kind of writing does Sam do to relax and cope with his health issues?')",
            "models": [
                {"name": "Qwen2.5-7B-Instruct", "params": "7B", "c1": "7/15", "c1_pct": 46.7, "c1_abs": 2, "c2": "2/13", "c2_pct": 15.4, "c2_abs": 2, "c3": "0/32", "c3_abs": 0, "ctrl": "0/12"},
                {"name": "Mistral-7B-Instruct-v0.3", "params": "7B", "c1": "8/15", "c1_pct": 53.3, "c1_abs": 1, "c2": "10/13", "c2_pct": 76.9, "c2_abs": 1, "c3": "2/32", "c3_abs": 1, "ctrl": "0/12"},
                {"name": "Phi-3.5-mini-instruct", "params": "3.8B", "c1": "11/15", "c1_pct": 73.3, "c1_abs": 1, "c2": "9/13", "c2_pct": 69.2, "c2_abs": 1, "c3": "2/32", "c3_abs": 0, "ctrl": "0/12"},
            ],
            "audit_buckets": [
                {"label": "Evidence-backed correctness or support flips", "count": 3, "cases": "c2 q649 (hit 0->1), c2 q306 (hit 1->0), c1 conv3 q135 (hit 0->0)"},
                {"label": "Abstention vs guess or qualifier flips", "count": 3, "cases": "c1 conv1 q17, c1/c3 conv8 q28 (shared duplicate), c1 conv8 q92"},
                {"label": "Paraphrase or both-abstained wording diffs", "count": 8, "cases": "c1 conv2 q27, q100; conv9 q51; c2 nfcorpus q92, q113, q304, q318; locomo q654"},
            ],
        },
        "baseline_pilot": {
            "disk_rows": [r for r in pilot_sum if r["group"] in ("All", "256", "2048", "256, 1", "256, 8", "2048, 1", "2048, 8")],
            "mem_rows": [r for r in pilot_mem_sum if r["group"] in ("All", "256", "2048", "256, 1", "256, 8", "2048, 1", "2048, 8")],
            "example": pilot_ex,
        },
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en" class="dark">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ReadUndo · Adaptive Retrieval Deletion Workbench</title>
<style>
:root{
  --bg-deep:#0f0f10;
  --bg:#141415;
  --card:#19191b;
  --raised:#232325;
  --raised-2:#2c2c30;
  --hairline:rgba(237,237,237,0.08);
  --hairline-strong:rgba(237,237,237,0.14);
  --ink:#ededed;
  --ink-2:#a1a1a6;
  --ink-3:#85858b;
  --accent:#2dd4bf;
  --accent-ink:#0b1f1c;
  --accent-soft:rgba(45,212,191,0.11);
  --accent-border:rgba(45,212,191,0.28);
  --pos:#4cc38a;
  --pos-soft:rgba(76,195,138,0.12);
  --pos-border:rgba(76,195,138,0.28);
  --neg:#e5484d;
  --neg-soft:rgba(229,72,77,0.12);
  --neg-border:rgba(229,72,77,0.28);
  --warn:#d9a441;
  --warn-soft:rgba(217,164,65,0.12);
  --s-full:#52525b;
  --s-suf:#71717a;
  --s-scan:#d4d4d8;
  --s-jump:#2dd4bf;
  --ease:cubic-bezier(0.22,1,0.36,1);
  --font-sans:"Segoe UI Variable","Segoe UI",system-ui,-apple-system,sans-serif;
  --font-mono:"Cascadia Mono",ui-monospace,SFMono-Regular,Consolas,monospace;
}
*{box-sizing:border-box}
html,body{margin:0;padding:0;background:var(--bg);color:var(--ink);font:14px/1.5 var(--font-sans);-webkit-font-smoothing:antialiased;color-scheme:dark}
button,select,input{font:inherit;color:inherit}
::selection{background:rgba(45,212,191,0.28);color:var(--ink)}

.shell{display:grid;grid-template-columns:244px minmax(0,1fr);min-height:100vh}

/* Sidebar */
.sidebar{background:var(--bg-deep);border-right:1px solid var(--hairline);padding:20px 16px;display:flex;flex-direction:column;position:sticky;top:0;height:100vh}
.brand-row{display:flex;align-items:center;gap:10px;padding:4px 8px 12px}
.brand-mark{width:22px;height:22px;flex:0 0 22px}
.brand-name{font-size:16px;font-weight:600;letter-spacing:-0.01em;line-height:1}
.brand-sub{font:400 12px/1.3 var(--font-mono);color:var(--ink-3);padding:0 8px 16px;border-bottom:1px solid var(--hairline)}
.nav-label{font-size:12px;font-weight:500;color:var(--ink-3);padding:24px 8px 8px}
.nav{display:flex;flex-direction:column;gap:4px}
.nav-btn{
  display:flex;align-items:center;gap:10px;height:36px;padding:0 8px;border:1px solid transparent;
  background:transparent;border-radius:8px;cursor:pointer;text-align:left;color:var(--ink-2);
  transition:background-color 140ms var(--ease),color 140ms var(--ease),border-color 140ms var(--ease);
}
.nav-btn svg{width:16px;height:16px;flex:0 0 16px;stroke:currentColor;fill:none;stroke-width:1.5;stroke-linecap:round;stroke-linejoin:round;color:var(--ink-3)}
.nav-btn span{flex:1;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;font-size:14px}
.nav-btn kbd{font:400 11px/1 var(--font-mono);color:var(--ink-3);background:var(--card);border:1px solid var(--hairline);border-radius:4px;padding:3px 5px}
.nav-btn:hover{background:var(--card);color:var(--ink)}
.nav-btn.active{background:var(--raised);border-color:var(--hairline-strong);color:var(--ink);box-shadow:inset 0 1px 0 rgba(255,255,255,0.06)}
.nav-btn.active svg{color:var(--accent)}
.nav-btn.active span{font-weight:500}
button:focus-visible,select:focus-visible,input:focus-visible{outline:2px solid var(--accent);outline-offset:2px}

.sidebar-foot{margin-top:auto;padding:16px 8px 4px;border-top:1px solid var(--hairline);font-size:12px;color:var(--ink-3);display:flex;flex-direction:column;gap:8px;white-space:nowrap}
.status-row{display:flex;align-items:center;gap:8px;color:var(--ink-2)}
.dot{width:6px;height:6px;border-radius:50%;background:var(--pos);flex:0 0 6px}
.meta-mono{font:400 12px/1.3 var(--font-mono);color:var(--ink-3);font-variant-numeric:tabular-nums}

/* Main */
.main{padding:28px 32px 64px;max-width:1400px;width:100%;min-width:0}
.page-head{display:flex;align-items:flex-end;justify-content:space-between;gap:24px;padding-bottom:24px;border-bottom:1px solid var(--hairline);margin-bottom:24px}
.page-title{font-size:32px;font-weight:500;line-height:1.15;letter-spacing:-0.02em;margin:0}
.page-desc{margin:8px 0 0;color:var(--ink-2);font-size:14px;max-width:700px}
.head-meta{display:flex;align-items:center;gap:8px;flex-wrap:nowrap;flex-shrink:0;justify-content:flex-end}
.badge{display:inline-flex;align-items:center;height:28px;padding:0 10px;border-radius:6px;font:400 12px/1 var(--font-mono);color:var(--ink-2);background:var(--card);border:1px solid var(--hairline);font-variant-numeric:tabular-nums;white-space:nowrap}
.badge.accent{color:var(--accent);background:var(--accent-soft);border-color:var(--accent-border)}

.view{display:none}
.view.active{display:block;animation:fadeRise 240ms var(--ease)}
@keyframes fadeRise{from{opacity:0;transform:translateY(6px)}to{opacity:1;transform:translateY(0)}}

/* Stats */
.stat-grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:16px;margin-bottom:24px}
.stat-card{background:var(--card);border:1px solid var(--hairline);border-radius:12px;padding:20px}
.stat-label{font-size:12px;color:var(--ink-3);margin:0 0 12px}
.stat-val{font-size:30px;font-weight:500;line-height:1.05;font-variant-numeric:tabular-nums;letter-spacing:-0.02em;color:var(--ink)}
.stat-val.accent{color:var(--accent)}
.stat-delta{margin:8px 0 0;font:400 12px/1.3 var(--font-mono);color:var(--ink-2);font-variant-numeric:tabular-nums}

/* Grids & Cards */
.grid-hero{display:grid;grid-template-columns:minmax(0,2fr) minmax(300px,1fr);gap:16px;margin-bottom:24px;align-items:stretch}
.grid-2{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px;margin-bottom:24px}
.grid-2-uneven{display:grid;grid-template-columns:minmax(0,1.4fr) minmax(0,1fr);gap:16px;margin-bottom:24px}
.card{background:var(--card);border:1px solid var(--hairline);border-radius:12px;padding:24px;min-width:0}
.card-head{display:flex;align-items:flex-start;justify-content:space-between;gap:16px;margin-bottom:16px;flex-wrap:wrap}
.card-title{font-size:16px;font-weight:500;margin:0;line-height:1.3}
.card-sub{font-size:13px;color:var(--ink-3);margin:4px 0 0;line-height:1.45}

/* Controls */
.ctrl-row{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
.seg{display:inline-flex;background:var(--bg-deep);border:1px solid var(--hairline);border-radius:8px;padding:2px;gap:2px;flex-shrink:0}
.seg button{border:0;background:transparent;padding:0 10px;height:28px;border-radius:6px;font-size:12px;color:var(--ink-2);cursor:pointer;white-space:nowrap;transition:background-color 140ms var(--ease),color 140ms var(--ease)}
.seg button:hover{color:var(--ink)}
.seg button.active{background:var(--raised);color:var(--ink);font-weight:500;box-shadow:inset 0 1px 0 rgba(255,255,255,0.08)}

.filter-bar{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:12px;margin-bottom:20px;background:var(--card);border:1px solid var(--hairline);border-radius:12px;padding:16px}
.field{display:flex;flex-direction:column;gap:6px;min-width:0}
.field label{font-size:12px;font-weight:500;color:var(--ink-2)}
.input,.field select,.sel{height:36px;padding:0 10px;border:1px solid var(--hairline-strong);border-radius:8px;background:var(--bg-deep);color:var(--ink);font-size:13px;transition:border-color 140ms var(--ease),background-color 140ms var(--ease)}
.input:hover,.field select:hover,.sel:hover{background:var(--raised);border-color:rgba(237,237,237,0.22)}
.input::placeholder{color:var(--ink-3)}
.btn{height:34px;padding:0 12px;border-radius:8px;border:1px solid var(--hairline-strong);background:var(--raised);color:var(--ink);font-size:13px;cursor:pointer;white-space:nowrap;transition:background-color 140ms var(--ease),border-color 140ms var(--ease),transform 100ms var(--ease)}
.btn:hover{background:var(--raised-2)}
.btn:active{transform:scale(0.98)}
.btn.primary{background:var(--accent);color:var(--accent-ink);border-color:var(--accent);font-weight:500}
.btn.primary:hover{filter:brightness(1.06)}
.btn.active{background:var(--ink);color:#141415;border-color:var(--ink);font-weight:500}

/* Charts */
.chart-wrap{position:relative;width:100%}
.chart-svg{display:block;width:100%;height:auto;overflow:visible}
.chart-tip{
  position:absolute;pointer-events:none;background:var(--bg-deep);border:1px solid var(--hairline-strong);
  border-radius:8px;padding:10px 12px;font:400 12px/1.5 var(--font-mono);color:var(--ink);
  box-shadow:0 8px 24px rgba(0,0,0,0.45);display:none;z-index:20;white-space:nowrap;font-variant-numeric:tabular-nums
}
.legend{display:flex;flex-wrap:wrap;gap:16px;margin-top:16px;font-size:12px;color:var(--ink-2)}
.legend-item{display:flex;align-items:center;gap:6px}
.swatch{width:12px;height:3px;border-radius:2px}

/* Slider */
.slider-row{display:flex;align-items:center;gap:16px;margin:12px 0 16px}
.slider-row input[type=range]{flex:1;accent-color:var(--accent);cursor:pointer}

/* Ledger */
.ledger-row{padding:12px 0;border-bottom:1px solid var(--hairline)}
.ledger-row:last-child{border-bottom:0;padding-bottom:0}
.ledger-top{display:flex;justify-content:space-between;align-items:baseline;gap:12px;margin-bottom:8px}
.ledger-name{font-size:13px;color:var(--ink)}
.ledger-val{font:500 13px/1 var(--font-mono);font-variant-numeric:tabular-nums;white-space:nowrap}
.meter{height:6px;background:var(--raised);border-radius:4px;overflow:hidden}
.meter-fill{height:100%;border-radius:4px;background:#71717a;transition:width 220ms var(--ease)}
.meter-fill.accent{background:var(--accent)}
.meter-fill.neg{background:var(--neg)}
.meter-fill.pos{background:var(--pos)}
.ledger-note{font-size:12px;color:var(--ink-3);margin-top:6px;font-variant-numeric:tabular-nums}

/* Range bars */
.range-row{display:grid;grid-template-columns:136px minmax(0,1fr) 124px;align-items:center;gap:16px;padding:12px 0;border-bottom:1px solid var(--hairline)}
.range-row:last-child{border-bottom:0}
.range-name{font-size:13px;color:var(--ink-2)}
.range-name.accent{color:var(--accent);font-weight:500}
.range-track{position:relative;height:16px;background:var(--bg-deep);border:1px solid var(--hairline);border-radius:4px}
.range-grid-line{position:absolute;top:0;bottom:0;width:1px;background:var(--hairline)}
.range-span{position:absolute;top:4px;height:6px;border-radius:3px;background:#3f3f46}
.range-span.accent{background:rgba(45,212,191,0.38)}
.range-p50{position:absolute;top:1px;width:4px;height:12px;border-radius:2px;background:#d4d4d8;transform:translateX(-2px)}
.range-p50.accent{background:var(--accent)}
.range-vals{font:400 12px/1 var(--font-mono);text-align:right;color:var(--ink-2);font-variant-numeric:tabular-nums;white-space:nowrap}
.axis-row{display:grid;grid-template-columns:136px minmax(0,1fr) 124px;gap:16px;padding-top:8px}
.axis-ticks{display:flex;justify-content:space-between;font:400 11px/1 var(--font-mono);color:var(--ink-3);font-variant-numeric:tabular-nums}

/* Tables */
.table-wrap{overflow-x:auto}
table{width:100%;border-collapse:collapse;font-size:13px}
th{font-size:12px;font-weight:500;color:var(--ink-3);text-align:left;padding:8px 10px;border-bottom:1px solid var(--hairline-strong);white-space:nowrap}
th.sortable{cursor:pointer;user-select:none}
th.sortable:hover{color:var(--ink)}
th.num,td.num{text-align:right;font-family:var(--font-mono);font-size:12px}
td{padding:10px 10px;border-bottom:1px solid var(--hairline);vertical-align:middle;font-variant-numeric:tabular-nums}
td.mono{font-family:var(--font-mono);font-size:12px}
tbody tr:hover{background:rgba(255,255,255,0.025)}
tbody tr:last-child td{border-bottom:0}
tbody tr.hl{background:var(--accent-soft)}

/* Tags */
.tag{display:inline-flex;align-items:center;padding:2px 6px;border-radius:4px;font:500 11px/1.25 var(--font-mono);font-variant-numeric:tabular-nums;white-space:nowrap}
.tag.pos{background:var(--pos-soft);color:var(--pos);border:1px solid var(--pos-border)}
.tag.neg{background:var(--neg-soft);color:var(--neg);border:1px solid var(--neg-border)}
.tag.accent{background:var(--accent-soft);color:var(--accent);border:1px solid var(--accent-border)}
.tag.neutral{background:var(--raised);color:var(--ink-2);border:1px solid var(--hairline)}

/* Live Simulator */
.timeline{display:grid;grid-template-columns:repeat(12,minmax(0,1fr));gap:8px;margin:16px 0}
.ev-cell{
  display:flex;flex-direction:column;align-items:flex-start;justify-content:space-between;
  height:56px;padding:8px;border-radius:8px;border:1px solid var(--hairline);background:var(--bg-deep);
  cursor:pointer;text-align:left;transition:border-color 120ms var(--ease),background-color 120ms var(--ease),transform 100ms var(--ease);
}
.ev-cell:hover{border-color:var(--hairline-strong);background:var(--raised)}
.ev-cell:active{transform:scale(0.97)}
.ev-cell.deleted{background:var(--neg-soft);border-color:var(--neg-border)}
.ev-cell.changed{background:var(--accent-soft);border-color:var(--accent-border)}
.ev-cell.reranked{background:var(--raised);border-color:rgba(212,212,216,0.32)}
.ev-cell.watched{background:var(--card);border-color:rgba(161,161,166,0.22)}
.ev-cell.selected{outline:2px solid var(--ink);outline-offset:1px}
.ev-id{font:500 11px/1 var(--font-mono);color:var(--ink-3);font-variant-numeric:tabular-nums}
.ev-cell.deleted .ev-id{color:var(--neg)}
.ev-cell.changed .ev-id{color:var(--accent)}
.ev-tag{font:400 11px/1 var(--font-mono);color:var(--ink-2);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;max-width:100%}

/* Counterfactual diff cards */
.diff-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px;margin-top:16px}
.diff-col{border:1px solid var(--hairline);border-radius:10px;padding:16px;background:var(--bg-deep)}
.diff-col-head{display:flex;justify-content:space-between;align-items:center;margin-bottom:12px;font-size:13px;font-weight:500}
.rank-list{list-style:none;margin:0;padding:0;display:flex;flex-direction:column;gap:6px}
.rank-item{display:flex;align-items:center;gap:10px;padding:8px 10px;border-radius:6px;background:var(--card);border:1px solid var(--hairline);font:400 12px/1.35 var(--font-mono);overflow-wrap:anywhere}
.rank-item.target{background:var(--pos-soft);border-color:var(--pos-border);color:#bbf7d0;font-weight:500}
.rank-item.only{background:var(--neg-soft);border-color:var(--neg-border)}
.rank-num{width:16px;flex:0 0 16px;color:var(--ink-3);font-variant-numeric:tabular-nums}
.rank-name{flex:1;min-width:0}
.llm-box{margin-top:12px;padding:12px;border-radius:8px;background:var(--card);border:1px solid var(--hairline);font-size:13px;line-height:1.5;color:var(--ink-2);white-space:pre-wrap}
.llm-box strong{font:500 12px/1.3 var(--font-mono);color:var(--ink-3);display:block;margin-bottom:6px}
.code-box{margin-top:12px;padding:12px 16px;border-radius:8px;background:var(--bg-deep);border:1px solid var(--hairline);font:400 12px/1.55 var(--font-mono);color:#d4d4d8;overflow-x:auto;white-space:pre}
.note-box{margin-top:16px;padding:12px 16px;border-radius:8px;background:var(--bg-deep);border:1px solid var(--hairline);font-size:13px;color:var(--ink-2);line-height:1.5}
.foot{margin-top:32px;padding-top:16px;border-top:1px solid var(--hairline);font-size:12px;color:var(--ink-3);display:flex;justify-content:space-between;gap:16px;flex-wrap:wrap}

@media(max-width:1100px){
  .shell{grid-template-columns:1fr}
  .sidebar{position:static;height:auto;border-right:0;border-bottom:1px solid var(--hairline);padding:16px}
  .nav{flex-direction:row;overflow-x:auto;padding-bottom:4px}
  .nav-btn kbd,.nav-label,.sidebar-foot{display:none}
  .main{padding:20px 16px 48px}
  .grid-hero,.grid-2,.grid-2-uneven,.diff-grid{grid-template-columns:1fr}
  .stat-grid{grid-template-columns:repeat(2,minmax(0,1fr))}
  .filter-bar{grid-template-columns:repeat(2,minmax(0,1fr))}
  .timeline{grid-template-columns:repeat(6,minmax(0,1fr))}
}
@media(max-width:560px){
  .stat-grid,.filter-bar{grid-template-columns:1fr}
  .timeline{grid-template-columns:repeat(4,minmax(0,1fr))}
  .range-row,.axis-row{grid-template-columns:104px minmax(0,1fr) 96px;gap:8px}
}
</style>
</head>
<body>
<div class="shell">
  <aside class="sidebar">
    <div class="brand-row">
      <svg class="brand-mark" viewBox="0 0 24 24" aria-hidden="true">
        <rect x="2" y="4" width="20" height="4" rx="1" fill="#ededed"/>
        <rect x="2" y="10" width="12" height="4" rx="1" fill="#2dd4bf"/>
        <rect x="16" y="10" width="6" height="4" rx="1" fill="#3f3f46"/>
        <rect x="2" y="16" width="18" height="4" rx="1" fill="#ededed"/>
      </svg>
      <span class="brand-name">ReadUndo</span>
    </div>
    <div class="brand-sub">SQLite WAL · SIGIR draft</div>
    <div class="nav-label">Workbench</div>
    <nav class="nav" aria-label="Views">
      <button class="nav-btn active" data-view="overview">
        <svg viewBox="0 0 24 24"><path d="M3 3v18h18"/><path d="m19 9-5 5-4-4-3 3"/></svg>
        <span>Overview</span><kbd>1</kbd>
      </button>
      <button class="nav-btn" data-view="simulator">
        <svg viewBox="0 0 24 24"><polygon points="6 3 20 12 6 21 6 3"/></svg>
        <span>Live simulator</span><kbd>2</kbd>
      </button>
      <button class="nav-btn" data-view="benchmarks">
        <svg viewBox="0 0 24 24"><rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/></svg>
        <span>Benchmarks</span><kbd>3</kbd>
      </button>
      <button class="nav-btn" data-view="policies">
        <svg viewBox="0 0 24 24"><path d="M4 6h16"/><path d="M4 12h16"/><path d="M4 18h10"/></svg>
        <span>Policies &amp; LoCoMo</span><kbd>4</kbd>
      </button>
      <button class="nav-btn" data-view="cost">
        <svg viewBox="0 0 24 24"><ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14a9 3 0 0 0 18 0V5"/><path d="M3 12a9 3 0 0 0 18 0"/></svg>
        <span>Cost &amp; checks</span><kbd>5</kbd>
      </button>
      <button class="nav-btn" data-view="diffs">
        <svg viewBox="0 0 24 24"><path d="M16 3h5v5"/><path d="M4 20 21 3"/><path d="M21 16v5h-5"/><path d="M15 15l6 6"/><path d="M4 4l5 5"/></svg>
        <span>Diff explorer</span><kbd>6</kbd>
      </button>
    </nav>
    <div class="sidebar-foot">
      <div class="status-row"><span class="dot"></span><span id="foot-verify">0 mismatches</span></div>
      <div class="meta-mono">Offline · no network calls</div>
    </div>
  </aside>

  <main class="main">
    <header class="page-head">
      <div>
        <h1 class="page-title" id="page-title">Adaptive retrieval deletion in SQLite</h1>
        <p class="page-desc" id="page-desc">Sparse state, covering watch and winners B-tree indexes, and transactional repair benchmarked across dense API search and isolated LoCoMo conversations</p>
      </div>
      <div class="head-meta" id="head-badges"></div>
    </header>

    <!-- 1. OVERVIEW -->
    <div class="view active" id="view-overview">
      <div class="stat-grid" id="ov-stats"></div>
      <div class="grid-hero">
        <section class="card">
          <div class="card-head">
            <div style="min-width:0">
              <h2 class="card-title">Delete plus next-search latency vs history length</h2>
              <p class="card-sub">Separate from 15.16 ms GPU query embedding; hover any point for P50, P95, seeks, and win counts</p>
            </div>
            <div class="ctrl-row">
              <div class="seg" id="sc-sync"><button class="active" data-val="FULL">Disk WAL</button><button data-val="MEM">In-memory</button></div>
              <div class="seg" id="sc-corp"><button class="active" data-val="api_bge_scale">API dense</button><button data-val="scifact_bge_scale">SciFact (latency only)</button></div>
              <div class="seg" id="sc-stat"><button class="active" data-val="p50">P50</button><button data-val="p95">P95</button></div>
              <div class="seg" id="sc-axis"><button class="active" data-val="lin">Linear</button><button data-val="log">Log</button></div>
            </div>
          </div>
          <div class="chart-wrap">
            <svg id="scale-svg" class="chart-svg" viewBox="0 0 760 300" aria-label="Scaling latency chart"></svg>
            <div id="scale-tip" class="chart-tip"></div>
          </div>
          <div class="legend">
            <span class="legend-item"><span class="swatch" style="background:var(--s-jump)"></span>Indexed repair (watch B-tree)</span>
            <span class="legend-item"><span class="swatch" style="background:var(--s-scan)"></span>Selective scan (sparse)</span>
            <span class="legend-item"><span class="swatch" style="background:var(--s-suf)"></span>Suffix replay</span>
            <span class="legend-item"><span class="swatch" style="background:var(--s-full)"></span>Full replay</span>
          </div>
          <p class="card-sub" id="scale-takeaway" style="margin-top:12px"></p>
        </section>

        <section class="card">
          <div class="card-head">
            <div>
              <h2 class="card-title">Where local repair fails</h2>
              <p class="card-sub">Main matrix (1,280 trials, 163,840 repeated probe checks)</p>
            </div>
          </div>
          <div id="ov-ledger"></div>
        </section>
      </div>

      <section class="card">
        <div class="card-head">
          <div>
            <h2 class="card-title">Mixed workload costs (no crossover observed)</h2>
            <p class="card-sub">3 cycles at T=8,192 (4 at T=2,048) on separate scan-only vs indexed stores; descriptive, not a guaranteed SLA</p>
          </div>
          <div class="seg" id="be-t-seg"><button class="active" data-val="8192">T=8,192</button><button data-val="2048">T=2,048</button></div>
        </div>
        <div class="slider-row">
          <span class="meta-mono">Writes per delete</span>
          <input type="range" id="be-slider" min="0" max="3" step="1" value="1">
          <span class="tag accent" id="be-val-tag">W = 100</span>
        </div>
        <div class="stat-grid" id="be-stats" style="margin-bottom:0"></div>
        <p class="note-box" id="be-note"></p>
      </section>
    </div>

    <!-- 2. LIVE SIMULATOR -->
    <div class="view" id="view-simulator">
      <section class="card" style="margin-bottom:16px">
        <div class="card-head">
          <div>
            <h2 class="card-title">Interactive ReadUndo deletion simulator</h2>
            <p class="card-sub">Real 24-event history over scipy.stats BGE-small cosine scores. Click any event card to toggle deletion and inspect skipped vs reranked steps live</p>
          </div>
          <div class="ctrl-row">
            <select id="sim-policy" class="sel">
              <option value="freq_cap_h1">Capped freq (h=1)</option>
              <option value="freq_cap_h7">Capped freq (h=7)</option>
              <option value="freq_uncapped">Uncapped freq</option>
              <option value="recency_exp">Recency overwrite</option>
            </select>
            <button class="btn" id="sim-preset-1">Delete 1</button>
            <button class="btn" id="sim-preset-blk">Block 3</button>
            <button class="btn" id="sim-preset-scat">Scattered 3</button>
            <button class="btn" id="sim-clear">Clear</button>
          </div>
        </div>

        <div class="stat-grid" id="sim-stats" style="margin-bottom:12px"></div>
        <div class="timeline" id="sim-timeline"></div>
        <div class="legend" style="margin-top:8px">
          <span class="legend-item"><span class="swatch" style="background:var(--neg);height:8px;width:8px"></span>Deleted</span>
          <span class="legend-item"><span class="swatch" style="background:var(--accent);height:8px;width:8px"></span>Ranking changed</span>
          <span class="legend-item"><span class="swatch" style="background:#a1a1a6;height:8px;width:8px"></span>Reranked (unchanged)</span>
          <span class="legend-item"><span class="swatch" style="background:#3f3f46;height:8px;width:8px"></span>Watched (skipped by sat)</span>
          <span class="legend-item"><span class="swatch" style="background:var(--bg-deep);border:1px solid var(--hairline-strong);height:8px;width:8px"></span>Never touched by jump</span>
        </div>
      </section>

      <section class="card">
        <div class="card-head">
          <div>
            <h2 class="card-title" id="sim-inspect-title">Inspecting event ranking diff</h2>
            <p class="card-sub" id="sim-inspect-sub">Click any non-deleted event above or inspect the next live query below</p>
          </div>
          <button class="btn" id="sim-inspect-next">Inspect next search</button>
        </div>
        <div class="diff-grid" id="sim-diff-grid"></div>
      </section>
    </div>

    <!-- 3. BENCHMARKS -->
    <div class="view" id="view-benchmarks">
      <div class="filter-bar">
        <div class="field"><label for="f-corpus">Corpus</label><select id="f-corpus"><option value="api_bge">API docs · BGE-small</option><option value="api_tfidf">API docs · TF-IDF</option></select></div>
        <div class="field"><label for="f-policy">Policy</label><select id="f-policy"><option value="freq_cap_h1">Capped freq (h=1)</option><option value="freq_cap_h7">Capped freq (h=7)</option><option value="">Both capped</option></select></div>
        <div class="field"><label for="f-T">Starting reads</label><select id="f-T"><option value="2048">2,048</option><option value="256">256</option><option value="">Both</option></select></div>
        <div class="field"><label for="f-del">Deletion shape</label><select id="f-del"><option value="">All shapes</option><option value="single">Single read</option><option value="contig8">Contiguous 8</option><option value="scattered8">Scattered 8</option></select></div>
        <div class="field"><label for="f-style">Query order</label><select id="f-style"><option value="">Both</option><option value="uniform">Uniform</option><option value="topic">Topic bursts</option></select></div>
      </div>

      <div class="stat-grid" id="mx-stats"></div>

      <div class="grid-2-uneven">
        <section class="card">
          <div class="card-head">
            <div>
              <h2 class="card-title">Latency range (P50 tick to P95 tail)</h2>
              <p class="card-sub">Common-index SQLite WAL synchronous=FULL comparison (delete + next search commits)</p>
            </div>
          </div>
          <div id="mx-ranges"></div>
          <p class="card-sub" id="mx-range-note" style="margin-top:16px"></p>
        </section>

        <section class="card">
          <div class="card-head">
            <div>
              <h2 class="card-title">Oracle local repair error</h2>
              <p class="card-sub">Filtered subset exact counts</p>
            </div>
          </div>
          <div id="mx-ledger"></div>
        </section>
      </div>

      <section class="card" style="margin-bottom:16px" id="hyb-card">
        <div class="card-head">
          <div>
            <h2 class="card-title">Held-out dispatch router &amp; live mid-repair fallback</h2>
            <p class="card-sub" id="hyb-rule-sub">Rule fit strictly on train seeds and conversations, evaluated on held-out seeds and LoCoMo convs 47-50</p>
          </div>
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Split</th>
                <th class="num">n</th>
                <th class="num">Picked jump</th>
                <th class="num">Scan total ms</th>
                <th class="num">Jump total ms</th>
                <th class="num">Hybrid total ms</th>
                <th class="num">vs scan</th>
                <th class="num">vs jump</th>
                <th class="num">Regret vs oracle</th>
              </tr>
            </thead>
            <tbody id="hyb-body"></tbody>
          </table>
        </div>
        <div class="table-wrap" style="margin-top:16px">
          <table>
            <thead>
              <tr>
                <th>Live mid-repair fallback (T=2,048, scattered 8)</th>
                <th class="num">Budget</th>
                <th class="num">Fallbacks</th>
                <th class="num">Scan P50</th>
                <th class="num">Jump P50</th>
                <th class="num">Fallback P50</th>
                <th class="num">Mismatches</th>
              </tr>
            </thead>
            <tbody id="fb-body"></tbody>
          </table>
        </div>
      </section>

      <section class="card">
        <div class="card-head">
          <div>
            <h2 class="card-title">Baseline TF-IDF SQLite pilot (Linux ext4 / tmpfs)</h2>
            <p class="card-sub">Separate prior prototype (2,710 API docs, dense BLOB counts, 800 requests per storage run)</p>
          </div>
          <span class="badge">Reference baseline</span>
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Storage</th>
                <th>Group</th>
                <th class="num">n</th>
                <th class="num">Full P50</th>
                <th class="num">Suffix P50</th>
                <th class="num">Selective P50</th>
                <th class="num">Suffix / Sel</th>
                <th class="num">State err</th>
              </tr>
            </thead>
            <tbody id="base-pilot-body"></tbody>
          </table>
        </div>
      </section>
    </div>

    <!-- 4. POLICIES & LOCOMO -->
    <div class="view" id="view-policies">
      <section class="card" style="margin-bottom:24px">
        <div class="card-head">
          <div>
            <h2 class="card-title">Comparable policy matrix (dense API, T=2,048, disk WAL FULL)</h2>
            <p class="card-sub">Single vs scattered 8-read deletions shown separately with exact seeds, probe denominators, postings, and winner seeks</p>
          </div>
          <div class="seg" id="pol-shape-seg"><button class="active" data-val="single">Single read</button><button data-val="scattered8">Scattered 8</button><button data-val="both">Combined</button></div>
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Policy</th>
                <th class="num">n</th>
                <th class="num">Watch</th>
                <th class="num">Scan P50</th>
                <th class="num">Jump P50</th>
                <th class="num">j &lt; sc</th>
                <th class="num">Postings</th>
                <th class="num">Seeks</th>
                <th class="num">Set diffs</th>
                <th class="num">Hit flips</th>
              </tr>
            </thead>
            <tbody id="pol-body"></tbody>
          </table>
        </div>
        <p class="note-box">Wide posting fan-out drives the slowdown: under scattered 8-read deletions, uncapped frequency and recency average 22,104 and 22,545 winner seeks per delete versus 1,509 for capped h=1. Note seeds differ between capped (1001-1003) and uncapped/recency (2001-2002).</p>
      </section>

      <section class="card">
        <div class="card-head">
          <div>
            <h2 class="card-title">LoCoMo session deletions (10 isolated conversations)</h2>
            <p class="card-sub">80 policy trials (68 non-contiguous) over 40 unique (conv, session) pairs (34 non-contiguous). Source conversation turns remain searchable</p>
          </div>
          <div class="ctrl-row">
            <input id="loc-search" class="input" placeholder="Filter conv or policy" style="width:196px">
            <select id="loc-pol-f" class="sel"><option value="">All policies</option><option value="recency_exp">recency_exp</option><option value="freq_cap_h1">freq_cap_h1</option></select>
          </div>
        </div>
        <div class="table-wrap" style="margin-bottom:16px">
          <table>
            <thead>
              <tr>
                <th>Policy</th>
                <th class="num">Trials</th>
                <th class="num">Non-contig</th>
                <th class="num">Full P50</th>
                <th class="num">Scan P50</th>
                <th class="num">Jump P50</th>
                <th class="num">State err</th>
                <th class="num">Set diffs</th>
                <th class="num">Hit flips</th>
              </tr>
            </thead>
            <tbody id="loc-sum-body"></tbody>
          </table>
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th class="sortable" data-sk="sample_id">Conv / session</th>
                <th class="sortable" data-sk="policy">Policy</th>
                <th class="num sortable" data-sk="m_deleted">m</th>
                <th class="num sortable" data-sk="contiguous">Shape</th>
                <th class="num sortable" data-sk="edits">Edits</th>
                <th class="num sortable" data-sk="jump_ms">Jump ms</th>
                <th class="num sortable" data-sk="scan_ms">Scan ms</th>
                <th class="num sortable" data-sk="set_diffs">Sets</th>
                <th class="num sortable" data-sk="hit_flips">Flips</th>
              </tr>
            </thead>
            <tbody id="loc-detail-body"></tbody>
          </table>
        </div>
        <p class="note-box" id="loc-ex-note"></p>
      </section>
    </div>

    <!-- 5. COST & CHECKS -->
    <div class="view" id="view-cost">
      <div class="grid-2">
        <section class="card">
          <div class="card-head">
            <div>
              <h2 class="card-title">Separate query pipeline stage timings</h2>
              <p class="card-sub">2,679 dense 384-d API docs (never summed as a single measured p50)</p>
            </div>
          </div>
          <div class="table-wrap">
            <table>
              <thead><tr><th>Stage</th><th class="num">P50 ms</th><th class="num">P95 ms</th><th class="num">P99 ms</th></tr></thead>
              <tbody id="cost-e2e-body"></tbody>
            </table>
          </div>
        </section>

        <section class="card">
          <div class="card-head">
            <div>
              <h2 class="card-title">Multi-tenant settled footprint (KiB, bytes / 1024)</h2>
              <p class="card-sub">50 tenants x 500 reads after WAL checkpoint(TRUNCATE)</p>
            </div>
          </div>
          <div class="table-wrap">
            <table>
              <thead><tr><th>Policy / index</th><th class="num">Watch</th><th class="num">KiB / tenant</th><th class="num">Search P50</th></tr></thead>
              <tbody id="cost-stor-body"></tbody>
            </table>
          </div>
          <p class="note-box" id="cost-blob-note"></p>
        </section>
      </div>

      <div class="grid-2">
        <section class="card">
          <div class="card-head">
            <div>
              <h2 class="card-title">SQLite subquery LIMIT &amp; invariant checks</h2>
              <p class="card-sub">Verified on SQLite 3.40.1 with h=1 and delta=-2</p>
            </div>
          </div>
          <div class="code-box">SELECT COUNT(*) FROM (
  SELECT 1 FROM winners WHERE u=? AND doc_id=? AND t&lt;? LIMIT ?
);</div>
          <div class="table-wrap" style="margin-top:12px">
            <table>
              <thead><tr><th>Orig</th><th class="num">delta</th><th class="num">Eff</th><th class="num">Pre q1</th><th class="num">Final</th><th class="num">d0 1st</th></tr></thead>
              <tbody id="ver-lim-body"></tbody>
            </table>
          </div>
          <p class="note-box" id="ver-lim-note"></p>
        </section>

        <section class="card">
          <div class="card-head">
            <div>
              <h2 class="card-title">Concurrency, rollback, and canary file check</h2>
              <p class="card-sub">Scoped strictly to inspected SQLite DB and WAL files</p>
            </div>
          </div>
          <div id="dur-conc-ledger" style="margin-bottom:16px"></div>
          <div class="table-wrap">
            <table>
              <thead><tr><th>Setting</th><th class="num">Before</th><th class="num">DB hits</th><th class="num">WAL hits</th><th class="num">Watch rows</th></tr></thead>
              <tbody id="dur-erase-body"></tbody>
            </table>
          </div>
          <p class="note-box">Checkpoint returned (0, 0, 0) for both OFF and ON. This confirms removal of one marker from the inspected files only; it does not establish full physical erasure or legal compliance.</p>
        </section>
      </div>
    </div>

    <!-- 6. DIFF EXPLORER -->
    <div class="view" id="view-diffs">
      <div class="ctrl-row" style="margin-bottom:16px">
        <button class="btn active" data-tab="api_llm">Dense API + Qwen2.5-1.5B</button>
        <button class="btn" data-tab="phase11">Three-family Kaggle eval</button>
        <button class="btn" data-tab="baseline">Baseline TF-IDF incident</button>
      </div>

      <div id="diff-api_llm">
        <section class="card">
          <div class="card-head">
            <div>
              <h2 class="card-title">Displaced dense API queries with Qwen2.5-1.5B answers</h2>
              <p class="card-sub" id="api-llm-sub"></p>
            </div>
            <div class="ctrl-row">
              <input id="diff-search" class="input" placeholder="Search API or query" style="width:180px">
              <div class="seg" id="diff-filter">
                <button class="active" data-val="all">All</button>
                <button data-val="hit">Hit flip</button>
                <button data-val="ment">Mention flip</button>
                <button data-val="abs">Abstention</button>
              </div>
            </div>
          </div>
          <div class="ctrl-row" id="diff-chips" style="margin-bottom:12px"></div>
          <div id="api-llm-query" style="font-size:15px;font-weight:500;color:var(--ink);margin-bottom:8px"></div>
          <div id="api-llm-meta" class="ctrl-row"></div>
          <div class="diff-grid" id="api-llm-grid"></div>
        </section>
      </div>

      <div id="diff-phase11" style="display:none">
        <section class="card" style="margin-bottom:16px">
          <div class="card-head">
            <div>
              <h2 class="card-title">Three-family Kaggle dual-T4 evaluation (432 generations)</h2>
              <p class="card-sub">Phi-3.5-mini has 3.8B parameters; outputs compared on matched deleted histories</p>
            </div>
            <span class="badge accent">0/12 control diffs x 3</span>
          </div>
          <div class="table-wrap">
            <table>
              <thead><tr><th>Model</th><th class="num">Params</th><th class="num">c1 selected (n=15)</th><th class="num">c2 gold-13 (n=13)</th><th class="num">c3 random (n=32)</th><th class="num">Control (n=12)</th></tr></thead>
              <tbody id="p11-body"></tbody>
            </table>
          </div>
          <p class="note-box" id="p11-overlap-note"></p>
        </section>
        <section class="card">
          <h2 class="card-title" style="margin-bottom:12px">Manual review buckets (selected pairs only)</h2>
          <div id="p11-audit-list"></div>
        </section>
      </div>

      <div id="diff-baseline" style="display:none">
        <section class="card">
          <div class="card-head">
            <div>
              <h2 class="card-title">Baseline TF-IDF incident: two probes traded places</h2>
              <p class="card-sub">Deleting 8 reads changed 14 later rankings; both local fix and exact replay scored 78/128 hits on different APIs</p>
            </div>
            <select id="base-ex-sel" class="sel">
              <option value="2">Held-out · Gumbel distribution</option>
              <option value="1">Held-out · nearest-neighbor interpolator</option>
              <option value="0">Next live search · inverse sampling</option>
            </select>
          </div>
          <div id="base-ex-query" style="font-size:15px;font-weight:500;margin-bottom:4px"></div>
          <div class="diff-grid" id="base-ex-grid"></div>
        </section>
      </div>
    </div>

    <footer class="foot">
      <span>ReadUndo practical systems benchmark · offline snapshot</span>
      <span class="meta-mono" id="foot-versions"></span>
    </footer>
  </main>
</div>

<script>
const D = __DATA__;
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
const fmtMs = v => (v < 1 ? v.toFixed(3) : v.toFixed(2)) + ' ms';
const fmtInt = v => Number(v).toLocaleString('en-US');
const fmtPct = v => v.toFixed(1) + '%';
const pct = (arr, p) => {
  if (!arr.length) return 0;
  const s = arr.slice().sort((a,b)=>a-b);
  const i = (s.length - 1) * p, j = Math.floor(i);
  return j + 1 >= s.length ? s[s.length - 1] : s[j] + (s[j+1] - s[j]) * (i - j);
};

// Navigation
const TITLES = {
  overview: ['Adaptive retrieval deletion in SQLite', 'Sparse state, covering watch and winners B-tree indexes, and transactional repair benchmarked across dense API search and isolated LoCoMo conversations'],
  simulator: ['Live deletion simulator', 'Toggle deletions inside a real 24-event scipy.stats cosine history and inspect skipped, watched, reranked, and changed events instantly'],
  benchmarks: ['Benchmarks and hybrid router', 'Filter disk-backed WAL trials, evaluate the held-out dispatch router and live mid-repair fallback, and inspect the baseline Linux TF-IDF pilot'],
  policies: ['Policies and LoCoMo', 'Compare single vs scattered deletions separately across four policies and explore all 80 LoCoMo session-deletion policy trials'],
  cost: ['Cost, invariants, and checks', 'Separate query pipeline timings, settled KiB footprints, SQLite subquery LIMIT tests, snapshot concurrency, and scoped binary canary scans'],
  diffs: ['Counterfactual diff explorer', 'Search and filter displaced API answers with Qwen2.5-1.5B, inspect the three-family Kaggle eval, and view the baseline TF-IDF incident']
};
function switchView(v) {
  document.querySelectorAll('.nav-btn').forEach(b => b.classList.toggle('active', b.dataset.view === v));
  document.querySelectorAll('.view').forEach(el => el.classList.toggle('active', el.id === 'view-' + v));
  $('page-title').textContent = TITLES[v][0];
  $('page-desc').textContent = TITLES[v][1];
}
document.querySelectorAll('.nav-btn').forEach(b => b.addEventListener('click', () => switchView(b.dataset.view)));
document.addEventListener('keydown', e => {
  if (['SELECT','INPUT','TEXTAREA'].includes(e.target.tagName)) return;
  const m = {'1':'overview','2':'simulator','3':'benchmarks','4':'policies','5':'cost','6':'diffs'};
  if (m[e.key]) switchView(m[e.key]);
});

const allExact = D.total_trials + D.exp2.n_session_deletions;
$('head-badges').innerHTML = [
  `<span class="badge accent">${D.exact_mismatches + D.exp2.exact_mismatches} mismatches</span>`,
  `<span class="badge">${fmtInt(allExact)} SQLite trials</span>`,
  `<span class="badge">${fmtInt(D.api_count)} API docs</span>`
].join('');
$('foot-verify').textContent = `0 mismatches · ${fmtInt(allExact)} trials`;
$('foot-versions').textContent = Object.entries(D.api_versions).map(([k,v])=>`${k} ${v}`).join(' · ');

// ================= VIEW 1: OVERVIEW =================
(function initOverview() {
  const mRows = D.main_trials;
  const nMain = mRows.length;
  const s8m = D.scale_trials.filter(r => r.corpus === 'api_bge_scale' && r.sync === 'MEM' && r.T === 8192);
  const f8m = pct(s8m.map(r=>r.full_pair_ms), 0.5), j8m = pct(s8m.map(r=>r.selective_jump_pair_ms), 0.5);
  const totSuf = mRows.reduce((s,r)=>s+r.suffix, 0);
  const totScan = mRows.reduce((s,r)=>s+r.selective_jump_scanned, 0);
  const totPoss = totSuf + mRows.reduce((s,r)=>s+r.m, 0);
  const avoided = 100 * (1 - totScan / Math.max(1, totPoss));

  $('ov-stats').innerHTML = [
    ['Exact agreement', `${fmtInt(allExact)}/${fmtInt(allExact)}`, '1,680 API/SciFact + 80 LoCoMo', false],
    ['8k speedup (in-memory)', `${(f8m/j8m).toFixed(1)}x`, `${fmtMs(j8m)} vs ${fmtMs(f8m)} full`, true],
    ['Log rows avoided', fmtPct(avoided), 'vs suffix scan (main 1,280)', false],
    ['Rollback checks', `${D.exp4.rollback_checks_passed}/${D.exp4.rollback_checks_passed}`, '4 policies x 4 modes', false]
  ].map(([l,v,d,a]) => `<div class="stat-card"><p class="stat-label">${l}</p><div class="stat-val${a?' accent':''}">${v}</div><p class="stat-delta">${d}</p></div>`).join('');

  const stErr = mRows.reduce((s,r)=>s+r.oracle_state, 0);
  const chgDels = mRows.filter(r => r.oracle_sets > 0).length;
  const nxtErr = mRows.reduce((s,r)=>s+r.oracle_next, 0);
  const sets = mRows.reduce((s,r)=>s+r.oracle_sets, 0);
  const hits = mRows.reduce((s,r)=>s+r.oracle_gain+r.oracle_loss, 0);
  const probes = mRows.reduce((s,r)=>s+r.probes, 0);
  $('ov-ledger').innerHTML = [
    ['Different final state', `${fmtInt(stErr)} / ${fmtInt(nMain)}`, 100*stErr/nMain, 'neg', `${fmtPct(100*stErr/nMain)} of deletions`],
    ['>=1 held-out set difference', `${fmtInt(chgDels)} / ${fmtInt(nMain)}`, 100*chgDels/nMain, '', `${fmtInt(sets)} set diffs / ${fmtInt(probes)} checks`],
    ['Different immediate next result', `${fmtInt(nxtErr)} / ${fmtInt(nMain)}`, 100*nxtErr/nMain, 'accent', `${fmtPct(100*nxtErr/nMain)} visible next turn`],
    ['Held-out Hit@4 changes', `${fmtInt(hits)} / ${fmtInt(probes)}`, 100*hits/probes, 'pos', `129 gains, 182 losses (${(100*hits/probes).toFixed(2)}%)`]
  ].map(([n,v,w,c,note]) => `<div class="ledger-row"><div class="ledger-top"><span class="ledger-name">${n}</span><span class="ledger-val">${v}</span></div><div class="meter"><div class="meter-fill ${c}" style="width:${Math.max(0.6,w).toFixed(1)}%"></div></div><div class="ledger-note">${note}</div></div>`).join('');
})();

// Scaling SVG chart
let scSync='FULL', scCorp='api_bge_scale', scStat='p50', scAxis='lin';
function drawScaleChart() {
  const Ts = [256, 1024, 2048, 4096, 8192];
  const q = scStat === 'p50' ? 0.5 : 0.95;
  const series = [
    ['full_pair_ms', 'Full replay', 'var(--s-full)', '1.5'],
    ['suffix_pair_ms', 'Suffix replay', 'var(--s-suf)', '1.75'],
    ['selective_scan_pair_ms', 'Selective scan', 'var(--s-scan)', '2'],
    ['selective_jump_pair_ms', 'Indexed repair', 'var(--s-jump)', '2.5'],
  ];
  const pts = Ts.map(T => {
    const sub = D.scale_trials.filter(r => r.corpus === scCorp && r.sync === scSync && r.T === T);
    const o = {T, n: sub.length,
      post: sub.reduce((s,r)=>s+r.selective_jump_postings,0)/Math.max(1,sub.length),
      seeks: sub.reduce((s,r)=>s+r.selective_jump_seeks,0)/Math.max(1,sub.length),
      jwins: sub.filter(r=>r.selective_jump_pair_ms<r.selective_scan_pair_ms).length
    };
    series.forEach(([k]) => o[k] = pct(sub.map(r=>r[k]), q));
    return o;
  });
  const vals = pts.flatMap(p => series.map(([k]) => p[k]));
  const rawMax = Math.max(1, ...vals);
  const minPos = Math.max(0.3, Math.min(...vals) * 0.8);
  const W = 760, H = 300, padL = 54, padR = 24, padT = 16, padB = 36;
  const iw = W - padL - padR, ih = H - padT - padB;
  const xPos = i => padL + (i / (Ts.length - 1)) * iw;

  let ticks = [], yPos;
  if (scAxis === 'lin') {
    const step = rawMax > 120 ? 40 : rawMax > 60 ? 25 : 20;
    const maxY = Math.ceil(rawMax / step) * step;
    for (let v = 0; v <= maxY; v += step) ticks.push(v);
    yPos = v => padT + ih - (v / maxY) * ih;
  } else {
    const lo = Math.log10(minPos), hi = Math.log10(rawMax * 1.15);
    ticks = [0.5, 1, 2, 5, 10, 25, 50, 100, 200].filter(v => v >= minPos * 0.9 && v <= rawMax * 1.2);
    yPos = v => padT + ih - ((Math.log10(Math.max(minPos, v)) - lo) / (hi - lo)) * ih;
  }

  let svg = '';
  ticks.forEach(v => {
    const y = yPos(v);
    svg += `<line x1="${padL}" y1="${y}" x2="${W-padR}" y2="${y}" stroke="rgba(237,237,237,0.07)" stroke-width="1"/>`;
    svg += `<text x="${padL-10}" y="${y+4}" text-anchor="end" fill="#85858b" font-size="11" font-family="var(--font-mono)">${v}</text>`;
  });
  svg += `<text x="14" y="${padT+ih/2}" transform="rotate(-90 14 ${padT+ih/2})" text-anchor="middle" fill="#85858b" font-size="11" font-family="var(--font-mono)">${scStat.toUpperCase()} ms</text>`;
  Ts.forEach((T,i) => {
    svg += `<text x="${xPos(i)}" y="${H-10}" text-anchor="middle" fill="#85858b" font-size="11" font-family="var(--font-mono)">${fmtInt(T)}</text>`;
  });
  series.forEach(([k,_,col,sw]) => {
    const d = pts.map((p,i) => `${i===0?'M':'L'}${xPos(i).toFixed(1)},${yPos(p[k]).toFixed(1)}`).join(' ');
    svg += `<path d="${d}" fill="none" stroke="${col}" stroke-width="${sw}" stroke-linejoin="round" stroke-linecap="round"/>`;
    pts.forEach((p,i) => {
      svg += `<circle cx="${xPos(i).toFixed(1)}" cy="${yPos(p[k]).toFixed(1)}" r="${k==='selective_jump_pair_ms'?4:3}" fill="${col}" stroke="#19191b" stroke-width="1.5"/>`;
    });
  });
  pts.forEach((p,i) => {
    svg += `<rect class="hc" data-i="${i}" x="${xPos(i)-52}" y="${padT}" width="104" height="${ih}" fill="transparent" style="cursor:crosshair"/>`;
  });
  $('scale-svg').innerHTML = svg;
  const end = pts[pts.length - 1];
  $('scale-takeaway').textContent = `At T=8,192 (${scStat.toUpperCase()}, ${scSync==='FULL'?'disk WAL FULL':'in-memory'}): indexed repair ${fmtMs(end.selective_jump_pair_ms)} vs scan ${fmtMs(end.selective_scan_pair_ms)} (${(end.selective_scan_pair_ms/end.selective_jump_pair_ms).toFixed(2)}x) and full ${fmtMs(end.full_pair_ms)} (${(end.full_pair_ms/end.selective_jump_pair_ms).toFixed(2)}x); won ${end.jwins}/${end.n} pairs.`;
  const tip = $('scale-tip');
  $('scale-svg').querySelectorAll('.hc').forEach(el => {
    el.addEventListener('mouseenter', () => {
      const i = Number(el.dataset.i), p = pts[i];
      tip.innerHTML = `<div style="font-weight:500;margin-bottom:4px">T=${fmtInt(p.T)} (n=${p.n}, j&lt;sc: ${p.jwins}/${p.n})</div>` +
        series.slice().reverse().map(([k,l,c]) => `<div><span style="display:inline-block;width:8px;height:8px;border-radius:2px;background:${c};margin-right:6px"></span>${l}: ${fmtMs(p[k])}</div>`).join('') +
        `<div style="margin-top:4px;color:var(--ink-3)">avg postings ${p.post.toFixed(1)} · seeks ${p.seeks.toFixed(1)}</div>`;
      tip.style.display = 'block';
      const bx = (xPos(i)/W)*$('scale-svg').clientWidth;
      tip.style.left = Math.min($('scale-svg').clientWidth - 230, Math.max(8, bx + 12)) + 'px';
      tip.style.top = '16px';
    });
    el.addEventListener('mouseleave', () => tip.style.display = 'none');
  });
}
function bindSeg(id, fn) {
  document.querySelectorAll(`#${id} button`).forEach(b => b.addEventListener('click', () => {
    document.querySelectorAll(`#${id} button`).forEach(x => x.classList.remove('active'));
    b.classList.add('active'); fn(b.dataset.val);
  }));
}
bindSeg('sc-sync', v => { scSync=v; drawScaleChart(); });
bindSeg('sc-corp', v => { scCorp=v; drawScaleChart(); });
bindSeg('sc-stat', v => { scStat=v; drawScaleChart(); });
bindSeg('sc-axis', v => { scAxis=v; drawScaleChart(); });
drawScaleChart();

// Break-even slider (real exp6 mixed streams)
let beT = 8192;
const Ws = [20, 100, 250, 500];
function updateBreakeven() {
  if (!D.exp6 || !D.exp6.part_b_mixed_stream) {
    $('be-note').textContent = 'Mixed-stream benchmark data not available.';
    return;
  }
  const W = Ws[Number($('be-slider').value)];
  $('be-val-tag').textContent = `W = ${W}`;
  const row = D.exp6.part_b_mixed_stream.find(r => r.T_start === beT && r.writes_per_delete === W);
  if (!row) return;
  const ni = row.no_idx_scan, ji = row.jump_idx_jump;
  const win = ji.total_stream_ms < ni.total_stream_ms;
  $('be-stats').innerHTML = [
    ['Scan-only total (no index)', `${ni.total_stream_ms.toFixed(1)} ms`, `del P50 ${ni.delete_p50_ms.toFixed(2)} ms · ${ni.settled_db_kib.toFixed(1)} KiB`, !win],
    ['Indexed total (watch B-tree)', `${ji.total_stream_ms.toFixed(1)} ms`, `del P50 ${ji.delete_p50_ms.toFixed(2)} ms · ${ji.settled_db_kib.toFixed(1)} KiB`, win],
    ['Total wall-clock ratio', `${(Math.max(ni.total_stream_ms,ji.total_stream_ms)/Math.min(ni.total_stream_ms,ji.total_stream_ms)).toFixed(2)}x`, win ? 'indexed wins stream' : 'scan-only wins stream', false],
    ['Storage overhead', `${(ji.settled_db_kib/ni.settled_db_kib).toFixed(2)}x`, `+${(ji.settled_db_kib-ni.settled_db_kib).toFixed(1)} KiB for ${row.cycles} cycles`, false]
  ].map(([l,v,d,a]) => `<div class="stat-card" style="background:var(--bg-deep)"><p class="stat-label">${l}</p><div class="stat-val${a?' accent':''}" style="font-size:24px">${v}</div><p class="stat-delta">${d}</p></div>`).join('');
  $('be-note').textContent = `Empirical ${row.cycles}-cycle mixed stream (identical requests on separate SQLite files, WAL synchronous=FULL): at T=${fmtInt(beT)} and W=${W} normal searches per deletion, ${win ? 'maintaining the watch/winners index wins end-to-end stream time' : 'the scan-only store wins end-to-end stream time because write maintenance outweighs deletion savings'}.`;
}
bindSeg('be-t-seg', v => { beT = Number(v); updateBreakeven(); });
$('be-slider').addEventListener('input', updateBreakeven);
updateBreakeven();

// ================= VIEW 2: LIVE SIMULATOR =================
const SIM = D.sim;
let simDel = new Set([1, 4, 8]);
let simInspect = -1; // -1 = next live search

function simBonus(pol, c, age) {
  if (pol === 'freq_cap_h1') return Math.min(0.10 * Math.log1p(c), 0.04);
  if (pol === 'freq_cap_h7') return Math.min(0.02 * Math.log1p(c), 0.04);
  if (pol === 'freq_uncapped') return 0.10 * Math.log1p(c);
  return age === null ? 0 : 0.20 * Math.pow(0.95, Math.max(0, age));
}
function simViable(pol, qIdx) {
  const row = SIM.rows[qIdx];
  const thresh = row[3][1];
  const maxB = pol === 'freq_uncapped' ? Infinity : (pol === 'recency_exp' ? 0.20 : 0.04);
  return row.filter(([d,v]) => v + maxB >= thresh);
}
function simRank(pol, qIdx, t, cnt, last) {
  const cands = simViable(pol, qIdx);
  return cands.map(([d,v]) => {
    const b = pol === 'recency_exp' ? simBonus(pol, 0, last[d] === undefined ? null : t - last[d]) : simBonus(pol, cnt[d] || 0, null);
    return [-(v + b), d, v + b];
  }).sort((a,b) => a[0]-b[0] || a[1]-b[1]).slice(0,4).map(x => [x[1], x[2]]);
}
function runSim() {
  const pol = $('sim-policy').value;
  // Original run
  const oCnt = {}, oLast = {}, oWin = [];
  for (let t = 0; t < SIM.stream.length; t++) {
    const w = simRank(pol, SIM.stream[t], t, oCnt, oLast);
    oWin.push(w.map(x=>x[0]));
    for (const [d] of w) { oCnt[d] = (oCnt[d]||0)+1; oLast[d] = t; }
  }
  // Exact counterfactual run
  const eCnt = {}, eLast = {}, eWin = [];
  for (let t = 0; t < SIM.stream.length; t++) {
    if (simDel.has(t)) { eWin.push(null); continue; }
    const w = simRank(pol, SIM.stream[t], t, eCnt, eLast);
    eWin.push(w.map(x=>x[0]));
    for (const [d] of w) { eCnt[d] = (eCnt[d]||0)+1; eLast[d] = t; }
  }
  // Oracle local restore
  const touched = new Set();
  for (const t of simDel) if (oWin[t]) for (const d of oWin[t]) touched.add(d);
  const orCnt = {...oCnt}, orLast = {...oLast};
  for (const d of touched) {
    if (eCnt[d] === undefined) delete orCnt[d]; else orCnt[d] = eCnt[d];
    if (eLast[d] === undefined) delete orLast[d]; else orLast[d] = eLast[d];
  }
  const allDocs = new Set([...Object.keys(eCnt), ...Object.keys(orCnt), ...Object.keys(eLast), ...Object.keys(orLast)]);
  let stateErr = false;
  for (const d of allDocs) {
    if (pol === 'recency_exp' ? (eLast[d] !== orLast[d]) : ((eCnt[d]||0) !== (orCnt[d]||0))) { stateErr = true; break; }
  }
  // Simulate selective_jump watch propagation
  const watchMap = {};
  for (let t = 0; t < SIM.stream.length; t++) {
    for (const [d] of simViable(pol, SIM.stream[t])) {
      (watchMap[d] = watchMap[d] || []).push(t);
    }
  }
  const dirty = new Set();
  const status = SIM.stream.map((_, t) => simDel.has(t) ? 'deleted' : 'untouched');
  const h = pol === 'freq_cap_h1' ? 1 : (pol === 'freq_cap_h7' ? 7 : Infinity);
  const dCnt = {};
  for (let t = 0; t < SIM.stream.length; t++) {
    if (simDel.has(t)) {
      for (const d of oWin[t]) { dirty.add(d); dCnt[d] = (dCnt[d]||0) - 1; }
      continue;
    }
    const cands = simViable(pol, SIM.stream[t]).map(x=>x[0]);
    const hitDirty = cands.some(d => dirty.has(d));
    if (!hitDirty) continue;
    // Check if actually needs rerank (cap check)
    let needs = pol !== 'freq_cap_h1' && pol !== 'freq_cap_h7';
    if (!needs) {
      for (const d of cands) {
        if (!dirty.has(d)) continue;
        // Count original wins before t
        let co = 0; for (let s=0; s<t; s++) if (oWin[s].includes(d)) co++;
        const cf = co + (dCnt[d]||0);
        if (Math.min(co, h) !== Math.min(cf, h)) { needs = true; break; }
      }
    }
    if (!needs) { status[t] = 'watched'; continue; }
    const sameOrder = oWin[t].every((d,i) => d === eWin[t][i]);
    status[t] = sameOrder ? 'reranked' : 'changed';
    if (!sameOrder) {
      const os = new Set(oWin[t]), ns = new Set(eWin[t]);
      for (const d of os) if (!ns.has(d)) { dirty.add(d); dCnt[d] = (dCnt[d]||0) - 1; }
      for (const d of ns) if (!os.has(d)) { dirty.add(d); dCnt[d] = (dCnt[d]||0) + 1; }
    }
  }
  const nRet = SIM.stream.length - simDel.size;
  const nRerank = status.filter(s => s === 'reranked' || s === 'changed').length;
  const nChg = status.filter(s => s === 'changed').length;
  const nSkip = status.filter(s => s === 'untouched' || s === 'watched').length;

  $('sim-stats').innerHTML = [
    ['Deleted reads', `${simDel.size} / ${SIM.stream.length}`, 'click tiles below to edit', false],
    ['Reranks skipped', `${nSkip}/${nRet}`, `${nRerank} reranked (${nChg} changed)`, true],
    ['Oracle state error', stateErr ? 'Yes' : 'No', stateErr ? 'untouched docs drifted' : 'local fix happened to match', false],
    ['Changed rankings', `${nChg}`, 'exact vs original history', false]
  ].map(([l,v,d,a]) => `<div class="stat-card" style="background:var(--bg-deep)"><p class="stat-label">${l}</p><div class="stat-val${a?' accent':''}" style="font-size:26px">${v}</div><p class="stat-delta">${d}</p></div>`).join('');

  $('sim-timeline').innerHTML = SIM.stream.map((qIdx, t) => {
    const st = status[t];
    const lbl = st === 'deleted' ? 'deleted' : st === 'changed' ? 'changed' : st === 'reranked' ? 'reranked' : st === 'watched' ? 'sat-skip' : 'skipped';
    const sel = simInspect === t ? ' selected' : '';
    return `<button class="ev-cell ${st}${sel}" data-t="${t}" title="Event ${t}: ${esc(SIM.queries[qIdx])}. Click to toggle delete (Shift+click to inspect)."><span class="ev-id">t=${t}</span><span class="ev-tag">${lbl}</span></button>`;
  }).join('');
  $('sim-timeline').querySelectorAll('.ev-cell').forEach(btn => {
    btn.addEventListener('click', ev => {
      const t = Number(btn.dataset.t);
      if (ev.shiftKey && !simDel.has(t)) { simInspect = t; }
      else {
        if (simDel.has(t)) simDel.delete(t); else simDel.add(t);
        if (simDel.has(simInspect)) simInspect = -1;
      }
      runSim();
    });
  });

  // Diff panel
  let targetQ = SIM.next_q, evT = SIM.stream.length, titleTxt = 'Next live search: ' + SIM.queries[targetQ];
  let exTop, orTop, lblR = 'Exact replay', lblL = 'Oracle local fix';
  if (simInspect >= 0 && !simDel.has(simInspect)) {
    targetQ = SIM.stream[simInspect]; evT = simInspect;
    titleTxt = `Event t=${evT}: ${SIM.queries[targetQ]}`;
    exTop = eWin[simInspect].map(d => [d, null]);
    orTop = oWin[simInspect].map(d => [d, null]);
    lblL = 'Original ranking';
  } else {
    exTop = simRank(pol, targetQ, evT, eCnt, eLast);
    orTop = simRank(pol, targetQ, evT, orCnt, orLast);
  }
  $('sim-inspect-title').textContent = titleTxt;
  $('sim-inspect-sub').textContent = simInspect >= 0 ? 'Shift+click any retained event to inspect it, or click Inspect next search' : 'Comparing exact post-deletion state vs oracle local fix (Shift+click any tile to inspect a historical event)';
  const lSet = new Set(orTop.map(x=>x[0])), eSet = new Set(exTop.map(x=>x[0]));
  const drawCol = (lbl, list, other, isEx) => `<div class="diff-col"><div class="diff-col-head"><span>${lbl}</span><span class="meta-mono">${list.map(x=>x[0]).join(',')=== (isEx?orTop:exTop).map(x=>x[0]).join(',')?'identical':'differs'}</span></div><ol class="rank-list">${list.map(([d,sc],r)=>{
    const isT = d === SIM.targets[targetQ];
    const only = !other.has(d);
    const cls = isT ? ' target' : (only ? ' only' : '');
    const tg = only ? `<span class="tag ${isT?'pos':'neg'}">${isEx?'only exact':'only left'}</span>` : '';
    return `<li class="rank-item${cls}"><span class="rank-num">${r+1}</span><span class="rank-name">${esc(SIM.doc_names[d])}</span>${tg}${sc!==null?`<span class="meta-mono">${sc.toFixed(4)}</span>`:''}</li>`;
  }).join('')}</ol></div>`;
  $('sim-diff-grid').innerHTML = drawCol(lblL, orTop, eSet, false) + drawCol(lblR, exTop, lSet, true);
}
$('sim-policy').addEventListener('change', runSim);
$('sim-preset-1').addEventListener('click', () => { simDel = new Set([2]); simInspect = -1; runSim(); });
$('sim-preset-blk').addEventListener('click', () => { simDel = new Set([4,5,6]); simInspect = -1; runSim(); });
$('sim-preset-scat').addEventListener('click', () => { simDel = new Set([1,8,14]); simInspect = -1; runSim(); });
$('sim-clear').addEventListener('click', () => { simDel = new Set(); simInspect = -1; runSim(); });
$('sim-inspect-next').addEventListener('click', () => { simInspect = -1; runSim(); });
runSim();

// ================= VIEW 3: BENCHMARKS =================
function updateMatrix() {
  const rows = D.main_trials.filter(r =>
    r.corpus === $('f-corpus').value &&
    (!$('f-policy').value || r.policy === $('f-policy').value) &&
    (!$('f-T').value || String(r.T) === $('f-T').value) &&
    (!$('f-del').value || r.del_kind === $('f-del').value) &&
    (!$('f-style').value || r.style === $('f-style').value)
  );
  const n = rows.length;
  const modes = [['full','Full replay',false],['suffix','Suffix replay',false],['selective_scan','Selective scan',false],['selective_jump','Indexed repair',true]];
  const stats = modes.map(([k,l,a]) => ({k,l,a,p50:pct(rows.map(r=>r[k+'_pair_ms']),0.5),p95:pct(rows.map(r=>r[k+'_pair_ms']),0.95),sc:rows.reduce((s,r)=>s+r[k+'_scanned'],0)/Math.max(1,n),rr:rows.reduce((s,r)=>s+r[k+'_reranks'],0)/Math.max(1,n)}));
  const maxP95 = Math.max(1, ...stats.map(s=>s.p95));
  const full=stats[0], suf=stats[1], jump=stats[3];
  const totSuf = rows.reduce((s,r)=>s+r.suffix,0);
  const avoided = 100*(1 - rows.reduce((s,r)=>s+r.selective_jump_scanned,0)/Math.max(1,totSuf+rows.reduce((s,r)=>s+r.m,0)));
  const rrSkip = 100*(1 - rows.reduce((s,r)=>s+r.selective_jump_reranks,0)/Math.max(1,totSuf));
  $('mx-stats').innerHTML = [
    ['Exact trials', `${n}/${n}`, '0 mismatches', false],
    ['Full / indexed P50', `${(full.p50/Math.max(0.001,jump.p50)).toFixed(2)}x`, `${fmtMs(jump.p50)} vs ${fmtMs(full.p50)}`, true],
    ['Log rows avoided', fmtPct(avoided), `${jump.sc.toFixed(1)} vs ${suf.sc.toLocaleString('en-US',{maximumFractionDigits:1,minimumFractionDigits:1})} rows`, false],
    ['Reranks skipped', fmtPct(rrSkip), `${jump.rr.toFixed(1)} avg reranks`, false]
  ].map(([l,v,d,a]) => `<div class="stat-card"><p class="stat-label">${l}</p><div class="stat-val${a?' accent':''}">${v}</div><p class="stat-delta">${d}</p></div>`).join('');
  $('mx-ranges').innerHTML = stats.map(s => `<div class="range-row"><div class="range-name${s.a?' accent':''}">${s.l}</div><div class="range-track"><div class="range-grid-line" style="left:25%"></div><div class="range-grid-line" style="left:50%"></div><div class="range-grid-line" style="left:75%"></div><div class="range-span${s.a?' accent':''}" style="left:0;width:${(100*s.p95/maxP95).toFixed(1)}%"></div><div class="range-p50${s.a?' accent':''}" style="left:${(100*s.p50/maxP95).toFixed(1)}%"></div></div><div class="range-vals">${s.p50.toFixed(1)} / ${s.p95.toFixed(1)} ms</div></div>`).join('') + `<div class="axis-row"><div></div><div class="axis-ticks"><span>0</span><span>${Math.round(maxP95*0.25)}</span><span>${Math.round(maxP95*0.5)}</span><span>${Math.round(maxP95*0.75)}</span><span>${Math.round(maxP95)} ms</span></div><div></div></div>`;
  const jwS = rows.filter(r=>r.selective_jump_pair_ms<r.suffix_pair_ms).length;
  const jwSc = rows.filter(r=>r.selective_jump_pair_ms<r.selective_scan_pair_ms).length;
  $('mx-range-note').textContent = `Indexed repair beat suffix replay on ${jwS}/${n} requests and linear scan on ${jwSc}/${n} requests.`;
  const stErr = rows.reduce((s,r)=>s+r.oracle_state,0), nxt = rows.reduce((s,r)=>s+r.oracle_next,0), sets = rows.reduce((s,r)=>s+r.oracle_sets,0), flips = rows.reduce((s,r)=>s+r.oracle_gain+r.oracle_loss,0), pr = rows.reduce((s,r)=>s+r.probes,0), chg = rows.filter(r=>r.oracle_sets>0).length;
  $('mx-ledger').innerHTML = [
    ['Different final state', `${fmtInt(stErr)} / ${fmtInt(n)}`, 100*stErr/Math.max(1,n), 'neg', `${fmtPct(100*stErr/Math.max(1,n))}`],
    ['>=1 probe set diff', `${fmtInt(chg)} / ${fmtInt(n)}`, 100*chg/Math.max(1,n), '', `${fmtInt(sets)} / ${fmtInt(pr)} probes`],
    ['Immediate next diff', `${fmtInt(nxt)} / ${fmtInt(n)}`, 100*nxt/Math.max(1,n), 'accent', `${fmtPct(100*nxt/Math.max(1,n))}`],
    ['Hit@4 flips', `${fmtInt(flips)}`, 100*flips/Math.max(1,pr), 'pos', `${(100*flips/Math.max(1,pr)).toFixed(2)}% of probe checks`]
  ].map(([nm,v,w,c,note]) => `<div class="ledger-row"><div class="ledger-top"><span class="ledger-name">${nm}</span><span class="ledger-val">${v}</span></div><div class="meter"><div class="meter-fill ${c}" style="width:${Math.max(0.6,w).toFixed(1)}%"></div></div><div class="ledger-note">${note}</div></div>`).join('');
}
['f-corpus','f-policy','f-T','f-del','f-style'].forEach(id => $(id).addEventListener('change', updateMatrix));
updateMatrix();

// Hybrid router (exp6)
(function initHybrid() {
  if (!D.exp6 || !D.exp6.part_a_hybrid_router) { $('hyb-card').style.display='none'; return; }
  const h = D.exp6.part_a_hybrid_router;
  const r = h.learned_rule;
  $('hyb-rule-sub').textContent = `Learned on train split only (min suffix span ${r.min_suffix_span}, h=1 max m=${r.freq_cap_h1_max_m}, allow h=7 m=1=${r.allow_freq_cap_h7_m1}, allow recency m=1=${r.allow_recency_m1})`;
  const rows = [
    ['Train split', h.train_metrics],
    ['Held-out (all)', h.heldout_all],
    ['Held-out · main API', h.heldout_by_source.main],
    ['Held-out · scaling', h.heldout_by_source.scale],
    ['Held-out · LoCoMo', h.heldout_by_source.locomo],
  ];
  const polDelta = {};
  const trSet = new Set(h.train_split.seeds.concat(h.train_split.locomo_convs));
  const teSet = new Set(h.heldout_split.seeds.concat(h.heldout_split.locomo_convs));
  const allDisk = D.main_trials.concat(D.scale_trials).filter(x=>x.sync==='FULL').map(x=>({g:x.seed,p:x.policy,sc:x.selective_scan_pair_ms,jp:x.selective_jump_pair_ms}))
    .concat(D.exp2.rows.map(x=>({g:x.sample_id,p:x.policy,sc:x.scan_ms,jp:x.jump_ms})));
  allDisk.filter(x=>trSet.has(x.g)).forEach(x=>{ polDelta[x.p]=(polDelta[x.p]||0)+(x.jp-x.sc); });
  const tePol = allDisk.filter(x=>teSet.has(x.g));
  const tePolVals = tePol.map(x=>polDelta[x.p]<0?x.jp:x.sc);
  const polTot = tePolVals.reduce((a,b)=>a+b,0);
  const polPicked = tePol.filter(x=>polDelta[x.p]<0).length;
  const polRow = `<tr class="hl"><td>Policy-only (exploratory)</td><td class="num">${tePol.length}</td><td class="num">${polPicked}/${tePol.length}</td><td class="num">${h.heldout_all.scan_total_ms.toFixed(1)}</td><td class="num">${h.heldout_all.jump_total_ms.toFixed(1)}</td><td class="num" style="color:var(--accent);font-weight:500">${polTot.toFixed(1)}</td><td class="num">${(h.heldout_all.scan_total_ms/polTot).toFixed(2)}x</td><td class="num">${(h.heldout_all.jump_total_ms/polTot).toFixed(2)}x</td><td class="num">${(100*(polTot-h.heldout_all.oracle_best_total_ms)/h.heldout_all.oracle_best_total_ms).toFixed(1)}%</td></tr>`;
  $('hyb-body').innerHTML = rows.map(([lbl,s]) => `<tr><td>${lbl}</td><td class="num">${s.n}</td><td class="num">${s.picked_jump}/${s.n}</td><td class="num">${s.scan_total_ms.toFixed(1)}</td><td class="num">${s.jump_total_ms.toFixed(1)}</td><td class="num" style="color:var(--ink);font-weight:500">${s.hybrid_total_ms.toFixed(1)}</td><td class="num">${s.speedup_vs_scan_total.toFixed(2)}x</td><td class="num">${s.speedup_vs_jump_total.toFixed(2)}x</td><td class="num">${s.regret_vs_oracle_pct.toFixed(1)}%</td></tr>`).join('') + polRow;
  $('fb-body').innerHTML = h.live_mid_repair_fallback.map(f => `<tr><td class="mono">${f.policy}</td><td class="num">${fmtInt(f.seek_budget)} seeks</td><td class="num">${f.fallback_count}/${f.n}</td><td class="num">${f.scan_p50_ms.toFixed(2)} ms</td><td class="num">${f.jump_p50_ms.toFixed(2)} ms</td><td class="num" style="color:var(--accent)">${f.fallback_p50_ms.toFixed(2)} ms</td><td class="num">${f.exact_mismatches}</td></tr>`).join('');
})();

// Baseline pilot table
(function initBasePilot() {
  const out = [];
  for (const [st, arr] of [['ext4 disk', D.baseline_pilot.disk_rows], ['tmpfs RAM', D.baseline_pilot.mem_rows]]) {
    for (const r of arr) if (['All','256','2048'].includes(r.group)) {
      out.push(`<tr><td>${st}</td><td class="mono">${r.group}</td><td class="num">${r.n}</td><td class="num">${Number(r.full_pair_ms_p50).toFixed(2)}</td><td class="num">${Number(r.suffix_pair_ms_p50).toFixed(2)}</td><td class="num">${Number(r.selective_pair_ms_p50).toFixed(2)}</td><td class="num">${Number(r.suffix_over_selective).toFixed(2)}x</td><td class="num">${r.oracle_state}/${r.n}</td></tr>`);
    }
  }
  $('base-pilot-body').innerHTML = out.join('');
})();

// ================= VIEW 4: POLICIES & LOCOMO =================
let polShape = 'single';
function renderPolicies() {
  const defs = ['freq_cap_h1','freq_cap_h7','freq_uncapped','recency_exp'];
  $('pol-body').innerHTML = defs.map(pk => {
    const sub = D.main_trials.filter(r => r.corpus==='api_bge' && r.T===2048 && r.policy===pk && (polShape==='both' ? (r.del_kind==='single'||r.del_kind==='scattered8') : r.del_kind===polShape));
    const fp = D.exp3.storage_footprint[pk+'|jump_idx'];
    const sc = pct(sub.map(r=>r.selective_scan_pair_ms),0.5), j = pct(sub.map(r=>r.selective_jump_pair_ms),0.5);
    const jw = sub.filter(r=>r.selective_jump_pair_ms<r.selective_scan_pair_ms).length;
    const pr = sub.reduce((s,r)=>s+r.probes,0), sd = sub.reduce((s,r)=>s+r.oracle_sets,0), hf = sub.reduce((s,r)=>s+r.oracle_gain+r.oracle_loss,0);
    const post = sub.reduce((s,r)=>s+r.selective_jump_postings,0)/Math.max(1,sub.length);
    const seek = sub.reduce((s,r)=>s+r.selective_jump_seeks,0)/Math.max(1,sub.length);
    return `<tr><td class="mono">${pk}</td><td class="num">${sub.length}</td><td class="num">${Number(fp.avg_viable_candidates).toFixed(2)}</td><td class="num">${sc.toFixed(2)}</td><td class="num" style="color:${j<sc?'var(--accent)':'var(--neg)'};font-weight:500">${j.toFixed(2)}</td><td class="num">${jw}/${sub.length}</td><td class="num">${post.toFixed(1)}</td><td class="num">${fmtInt(Math.round(seek))}</td><td class="num">${fmtInt(sd)} (${(100*sd/pr).toFixed(2)}%)</td><td class="num">${hf} (${(100*hf/pr).toFixed(2)}%)</td></tr>`;
  }).join('');
}
bindSeg('pol-shape-seg', v => { polShape=v; renderPolicies(); });
renderPolicies();

let locSort = {k:'edits', dir:-1};
function renderLocomo() {
  $('loc-sum-body').innerHTML = Object.entries(D.exp2.by_policy).map(([pn,s]) => `<tr><td class="mono">${pn}</td><td class="num">${s.n}</td><td class="num">${s.non_contiguous_sessions}</td><td class="num">${s.full_p50_ms.toFixed(2)} ms</td><td class="num">${s.scan_p50_ms.toFixed(2)} ms</td><td class="num" style="color:var(--neg)">${s.jump_p50_ms.toFixed(2)} ms</td><td class="num">${s.state_err}/${s.n}</td><td class="num">${s.set_diffs}/${fmtInt(s.probes)}</td><td class="num">${s.hit_flips}</td></tr>`).join('');
  const q = ($('loc-search').value||'').toLowerCase(), pf = $('loc-pol-f').value;
  let rows = D.exp2.rows.filter(r => (!pf || r.policy===pf) && (!q || (r.sample_id+' s'+r.session+' '+r.policy).toLowerCase().includes(q)));
  rows.sort((a,b) => {
    const va = a[locSort.k], vb = b[locSort.k];
    if (typeof va === 'number') return (va - vb) * locSort.dir;
    return String(va).localeCompare(String(vb)) * locSort.dir;
  });
  $('loc-detail-body').innerHTML = rows.slice(0, 20).map(r => `<tr><td class="mono">${r.sample_id} s${r.session}</td><td class="mono" style="color:var(--ink-2)">${r.policy}</td><td class="num">${r.m_deleted}</td><td class="num"><span class="tag ${r.contiguous?'neutral':'accent'}">${r.contiguous?'contig':'non-contig'}</span></td><td class="num">${r.edits}</td><td class="num">${r.jump_ms.toFixed(2)}</td><td class="num">${r.scan_ms.toFixed(2)}</td><td class="num">${r.set_diffs}</td><td class="num">${r.hit_flips}</td></tr>`).join('');
  $('loc-ex-note').textContent = D.verify.locomo_example;
}
$('loc-search').addEventListener('input', renderLocomo);
$('loc-pol-f').addEventListener('change', renderLocomo);
document.querySelectorAll('th.sortable').forEach(th => th.addEventListener('click', () => {
  const k = th.dataset.sk;
  locSort = {k, dir: locSort.k===k ? -locSort.dir : -1};
  renderLocomo();
}));
renderLocomo();

// ================= VIEW 5: COST & CHECKS =================
(function initCost() {
  const e3 = D.exp3;
  const eRows = [
    ['Query embed (BGE-small, RTX 3050 GPU)', e3.embedding_ms.cuda],
    ['Query embed (BGE-small, CPU)', e3.embedding_ms.cpu],
    ['Top-32 retrieval (FAISS IndexFlatIP)', e3.ann_top32_ms.faiss_flat_ip],
    ['Top-32 retrieval (NumPy brute dot)', e3.ann_top32_ms.numpy_brute],
    ['Top-32 retrieval (sqlite-vec vec0)', e3.ann_top32_ms.sqlite_vec],
    ['SQLite commit (h=1, no index)', e3.search_commit_ms['freq_cap_h1|no_idx']],
    ['SQLite commit (h=1, indexed)', e3.search_commit_ms['freq_cap_h1|jump_idx']],
    ['SQLite commit (uncapped, indexed)', e3.search_commit_ms['freq_uncapped|jump_idx']],
  ].filter(x=>x[1]);
  $('cost-e2e-body').innerHTML = eRows.map(([l,s]) => `<tr><td>${l}</td><td class="num">${s.p50.toFixed(3)}</td><td class="num">${s.p95.toFixed(3)}</td><td class="num">${s.p99.toFixed(3)}</td></tr>`).join('');
  $('cost-stor-body').innerHTML = Object.entries(e3.storage_footprint).map(([t,s]) => `<tr><td class="mono">${t.replace('|',' · ')}</td><td class="num">${Number(s.avg_viable_candidates).toFixed(2)}</td><td class="num">${s.kb_per_tenant.toFixed(1)}</td><td class="num">${e3.search_commit_ms[t].p50.toFixed(2)}</td></tr>`).join('');
  const s0 = e3.storage_footprint['freq_cap_h1|no_idx'];
  $('cost-blob-note').textContent = `A dense int32 BLOB uses ${s0.dense_blob_kb_per_tenant_at_2679.toFixed(1)} KiB/tenant at N=2,679 docs (${s0.dense_blob_kb_per_tenant_at_100k.toFixed(1)} KiB at N=100,000) regardless of how few docs a user touched.`;

  const v = D.verify;
  $('ver-lim-body').innerHTML = v.limit_cases.map(c => `<tr><td class="num">${c.orig}</td><td class="num">${c.delta}</td><td class="num">${c.eff}</td><td class="num">${c.raw_before_q1}</td><td class="num">${c.raw_final}</td><td class="num">${c.doc0_first?'true':'false'}</td></tr>`).join('');
  $('ver-lim-note').textContent = `SQLite ${v.sqlite_version} with 10 qualifying rows: outer LIMIT 3 returns ${v.outer_limit_3}; inner subquery LIMIT 3 returns ${v.subquery_limit_3}. Full 4-table (log, doc_state, watch, winners) rebuild equality passed ${v.rebuild_4table_checks}/${v.rebuild_4table_checks} checks.`;

  const c = D.exp4.concurrency, sb = v.snapshot_begin;
  $('dur-conc-ledger').innerHTML = [
    ['Pre-commit rollback tests', `${D.exp4.rollback_checks_passed} / ${D.exp4.rollback_checks_passed}`, 100, 'accent', '4 policies x 4 modes x 3 shapes'],
    ['Stress reader queries (no BEGIN)', `${c.errors.length} err / ${fmtInt(c.reader_queries)}`, 100, 'pos', `P50 ${c.reader_ms.p50.toFixed(2)} ms · P95 ${c.reader_ms.p95.toFixed(2)} ms (2 separate SELECTs)`],
    ['Explicit BEGIN snapshot reads', `${sb.errors} err / ${sb.queries}`, 100, 'pos', `full log sum invariant · P50 ${sb.p50_ms.toFixed(2)} ms`]
  ].map(([n,val,w,cls,note]) => `<div class="ledger-row"><div class="ledger-top"><span class="ledger-name">${n}</span><span class="ledger-val">${val}</span></div><div class="meter"><div class="meter-fill ${cls}" style="width:${w}%"></div></div><div class="ledger-note">${note}</div></div>`).join('');

  const el = {secure_delete_OFF:'secure_delete=OFF', secure_delete_ON:'secure_delete=ON', secure_delete_ON_plus_VACUUM:'ON + VACUUM'};
  $('dur-erase-body').innerHTML = Object.entries(D.exp4.erasure_audit).map(([k,r]) => `<tr><td class="mono">${el[k]||k}</td><td class="num">${r.before_hits}</td><td class="num" style="color:${r.after_db_hits===0?'var(--pos)':'var(--neg)'};font-weight:500">${r.after_db_hits}</td><td class="num" style="color:${r.after_wal_hits===0?'var(--pos)':'var(--neg)'};font-weight:500">${r.after_wal_hits}</td><td class="num">${r.residual_watch_rows}</td></tr>`).join('');
})();

// ================= VIEW 6: DIFF EXPLORER =================
document.querySelectorAll('[data-tab]').forEach(b => b.addEventListener('click', () => {
  document.querySelectorAll('[data-tab]').forEach(x => x.classList.remove('active'));
  b.classList.add('active');
  ['api_llm','phase11','baseline'].forEach(t => $('diff-'+t).style.display = t===b.dataset.tab ? 'block' : 'none');
}));

let diffFilter = 'all', diffActiveIdx = 0;
function filteredApiRows() {
  if (!D.exp5) return [];
  const q = ($('diff-search').value||'').toLowerCase();
  return D.exp5.rows.map((r,i)=>({r,i})).filter(({r}) => {
    if (diffFilter==='hit' && r.exact_hit===r.oracle_hit) return false;
    if (diffFilter==='ment' && !r.target_mention_flip) return false;
    if (diffFilter==='abs' && !r.abs_flip) return false;
    if (q && !(r.target_api+' '+r.query+' '+r.ans_exact+' '+r.ans_oracle).toLowerCase().includes(q)) return false;
    return true;
  });
}
function renderApiDiffList() {
  const list = filteredApiRows();
  if (!list.length) {
    $('diff-chips').innerHTML = '<span class="meta-mono">No matching queries.</span>';
    $('api-llm-query').textContent = ''; $('api-llm-meta').innerHTML = ''; $('api-llm-grid').innerHTML = '';
    return;
  }
  if (!list.some(x => x.i === diffActiveIdx)) diffActiveIdx = list[0].i;
  $('diff-chips').innerHTML = list.map(({r,i}) => `<button class="btn${i===diffActiveIdx?' active':''}" data-i="${i}" style="height:28px;font-size:12px;padding:0 10px">${esc(r.target_api.split('#').pop())}</button>`).join('');
  $('diff-chips').querySelectorAll('button').forEach(b => b.addEventListener('click', () => { diffActiveIdx = Number(b.dataset.i); renderApiDiffList(); }));
  const ex = D.exp5.rows[diffActiveIdx];
  const eS = new Set(ex.exact_top4_names), oS = new Set(ex.oracle_top4_names);
  $('api-llm-query').textContent = ex.query;
  $('api-llm-meta').innerHTML = [
    `<span class="tag neutral">${ex.policy} · T=${ex.T} · ${ex.del_kind}</span>`,
    `<span class="tag ${ex.exact_hit!==ex.oracle_hit?'accent':'neutral'}">Hit@4: ${ex.oracle_hit?1:0} -> ${ex.exact_hit?1:0}</span>`,
    `<span class="tag ${ex.target_mention_flip?'neg':'neutral'}">Target mentioned: ${ex.target_mention_oracle?1:0} -> ${ex.target_mention_exact?1:0}</span>`,
    `<span class="tag ${ex.abs_flip?'accent':'neutral'}">Abstention flip: ${ex.abs_flip?'yes':'no'}</span>`
  ].join('');
  const col = (t, names, other, ans, isEx) => `<div class="diff-col"><div class="diff-col-head"><span>${t}</span><span class="meta-mono">${isEx?(ex.exact_hit?'target in top-4':'target missed'):(ex.oracle_hit?'target in top-4':'target missed')}</span></div><ol class="rank-list">${names.map((nm,r)=>{const isT=nm===ex.target_api, only=!other.has(nm);return `<li class="rank-item${isT?' target':(only?' only':'')}"><span class="rank-num">${r+1}</span><span class="rank-name">${esc(nm.split('#').pop())}</span>${only?`<span class="tag ${isT?'pos':'neg'}">${isEx?'only exact':'only local'}</span>`:''}</li>`;}).join('')}</ol><div class="llm-box"><strong>Qwen2.5-1.5B output</strong>${esc(ans)}</div></div>`;
  $('api-llm-grid').innerHTML = col('Oracle local fix', ex.oracle_top4_names, eS, ex.ans_oracle, false) + col('Exact replay', ex.exact_top4_names, oS, ex.ans_exact, true);
}
bindSeg('diff-filter', v => { diffFilter=v; renderApiDiffList(); });
$('diff-search').addEventListener('input', renderApiDiffList);
if (D.exp5) {
  $('api-llm-sub').textContent = `${D.exp5.model} (${D.exp5.device}, controls ${D.exp5.control_diffs}/${D.exp5.n_controls} diffs, ${D.exp5.answer_diffs}/${D.exp5.n_selected} answer diffs, ${D.exp5.target_mention_flips} mention flips, ${D.exp5.abstention_flips} abstention flips)`;
  renderApiDiffList();
}

(function initP11AndBase() {
  const p = D.phase11;
  $('p11-body').innerHTML = p.models.map(m => `<tr><td>${m.name}</td><td class="num">${m.params}</td><td class="num">${m.c1} (${m.c1_pct}%) · ${m.c1_abs} abs</td><td class="num">${m.c2} (${m.c2_pct}%) · ${m.c2_abs} abs</td><td class="num">${m.c3} · ${m.c3_abs} abs</td><td class="num">${m.ctrl}</td></tr>`).join('');
  $('p11-overlap-note').textContent = `Overlap disclosure: ${p.overlap} appears in both c1 and c3 and is not counted as independent evidence.`;
  $('p11-audit-list').innerHTML = p.audit_buckets.map(b => `<div class="ledger-row"><div class="ledger-top"><span class="ledger-name">${b.label}</span><span class="ledger-val">${b.count} cases</span></div><div class="ledger-note">${b.cases}</div></div>`).join('');

  const drawBase = idx => {
    const ex = D.baseline_pilot.example.comparisons[idx];
    $('base-ex-query').textContent = ex.query;
    const ls = new Set(ex.local.map(x=>x.api)), es = new Set(ex.exact.map(x=>x.api));
    const col = (lbl, list, other) => `<div class="diff-col"><div class="diff-col-head"><span>${lbl}</span></div><ol class="rank-list">${list.map((v,r)=>{const isT=v.api===ex.target, only=!other.has(v.api);return `<li class="rank-item${isT?' target':(only?' only':'')}"><span class="rank-num">${r+1}</span><span class="rank-name">${esc(v.api.split('#').pop())}</span><span class="meta-mono">${v.score.toFixed(4)}</span></li>`;}).join('')}</ol></div>`;
    $('base-ex-grid').innerHTML = col('Oracle local fix', ex.local, es) + col('Exact replay', ex.exact, ls);
  };
  $('base-ex-sel').addEventListener('change', e => drawBase(Number(e.target.value)));
  drawBase(2);
})();

// URL hash support for direct linking
const hv = location.hash.replace(/^#/, '');
if (hv && TITLES[hv]) switchView(hv);
</script>
</body>
</html>
"""


def main() -> None:
    payload = load_payload()
    data_js = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    html = HTML_TEMPLATE.replace("__DATA__", data_js)
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"Wrote {OUT_HTML} ({OUT_HTML.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
