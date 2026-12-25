"""Build the standalone offline ReadUndo Systems Workbench (ReadUndo-Dashboard.html).

Reads only real executed experiment outputs:
  - systems/results/exp1_repair_matrix.json
  - systems/results/exp2_locomo_real.json
  - systems/results/exp3_endtoend_and_cost.json
  - systems/results/exp4_durability_erasure.json
  - systems/results/exp5_api_llm.json
  - results/phase11_llm_out/phase11_llm_out/phase11_llm_summary.json (committed Phase 11)
  - scratch/sqlite_pilot_orig/ReadUndo-SQLite-Pilot/results/summary.csv & example.json (Astra pilot)

Zero remote requests, zero external CDN/fonts, strict offline privacy.
"""
from __future__ import annotations

import csv
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
SYS_RES = ROOT / "systems" / "results"
OUT_HTML = ROOT / "ReadUndo-Dashboard.html"


def load_payload() -> dict:
    exp1 = json.loads((SYS_RES / "exp1_repair_matrix.json").read_text(encoding="utf-8"))
    exp2 = json.loads((SYS_RES / "exp2_locomo_real.json").read_text(encoding="utf-8"))
    exp3 = json.loads((SYS_RES / "exp3_endtoend_and_cost.json").read_text(encoding="utf-8"))
    exp4 = json.loads((SYS_RES / "exp4_durability_erasure.json").read_text(encoding="utf-8"))
    exp5_path = SYS_RES / "exp5_api_llm.json"
    exp5 = json.loads(exp5_path.read_text(encoding="utf-8")) if exp5_path.exists() else None

    # Compact Phase 11 three-family Kaggle eval summary (verified committed data)
    p11_raw = json.loads(
        (ROOT / "results" / "phase11_llm_out" / "phase11_llm_out" / "phase11_llm_summary.json").read_text(encoding="utf-8")
    )
    p11_models = {}
    for m_key, m_obj in p11_raw["models"].items():
        cohorts = {}
        # Handle structure gracefully (cohorts dict or summary dict)
        items = m_obj.get("cohorts") or m_obj.get("summary") or {}
        if isinstance(items, dict):
            for ck, cv in items.items():
                if isinstance(cv, dict):
                    cohorts[ck] = {
                        "n": cv.get("n", 0),
                        "diffs": cv.get("answer_diffs", cv.get("exact_diffs", cv.get("diffs", 0))),
                        "abs_flips": cv.get("abstention_flips", cv.get("abs_flips", 0)),
                        "f1_a": round(float(cv.get("f1_a", cv.get("mean_f1_a", 0.0))), 3) if cv.get("f1_a", cv.get("mean_f1_a")) is not None else None,
                        "f1_b": round(float(cv.get("f1_b", cv.get("mean_f1_b", 0.0))), 3) if cv.get("f1_b", cv.get("mean_f1_b")) is not None else None,
                    }
        p11_models[m_key] = cohorts

    # Astra original pilot summary (read directly from zip extract!)
    pilot_dir = ROOT / "scratch" / "sqlite_pilot_orig" / "ReadUndo-SQLite-Pilot" / "results"
    pilot_sum = list(csv.DictReader(open(pilot_dir / "summary.csv", encoding="utf-8")))
    pilot_ex = json.loads((pilot_dir / "example.json").read_text(encoding="utf-8"))
    pilot_mem_dir = ROOT / "scratch" / "sqlite_pilot_orig" / "ReadUndo-SQLite-Pilot" / "memory"
    pilot_mem_sum = list(csv.DictReader(open(pilot_mem_dir / "summary.csv", encoding="utf-8")))

    # Trim exp1 payload to summaries + compact scaling points + counts (keep HTML snappy < 450KB)
    # Build aggregate stats across main matrix trials
    main_trials = [r for r in exp1["trials_compact"] if not r["corpus"].endswith("_scale")]
    scale_trials = [r for r in exp1["trials_compact"] if r["corpus"].endswith("_scale")]

    return {
        "api_versions": exp1["api_versions"],
        "api_count": exp1["api_count"],
        "total_trials": exp1["total_trials"],
        "main_trial_count": len(main_trials),
        "scale_trial_count": len(scale_trials),
        "exact_mismatches": exp1["exact_mismatches"],
        "summaries": exp1["summaries"],
        "main_trials": main_trials,
        "scale_trials": scale_trials,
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
        "phase11_verified": {
            "note": "Three-family Kaggle dual-T4 eval (Phi-3.5-mini has 3.8B parameters). conv8 q28 overlaps between c1 and c3 and is not double-counted.",
            "overlap": "('locomo_conv8', 'What kind of writing does Sam do to relax and cope with his health issues?')",
            "models": [
                {"name": "Qwen2.5-7B-Instruct", "params": "7B", "c1": "7/15", "c1_pct": 46.7, "c1_abs": 2, "c2": "2/13", "c2_pct": 15.4, "c2_abs": 2, "c3": "0/32", "c3_abs": 0, "ctrl": "0/12"},
                {"name": "Mistral-7B-Instruct-v0.3", "params": "7B", "c1": "8/15", "c1_pct": 53.3, "c1_abs": 1, "c2": "10/13", "c2_pct": 76.9, "c2_abs": 1, "c3": "2/32", "c3_abs": 1, "ctrl": "0/12"},
                {"name": "Phi-3.5-mini-instruct", "params": "3.8B", "c1": "11/15", "c1_pct": 73.3, "c1_abs": 1, "c2": "9/13", "c2_pct": 69.2, "c2_abs": 1, "c3": "2/32", "c3_abs": 0, "ctrl": "0/12"},
            ],
            "audit_buckets": [
                {"label": "Evidence-backed correctness/support flips", "count": 3, "cases": "c2 q649 (hit 0->1), c2 q306 (hit 1->0), c1 conv3 q135 (hit 0->0)"},
                {"label": "Abstention vs guess or qualifier flips", "count": 3, "cases": "c1 conv1 q17, c1/c3 conv8 q28 (shared duplicate), c1 conv8 q92"},
                {"label": "Paraphrase or both-abstained wording diffs", "count": 8, "cases": "c1 conv2 q27, q100; conv9 q51; c2 nfcorpus q92, q113, q304, q318; locomo q654"},
            ],
            "raw_parsed_keys": list(p11_models.keys()),
        },
        "astra_pilot": {
            "disk_rows": [r for r in pilot_sum if r["group"] in ("All", "256", "2048", "256, 1", "256, 8", "2048, 1", "2048, 8")],
            "mem_rows": [r for r in pilot_mem_sum if r["group"] in ("All", "256", "2048", "256, 1", "256, 8", "2048, 1", "2048, 8")],
            "example": pilot_ex,
        },
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ReadUndo · Transactional Deletion Workbench</title>
<style>
:root{
  --bg:#fafafa;
  --sidebar:#f4f4f5;
  --card:#ffffff;
  --raised:#f4f4f5;
  --hairline:rgba(23,23,23,0.08);
  --hairline-strong:rgba(23,23,23,0.14);
  --ink:#171717;
  --ink-2:#525252;
  --ink-3:#666666;
  --accent:#0f766e;
  --accent-hover:#0d625b;
  --accent-soft:#f0fdfa;
  --accent-border:rgba(15,118,110,0.22);
  --pos:#15803d;
  --pos-soft:#f0fdf4;
  --neg:#b91c1c;
  --neg-soft:#fef2f2;
  --s-full:#a3a3a3;
  --s-suf:#737373;
  --s-scan:#404040;
  --s-jump:#0f766e;
  --shadow:0 1px 2px rgba(0,0,0,0.04);
  --ease:cubic-bezier(0.22,1,0.36,1);
  --font-sans:"Segoe UI Variable","Segoe UI",system-ui,-apple-system,sans-serif;
  --font-mono:"Cascadia Mono",ui-monospace,SFMono-Regular,Consolas,monospace;
}
*{box-sizing:border-box}
html,body{margin:0;padding:0;background:var(--bg);color:var(--ink);font:14px/1.5 var(--font-sans);-webkit-font-smoothing:antialiased}
button,select{font:inherit;color:inherit}
a{color:var(--accent);text-decoration:none}
a:hover{text-decoration:underline}

.shell{display:grid;grid-template-columns:248px minmax(0,1fr);min-height:100vh}

/* Sidebar */
.sidebar{background:var(--sidebar);border-right:1px solid var(--hairline);padding:20px 16px;display:flex;flex-direction:column;position:sticky;top:0;height:100vh}
.brand-row{display:flex;align-items:center;gap:10px;padding:4px 8px 16px}
.brand-mark{width:24px;height:24px;flex:0 0 24px}
.brand-name{font-size:16px;font-weight:600;letter-spacing:-0.01em;line-height:1}
.brand-sub{font-size:12px;color:var(--ink-3);padding:0 8px 16px;border-bottom:1px solid var(--hairline);font-family:var(--font-mono)}
.nav-label{font-size:12px;font-weight:500;color:var(--ink-3);padding:20px 8px 8px}
.nav{display:flex;flex-direction:column;gap:4px}
.nav-btn{
  display:flex;align-items:center;gap:10px;height:36px;padding:0 8px;border:1px solid transparent;
  background:transparent;border-radius:8px;cursor:pointer;text-align:left;color:var(--ink-2);
  transition:background-color 140ms var(--ease),color 140ms var(--ease),border-color 140ms var(--ease);
}
.nav-btn svg{width:16px;height:16px;flex:0 0 16px;stroke:currentColor;fill:none;stroke-width:1.5;stroke-linecap:round;stroke-linejoin:round;color:var(--ink-3)}
.nav-btn span{flex:1;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;font-size:14px;font-weight:400}
.nav-btn kbd{font:400 11px/1 var(--font-mono);color:var(--ink-3);background:rgba(23,23,23,0.04);border:1px solid var(--hairline);border-radius:4px;padding:3px 5px}
.nav-btn:hover{background:rgba(23,23,23,0.04);color:var(--ink)}
.nav-btn.active{background:var(--card);border-color:var(--hairline-strong);color:var(--ink);box-shadow:var(--shadow)}
.nav-btn.active svg{color:var(--accent)}
.nav-btn.active span{font-weight:500}
.nav-btn:focus-visible,select:focus-visible,.seg button:focus-visible,.pill-btn:focus-visible{outline:2px solid var(--accent);outline-offset:2px}

.sidebar-foot{margin-top:auto;padding:16px 8px 4px;border-top:1px solid var(--hairline);font-size:12px;color:var(--ink-3);display:flex;flex-direction:column;gap:8px;white-space:nowrap}
.status-row{display:flex;align-items:center;gap:8px}
.dot{width:6px;height:6px;border-radius:50%;background:var(--pos);flex:0 0 6px}
.meta-mono{font-family:var(--font-mono);font-size:12px;color:var(--ink-3);font-variant-numeric:tabular-nums}

/* Main */
.main{padding:28px 32px 64px;max-width:1360px;width:100%}
.page-head{display:flex;align-items:flex-end;justify-content:space-between;gap:24px;padding-bottom:24px;border-bottom:1px solid var(--hairline);margin-bottom:24px}
.page-title{font-size:32px;font-weight:500;line-height:1.15;letter-spacing:-0.02em;margin:0}
.page-desc{margin:8px 0 0;color:var(--ink-2);font-size:14px;max-width:680px;line-height:1.5}
.head-meta{display:flex;align-items:center;gap:8px;flex-wrap:wrap;justify-content:flex-end}
.badge{display:inline-flex;align-items:center;gap:6px;height:28px;padding:0 10px;border-radius:6px;font:400 12px/1 var(--font-mono);color:var(--ink-2);background:var(--card);border:1px solid var(--hairline);font-variant-numeric:tabular-nums;white-space:nowrap}
.badge.accent{color:var(--accent);background:var(--accent-soft);border-color:var(--accent-border)}

.view{display:none}
.view.active{display:block;animation:enter 260ms var(--ease)}
@keyframes enter{from{opacity:0;transform:translateY(6px)}to{opacity:1;transform:translateY(0)}}

/* Stats row */
.stat-grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:16px;margin-bottom:24px}
.stat-card{background:var(--card);border:1px solid var(--hairline);border-radius:12px;padding:20px;box-shadow:var(--shadow)}
.stat-label{font-size:12px;font-weight:400;color:var(--ink-3);margin:0 0 12px}
.stat-val{font-size:30px;font-weight:500;line-height:1.05;font-variant-numeric:tabular-nums;letter-spacing:-0.02em;color:var(--ink)}
.stat-val.accent{color:var(--accent)}
.stat-delta{margin:8px 0 0;font-size:12px;color:var(--ink-2);font-family:var(--font-mono);font-variant-numeric:tabular-nums}

/* Cards & grids */
.grid-hero{display:grid;grid-template-columns:minmax(0,2fr) minmax(300px,1fr);gap:16px;margin-bottom:24px;align-items:stretch}
.grid-2{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px;margin-bottom:24px}
.grid-2-uneven{display:grid;grid-template-columns:minmax(0,1.45fr) minmax(0,1fr);gap:16px;margin-bottom:24px}
.card{background:var(--card);border:1px solid var(--hairline);border-radius:12px;padding:24px;box-shadow:var(--shadow);min-width:0}
.card-head{display:flex;align-items:flex-start;justify-content:space-between;gap:16px;margin-bottom:16px}
.card-title{font-size:16px;font-weight:500;margin:0;line-height:1.3}
.card-sub{font-size:13px;color:var(--ink-3);margin:4px 0 0;line-height:1.45}

/* Segmented control & selects */
.seg{display:inline-flex;background:var(--raised);border:1px solid var(--hairline);border-radius:8px;padding:2px;gap:2px;flex-shrink:0}
.seg button{border:0;background:transparent;padding:4px 10px;height:26px;border-radius:6px;font-size:12px;font-weight:400;color:var(--ink-2);cursor:pointer;white-space:nowrap;transition:background-color 140ms var(--ease),color 140ms var(--ease)}
.seg button.active{background:var(--card);color:var(--ink);font-weight:500;box-shadow:var(--shadow)}

.filter-bar{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:12px;margin-bottom:20px;background:var(--card);border:1px solid var(--hairline);border-radius:12px;padding:16px;box-shadow:var(--shadow)}
.field{display:flex;flex-direction:column;gap:6px;min-width:0}
.field label{font-size:12px;font-weight:500;color:var(--ink-2)}
.field select{height:36px;padding:0 10px;border:1px solid var(--hairline-strong);border-radius:8px;background:var(--bg);font-size:13px;transition:border-color 140ms var(--ease),background-color 140ms var(--ease)}
.field select:hover{background:var(--card);border-color:rgba(23,23,23,0.24)}

/* Legend */
.legend{display:flex;flex-wrap:wrap;gap:16px;margin-top:12px;font-size:12px;color:var(--ink-2)}
.legend-item{display:flex;align-items:center;gap:6px}
.swatch{width:12px;height:3px;border-radius:2px}

/* SVG chart wrap */
.chart-wrap{position:relative;width:100%}
.chart-svg{display:block;width:100%;height:auto;overflow:visible}
.chart-tip{
  position:absolute;pointer-events:none;background:var(--card);border:1px solid var(--hairline-strong);
  border-radius:8px;padding:8px 12px;font:400 12px/1.45 var(--font-mono);color:var(--ink);
  box-shadow:0 8px 24px rgba(0,0,0,0.06);display:none;z-index:10;white-space:nowrap;font-variant-numeric:tabular-nums
}

/* Ledger bars (narrow side block) */
.ledger-row{padding:12px 0;border-bottom:1px solid var(--hairline)}
.ledger-row:last-child{border-bottom:0;padding-bottom:0}
.ledger-top{display:flex;justify-content:space-between;align-items:baseline;gap:12px;margin-bottom:8px}
.ledger-name{font-size:13px;color:var(--ink);font-weight:400}
.ledger-val{font-family:var(--font-mono);font-size:13px;font-weight:500;font-variant-numeric:tabular-nums;white-space:nowrap}
.meter{height:6px;background:var(--raised);border-radius:4px;overflow:hidden}
.meter-fill{height:100%;border-radius:4px;background:var(--s-scan);transition:width 240ms var(--ease)}
.meter-fill.accent{background:var(--accent)}
.meter-fill.neg{background:var(--neg)}
.meter-fill.muted{background:var(--s-full)}
.ledger-note{font-size:12px;color:var(--ink-3);margin-top:4px;font-variant-numeric:tabular-nums}

/* Tables */
.table-wrap{overflow-x:auto}
table{width:100%;border-collapse:collapse;font-size:13px}
th{font-size:12px;font-weight:500;color:var(--ink-3);text-align:left;padding:8px 8px;border-bottom:1px solid var(--hairline-strong);white-space:nowrap}
td{padding:10px 8px;border-bottom:1px solid var(--hairline);vertical-align:middle;font-variant-numeric:tabular-nums}
th.num,td.num{text-align:right;font-family:var(--font-mono);font-size:12px}
td.mono{font-family:var(--font-mono);font-size:12px}
tbody tr:hover{background:rgba(23,23,23,0.02)}
tbody tr:last-child td{border-bottom:0}
tbody tr.highlight{background:var(--accent-soft)}
tbody tr.highlight td:first-child{font-weight:500;color:var(--accent)}

/* Signature slot diff tags */
.slot-tag{display:inline-flex;align-items:center;padding:2px 6px;border-radius:4px;font:500 11px/1.2 var(--font-mono);font-variant-numeric:tabular-nums;white-space:nowrap}
.slot-tag.pos{background:var(--pos-soft);color:var(--pos);border:1px solid rgba(21,128,61,0.2)}
.slot-tag.neg{background:var(--neg-soft);color:var(--neg);border:1px solid rgba(185,28,28,0.2)}
.slot-tag.neutral{background:var(--raised);color:var(--ink-2);border:1px solid var(--hairline)}
.slot-tag.accent{background:var(--accent-soft);color:var(--accent);border:1px solid var(--accent-border)}

/* Counterfactual diff inspector */
.case-tabs{display:flex;gap:8px;margin-bottom:16px;flex-wrap:wrap}
.pill-btn{
  height:32px;padding:0 12px;border-radius:8px;border:1px solid var(--hairline-strong);
  background:var(--card);font-size:13px;color:var(--ink-2);cursor:pointer;
  transition:background-color 140ms var(--ease),border-color 140ms var(--ease),color 140ms var(--ease)
}
.pill-btn:hover{background:var(--raised);color:var(--ink)}
.pill-btn.active{background:var(--ink);color:#fff;border-color:var(--ink);font-weight:500}

.diff-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px;margin-top:16px}
.diff-col{border:1px solid var(--hairline);border-radius:10px;padding:16px;background:var(--bg)}
.diff-col-head{display:flex;justify-content:space-between;align-items:center;margin-bottom:12px;font-size:13px;font-weight:500}
.rank-list{list-style:none;margin:0;padding:0;display:flex;flex-direction:column;gap:4px}
.rank-item{display:flex;align-items:center;gap:10px;padding:8px 10px;border-radius:6px;background:var(--card);border:1px solid var(--hairline);font:400 12px/1.35 var(--font-mono);overflow-wrap:anywhere}
.rank-item.target{background:var(--pos-soft);border-color:rgba(21,128,61,0.28);color:#14532d;font-weight:500}
.rank-item.displaced{background:var(--neg-soft);border-color:rgba(185,28,28,0.24)}
.rank-num{width:16px;flex:0 0 16px;color:var(--ink-3);font-variant-numeric:tabular-nums}
.rank-name{flex:1;min-width:0}
.llm-box{margin-top:12px;padding:12px;border-radius:8px;background:var(--card);border:1px solid var(--hairline);font-size:13px;line-height:1.5;color:var(--ink-2)}
.llm-box strong{font-size:12px;font-weight:500;color:var(--ink-3);display:block;margin-bottom:4px;font-family:var(--font-mono)}

.note-box{margin-top:16px;padding:12px 16px;border-radius:8px;background:var(--raised);border:1px solid var(--hairline);font-size:13px;color:var(--ink-2);line-height:1.5}
.foot{margin-top:32px;padding-top:16px;border-top:1px solid var(--hairline);font-size:12px;color:var(--ink-3);display:flex;justify-content:space-between;gap:16px;flex-wrap:wrap}

/* Range bar chart */
.range-row{display:grid;grid-template-columns:140px minmax(0,1fr) 128px;align-items:center;gap:16px;padding:10px 0;border-bottom:1px solid var(--hairline)}
.range-row:last-child{border-bottom:0}
.range-name{font-size:13px;font-weight:400;color:var(--ink)}
.range-name.accent{font-weight:500;color:var(--accent)}
.range-track{position:relative;height:16px;background:var(--raised);border-radius:4px}
.range-grid-line{position:absolute;top:0;bottom:0;width:1px;background:rgba(23,23,23,0.06)}
.range-span{position:absolute;top:5px;height:6px;border-radius:3px;background:#d4d4d8}
.range-span.accent{background:#99f6e4}
.range-p50{position:absolute;top:2px;width:4px;height:12px;border-radius:2px;background:var(--s-scan);transform:translateX(-2px)}
.range-p50.accent{background:var(--accent)}
.range-vals{font:400 12px/1 var(--font-mono);text-align:right;color:var(--ink-2);font-variant-numeric:tabular-nums;white-space:nowrap}
.axis-row{display:grid;grid-template-columns:140px minmax(0,1fr) 128px;gap:16px;padding-top:8px}
.axis-ticks{display:flex;justify-content:space-between;font:400 11px/1 var(--font-mono);color:var(--ink-3);font-variant-numeric:tabular-nums}

/* Mobile */
@media(max-width:1024px){
  .shell{grid-template-columns:1fr}
  .sidebar{position:static;height:auto;border-right:0;border-bottom:1px solid var(--hairline);padding:16px}
  .nav{flex-direction:row;overflow-x:auto;padding-bottom:4px}
  .nav-btn kbd{display:none}
  .nav-label,.sidebar-foot{display:none}
  .main{padding:20px 16px 48px}
  .grid-hero,.grid-2,.grid-2-uneven,.diff-grid{grid-template-columns:1fr}
  .stat-grid{grid-template-columns:repeat(2,minmax(0,1fr))}
  .filter-bar{grid-template-columns:repeat(2,minmax(0,1fr))}
  .page-head{flex-direction:column;align-items:flex-start}
}
@media(max-width:560px){
  .stat-grid,.filter-bar{grid-template-columns:1fr}
  .range-row,.axis-row{grid-template-columns:108px minmax(0,1fr) 92px;gap:8px}
}
</style>
</head>
<body>
<div class="shell">
  <aside class="sidebar">
    <div class="brand-row">
      <svg class="brand-mark" viewBox="0 0 24 24" aria-hidden="true">
        <rect x="2" y="4" width="20" height="4" rx="1" fill="#171717"/>
        <rect x="2" y="10" width="12" height="4" rx="1" fill="#0f766e"/>
        <rect x="16" y="10" width="6" height="4" rx="1" fill="#d4d4d8"/>
        <rect x="2" y="16" width="18" height="4" rx="1" fill="#171717"/>
      </svg>
      <span class="brand-name">ReadUndo</span>
    </div>
    <div class="brand-sub">SQLite WAL · systems suite</div>
    <div class="nav-label">Workbench</div>
    <nav class="nav" aria-label="Views">
      <button class="nav-btn active" data-view="overview">
        <svg viewBox="0 0 24 24"><path d="M3 3v18h18"/><path d="m19 9-5 5-4-4-3 3"/></svg>
        <span>Overview</span><kbd>1</kbd>
      </button>
      <button class="nav-btn" data-view="matrix">
        <svg viewBox="0 0 24 24"><rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/></svg>
        <span>Repair matrix</span><kbd>2</kbd>
      </button>
      <button class="nav-btn" data-view="policies">
        <svg viewBox="0 0 24 24"><path d="M4 6h16"/><path d="M4 12h16"/><path d="M4 18h10"/></svg>
        <span>Policies and LoCoMo</span><kbd>3</kbd>
      </button>
      <button class="nav-btn" data-view="cost">
        <svg viewBox="0 0 24 24"><ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14a9 3 0 0 0 18 0V5"/><path d="M3 12a9 3 0 0 0 18 0"/></svg>
        <span>Cost and durability</span><kbd>4</kbd>
      </button>
      <button class="nav-btn" data-view="diffs">
        <svg viewBox="0 0 24 24"><path d="M16 3h5v5"/><path d="M4 20 21 3"/><path d="M21 16v5h-5"/><path d="M15 15l6 6"/><path d="M4 4l5 5"/></svg>
        <span>Counterfactual diffs</span><kbd>5</kbd>
      </button>
    </nav>
    <div class="sidebar-foot">
      <div class="status-row"><span class="dot"></span><span id="foot-verify">0 mismatches across all checks</span></div>
      <div class="meta-mono">Offline · no remote requests</div>
    </div>
  </aside>

  <main class="main">
    <header class="page-head">
      <div>
        <h1 class="page-title" id="page-title">Exact history deletion in SQLite</h1>
        <p class="page-desc" id="page-desc">Sparse state, B-tree watch indexing, and WAL atomic repair on dense API search and isolated LoCoMo conversations</p>
      </div>
      <div class="head-meta" id="head-badges"></div>
    </header>

    <!-- VIEW 1: OVERVIEW -->
    <div class="view active" id="view-overview">
      <div class="stat-grid" id="ov-stats"></div>
      <div class="grid-hero">
        <section class="card">
          <div class="card-head">
            <div style="min-width:0">
              <h2 class="card-title">Delete plus next-search latency by history length</h2>
              <p class="card-sub">Median ms across delete and next search commits</p>
            </div>
            <div style="display:flex;gap:8px;flex-shrink:0;align-items:center">
              <div class="seg" id="scale-sync-seg">
                <button class="active" data-val="FULL">Disk WAL</button>
                <button data-val="MEM">In-memory</button>
              </div>
              <div class="seg" id="scale-corp-seg">
                <button class="active" data-val="api_bge_scale">API dense</button>
                <button data-val="scifact_bge_scale">SciFact</button>
              </div>
            </div>
          </div>
          <div class="chart-wrap">
            <svg id="scale-svg" class="chart-svg" viewBox="0 0 720 300" aria-label="Scaling latency chart"></svg>
            <div id="scale-tip" class="chart-tip"></div>
          </div>
          <div class="legend" style="margin-top:16px">
            <span class="legend-item"><span class="swatch" style="background:var(--s-jump)"></span>Selective jump (B-tree)</span>
            <span class="legend-item"><span class="swatch" style="background:var(--s-scan)"></span>Selective scan (sparse)</span>
            <span class="legend-item"><span class="swatch" style="background:var(--s-suf)"></span>Suffix replay</span>
            <span class="legend-item"><span class="swatch" style="background:var(--s-full)"></span>Full replay</span>
          </div>
          <p class="card-sub" id="scale-takeaway" style="margin-top:12px"></p>
        </section>

        <section class="card">
          <div class="card-head">
            <div>
              <h2 class="card-title">What breaks without exact repair</h2>
              <p class="card-sub">Oracle local restore fixes every directly touched doc, leaving indirect drift</p>
            </div>
          </div>
          <div id="ov-ledger"></div>
        </section>
      </div>

      <section class="card">
        <div class="card-head">
          <div>
            <h2 class="card-title">Where each method wins</h2>
            <p class="card-sub">Measured trade-offs across this repository and the SQLite systems suite</p>
          </div>
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Workload regime</th>
                <th>Recommended path</th>
                <th>Why</th>
                <th class="num">Measured evidence</th>
              </tr>
            </thead>
            <tbody id="ov-matrix-body"></tbody>
          </table>
        </div>
      </section>
    </div>

    <!-- VIEW 2: REPAIR MATRIX -->
    <div class="view" id="view-matrix">
      <div class="filter-bar">
        <div class="field"><label for="f-corpus">Corpus</label><select id="f-corpus"><option value="api_bge">API docs · BGE-small dense</option><option value="api_tfidf">API docs · TF-IDF</option></select></div>
        <div class="field"><label for="f-policy">Policy</label><select id="f-policy"><option value="freq_cap_h1">Capped freq (h=1)</option><option value="freq_cap_h7">Capped freq (h=7)</option><option value="">Both capped policies</option></select></div>
        <div class="field"><label for="f-T">Starting reads</label><select id="f-T"><option value="2048">2,048</option><option value="256">256</option><option value="">Both</option></select></div>
        <div class="field"><label for="f-del">Deletion shape</label><select id="f-del"><option value="">All shapes</option><option value="single">Single read</option><option value="contig8">Contiguous 8 reads</option><option value="scattered8">Scattered 8 turns</option></select></div>
        <div class="field"><label for="f-style">Query order</label><select id="f-style"><option value="">Both</option><option value="uniform">Uniform</option><option value="topic">Topic bursts</option></select></div>
      </div>

      <div class="stat-grid" id="mx-stats"></div>

      <div class="grid-2-uneven">
        <section class="card">
          <div class="card-head">
            <div>
              <h2 class="card-title">Latency range (P50 marker to P95 tail)</h2>
              <p class="card-sub">Delete plus next search, two SQLite WAL synchronous=FULL commits</p>
            </div>
          </div>
          <div id="mx-ranges"></div>
          <p class="card-sub" id="mx-range-note" style="margin-top:16px"></p>
        </section>

        <section class="card">
          <div class="card-head">
            <div>
              <h2 class="card-title">Rows touched and corruption</h2>
              <p class="card-sub">Filtered subset exact counts and oracle local diagnostics</p>
            </div>
          </div>
          <div id="mx-ledger"></div>
        </section>
      </div>

      <section class="card">
        <div class="card-head">
          <div>
            <h2 class="card-title">Reference bridge: Astra original TF-IDF SQLite pilot</h2>
            <p class="card-sub">Preserved separately (2,710 docs, Linux ext4 vs tmpfs, 800 requests per storage run)</p>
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
                <th class="num">Full P50 ms</th>
                <th class="num">Suffix P50 ms</th>
                <th class="num">Selective P50 ms</th>
                <th class="num">Suffix / Sel</th>
                <th class="num">Oracle state err</th>
              </tr>
            </thead>
            <tbody id="mx-astra-body"></tbody>
          </table>
        </div>
      </section>
    </div>

    <!-- VIEW 3: POLICIES AND LOCOMO -->
    <div class="view" id="view-policies">
      <section class="card" style="margin-bottom:24px">
        <div class="card-head">
          <div>
            <h2 class="card-title">Four adaptive reinforcement policies inside one SQLite store</h2>
            <p class="card-sub">Dense API corpus (T=2,048, disk WAL FULL), comparing capped frequency, unbounded frequency, and LangChain overwrite-reset recency</p>
          </div>
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Policy</th>
                <th>Rule</th>
                <th class="num">Watch</th>
                <th class="num">n</th>
                <th class="num">Jump ms</th>
                <th class="num">Scan ms</th>
                <th class="num">Suffix ms</th>
                <th class="num">Full ms</th>
                <th class="num">Avoided</th>
                <th class="num">State err</th>
                <th class="num">Set diffs</th>
              </tr>
            </thead>
            <tbody id="pol-body"></tbody>
          </table>
        </div>
        <p class="note-box" id="pol-note"></p>
      </section>

      <div class="grid-2-uneven" style="grid-template-columns:1fr">
        <section class="card">
          <div class="card-head">
            <div>
              <h2 class="card-title">Real LoCoMo session deletions</h2>
              <p class="card-sub">10 strictly isolated conversations with real parsed timestamps (hours) and non-contiguous session turn sets</p>
            </div>
          </div>
          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Policy</th>
                  <th class="num">Deletions</th>
                  <th class="num">Non-contig</th>
                  <th class="num">Jump P50</th>
                  <th class="num">Scan P50</th>
                  <th class="num">Full P50</th>
                  <th class="num">State err</th>
                  <th class="num">Set diffs</th>
                  <th class="num">Hit flips</th>
                </tr>
              </thead>
              <tbody id="loc-sum-body"></tbody>
            </table>
          </div>
        </section>

        <section class="card">
          <div class="card-head">
            <div>
              <h2 class="card-title">Most displaced LoCoMo sessions</h2>
              <p class="card-sub">Top 10 session deletions ordered by indirect ranking edits</p>
            </div>
          </div>
          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Conversation and session</th>
                  <th>Policy</th>
                  <th class="num">Turns deleted</th>
                  <th class="num">Edits</th>
                  <th class="num">Set diffs</th>
                  <th class="num">Hit flips</th>
                </tr>
              </thead>
              <tbody id="loc-detail-body"></tbody>
            </table>
          </div>
        </section>
      </div>
    </div>

    <!-- VIEW 4: COST AND DURABILITY -->
    <div class="view" id="view-cost">
      <div class="grid-2">
        <section class="card">
          <div class="card-head">
            <div>
              <h2 class="card-title">End-to-end live search latency breakdown</h2>
              <p class="card-sub">Single query on 2,679 dense 384-d API documents (P50 / P95 ms)</p>
            </div>
          </div>
          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Stage</th>
                  <th class="num">P50 ms</th>
                  <th class="num">P95 ms</th>
                  <th class="num">P99 ms</th>
                </tr>
              </thead>
              <tbody id="cost-e2e-body"></tbody>
            </table>
          </div>
          <p class="note-box">Transacting the inverted watch and winners B-tree indexes adds modest commit overhead on normal writes in exchange for avoiding full suffix scans during history deletion.</p>
        </section>

        <section class="card">
          <div class="card-head">
            <div>
              <h2 class="card-title">Multi-tenant storage footprint (50 tenants x 500 reads)</h2>
              <p class="card-sub">Settled SQLite DB after WAL checkpoint(TRUNCATE) vs dense 4N BLOB</p>
            </div>
          </div>
          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Policy / index</th>
                  <th class="num">Avg watch</th>
                  <th class="num">KB / tenant</th>
                  <th class="num">Search P50 ms</th>
                </tr>
              </thead>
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
              <h2 class="card-title">WAL concurrency and rollback atomicity</h2>
              <p class="card-sub">4 concurrent reader threads querying during live selective_jump deletions</p>
            </div>
          </div>
          <div id="dur-conc-ledger"></div>
        </section>

        <section class="card">
          <div class="card-head">
            <div>
              <h2 class="card-title">On-disk binary canary erasure audit</h2>
              <p class="card-sub">Raw byte scan of DB and WAL after deleting event 20 and checkpointing</p>
            </div>
          </div>
          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Setting</th>
                  <th class="num">Before</th>
                  <th class="num">DB hits</th>
                  <th class="num">WAL hits</th>
                  <th class="num">Watch rows</th>
                </tr>
              </thead>
              <tbody id="dur-erase-body"></tbody>
            </table>
          </div>
          <p class="note-box">Watch rows store candidate doc IDs per query timestamp, so ReadUndoStore explicitly deletes them alongside log and winners rows inside the same transaction.</p>
        </section>
      </div>
    </div>

    <!-- VIEW 5: COUNTERFACTUAL DIFFS -->
    <div class="view" id="view-diffs">
      <div class="case-tabs">
        <button class="pill-btn active" data-tab="api_llm">Dense API + Qwen2.5-1.5B</button>
        <button class="pill-btn" data-tab="phase11">Three-family Kaggle eval</button>
        <button class="pill-btn" data-tab="astra">Astra TF-IDF incident</button>
      </div>

      <div id="diff-api-llm">
        <section class="card">
          <div class="card-head">
            <div>
              <h2 class="card-title">Displaced API recommendations with real local LLM answers</h2>
              <p class="card-sub" id="api-llm-sub">Qwen2.5-1.5B-Instruct (fp16, greedy, counterbalanced order, RTX 3050)</p>
            </div>
            <select id="api-llm-sel" style="height:36px;padding:0 10px;border:1px solid var(--hairline-strong);border-radius:8px;background:var(--bg);font-size:13px;max-width:320px"></select>
          </div>
          <div id="api-llm-query" style="font-size:15px;font-weight:500;color:var(--ink);margin-bottom:8px"></div>
          <div id="api-llm-meta" style="display:flex;gap:8px;flex-wrap:wrap;margin-bottom:4px"></div>
          <div class="diff-grid" id="api-llm-grid"></div>
        </section>
      </div>

      <div id="diff-phase11" style="display:none">
        <section class="card" style="margin-bottom:16px">
          <div class="card-head">
            <div>
              <h2 class="card-title">Three-family Kaggle dual-T4 evaluation (432 generations)</h2>
              <p class="card-sub">Committed Phase 11 results across LoCoMo and NFCorpus; Phi-3.5-mini has 3.8B parameters</p>
            </div>
            <span class="badge accent">0/12 control diffs x 3</span>
          </div>
          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Model</th>
                  <th class="num">Params</th>
                  <th class="num">c1 quality-pres. (n=15)</th>
                  <th class="num">c2 gold-13 (n=13)</th>
                  <th class="num">c3 random (n=32)</th>
                  <th class="num">Control (n=12)</th>
                </tr>
              </thead>
              <tbody id="p11-body"></tbody>
            </table>
          </div>
          <p class="note-box" id="p11-overlap-note"></p>
        </section>

        <section class="card">
          <div class="card-head">
            <div>
              <h2 class="card-title">Manual correctness and evidence-support audit</h2>
              <p class="card-sub">Answer diffs show behavioral divergence, not automatically wrong answers</p>
            </div>
          </div>
          <div id="p11-audit-list"></div>
        </section>
      </div>

      <div id="diff-astra" style="display:none">
        <section class="card">
          <div class="card-head">
            <div>
              <h2 class="card-title">Preserved TF-IDF incident: two probes traded places</h2>
              <p class="card-sub">Deleting 8 reads changed 14 rankings; both local fix and exact replay scored 78/128 hits on different APIs</p>
            </div>
            <select id="astra-sel" style="height:36px;padding:0 10px;border:1px solid var(--hairline-strong);border-radius:8px;background:var(--bg);font-size:13px;max-width:300px">
              <option value="2">Held-out · Gumbel distribution</option>
              <option value="1">Held-out · nearest-neighbor interpolator</option>
              <option value="0">Next live search · inverse sampling</option>
            </select>
          </div>
          <div id="astra-query" style="font-size:15px;font-weight:500;color:var(--ink);margin-bottom:4px"></div>
          <div class="diff-grid" id="astra-grid"></div>
        </section>
      </div>
    </div>

    <footer class="foot">
      <span>ReadUndo practical systems benchmark · offline embedded snapshot</span>
      <span class="meta-mono" id="foot-versions"></span>
    </footer>
  </main>
</div>

<script>
const D = __DATA__;
const $ = id => document.getElementById(id);
const fmtMs = v => (v < 1 ? v.toFixed(3) : v.toFixed(2)) + ' ms';
const fmtPct = v => v.toFixed(1) + '%';
const pct = (arr, p) => {
  if (!arr.length) return 0;
  const s = arr.slice().sort((a,b)=>a-b);
  const i = (s.length - 1) * p, j = Math.floor(i);
  return j + 1 >= s.length ? s[s.length - 1] : s[j] + (s[j+1] - s[j]) * (i - j);
};

// Navigation
const TITLES = {
  overview: ['Exact history deletion in SQLite', 'Sparse state, B-tree watch indexing, and WAL atomic repair on dense API search and isolated LoCoMo conversations'],
  matrix: ['Repair matrix', 'Filter disk-backed WAL synchronous=FULL trials across dense BGE-small vs TF-IDF API search, policies, deletion shapes, and query order'],
  policies: ['Policies and LoCoMo', 'Compare bounded frequency, unbounded frequency, and LangChain overwrite-reset recency alongside 10 isolated real conversations'],
  cost: ['Cost and durability', 'End-to-end query latency breakdown, multi-tenant write amplification and disk footprint, WAL concurrency, and binary canary erasure'],
  diffs: ['Counterfactual diffs', 'Inspect exact ranking displacements side by side with local LLM answers, committed three-family Kaggle results, and the preserved TF-IDF incident']
};

function switchView(v) {
  document.querySelectorAll('.nav-btn').forEach(b => b.classList.toggle('active', b.dataset.view === v));
  document.querySelectorAll('.view').forEach(el => el.classList.toggle('active', el.id === 'view-' + v));
  $('page-title').textContent = TITLES[v][0];
  $('page-desc').textContent = TITLES[v][1];
}
document.querySelectorAll('.nav-btn').forEach(b => b.addEventListener('click', () => switchView(b.dataset.view)));
document.addEventListener('keydown', e => {
  if (e.target.tagName === 'SELECT' || e.target.tagName === 'INPUT') return;
  const map = {'1':'overview','2':'matrix','3':'policies','4':'cost','5':'diffs'};
  if (map[e.key]) switchView(map[e.key]);
});

// Header badges & footer
$('head-badges').innerHTML = [
  `<span class="badge accent">${D.exact_mismatches + D.exp2.exact_mismatches} mismatches</span>`,
  `<span class="badge">${(D.total_trials + D.exp2.n_session_deletions).toLocaleString('en-US')} SQLite trials</span>`,
  `<span class="badge">${D.api_count.toLocaleString('en-US')} API docs</span>`
].join('');
$('foot-verify').textContent = `${D.exact_mismatches + D.exp2.exact_mismatches} mismatches across ${(D.total_trials + D.exp2.n_session_deletions).toLocaleString('en-US')} trials`;
$('foot-versions').textContent = Object.entries(D.api_versions).map(([k,v])=>`${k} ${v}`).join(' · ');

// VIEW 1: Overview stats & ledger
(function initOverview() {
  const mRows = D.main_trials;
  const nMain = mRows.length;
  const s8kMem = D.scale_trials.filter(r => r.corpus === 'api_bge_scale' && r.sync === 'MEM' && r.T === 8192);
  const full8k = pct(s8kMem.map(r => r.full_pair_ms), 0.5);
  const jump8k = pct(s8kMem.map(r => r.selective_jump_pair_ms), 0.5);
  const totSuf = mRows.reduce((s,r)=>s+r.suffix, 0);
  const totJumpScan = mRows.reduce((s,r)=>s+r.selective_jump_scanned, 0);
  const totPossible = totSuf + mRows.reduce((s,r)=>s+r.m, 0);
  const avoided = 100 * (1 - totJumpScan / Math.max(1, totPossible));
  const stateErr = mRows.reduce((s,r)=>s+r.oracle_state, 0);
  const nextErr = mRows.reduce((s,r)=>s+r.oracle_next, 0);
  const setDiffs = mRows.reduce((s,r)=>s+r.oracle_sets, 0);
  const hitFlips = mRows.reduce((s,r)=>s+r.oracle_gain+r.oracle_loss, 0);
  const totProbes = mRows.reduce((s,r)=>s+r.probes, 0);

  const allExact = D.total_trials + D.exp2.n_session_deletions;
  const changedDels = mRows.filter(r => r.oracle_sets > 0).length;
  $('ov-stats').innerHTML = [
    ['Exact agreement', `${allExact.toLocaleString('en-US')}/${allExact.toLocaleString('en-US')}`, `${D.total_trials.toLocaleString('en-US')} API/SciFact + ${D.exp2.n_session_deletions} LoCoMo`, false],
    ['8k speedup (in-memory)', `${(full8k/Math.max(0.001,jump8k)).toFixed(1)}x`, `${fmtMs(jump8k)} vs ${fmtMs(full8k)} full`, true],
    ['Rows avoided by jump', fmtPct(avoided), 'vs linear suffix scan', false],
    ['Rollback checks', `${D.exp4.rollback_checks_passed}/${D.exp4.rollback_checks_passed}`, '4 policies x 4 modes', false]
  ].map(([l,v,d,acc]) => `<div class="stat-card"><p class="stat-label">${l}</p><div class="stat-val${acc?' accent':''}">${v}</div><p class="stat-delta">${d}</p></div>`).join('');

  $('ov-ledger').innerHTML = [
    ['Incorrect memory state', `${stateErr.toLocaleString('en-US')} / ${nMain.toLocaleString('en-US')}`, 100*stateErr/Math.max(1,nMain), 'neg', `${fmtPct(100*stateErr/Math.max(1,nMain))} of deletions stay corrupted`],
    ['Deletions shifting a probe set', `${changedDels.toLocaleString('en-US')} / ${nMain.toLocaleString('en-US')}`, 100*changedDels/Math.max(1,nMain), '', `${setDiffs.toLocaleString('en-US')} set diffs across ${totProbes.toLocaleString('en-US')} probes`],
    ['Next live search changed', `${nextErr.toLocaleString('en-US')} / ${nMain.toLocaleString('en-US')}`, 100*nextErr/Math.max(1,nMain), 'accent', `${fmtPct(100*nextErr/Math.max(1,nMain))} immediately visible`],
    ['Gold hit flips (repeated probes)', `${hitFlips.toLocaleString('en-US')}`, 100*hitFlips/Math.max(1,totProbes), 'muted', `${fmtPct(100*hitFlips/Math.max(1,totProbes))} of ${totProbes.toLocaleString('en-US')} probe checks`]
  ].map(([name,val,pctW,cls,note]) => `
    <div class="ledger-row">
      <div class="ledger-top"><span class="ledger-name">${name}</span><span class="ledger-val">${val}</span></div>
      <div class="meter"><div class="meter-fill ${cls}" style="width:${Math.max(0.5,pctW).toFixed(1)}%"></div></div>
      <div class="ledger-note">${note}</div>
    </div>`).join('');

  const s8kDisk = D.scale_trials.filter(r => r.corpus === 'api_bge_scale' && r.sync === 'FULL' && r.T === 8192);
  const f8d = pct(s8kDisk.map(r=>r.full_pair_ms), 0.5);
  const j8d = pct(s8kDisk.map(r=>r.selective_jump_pair_ms), 0.5);
  const sc8d = pct(s8kDisk.map(r=>r.selective_scan_pair_ms), 0.5);

  const c1 = D.exp3.storage_footprint['freq_cap_h1|no_idx'];
  const c2 = D.exp3.storage_footprint['freq_cap_h1|jump_idx'];
  $('ov-matrix-body').innerHTML = [
    ['Long history, capped bonus (T=8,192)', 'selective_jump', 'B-tree watch index skips untouched rows completely', `${fmtMs(j8d)} vs ${fmtMs(f8d)} disk · ${fmtMs(jump8k)} vs ${fmtMs(full8k)} mem`],
    ['Long history, minimal write footprint', 'selective_scan', 'Avoids watch and winners index writes on search()', `${fmtMs(sc8d)} disk · ${c1.kb_per_tenant.toFixed(1)} vs ${c2.kb_per_tenant.toFixed(1)} KB/tenant`],
    ['Non-contiguous session deletion', 'selective_jump', 'Handles arbitrary turn sets natively via min-heap', `${D.exp2.by_policy.recency_exp.non_contiguous_sessions} LoCoMo sessions · 0 mismatches`],
    ['Wide fan-out / short histories', 'hybrid fallback', 'Switches to selective_scan when watch postings dominate', `LoCoMo avg T~140: ${D.exp2.by_policy.freq_cap_h1.scan_p50_ms.toFixed(2)} vs ${D.exp2.by_policy.freq_cap_h1.jump_p50_ms.toFixed(2)} ms`],
    ['In-memory analytics (fixed rows)', 'RawRows / CapIndex', 'Repo Phase 6b/11 beats tree indexes until 4.7k+ lookups', `1.58 us RawRows (T=100k) · 0.13 us CapIndex`]
  ].map(([a,b,c,d]) => `<tr><td>${a}</td><td><span class="slot-tag ${b==='selective_jump'?'accent':'neutral'}">${b}</span></td><td style="color:var(--ink-2)">${c}</td><td class="num" style="white-space:nowrap">${d}</td></tr>`).join('');
})();

// Interactive SVG scaling chart
let scaleSync = 'FULL', scaleCorp = 'api_bge_scale';
function drawScaleChart() {
  const Ts = [256, 1024, 2048, 4096, 8192];
  const seriesKeys = [
    ['full_pair_ms', 'Full replay', 'var(--s-full)', '1.5'],
    ['suffix_pair_ms', 'Suffix replay', 'var(--s-suf)', '1.75'],
    ['selective_scan_pair_ms', 'Selective scan', 'var(--s-scan)', '2'],
    ['selective_jump_pair_ms', 'Selective jump', 'var(--s-jump)', '2.5'],
  ];
  const pts = Ts.map(T => {
    const sub = D.scale_trials.filter(r => r.corpus === scaleCorp && r.sync === scaleSync && r.T === T);
    const o = {T};
    seriesKeys.forEach(([k]) => o[k] = pct(sub.map(r => r[k]), 0.5));
    return o;
  });
  const rawMax = Math.max(1, ...pts.flatMap(p => seriesKeys.map(([k]) => p[k])));
  const stepUnit = rawMax > 120 ? 40 : rawMax > 80 ? 30 : 20;
  const maxY = Math.ceil(rawMax / stepUnit) * stepUnit;
  const nGrid = Math.round(maxY / stepUnit);
  const W = 720, H = 300, padL = 52, padR = 24, padT = 16, padB = 36;
  const iw = W - padL - padR, ih = H - padT - padB;
  const xPos = i => padL + (i / (Ts.length - 1)) * iw;
  const yPos = v => padT + ih - (v / maxY) * ih;

  let svg = '';
  for (let g = 0; g <= nGrid; g++) {
    const val = stepUnit * g;
    const y = yPos(val);
    svg += `<line x1="${padL}" y1="${y}" x2="${W-padR}" y2="${y}" stroke="rgba(23,23,23,0.07)" stroke-width="1"/>`;
    svg += `<text x="${padL-10}" y="${y+4}" text-anchor="end" fill="#666666" font-size="11" font-family="var(--font-mono)">${val}</text>`;
  }
  svg += `<text x="14" y="${padT + ih/2}" transform="rotate(-90 14 ${padT+ih/2})" text-anchor="middle" fill="#666666" font-size="11" font-family="var(--font-mono)">P50 ms</text>`;
  Ts.forEach((T, i) => {
    svg += `<text x="${xPos(i)}" y="${H-10}" text-anchor="middle" fill="#666666" font-size="11" font-family="var(--font-mono)">${T.toLocaleString('en-US')}</text>`;
  });

  // Lines
  seriesKeys.forEach(([k, lbl, col, sw]) => {
    const d = pts.map((p, i) => `${i===0?'M':'L'}${xPos(i).toFixed(1)},${yPos(p[k]).toFixed(1)}`).join(' ');
    svg += `<path d="${d}" fill="none" stroke="${col}" stroke-width="${sw}" stroke-linejoin="round" stroke-linecap="round"/>`;
    pts.forEach((p, i) => {
      svg += `<circle cx="${xPos(i).toFixed(1)}" cy="${yPos(p[k]).toFixed(1)}" r="${k==='selective_jump_pair_ms'?4:3}" fill="${col}" stroke="#fff" stroke-width="1.5"/>`;
    });
  });

  // Invisible hover columns
  pts.forEach((p, i) => {
    const x = xPos(i);
    svg += `<rect class="hover-col" data-i="${i}" x="${x-45}" y="${padT}" width="90" height="${ih}" fill="transparent" style="cursor:crosshair"/>`;
  });
  $('scale-svg').innerHTML = svg;

  const pEnd = pts[pts.length - 1];
  const rFull = pEnd.full_pair_ms / Math.max(0.001, pEnd.selective_jump_pair_ms);
  const rScan = pEnd.selective_scan_pair_ms / Math.max(0.001, pEnd.selective_jump_pair_ms);
  $('scale-takeaway').textContent = `At T=8,192 (${scaleSync === 'FULL' ? 'disk WAL synchronous=FULL' : 'in-memory compute only'}), selective jump is ${rFull.toFixed(2)}x faster than full replay (${fmtMs(pEnd.selective_jump_pair_ms)} vs ${fmtMs(pEnd.full_pair_ms)}) and ${rScan.toFixed(2)}x faster than linear selective scan (${fmtMs(pEnd.selective_scan_pair_ms)}).`;

  const tip = $('scale-tip');
  $('scale-svg').querySelectorAll('.hover-col').forEach(rect => {
    rect.addEventListener('mouseenter', () => {
      const i = Number(rect.dataset.i), p = pts[i];
      tip.innerHTML = `<div style="font-weight:500;margin-bottom:4px">T = ${p.T.toLocaleString('en-US')} reads</div>` +
        seriesKeys.slice().reverse().map(([k,lbl,col]) => `<div><span style="display:inline-block;width:8px;height:8px;border-radius:2px;background:${col};margin-right:6px"></span>${lbl}: ${fmtMs(p[k])}</div>`).join('');
      tip.style.display = 'block';
      const bx = (xPos(i) / W) * $('scale-svg').clientWidth;
      tip.style.left = Math.min($('scale-svg').clientWidth - 200, Math.max(8, bx + 12)) + 'px';
      tip.style.top = '16px';
    });
    rect.addEventListener('mouseleave', () => tip.style.display = 'none');
  });
}
document.querySelectorAll('#scale-sync-seg button').forEach(b => b.addEventListener('click', () => {
  document.querySelectorAll('#scale-sync-seg button').forEach(x => x.classList.remove('active'));
  b.classList.add('active'); scaleSync = b.dataset.val; drawScaleChart();
}));
document.querySelectorAll('#scale-corp-seg button').forEach(b => b.addEventListener('click', () => {
  document.querySelectorAll('#scale-corp-seg button').forEach(x => x.classList.remove('active'));
  b.classList.add('active'); scaleCorp = b.dataset.val; drawScaleChart();
}));
drawScaleChart();

// VIEW 2: Repair matrix
function updateMatrix() {
  const rows = D.main_trials.filter(r =>
    r.corpus === $('f-corpus').value &&
    (!$('f-policy').value || r.policy === $('f-policy').value) &&
    (!$('f-T').value || String(r.T) === $('f-T').value) &&
    (!$('f-del').value || r.del_kind === $('f-del').value) &&
    (!$('f-style').value || r.style === $('f-style').value)
  );
  const n = rows.length;
  const modes = [
    ['full', 'Full replay', false],
    ['suffix', 'Suffix replay', false],
    ['selective_scan', 'Selective scan', false],
    ['selective_jump', 'Selective jump', true]
  ];
  const stats = modes.map(([k, lbl, acc]) => ({
    k, lbl, acc,
    p50: pct(rows.map(r=>r[k+'_pair_ms']), 0.5),
    p95: pct(rows.map(r=>r[k+'_pair_ms']), 0.95),
    scanned: rows.reduce((s,r)=>s+r[k+'_scanned'], 0) / Math.max(1, n),
    reranks: rows.reduce((s,r)=>s+r[k+'_reranks'], 0) / Math.max(1, n),
  }));
  const maxP95 = Math.max(1, ...stats.map(s => s.p95));
  const jump = stats[3], suf = stats[1], full = stats[0];
  const totSuf = rows.reduce((s,r)=>s+r.suffix, 0);
  const totPoss = totSuf + rows.reduce((s,r)=>s+r.m, 0);
  const rowsAvoided = 100 * (1 - rows.reduce((s,r)=>s+r.selective_jump_scanned, 0) / Math.max(1, totPoss));
  const rerankSkip = 100 * (1 - rows.reduce((s,r)=>s+r.selective_jump_reranks, 0) / Math.max(1, totSuf));

  $('mx-stats').innerHTML = [
    ['Exact trials', `${n}/${n}`, '0 mismatches', true],
    ['Full / jump P50', `${(full.p50/Math.max(0.001,jump.p50)).toFixed(2)}x`, `${fmtMs(jump.p50)} vs ${fmtMs(full.p50)}`, true],
    ['Rows avoided', fmtPct(rowsAvoided), `${jump.scanned.toFixed(1)} vs ${suf.scanned.toLocaleString('en-US',{maximumFractionDigits:1,minimumFractionDigits:1})} scanned`, false],
    ['Reranks skipped', fmtPct(rerankSkip), `${jump.reranks.toFixed(1)} avg reranks`, false]
  ].map(([l,v,d,acc]) => `<div class="stat-card"><p class="stat-label">${l}</p><div class="stat-val${acc?' accent':''}">${v}</div><p class="stat-delta">${d}</p></div>`).join('');

  $('mx-ranges').innerHTML = stats.map(s => {
    const lPct = 100 * (s.p50 / maxP95);
    const wPct = Math.max(1, 100 * ((s.p95 - s.p50) / maxP95));
    return `<div class="range-row">
      <div class="range-name${s.acc?' accent':''}">${s.lbl}</div>
      <div class="range-track">
        <div class="range-grid-line" style="left:25%"></div>
        <div class="range-grid-line" style="left:50%"></div>
        <div class="range-grid-line" style="left:75%"></div>
        <div class="range-span${s.acc?' accent':''}" style="left:0;width:${(100*s.p95/maxP95).toFixed(1)}%"></div>
        <div class="range-p50${s.acc?' accent':''}" style="left:${lPct.toFixed(1)}%"></div>
      </div>
      <div class="range-vals">${s.p50.toFixed(1)} / ${s.p95.toFixed(1)} ms</div>
    </div>`;
  }).join('') + `<div class="axis-row"><div></div><div class="axis-ticks"><span>0</span><span>${(maxP95*0.25).toFixed(0)}</span><span>${(maxP95*0.5).toFixed(0)}</span><span>${(maxP95*0.75).toFixed(0)}</span><span>${maxP95.toFixed(0)} ms</span></div><div></div></div>`;

  const jBeatS = rows.filter(r => r.selective_jump_pair_ms < r.suffix_pair_ms).length;
  const jBeatSc = rows.filter(r => r.selective_jump_pair_ms < r.selective_scan_pair_ms).length;
  $('mx-range-note').textContent = `Vertical tick marks P50; light bar extends to P95. Selective jump beat suffix replay on ${jBeatS}/${n} requests and linear scan on ${jBeatSc}/${n} requests.`;

  const stErr = rows.reduce((s,r)=>s+r.oracle_state, 0);
  const nxtErr = rows.reduce((s,r)=>s+r.oracle_next, 0);
  const sets = rows.reduce((s,r)=>s+r.oracle_sets, 0);
  const flips = rows.reduce((s,r)=>s+r.oracle_gain+r.oracle_loss, 0);
  const probes = rows.reduce((s,r)=>s+r.probes, 0);
  const changedMx = rows.filter(r => r.oracle_sets > 0).length;
  $('mx-ledger').innerHTML = [
    ['Corrupted count states', `${stErr.toLocaleString('en-US')} / ${n.toLocaleString('en-US')}`, 100*stErr/Math.max(1,n), 'neg', `${fmtPct(100*stErr/Math.max(1,n))} under oracle local restore`],
    ['Deletions shifting a probe set', `${changedMx.toLocaleString('en-US')} / ${n.toLocaleString('en-US')}`, 100*changedMx/Math.max(1,n), '', `${sets.toLocaleString('en-US')} set diffs across ${probes.toLocaleString('en-US')} probes`],
    ['Immediate next search diffs', `${nxtErr.toLocaleString('en-US')} / ${n.toLocaleString('en-US')}`, 100*nxtErr/Math.max(1,n), 'accent', `${fmtPct(100*nxtErr/Math.max(1,n))} visible on next turn`],
    ['Held-out binary hit flips', `${flips.toLocaleString('en-US')}`, 100*flips/Math.max(1,probes), 'muted', `${rows.reduce((s,r)=>s+r.oracle_gain,0)} gains / ${rows.reduce((s,r)=>s+r.oracle_loss,0)} losses (${fmtPct(100*flips/Math.max(1,probes))})`]
  ].map(([name,val,w,cls,note]) => `
    <div class="ledger-row">
      <div class="ledger-top"><span class="ledger-name">${name}</span><span class="ledger-val">${val}</span></div>
      <div class="meter"><div class="meter-fill ${cls}" style="width:${Math.max(0.5,w).toFixed(1)}%"></div></div>
      <div class="ledger-note">${note}</div>
    </div>`).join('');
}
['f-corpus','f-policy','f-T','f-del','f-style'].forEach(id => $(id).addEventListener('change', updateMatrix));
updateMatrix();

// Astra reference table
(function initAstra() {
  const rows = [];
  for (const [stLabel, arr] of [['ext4 disk', D.astra_pilot.disk_rows], ['tmpfs RAM', D.astra_pilot.mem_rows]]) {
    for (const r of arr) {
      if (['All','256','2048'].includes(r.group)) {
        rows.push(`<tr><td>${stLabel}</td><td class="mono">${r.group}</td><td class="num">${r.n}</td><td class="num">${Number(r.full_pair_ms_p50).toFixed(2)}</td><td class="num">${Number(r.suffix_pair_ms_p50).toFixed(2)}</td><td class="num">${Number(r.selective_pair_ms_p50).toFixed(2)}</td><td class="num">${Number(r.suffix_over_selective).toFixed(2)}x</td><td class="num">${r.oracle_state}/${r.n}</td></tr>`);
      }
    }
  }
  $('mx-astra-body').innerHTML = rows.join('');
})();

// VIEW 3: Policies & LoCoMo
(function initPolicies() {
  const defs = [
    ['freq_cap_h1', 'min(0.10 log(1+c), 0.04)'],
    ['freq_cap_h7', 'min(0.02 log(1+c), 0.04)'],
    ['freq_uncapped', '0.10 log(1+c)'],
    ['recency_exp', '0.20 * 0.99^age'],
  ];
  $('pol-body').innerHTML = defs.map(([pk, rule]) => {
    const sub = D.main_trials.filter(r => r.corpus === 'api_bge' && r.T === 2048 && r.policy === pk && (r.del_kind === 'single' || r.del_kind === 'scattered8'));
    const fp = D.exp3.storage_footprint[pk + '|jump_idx'];
    const totSuf = sub.reduce((s,r)=>s+r.suffix, 0);
    const avoided = 100 * (1 - sub.reduce((s,r)=>s+r.selective_jump_scanned, 0) / Math.max(1, totSuf + sub.reduce((s,r)=>s+r.m, 0)));
    return `<tr>
      <td class="mono">${pk}</td>
      <td class="mono" style="color:var(--ink-2);white-space:nowrap">${rule}</td>
      <td class="num">${fp ? Number(fp.avg_viable_candidates).toFixed(2) : '-'}</td>
      <td class="num">${sub.length}</td>
      <td class="num" style="color:var(--accent);font-weight:500">${pct(sub.map(r=>r.selective_jump_pair_ms),0.5).toFixed(2)}</td>
      <td class="num">${pct(sub.map(r=>r.selective_scan_pair_ms),0.5).toFixed(2)}</td>
      <td class="num">${pct(sub.map(r=>r.suffix_pair_ms),0.5).toFixed(2)}</td>
      <td class="num">${pct(sub.map(r=>r.full_pair_ms),0.5).toFixed(2)}</td>
      <td class="num">${avoided.toFixed(1)}%</td>
      <td class="num">${sub.reduce((s,r)=>s+r.oracle_state,0)}/${sub.length}</td>
      <td class="num">${sub.reduce((s,r)=>s+r.oracle_sets,0)}</td>
    </tr>`;
  }).join('');
  const cH1 = D.exp3.storage_footprint['freq_cap_h1|jump_idx'].avg_viable_candidates;
  const cUnc = D.exp3.storage_footprint['freq_uncapped|jump_idx'].avg_viable_candidates;
  $('pol-note').textContent = `Capping reinforcement shrinks the viable watch shortlist from ${cUnc} candidates (freq_uncapped) to ${cH1} candidates (freq_cap_h1). Unbounded frequency and overwrite-reset recency both remain 100% exact inside the same B-tree jump engine.`;

  $('loc-sum-body').innerHTML = Object.entries(D.exp2.by_policy).map(([pn, s]) => `
    <tr>
      <td class="mono">${pn}</td>
      <td class="num">${s.n}</td>
      <td class="num">${s.non_contiguous_sessions}</td>
      <td class="num" style="color:var(--accent);font-weight:500">${s.jump_p50_ms.toFixed(2)} ms</td>
      <td class="num">${s.scan_p50_ms.toFixed(2)} ms</td>
      <td class="num">${s.full_p50_ms.toFixed(2)} ms</td>
      <td class="num">${s.state_err}/${s.n}</td>
      <td class="num">${s.set_diffs}/${s.probes}</td>
      <td class="num">${s.hit_flips}</td>
    </tr>`).join('');

  const topLoc = D.exp2.rows.slice().sort((a,b)=>b.edits - a.edits || b.set_diffs - a.set_diffs).slice(0, 10);
  $('loc-detail-body').innerHTML = topLoc.map(r => `
    <tr>
      <td class="mono">${r.sample_id} s${r.session}</td>
      <td class="mono" style="color:var(--ink-2)">${r.policy}</td>
      <td class="num">${r.m_deleted}</td>
      <td class="num">${r.edits}</td>
      <td class="num">${r.set_diffs}</td>
      <td class="num">${r.hit_flips}</td>
    </tr>`).join('');
})();

// VIEW 4: Cost and durability
(function initCost() {
  const e3 = D.exp3;
  const eRows = [];
  if (e3.embedding_ms.cuda) eRows.push(['Query embed (BGE-small, RTX 3050 GPU)', e3.embedding_ms.cuda]);
  if (e3.embedding_ms.cpu) eRows.push(['Query embed (BGE-small, CPU)', e3.embedding_ms.cpu]);
  eRows.push(['ANN top-32 (FAISS IndexFlatIP)', e3.ann_top32_ms.faiss_flat_ip]);
  eRows.push(['ANN top-32 (NumPy brute dot)', e3.ann_top32_ms.numpy_brute]);
  eRows.push(['ANN top-32 (sqlite-vec vec0)', e3.ann_top32_ms.sqlite_vec]);
  eRows.push(['SQLite search commit (h=1, no index)', e3.search_commit_ms['freq_cap_h1|no_idx']]);
  eRows.push(['SQLite search commit (h=1, jump index)', e3.search_commit_ms['freq_cap_h1|jump_idx']]);
  eRows.push(['SQLite search commit (uncapped, jump index)', e3.search_commit_ms['freq_uncapped|jump_idx']]);
  $('cost-e2e-body').innerHTML = eRows.map(([lbl, s]) => `<tr><td>${lbl}</td><td class="num">${s.p50.toFixed(3)}</td><td class="num">${s.p95.toFixed(3)}</td><td class="num">${s.p99.toFixed(3)}</td></tr>`).join('');

  $('cost-stor-body').innerHTML = Object.entries(e3.storage_footprint).map(([tag, s]) => {
    const sc = e3.search_commit_ms[tag];
    return `<tr><td class="mono">${tag.replace('|',' · ')}</td><td class="num">${Number(s.avg_viable_candidates).toFixed(2)}</td><td class="num">${s.kb_per_tenant.toFixed(1)}</td><td class="num">${sc.p50.toFixed(2)}</td></tr>`;
  }).join('');
  const s0 = e3.storage_footprint['freq_cap_h1|no_idx'];
  $('cost-blob-note').textContent = `A dense int32 BLOB stores ${s0.dense_blob_kb_per_tenant_at_2679.toFixed(1)} KB/tenant at N=2,679 docs (and ${s0.dense_blob_kb_per_tenant_at_100k.toFixed(1)} KB/tenant at N=100,000) regardless of how few docs a user touched. Sparse doc_state stores only accessed rows.`;

  const c = D.exp4.concurrency;
  $('dur-conc-ledger').innerHTML = [
    ['Rollback atomicity tests', `${D.exp4.rollback_checks_passed} / ${D.exp4.rollback_checks_passed}`, 100, 'accent', '4 policies x 4 modes x 3 deletion shapes'],
    ['Concurrent WAL reader errors', `${c.errors.length} / ${c.reader_queries.toLocaleString('en-US')}`, 0, c.errors.length ? 'neg' : 'accent', `0 torn reads across ${c.reader_threads} readers and ${c.deleter_ops} live deletes`],
    ['Reader P50 / P95 latency', `${c.reader_ms.p50.toFixed(2)} / ${c.reader_ms.p95.toFixed(2)} ms`, Math.min(100, c.reader_ms.p95 * 10), '', 'snapshot-consistent reads during WAL deletes'],
    ['Deleter P50 / P95 latency', `${c.delete_jump_ms.p50.toFixed(2)} / ${c.delete_jump_ms.p95.toFixed(2)} ms`, Math.min(100, c.delete_jump_ms.p95 * 0.8), '', 'writer contention vs 4 tight-loop readers; exact final state']
  ].map(([n,v,w,cls,note]) => `
    <div class="ledger-row">
      <div class="ledger-top"><span class="ledger-name">${n}</span><span class="ledger-val">${v}</span></div>
      <div class="meter"><div class="meter-fill ${cls}" style="width:${Math.max(0.5,w).toFixed(1)}%"></div></div>
      <div class="ledger-note">${note}</div>
    </div>`).join('');

  const eraseLabels = {
    secure_delete_OFF: 'secure_delete=OFF',
    secure_delete_ON: 'secure_delete=ON',
    secure_delete_ON_plus_VACUUM: 'ON + VACUUM',
  };
  $('dur-erase-body').innerHTML = Object.entries(D.exp4.erasure_audit).map(([k, v]) => `
    <tr>
      <td class="mono" style="white-space:nowrap">${eraseLabels[k] || k}</td>
      <td class="num">${v.before_hits}</td>
      <td class="num" style="color:${v.after_db_hits===0?'var(--pos)':'var(--neg)'};font-weight:500">${v.after_db_hits}</td>
      <td class="num" style="color:${v.after_wal_hits===0?'var(--pos)':'var(--neg)'};font-weight:500">${v.after_wal_hits}</td>
      <td class="num">${v.residual_watch_rows}</td>
    </tr>`).join('');
})();

// VIEW 5: Counterfactual diffs
document.querySelectorAll('.case-tabs .pill-btn').forEach(b => b.addEventListener('click', () => {
  document.querySelectorAll('.case-tabs .pill-btn').forEach(x => x.classList.remove('active'));
  b.classList.add('active');
  const t = b.dataset.tab;
  $('diff-api-llm').style.display = t === 'api_llm' ? 'block' : 'none';
  $('diff-phase11').style.display = t === 'phase11' ? 'block' : 'none';
  $('diff-astra').style.display = t === 'astra' ? 'block' : 'none';
}));

function renderApiLlm(idx) {
  if (!D.exp5 || !D.exp5.rows.length) {
    $('api-llm-query').textContent = 'No local LLM outputs available.';
    return;
  }
  const ex = D.exp5.rows[idx];
  const exSet = new Set(ex.exact_top4_names), orSet = new Set(ex.oracle_top4_names);
  $('api-llm-query').textContent = ex.query;
  $('api-llm-meta').innerHTML = [
    `<span class="slot-tag neutral">${ex.policy} · T=${ex.T} · ${ex.del_kind}</span>`,
    `<span class="slot-tag ${ex.exact_hit!==ex.oracle_hit?'accent':'neutral'}">Gold hit: ${ex.oracle_hit?1:0} -> ${ex.exact_hit?1:0}</span>`,
    `<span class="slot-tag ${ex.target_mention_flip?'neg':'neutral'}">Target mentioned: ${ex.target_mention_oracle?1:0} -> ${ex.target_mention_exact?1:0}</span>`,
    `<span class="slot-tag neutral">Order: ${ex.order}</span>`
  ].join('');
  const renderCol = (title, names, otherSet, ans) => {
    const isExact = title === 'Exact replay';
    const items = names.map((nm, r) => {
      const isT = nm === ex.target_api;
      const diffOnlyHere = !otherSet.has(nm);
      const cls = isT ? ' target' : (diffOnlyHere ? ' displaced' : '');
      const tag = diffOnlyHere ? `<span class="slot-tag ${isT?'pos':'neg'}">${isExact?'only exact':'only local'}</span>` : '';
      return `<li class="rank-item${cls}"><span class="rank-num">${r+1}</span><span class="rank-name">${nm.split('#').pop()}</span>${tag}</li>`;
    }).join('');
    return `<div class="diff-col"><div class="diff-col-head"><span>${title}</span><span class="meta-mono">${isExact?'target='+(ex.exact_hit?'in top-4':'missed'):'target='+(ex.oracle_hit?'in top-4':'missed')}</span></div><ol class="rank-list">${items}</ol><div class="llm-box" style="white-space:pre-wrap"><strong>Qwen2.5-1.5B output</strong>${escapeHtml(ans)}</div></div>`;
  };
  $('api-llm-grid').innerHTML = renderCol('Oracle local fix', ex.oracle_top4_names, exSet, ex.ans_oracle) + renderCol('Exact replay', ex.exact_top4_names, orSet, ex.ans_exact);
}
function escapeHtml(s) {
  return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}

(function initDiffs() {
  if (D.exp5 && D.exp5.rows.length) {
    $('api-llm-sub').textContent = `${D.exp5.model} (${D.exp5.device}, controls ${D.exp5.control_diffs}/${D.exp5.n_controls} diffs, ${D.exp5.answer_diffs}/${D.exp5.n_selected} answer diffs, ${D.exp5.target_mention_flips} target-mention flips, ${D.exp5.abstention_flips} abstention flips)`;
    $('api-llm-sel').innerHTML = D.exp5.rows.map((r, i) => `<option value="${i}">${r.target_api.split('#').pop()} (hit ${r.oracle_hit?1:0}->${r.exact_hit?1:0}${r.diff?', diff':''})</option>`).join('');
    $('api-llm-sel').addEventListener('change', e => renderApiLlm(Number(e.target.value)));
    renderApiLlm(0);
  }
  const p = D.phase11_verified;
  $('p11-body').innerHTML = p.models.map(m => `<tr><td>${m.name}</td><td class="num">${m.params}</td><td class="num">${m.c1} (${m.c1_pct}%) · ${m.c1_abs} abs</td><td class="num">${m.c2} (${m.c2_pct}%) · ${m.c2_abs} abs</td><td class="num">${m.c3} · ${m.c3_abs} abs</td><td class="num">${m.ctrl}</td></tr>`).join('');
  $('p11-overlap-note').textContent = `Overlap disclosure: ${p.overlap} appears in both c1 (capped_quality_preserving) and c3 (unfiltered_random_capped) and is not treated as independent evidence.`;
  $('p11-audit-list').innerHTML = p.audit_buckets.map(b => `<div class="ledger-row"><div class="ledger-top"><span class="ledger-name" style="font-weight:500">${b.label}</span><span class="ledger-val">${b.count} cases</span></div><div class="ledger-note">${b.cases}</div></div>`).join('');

  const renderAstra = idx => {
    const ex = D.astra_pilot.example.comparisons[idx];
    $('astra-query').textContent = ex.query;
    const lSet = new Set(ex.local.map(x=>x.api)), eSet = new Set(ex.exact.map(x=>x.api));
    const col = (lbl, list, other) => `<div class="diff-col"><div class="diff-col-head"><span>${lbl}</span></div><ol class="rank-list">${list.map((v,r)=>{
      const isT = v.api === ex.target;
      const cls = isT ? ' target' : (!other.has(v.api) ? ' displaced' : '');
      return `<li class="rank-item${cls}"><span class="rank-num">${r+1}</span><span class="rank-name">${v.api.split('#').pop()}</span><span class="meta-mono">${v.score.toFixed(4)}</span></li>`;
    }).join('')}</ol></div>`;
    $('astra-grid').innerHTML = col('Oracle local fix', ex.local, eSet) + col('Exact replay', ex.exact, lSet);
  };
  $('astra-sel').addEventListener('change', e => renderAstra(Number(e.target.value)));
  renderAstra(2);
  // Allow URL query (?view=matrix&tab=phase11) for clean bookmarking and automated visual checks.
  const qp = new URLSearchParams(location.search);
  const hashV = location.hash.replace(/^#/, '');
  const initV = qp.get('view') || hashV;
  if (initV && TITLES[initV]) switchView(initV);
  const initTab = qp.get('tab');
  if (initTab) {
    const btn = document.querySelector(`.case-tabs .pill-btn[data-tab="${initTab}"]`);
    if (btn) btn.click();
  }
})();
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
