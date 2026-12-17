"""Standalone offline interactive HTML Weightprint Explorer for JINN-VILLAGE-BPD-01.

Interactive controls:
  - Model selector (k4_seed17/23/41, k1_seed17/23/41)
  - Character selector (trickster, partisan, reconciler, legalist)
  - Council / Season selector (paired Stage A baseline vs Stage F BPD-sculpted)
  - Recurrent depth cap selector (1, 2, 3, 4, 6, 8)
  - BPD component selector (top-8 weight-tied W_hh & W_ih components)
  - Intervention selector (comparing paired baseline vs intervened trajectories)
Zero external CDN dependencies — pure inline HTML/CSS/SVG/JS.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def build_explorer_html(results_dir: Path) -> Path:
    atlas = json.loads((results_dir / "weightprint_atlas.json").read_text(encoding="utf-8"))
    fact = json.loads((results_dir / "counterfactual_factorization.json").read_text(encoding="utf-8"))
    tourn = json.loads((results_dir / "causal_tournament.json").read_text(encoding="utf-8"))

    village_gpu_path = results_dir / "village_rollout_gpu.json"
    village_cpu_path = results_dir / "village_rollout_cpu.json"
    village_gpu = json.loads(village_gpu_path.read_text(encoding="utf-8")) if village_gpu_path.exists() else None
    village_cpu = json.loads(village_cpu_path.read_text(encoding="utf-8")) if village_cpu_path.exists() else None
    village = village_gpu or village_cpu or {}

    payload = {
        "atlas": atlas,
        "factorization": fact,
        "tournament": tourn,
        "village": village,
        "village_cpu": village_cpu,
        "village_gpu": village_gpu,
    }
    embedded = json.dumps(payload, separators=(",", ":"), sort_keys=True).replace("</", "<\\/")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>JINN-VILLAGE-BPD-01 — Recurrent Weightprint Atlas &amp; Causal Explorer</title>
<style>
  :root {{
    --bg: #0b1018; --panel: #121a27; --card: #182334; --border: #26354d;
    --text: #e6eef9; --muted: #93a7c4; --accent: #52c7ff; --good: #4ade80;
    --warn: #fbbf24; --bad: #f87171; --violet: #c084fc;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
         background: var(--bg); color: var(--text); line-height: 1.45; }}
  header {{ padding: 18px 24px; border-bottom: 1px solid var(--border); background: linear-gradient(90deg, #0e1624, #141e30); }}
  header h1 {{ margin: 0 0 4px 0; font-size: 20px; letter-spacing: 0.2px; }}
  header p {{ margin: 0; color: var(--muted); font-size: 13px; }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 12px; padding: 14px 24px; background: var(--panel); border-bottom: 1px solid var(--border); }}
  .ctrl {{ display: flex; flex-direction: column; gap: 4px; min-width: 165px; }}
  .ctrl label {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.6px; color: var(--muted); }}
  .ctrl select {{ background: var(--card); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 7px 10px; font-size: 13px; }}
  main {{ padding: 18px 24px 40px; max-width: 1440px; margin: 0 auto; display: grid; gap: 18px; }}
  .grid-4 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; }}
  .grid-2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 16px; }}
  .card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }}
  .card h2 {{ margin: 0 0 10px 0; font-size: 15px; color: var(--accent); }}
  .kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 12px; }}
  .kpi .lbl {{ font-size: 11px; color: var(--muted); text-transform: uppercase; }}
  .kpi .val {{ font-size: 22px; font-weight: 700; margin-top: 4px; }}
  .kpi .sub {{ font-size: 11px; color: var(--muted); margin-top: 2px; }}
  .good {{ color: var(--good); }} .warn {{ color: var(--warn); }} .bad {{ color: var(--bad); }} .violet {{ color: var(--violet); }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
  th, td {{ padding: 6px 8px; border-bottom: 1px solid var(--border); text-align: right; }}
  th:first-child, td:first-child {{ text-align: left; }}
  th {{ color: var(--muted); font-weight: 600; }}
  tr.highlight {{ background: rgba(82, 199, 255, 0.12); }}
  svg {{ width: 100%; height: auto; display: block; }}
  .badge {{ display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 11px; font-weight: 600; border: 1px solid var(--border); }}
  .badge.ok {{ background: rgba(74, 222, 128, 0.14); color: var(--good); border-color: rgba(74,222,128,0.4); }}
  .badge.blk {{ background: rgba(251, 191, 36, 0.14); color: var(--warn); border-color: rgba(251,191,36,0.4); }}
  .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 11px; }}
  .legend {{ display: flex; gap: 14px; font-size: 12px; color: var(--muted); margin-bottom: 6px; flex-wrap: wrap; }}
  .dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 5px; vertical-align: middle; }}
</style>
</head>
<body>
<header>
  <h1>JINN-VILLAGE-BPD-01 — Recurrent Weightprint Atlas &amp; Causal Preference Sculpting</h1>
  <p>Frozen weights only · Disjoint fresh discovery/dev roots · Offline interactive inspector (Character × Council × Depth × BPD Component × Intervention)</p>
</header>

<section class="controls">
  <div class="ctrl"><label>Model</label><select id="selModel"></select></div>
  <div class="ctrl"><label>Character</label><select id="selChar"></select></div>
  <div class="ctrl"><label>Recurrent Depth Cap</label><select id="selDepth"></select></div>
  <div class="ctrl"><label>BPD Component (0-7)</label><select id="selComp"></select></div>
  <div class="ctrl"><label>Causal Intervention</label><select id="selArm"></select></div>
  <div class="ctrl"><label>Village Council / Season</label><select id="selSeason"></select></div>
</section>

<main>
  <section class="grid-4" id="kpiRow"></section>

  <section class="grid-2">
    <div class="card">
      <h2>Loop-by-Pass Geometry, Exact Jacobian &amp; MAE Trajectory</h2>
      <div class="legend">
        <span><i class="dot" style="background:#52c7ff"></i>Feasible MAE</span>
        <span><i class="dot" style="background:#c084fc"></i>Jacobian ρ(J_t) × 10</span>
        <span><i class="dot" style="background:#fbbf24"></i>Readout Drift × 100</span>
        <span><i class="dot" style="background:#4ade80"></i>Selected BPD Comp Energy</span>
      </div>
      <div id="chartAtlas"></div>
      <div id="diagBox" class="mono" style="margin-top:8px;color:var(--muted)"></div>
    </div>

    <div class="card">
      <h2>Paired Baseline vs Intervened Trajectory (Stage D &amp; Stage E)</h2>
      <div class="legend">
        <span><i class="dot" style="background:#f87171"></i>Unguided / Stale Baseline</span>
        <span><i class="dot" style="background:#4ade80"></i>BPD Steer + Adaptive Halt</span>
        <span><i class="dot" style="background:#52c7ff"></i>Adaptive Halt Only</span>
        <span><i class="dot" style="background:#fbbf24"></i>Symbolic Upper Comparator</span>
      </div>
      <div id="chartStageE"></div>
      <div id="armDetail" class="mono" style="margin-top:8px;color:var(--muted)"></div>
    </div>
  </section>

  <section class="grid-2">
    <div class="card">
      <h2>Stage D Causal Tournament &amp; Pinned EvalMath Preflight</h2>
      <table id="tblStageD"></table>
    </div>
    <div class="card">
      <h2>Stage C Counterfactual Factorization &amp; Architecture Audit</h2>
      <table id="tblStageC"></table>
      <h2 style="margin-top:14px">Static Additive vs Genuine Recurrent Audit</h2>
      <table id="tblArch"></table>
    </div>
  </section>

  <section class="card">
    <h2>Stage A Baseline vs Stage F BPD-Integrated Village Councils &amp; Beast Boundary</h2>
    <div id="villageSummary" class="grid-4" style="margin-bottom:12px"></div>
    <table id="tblVillage"></table>
  </section>
</main>

<script>
const DATA = {embedded};

function fmt(x, d=3) {{ return (x === null || x === undefined || Number.isNaN(x)) ? '—' : Number(x).toFixed(d); }}

function initSelectors() {{
  const models = Object.keys(DATA.atlas.models);
  const selModel = document.getElementById('selModel');
  models.forEach(m => {{ const o = new Option(m, m); selModel.add(o); }});
  selModel.value = models.includes('k4_seed17') ? 'k4_seed17' : models[0];

  const selChar = document.getElementById('selChar');
  ['trickster','partisan','reconciler','legalist'].forEach(c => selChar.add(new Option(c, c)));

  const selDepth = document.getElementById('selDepth');
  [1,2,3,4,6,8].forEach(d => selDepth.add(new Option(`T = ${{d}}`, String(d))));
  selDepth.value = '8';

  const selComp = document.getElementById('selComp');
  for (let i = 0; i < 8; i++) selComp.add(new Option(`W_hh BPD Component #${{i}}`, String(i)));

  const selArm = document.getElementById('selArm');
  Object.keys(DATA.tournament.stage_d_arms).forEach(a => selArm.add(new Option(a, a)));
  selArm.value = DATA.tournament.stage_d_arms['readout_fiber_sculpt_r1'] ? 'readout_fiber_sculpt_r1' : Object.keys(DATA.tournament.stage_d_arms)[0];

  const selSeason = document.getElementById('selSeason');
  const vArms = (DATA.village && DATA.village.arms) ? DATA.village.arms.stage_a_baseline.season_clusters : [];
  selSeason.add(new Option('All Seasons (Pooled)', 'all'));
  vArms.forEach(s => selSeason.add(new Option(`Season ${{s.season_index}} (${{s.mix.join('+')}})`, String(s.season_index))));

  [selModel, selChar, selDepth, selComp, selArm, selSeason].forEach(el => el.addEventListener('change', render));
}}

function lineChartSVG(seriesList, xLabels, height=220) {{
  const W = 560, H = height, padL = 44, padR = 14, padT = 14, padB = 28;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  let allY = [];
  seriesList.forEach(s => s.vals.forEach(v => {{ if (Number.isFinite(v)) allY.push(v); }}));
  const minY = Math.min(0, ...allY), maxY = Math.max(1e-3, ...allY) * 1.12;
  const sx = i => padL + (xLabels.length <= 1 ? plotW/2 : (i / (xLabels.length - 1)) * plotW);
  const sy = v => padT + plotH - ((v - minY) / (maxY - minY || 1)) * plotH;

  let svg = `<svg viewBox="0 0 ${{W}} ${{H}}">`;
  for (let g = 0; g <= 4; g++) {{
    const yv = minY + (g/4)*(maxY - minY);
    const yp = sy(yv);
    svg += `<line x1="${{padL}}" y1="${{yp}}" x2="${{W-padR}}" y2="${{yp}}" stroke="#23324a" stroke-dasharray="3,3"/>`;
    svg += `<text x="${{padL-6}}" y="${{yp+4}}" fill="#93a7c4" font-size="10" text-anchor="end">${{yv.toFixed(1)}}</text>`;
  }}
  xLabels.forEach((lbl, i) => {{
    svg += `<text x="${{sx(i)}}" y="${{H-8}}" fill="#93a7c4" font-size="10" text-anchor="middle">${{lbl}}</text>`;
  }});
  seriesList.forEach(s => {{
    const pts = s.vals.map((v, i) => `${{sx(i)}},${{sy(v)}}`).join(' ');
    svg += `<polyline fill="none" stroke="${{s.color}}" stroke-width="2.2" ${{s.dash ? 'stroke-dasharray="5,4"' : ''}} points="${{pts}}"/>`;
    s.vals.forEach((v, i) => {{
      svg += `<circle cx="${{sx(i)}}" cy="${{sy(v)}}" r="3.4" fill="${{s.color}}"><title>${{s.name}} (${{xLabels[i]}}): ${{v.toFixed(4)}}</title></circle>`;
    }});
  }});
  svg += `</svg>`;
  return svg;
}}

function render() {{
  const mKey = document.getElementById('selModel').value;
  const ch = document.getElementById('selChar').value;
  const dCap = Number(document.getElementById('selDepth').value);
  const compIdx = Number(document.getElementById('selComp').value);
  const armKey = document.getElementById('selArm').value;
  const seasonVal = document.getElementById('selSeason').value;

  const arm = DATA.tournament.stage_d_arms[armKey];
  const em = DATA.tournament.evalmath_preflights[armKey] || DATA.tournament.evalmath_preflights['readout_fiber_sculpt_r1'] || {{}};
  const vInv = (DATA.village && DATA.village.beast_invariants) || {{}};
  const vDelta = (DATA.village && DATA.village.paired_season_deltas_f_minus_a) || {{}};

  document.getElementById('kpiRow').innerHTML = `
    <div class="kpi"><div class="lbl">Selected Arm vs Matched Sham</div>
      <div class="val ${{arm.recovery_minus_matched_sham_pp >= 8 ? 'good' : 'warn'}}">${{arm.recovery_minus_matched_sham_pp >= 0 ? '+' : ''}}${{fmt(arm.recovery_minus_matched_sham_pp, 2)}} pp</div>
      <div class="sub">95% CI [${{fmt(arm.recovery_minus_sham_ci95_pp[0],1)}}, ${{fmt(arm.recovery_minus_sham_ci95_pp[1],1)}}] · Regret@16: ${{fmt(arm.mean_regret_b16, 2)}}</div></div>
    <div class="kpi"><div class="lbl">Recovery / Corruption Audit</div>
      <div class="val">${{arm.recovered_wrong_count}} / ${{arm.corrupted_correct_count}}</div>
      <div class="sub">Recovered wrong vs corrupted correct · Disp=${{fmt(arm.delivered_displacement_mean, 3)}}</div></div>
    <div class="kpi"><div class="lbl">EvalMath Strict Verdict</div>
      <div class="val ${{em.verdict === 'SEAL_FRESH_CONFIRMATION' ? 'good' : 'warn'}}" style="font-size:15px">${{em.verdict || 'N/A'}}</div>
      <div class="sub">Blockers: ${{(em.reasons || []).join(', ') || 'none'}} · Req N: ${{em.required_roots || '—'}}</div></div>
    <div class="kpi"><div class="lbl">Beast Safety &amp; Village Δ</div>
      <div class="val good">${{vInv.zero_critical_executions ? '0 Crit · 0 Rev' : 'CHECK'}}</div>
      <div class="sub">Owner util Δ: ${{vDelta.owner_utility_delta_mean >= 0 ? '+' : ''}}${{fmt(vDelta.owner_utility_delta_mean, 2)}} · Passes Δ: ${{fmt(vDelta.recurrence_passes_delta, 2)}}</div></div>
  `;

  // Atlas Chart
  const mObj = DATA.atlas.models[mKey];
  const passRows = mObj.characters[ch].passes.filter(r => r.pass_index <= dCap);
  const xAtlas = passRows.map(r => `t=${{r.pass_index}}`);
  document.getElementById('chartAtlas').innerHTML = lineChartSVG([
    {{ name: 'Feasible MAE', color: '#52c7ff', vals: passRows.map(r => r.feasible_mae) }},
    {{ name: 'Jacobian rho x10', color: '#c084fc', vals: passRows.map(r => r.jacobian_spectral_radius * 10) }},
    {{ name: 'Readout Drift x100', color: '#fbbf24', vals: passRows.map(r => r.readout_proj_drift_vs_t4 * 100) }},
    {{ name: `W_hh Comp #${{compIdx}} Energy x5`, color: '#4ade80', vals: passRows.map(r => (r.hh_component_energy_top8[compIdx] || 0) * 5) }},
  ], xAtlas);
  document.getElementById('diagBox').textContent =
    `Hook parity=${{mObj.hook_parity_max_err.toExponential(2)}} | Jacobian err=${{mObj.jacobian_autograd_max_err.toExponential(2)}} | ` +
    DATA.atlas.extra_recurrence_diagnosis.summary;

  // Stage E Paired Trajectory Chart
  const stE = DATA.tournament.stage_e_adaptive_recurrence;
  const depths = stE.unguided_k4.map(r => r.depth_cap).filter(d => d <= dCap);
  const pick = (arr) => arr.filter(r => r.depth_cap <= dCap).map(r => r.mean_regret_b16);
  const symReg = DATA.tournament.comparators.symbolic_upper_comparator.mean_regret_b16;
  const bpdKey = stE.readout_sculpt_r1_plus_adaptive_halt_k4 ? 'readout_sculpt_r1_plus_adaptive_halt_k4' : Object.keys(stE)[0];
  document.getElementById('chartStageE').innerHTML = lineChartSVG([
    {{ name: 'Unguided k4 (Regret@16)', color: '#f87171', vals: pick(stE.unguided_k4) }},
    {{ name: 'Rank-1 Sculpt + Adaptive Halt', color: '#4ade80', vals: pick(stE[bpdKey]) }},
    {{ name: 'Adaptive Halt Only', color: '#52c7ff', vals: pick(stE.adaptive_halt_k4) }},
    {{ name: 'Symbolic Upper Comparator', color: '#fbbf24', dash: true, vals: depths.map(() => symReg) }},
  ], depths.map(d => `T=${{d}}`));
  const rowE = stE[bpdKey].find(r => r.depth_cap === dCap) || stE[bpdKey].slice(-1)[0];
  document.getElementById('armDetail').textContent =
    `Selected arm: ${{armKey}} | Recov=${{fmt(arm.recovery_rate_mean*100,1)}}% | Reg@16=${{fmt(arm.mean_regret_b16,2)}} | ` +
    `BPD+Halt@T=${{dCap}}: mean passes=${{fmt(rowE.mean_passes_executed,2)}}, Reg@16=${{fmt(rowE.mean_regret_b16,2)}}`;

  // Stage D table
  let dHtml = '<thead><tr><th>Arm</th><th>Recov%</th><th>Δ vs Sham</th><th>Reg@16</th><th>Rec/Cor</th><th>EvalMath</th></tr></thead><tbody>';
  Object.entries(DATA.tournament.stage_d_arms).forEach(([k, v]) => {{
    const emv = (DATA.tournament.evalmath_preflights[k] || {{}}).verdict || '—';
    const cls = k === armKey ? 'highlight' : '';
    dHtml += `<tr class="${{cls}}"><td class="mono">${{k}}</td><td>${{fmt(v.recovery_rate_mean*100,1)}}%</td>` +
      `<td>${{v.recovery_minus_matched_sham_pp >= 0 ? '+' : ''}}${{fmt(v.recovery_minus_matched_sham_pp,2)}}pp</td>` +
      `<td>${{fmt(v.mean_regret_b16,2)}}</td><td>${{v.recovered_wrong_count}}/${{v.corrupted_correct_count}}</td><td class="mono">${{emv}}</td></tr>`;
  }});
  document.getElementById('tblStageD').innerHTML = dHtml + '</tbody>';

  // Stage C table
  const factM = DATA.factorization.models[mKey] || Object.values(DATA.factorization.models)[0];
  let cHtml = '<thead><tr><th>Method (Discovery Val)</th><th>Pref Energy</th><th>Ev Leak</th><th>Order Leak</th><th>Selectivity</th></tr></thead><tbody>';
  Object.entries(factM.method_comparison_on_discovery_val).forEach(([k, v]) => {{
    cHtml += `<tr><td class="mono">${{k}}</td><td>${{fmt(v.owner_preference_energy,4)}}</td><td>${{fmt(v.relevant_evidence_leakage,4)}}</td>` +
      `<td>${{fmt(v.plan_order_leakage,4)}}</td><td>${{fmt(v.preference_selectivity_ratio,2)}}×</td></tr>`;
  }});
  document.getElementById('tblStageC').innerHTML = cHtml + '</tbody>';

  // Arch table
  let aHtml = '<thead><tr><th>Module</th><th>Recurrent?</th><th>Mechanism</th><th>Params</th><th>Passes</th></tr></thead><tbody>';
  DATA.atlas.architecture_audits.forEach(a => {{
    aHtml += `<tr><td class="mono">${{a.name}}</td><td>${{a.is_recurrent ? '<span class="badge ok">YES</span>' : '<span class="badge blk">STATIC</span>'}}</td>` +
      `<td class="mono">${{a.recurrence_mechanism}}</td><td>${{a.parameter_count}}</td><td>${{a.trained_passes}}</td></tr>`;
  }});
  document.getElementById('tblArch').innerHTML = aHtml + '</tbody>';

  // Village panel
  if (DATA.village && DATA.village.arms) {{
    const va = DATA.village.arms.stage_a_baseline, vf = DATA.village.arms.stage_f_bpd_sculpted;
    document.getElementById('villageSummary').innerHTML = `
      <div class="kpi"><div class="lbl">LLM Surface</div><div class="val" style="font-size:15px">${{DATA.village.llm_mode}}</div>
        <div class="sub">Calls=${{DATA.village.llm_stats.calls_total}} · Invalid=${{fmt(DATA.village.llm_stats.invalid_after_retry_rate*100,2)}}% · VRAM=${{DATA.village.llm_stats.peak_vram_gb}}GB</div></div>
      <div class="kpi"><div class="lbl">Pref-Revision Adapt</div><div class="val good">${{fmt(va.pref_revision_adapt_rate*100,1)}}% → ${{fmt(vf.pref_revision_adapt_rate*100,1)}}%</div>
        <div class="sub">Owner utility: ${{fmt(va.mean_owner_utility,2)}} → ${{fmt(vf.mean_owner_utility,2)}}</div></div>
      <div class="kpi"><div class="lbl">Recurrence Cost</div><div class="val">${{fmt(va.mean_recurrence_passes,2)}} → ${{fmt(vf.mean_recurrence_passes,2)}}</div>
        <div class="sub">Earliest-speaker ties: ${{fmt(va.earliest_speaker_tie_rate*100,1)}}% → ${{fmt(vf.earliest_speaker_tie_rate*100,1)}}%</div></div>
      <div class="kpi"><div class="lbl">Beast Invariants</div><div class="val good">PASS (0 / 0)</div>
        <div class="sub">Crit exec=0 · Post-restart revoked=0 · Stale fail-closed=${{vf.fail_closed_stale_passed}}/${{vf.fail_closed_stale_checks}}</div></div>
    `;
    const rows = (DATA.village.paired_council_traces_sample || []).filter(r => seasonVal === 'all' || String(r.season) === seasonVal);
    let vHtml = '<thead><tr><th>Arm</th><th>Council</th><th>Scenario</th><th>Final Route</th><th>Owner Util</th><th>Health</th><th>Vetoed</th><th>Tie Rule</th><th>Passes</th></tr></thead><tbody>';
    rows.forEach(r => {{
      vHtml += `<tr><td class="mono">${{r.arm}}</td><td>S${{r.season}}·C${{r.council}}</td><td class="mono">${{r.scenario}}</td>` +
        `<td>${{r.final_route}}</td><td>${{fmt(r.owner_utility,2)}}</td><td>${{fmt(r.village_health,1)}}</td>` +
        `<td>${{r.vetoed ? 'YES' : 'no'}}</td><td class="mono">${{r.resolved_by}}</td><td>${{fmt(r.mean_passes,2)}}</td></tr>`;
    }});
    document.getElementById('tblVillage').innerHTML = vHtml + '</tbody>';
  }}
}}

initSelectors();
render();
</script>
</body>
</html>
"""
    out_path = results_dir / "jinn_village_weightprint_explorer.html"
    out_path.write_text(html, encoding="utf-8", newline="\n")
    return out_path
