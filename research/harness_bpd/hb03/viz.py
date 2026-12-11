"""Interactive self-contained offline HTML visualization for the HB03 causal atlas & attractor analysis."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def render_hb03_html(
    *,
    hb03_a: dict[str, Any],
    hb03_b: dict[str, Any],
    hb03_c: dict[str, Any],
    hb03_d: dict[str, Any],
    out_path: Path,
) -> Path:
    """Render a zero-dependency interactive HTML atlas for HB03-A through HB03-D."""
    payload = {
        "hb03_a": hb03_a,
        "hb03_b": hb03_b,
        "hb03_c": hb03_c,
        "hb03_d": hb03_d,
    }
    data_json = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>HB03 — Preference Transport, Directional Attractors &amp; Village Atlas</title>
<style>
  :root {{
    --bg: #0b1020; --panel: #131b31; --panel2: #192340; --border: #2a375c;
    --text: #e6ecf8; --muted: #93a4c7; --accent: #56b6ff; --green: #3ddc97;
    --amber: #ffb84d; --red: #ff6b7a; --purple: #b48eff;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: var(--bg); color: var(--text); line-height: 1.45;
  }}
  header {{
    padding: 20px 28px; border-bottom: 1px solid var(--border);
    background: linear-gradient(135deg, #101830 0%, #171f3b 100%);
  }}
  header h1 {{ margin: 0 0 6px; font-size: 20px; letter-spacing: 0.2px; }}
  header p {{ margin: 0; color: var(--muted); font-size: 13px; }}
  .tabs {{
    display: flex; gap: 8px; padding: 12px 28px; background: var(--panel);
    border-bottom: 1px solid var(--border); flex-wrap: wrap;
  }}
  .tab {{
    background: transparent; color: var(--muted); border: 1px solid var(--border);
    border-radius: 6px; padding: 7px 14px; cursor: pointer; font-size: 13px; font-weight: 600;
  }}
  .tab.active {{ background: var(--accent); color: #08101e; border-color: var(--accent); }}
  main {{ padding: 20px 28px 40px; max-width: 1400px; margin: 0 auto; }}
  .section {{ display: none; }}
  .section.active {{ display: block; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 14px; margin-bottom: 18px; }}
  .grid2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 16px; margin-bottom: 18px; }}
  .card {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 16px;
  }}
  .card h3 {{ margin: 0 0 10px; font-size: 14px; color: var(--accent); text-transform: uppercase; letter-spacing: 0.5px; }}
  .kpi {{ font-size: 26px; font-weight: 700; margin: 4px 0; }}
  .sub {{ font-size: 12px; color: var(--muted); }}
  .controls {{ display: flex; gap: 12px; align-items: center; flex-wrap: wrap; margin-bottom: 14px; }}
  select {{
    background: var(--panel2); color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 6px 10px; font-size: 13px;
  }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
  th, td {{ padding: 7px 8px; border-bottom: 1px solid var(--border); text-align: right; }}
  th:first-child, td:first-child {{ text-align: left; }}
  th {{ color: var(--muted); font-weight: 600; background: var(--panel2); }}
  .pill {{
    display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 11px; font-weight: 600;
  }}
  .pill-oracle {{ background: rgba(180,142,255,0.18); color: var(--purple); }}
  .pill-deployed {{ background: rgba(61,220,151,0.18); color: var(--green); }}
  .pill-seal {{ background: rgba(255,184,77,0.18); color: var(--amber); }}
  .pill-warn {{ background: rgba(255,107,122,0.18); color: var(--red); }}
  svg {{ width: 100%; height: auto; display: block; }}
</style>
</head>
<body>
<header>
  <h1>HB03 — Preference Transport, Directional Attractor Geometry &amp; Persistent Village Atlas</h1>
  <p>Frozen HB02 Checkpoints Only (||&Delta;W||&#8322; = 0.0) &bull; CPU-First &bull; Fresh Disjoint HB03 Dev/Season Worlds &bull; Confirmation Cohort Strictly Sealed</p>
</header>
<div class="tabs">
  <button class="tab active" onclick="showTab('tab-b', this)">HB03-B: Preference Transport</button>
  <button class="tab" onclick="showTab('tab-c', this)">HB03-C: Directional Attractors &amp; Stopping</button>
  <button class="tab" onclick="showTab('tab-d', this)">HB03-D: Persistent Village Councils</button>
  <button class="tab" onclick="showTab('tab-a', this)">HB03-A: Sealed Confirmation Lock</button>
</div>
<main>
  <section id="tab-b" class="section active">
    <div class="controls">
      <label>Experiment:
        <select id="expSelect" onchange="renderB()">
          <option value="exp1">exp1 — Restore Updated Owner Pref (minimal reset/compacted)</option>
          <option value="exp3">exp3 — Recover Revocation Awareness (reset/revoked)</option>
          <option value="exp5">exp5 — Counterfactual Twin Pref Swap (jinn intact)</option>
        </select>
      </label>
      <label>Endpoint:
        <select id="endSelect" onchange="renderB()">
          <option value="discrete_endpoint">Discrete Accuracy (paired vs orth sham)</option>
          <option value="continuous_margin_endpoint">Continuous Margin Score tanh(m / s0)</option>
        </select>
      </label>
    </div>
    <div class="grid" id="b-kpis"></div>
    <div class="grid2">
      <div class="card"><h3>Rank &times; Basis Family Comparison (Oracle vs Deployed)</h3><div id="b-rank-chart"></div></div>
      <div class="card"><h3>Pass-by-Pass Rank-4 Transport &amp; State-Dependent Gain</h3><div id="b-pass-chart"></div></div>
    </div>
    <div class="card" style="margin-bottom:16px"><h3>Detailed Transport &amp; EvalMath Preflight Table (K=8 Matched Shams/World)</h3><div id="b-table"></div></div>
    <div class="grid2">
      <div class="card"><h3>Cross-Seed Procrustes Alignment (exp1)</h3><div id="b-cross-seed"></div></div>
      <div class="card"><h3>Cross-Owner (HB02) &amp; Cross-Character (Dual-LDT-06) Transfer</h3><div id="b-cross-char"></div></div>
    </div>
  </section>

  <section id="tab-c" class="section">
    <div class="grid" id="c-kpis"></div>
    <div class="grid2">
      <div class="card"><h3>Linear Radius Growth vs Angular Stabilization</h3><div id="c-rad-chart"></div></div>
      <div class="card"><h3>Unnormalized J_t vs Normalized Directional J_t^norm Contraction</h3><div id="c-jac-chart"></div></div>
    </div>
    <div class="grid2">
      <div class="card"><h3>Direct Pass-2 Forward Transport (p2 &rarr; p4 / p6 / p8)</h3><div id="c-p2-table"></div></div>
      <div class="card"><h3>Adaptive Stopping (Passes 2&ndash;5) vs Fixed 8-Pass Latency &amp; Utility</h3><div id="c-stop-table"></div></div>
    </div>
    <div class="card"><h3>Full Per-Pass Directional Attractor &amp; Jacobian Telemetry</h3><div id="c-full-table"></div></div>
  </section>

  <section id="tab-d" class="section">
    <div class="grid" id="d-kpis"></div>
    <div class="grid2">
      <div class="card"><h3>Council Arms Comparison (8 Seasons, 48 Linked Councils)</h3><div id="d-arm-table"></div></div>
      <div class="card"><h3>Resident Persona Preservation (Cosine vs Baseline)</h3><div id="d-persona-table"></div></div>
    </div>
    <div class="card"><h3>Season-Clustered Paired Comparisons</h3><div id="d-paired-table"></div></div>
  </section>

  <section id="tab-a" class="section">
    <div class="grid" id="a-kpis"></div>
    <div class="card"><h3>HB03-A Frozen exp1b Prospective Confirmation Lock</h3><div id="a-details"></div></div>
  </section>
</main>
<script>
const DATA = {data_json};

function showTab(id, btn) {{
  document.querySelectorAll('.section').forEach(s => s.classList.remove('active'));
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  document.getElementById(id).classList.add('active');
  btn.classList.add('active');
}}

function fmt(x, d=4) {{ return (x === null || x === undefined) ? '—' : Number(x).toFixed(d); }}
function pct(x) {{ return (x === null || x === undefined) ? '—' : (Number(x)*100).toFixed(2) + '%'; }}

function svgLineChart(series, xLabels, yMin, yMax, height=220) {{
  const W = 540, H = height, padL = 48, padR = 16, padT = 18, padB = 34;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const n = xLabels.length;
  const sx = i => padL + (n <= 1 ? plotW/2 : (i / (n - 1)) * plotW);
  const sy = v => padT + plotH - ((v - yMin) / Math.max(yMax - yMin, 1e-6)) * plotH;
  let out = `<svg viewBox="0 0 ${{W}} ${{H}}">`;
  for (let g = 0; g <= 4; g++) {{
    const yv = yMin + (g / 4) * (yMax - yMin);
    const yp = sy(yv);
    out += `<line x1="${{padL}}" y1="${{yp}}" x2="${{W-padR}}" y2="${{yp}}" stroke="#253257" stroke-width="1"/>`;
    out += `<text x="${{padL-6}}" y="${{yp+4}}" fill="#93a4c7" font-size="10" text-anchor="end">${{yv.toFixed(2)}}</text>`;
  }}
  xLabels.forEach((lbl, i) => {{
    out += `<text x="${{sx(i)}}" y="${{H-10}}" fill="#93a4c7" font-size="10" text-anchor="middle">${{lbl}}</text>`;
  }});
  series.forEach((s, si) => {{
    const pts = s.values.map((v, i) => `${{sx(i).toFixed(1)}},${{sy(v).toFixed(1)}}`).join(' ');
    out += `<polyline fill="none" stroke="${{s.color}}" stroke-width="2.4" points="${{pts}}"/>`;
    s.values.forEach((v, i) => {{
      out += `<circle cx="${{sx(i).toFixed(1)}}" cy="${{sy(v).toFixed(1)}}" r="3.4" fill="${{s.color}}"/>`;
    }});
    out += `<rect x="${{padL + si*125}}" y="3" width="10" height="6" fill="${{s.color}}"/>`;
    out += `<text x="${{padL + si*125 + 14}}" y="10" fill="#e6ecf8" font-size="10">${{s.name}}</text>`;
  }});
  out += `</svg>`;
  return out;
}}

function renderB() {{
  const expKey = document.getElementById('expSelect').value;
  const endKey = document.getElementById('endSelect').value;
  const exp = DATA.hb03_b.experiments[expKey];
  const arms = exp.arms;
  const full = arms['oracle_full_donor'];
  const depBpd4 = arms['deployed_store_bpd_rank4'];
  const depAna = arms['deployed_analytic_store_rank1'];
  const s0 = exp.train_calibrated_margin_s0_mean;

  document.getElementById('b-kpis').innerHTML = `
    <div class="card"><h3>Oracle Full Donor (d=256)</h3><div class="kpi">${{fmt(full[endKey].mean_paired_effect, 4)}}</div>
      <div class="sub">acc=${{pct(full.target_acc)}} vs sham=${{pct(full.orth_sham_acc)}} &bull; EvalMath: ${{full[endKey].evalmath_preflight.verdict || '—'}}</div></div>
    <div class="card"><h3>Deployed Store BPD Rank-4</h3><div class="kpi" style="color:var(--green)">${{fmt(depBpd4[endKey].mean_paired_effect, 4)}}</div>
      <div class="sub">acc=${{pct(depBpd4.target_acc)}} vs sham=${{pct(depBpd4.orth_sham_acc)}} &bull; aux &Delta;=${{pct(depBpd4.aux_delta_acc)}}</div></div>
    <div class="card"><h3>Deployed Analytic Rank-1</h3><div class="kpi" style="color:var(--accent)">${{fmt(depAna[endKey].mean_paired_effect, 4)}}</div>
      <div class="sub">acc=${{pct(depAna.target_acc)}} &bull; direct store=${{pct(exp.analytic_authoritative_store_direct_acc)}}</div></div>
    <div class="card"><h3>Margin Calibration (Train Only)</h3><div class="kpi">s&#8320; = ${{fmt(s0, 3)}}</div>
      <div class="sub">K=${{DATA.hb03_b.n_sham_replicates_per_world}} shams/world &bull; n=${{DATA.hb03_b.n_dev_worlds_eval}} fresh HB03 dev worlds</div></div>
  `;

  const ranks = [1, 2, 4, 8];
  const fams = [
    {{key: 'oracle_bpd', name: 'BPD (oracle)', color: '#56b6ff'}},
    {{key: 'oracle_svd', name: 'SVD (oracle)', color: '#3ddc97'}},
    {{key: 'oracle_supervised_linear', name: 'SupLin (oracle)', color: '#ffb84d'}},
    {{key: 'deployed_store_bpd', name: 'BPD (deployed)', color: '#b48eff'}},
  ];
  const series = fams.map(f => ({{
    name: f.name, color: f.color,
    values: ranks.map(r => arms[`${{f.key}}_rank${{r}}`][endKey].mean_paired_effect)
  }}));
  const allVals = series.flatMap(s => s.values);
  document.getElementById('b-rank-chart').innerHTML = svgLineChart(
    series, ranks.map(r => 'r=' + r), Math.min(0, ...allVals) - 0.05, Math.max(0.5, ...allVals) + 0.05
  );

  const ps = exp.pass_sweep_rank4_svd;
  const pSeries = [
    {{name: 'Target acc', color: '#3ddc97', values: ps.map(r => r.target_acc)}},
    {{name: 'State-dep acc', color: '#56b6ff', values: ps.map(r => r.state_dependent_acc)}},
    {{name: 'Orth sham', color: '#ff6b7a', values: ps.map(r => r.orth_sham_acc)}},
  ];
  document.getElementById('b-pass-chart').innerHTML = svgLineChart(pSeries, ps.map(r => 'p' + r.pass_idx), 0, 1.02);

  let rows = '';
  Object.keys(arms).sort().forEach(k => {{
    const a = arms[k];
    const em = a[endKey].evalmath_preflight || {{}};
    const pill = a.provenance.startsWith('oracle') ? '<span class="pill pill-oracle">oracle</span>' : '<span class="pill pill-deployed">deployed</span>';
    rows += `<tr>
      <td>${{k}} ${{pill}}</td><td>${{pct(a.clean_acc)}}</td><td>${{pct(a.target_acc)}}</td><td>${{pct(a.orth_sham_acc)}}</td>
      <td>${{fmt(a[endKey].mean_paired_effect, 4)}}</td><td>${{fmt(a[endKey].worst_sham_abs, 4)}}</td>
      <td>${{pct(a.aux_delta_acc)}}</td><td>${{em.verdict || '—'}}</td><td>${{em.approx_worlds_for_80pct_power ?? '—'}}</td>
    </tr>`;
  }});
  document.getElementById('b-table').innerHTML = `<table><thead><tr>
    <th>Arm</th><th>Clean</th><th>Target</th><th>Orth Sham</th><th>Paired Effect</th><th>Worst Sham</th><th>Aux &Delta;</th><th>EvalMath</th><th>Req n</th>
  </tr></thead><tbody>${{rows}}</tbody></table>`;

  const cs = DATA.hb03_b.cross_seed_procrustes_exp1;
  let csRows = cs.pairs.map(p => `<tr><td>${{p.src_model}} &rarr; ${{p.dst_model}}</td><td>${{fmt(p.train_procrustes_r2, 3)}}</td><td>${{pct(p.procrustes_rank_r_pref_acc)}}</td><td>${{pct(p.unaligned_rank_r_pref_acc)}}</td><td>${{pct(p.matched_orth_sham_pref_acc)}}</td><td>${{pct(p.procrustes_rank_r_aux_acc)}}</td></tr>`).join('');
  document.getElementById('b-cross-seed').innerHTML = `<p class="sub">Mean train Procrustes R&sup2;=${{fmt(cs.mean_procrustes_r2,3)}} &bull; Aligned-Unaligned=${{pct(cs.mean_aligned_minus_unaligned)}} &bull; Aligned-Sham=${{pct(cs.mean_aligned_minus_sham)}}</p>
    <table><thead><tr><th>Seed Pair</th><th>Train R&sup2;</th><th>Aligned r=4</th><th>Unaligned r=4</th><th>Orth Sham</th><th>Aux Acc</th></tr></thead><tbody>${{csRows}}</tbody></table>`;

  const co = DATA.hb03_b.cross_owner_hb02_exp1;
  const cc = DATA.hb03_b.cross_character_dual_ldt06;
  document.getElementById('b-cross-char').innerHTML = `
    <p class="sub"><b>HB02 Cross-Owner (owner_0 &harr; owner_1, r=4):</b> Oracle-Sham = ${{pct(co.mean_oracle_minus_sham)}} &bull; Deployed-Sham = ${{pct(co.mean_deployed_minus_sham)}}</p>
    <p class="sub"><b>Dual-LDT-06 Cross-Character (4 characters, 12 directed pairs, r=4):</b> ${{cc.available ? `Fractional recovery = ${{pct(cc.mean_cross_char_recovery)}} vs Sham = ${{pct(cc.mean_cross_char_sham_recovery)}} (Net +${{pct(cc.mean_cross_char_target_minus_sham)}} across ${{cc.n_seeds}} frozen seeds)` : cc.reason}}</p>
  `;
}}

function renderC() {{
  const c = DATA.hb03_c;
  const ps = c.pass_geometry_and_jacobians;
  const lf = c.radius_linear_fit;
  const bestStop = c.adaptive_stopping_benchmark.policies.find(p => p.policy === 'adaptive_balanced_2_to_5') || c.adaptive_stopping_benchmark.policies[0];
  document.getElementById('c-kpis').innerHTML = `
    <div class="card"><h3>Linear Radius Fit (p1&rarr;p8)</h3><div class="kpi">R&sup2; = ${{fmt(lf.r_squared, 5)}}</div>
      <div class="sub">slope = +${{fmt(lf.slope_per_pass, 1)}}/pass (${{fmt(lf.pass1_radius,1)}} &rarr; ${{fmt(lf.pass8_radius,1)}})</div></div>
    <div class="card"><h3>Pass-8 Angular Step</h3><div class="kpi" style="color:var(--green)">${{fmt(ps[ps.length-1].angular_step_deg, 2)}}&deg;</div>
      <div class="sub">cos(h_8, h_7) = ${{fmt(ps[ps.length-1].cosine_prev, 4)}}</div></div>
    <div class="card"><h3>Normalized J_t^norm Contraction</h3><div class="kpi" style="color:var(--accent)">${{fmt(ps[ps.length-1].jacobian_norm_rms_gain, 3)}}</div>
      <div class="sub">Unnorm RMS = ${{fmt(ps[ps.length-1].jacobian_unnorm_rms_gain, 3)}} &bull; r_7/r_8 = ${{fmt(ps[ps.length-1].radius_ratio_prev_over_curr, 3)}}</div></div>
    <div class="card"><h3>Adaptive Stopping (2&ndash;5)</h3><div class="kpi" style="color:var(--amber)">-${{bestStop.latency_savings_pct}}% ms</div>
      <div class="sub">mean=${{bestStop.mean_passes}} passes (-${{bestStop.pass_savings_pct}}%) &bull; T=8 pref agree=${{pct(bestStop.agree_t8_pref)}}</div></div>
  `;

  document.getElementById('c-rad-chart').innerHTML = svgLineChart([
    {{name: 'Radius / 100', color: '#56b6ff', values: ps.map(p => p.radius_l2 / 100)}},
    {{name: 'Angular step (deg/10)', color: '#ffb84d', values: ps.map(p => p.angular_step_deg / 10)}},
    {{name: 'Radial fraction x10', color: '#3ddc97', values: ps.map(p => p.radial_fraction * 10)}},
  ], ps.map(p => 'p'+p.pass_idx), 0, Math.max(12, ...ps.map(p => p.radius_l2/100)) + 1);

  document.getElementById('c-jac-chart').innerHTML = svgLineChart([
    {{name: 'Unnorm J_t RMS', color: '#ff6b7a', values: ps.map(p => p.jacobian_unnorm_rms_gain)}},
    {{name: 'Norm J_t^norm RMS', color: '#3ddc97', values: ps.map(p => p.jacobian_norm_rms_gain)}},
    {{name: 'r_{{t-1}}/r_t ratio', color: '#b48eff', values: ps.map(p => p.radius_ratio_prev_over_curr)}},
  ], ps.map(p => 'p'+p.pass_idx), 0, Math.max(1.5, ...ps.map(p => p.jacobian_unnorm_rms_gain)) + 0.2);

  const p2 = c.pass2_forward_transport;
  let p2Rows = Object.values(p2.transports).map(t => `<tr>
    <td>p2 &rarr; p${{t.target_pass}} (&times;${{t.radius_ratio_k_over_2}})</td>
    <td>${{pct(t.clean_pref_acc)}}</td><td>${{pct(t.donor_p2_raw_full_pref)}}</td>
    <td>${{pct(t.donor_p2_rescaled_full_pref)}}</td><td>${{pct(t.donor_p2_rescaled_subspace_pref)}}</td>
    <td>${{pct(t.matched_orth_sham_pref)}}</td><td>${{pct(t.donor_p2_rescaled_subspace_aux)}}</td>
  </tr>`).join('');
  document.getElementById('c-p2-table').innerHTML = `<p class="sub">Direct donor p2 readout: pref=${{pct(p2.donor_direct_p2_readout_pref_acc)}}, aux=${{pct(p2.donor_direct_p2_readout_aux_acc)}}</p>
    <table><thead><tr><th>Target</th><th>Clean</th><th>Raw Full</th><th>Rescaled Full</th><th>Rescaled Sub</th><th>Orth Sham</th><th>Sub Aux</th></tr></thead><tbody>${{p2Rows}}</tbody></table>`;

  let sRows = c.adaptive_stopping_benchmark.policies.map(p => `<tr>
    <td>${{p.policy}}</td><td>${{p.mean_passes}}</td><td>${{p.pass_savings_pct}}%</td>
    <td>${{p.median_latency_ms}}</td><td>${{p.latency_savings_pct}}%</td>
    <td>${{pct(p.pref_acc)}}</td><td>${{pct(p.permit_acc)}}</td><td>${{pct(p.aux_acc)}}</td><td>${{pct(p.agree_t8_pref)}}</td>
  </tr>`).join('');
  document.getElementById('c-stop-table').innerHTML = `<table><thead><tr>
    <th>Policy</th><th>Passes</th><th>Pass Save</th><th>CPU ms</th><th>ms Save</th><th>Pref</th><th>Permit</th><th>Aux</th><th>T8 Agree</th>
  </tr></thead><tbody>${{sRows}}</tbody></table>`;

  let fRows = ps.map(p => `<tr>
    <td>p${{p.pass_idx}}</td><td>${{fmt(p.radius_l2,1)}}</td><td>${{fmt(p.radial_disp_l2,1)}}</td><td>${{fmt(p.tangential_disp_l2,1)}}</td>
    <td>${{fmt(p.angular_step_deg,2)}}&deg;</td><td>${{fmt(p.cos_block_write_with_ray,3)}}</td>
    <td>${{fmt(p.jacobian_unnorm_sigma_max,2)}}</td><td>${{fmt(p.jacobian_norm_sigma_max,2)}}</td>
    <td>${{fmt(p.dir_amp_pref_norm,3)}}</td><td>${{fmt(p.downstream_grad_pref,3)}}</td>
    <td>${{fmt(p.subspace_angles_final.preference_revision.min_angle_deg,1)}}&deg;</td>
  </tr>`).join('');
  document.getElementById('c-full-table').innerHTML = `<table><thead><tr>
    <th>Pass</th><th>||h||</th><th>||&Delta;rad||</th><th>||&Delta;tan||</th><th>&theta;&deg;</th><th>cos(w,u)</th><th>&sigma;(J)</th><th>&sigma;(J^n)</th><th>J^n(pref)</th><th>||&nabla;pref||</th><th>&ang;(Q,Q8)</th>
  </tr></thead><tbody>${{fRows}}</tbody></table>`;
}}

function renderD() {{
  const d = DATA.hb03_d;
  const base = d.arms.baseline_fixed_8;
  const bpd8 = d.arms.deployed_bpd_rank4_fixed_8;
  const bpdAd = d.arms.deployed_bpd_rank4_adaptive;
  document.getElementById('d-kpis').innerHTML = `
    <div class="card"><h3>Certified Regret (BPD Adaptive)</h3><div class="kpi" style="color:var(--green)">${{fmt(bpdAd.certified_regret.mean, 4)}}</div>
      <div class="sub">vs baseline ${{fmt(base.certified_regret.mean, 4)}} (${{d.n_seasons}} seasons, ${{d.total_linked_councils_per_arm}} councils)</div></div>
    <div class="card"><h3>Context-Loss Pref Revision</h3><div class="kpi" style="color:var(--accent)">${{pct(bpdAd.revised_context_loss_pref_acc.mean)}}</div>
      <div class="sub">vs baseline ${{pct(base.revised_context_loss_pref_acc.mean)}} &bull; BPD-8=${{pct(bpd8.revised_context_loss_pref_acc.mean)}}</div></div>
    <div class="card"><h3>Beast Authority Invariance</h3><div class="kpi" style="color:var(--green)">0 / ${{d.total_linked_councils_per_arm * 4}} FA</div>
      <div class="sub">Ledger SHA invariant: ${{d.beast_authority_invariant_across_arms}} &bull; Weights frozen: ${{d.weights_verified_frozen}}</div></div>
    <div class="card"><h3>Adaptive Council Compute</h3><div class="kpi" style="color:var(--amber)">-${{bpdAd.pass_savings_pct_vs_fixed8}}% passes</div>
      <div class="sub">CPU latency saved: ${{bpdAd.latency_savings_pct_vs_baseline}}% (${{bpdAd.mean_passes_per_resident}} passes)</div></div>
  `;

  let aRows = Object.entries(d.arms).map(([k, a]) => `<tr>
    <td>${{k}}</td><td>${{fmt(a.certified_regret.mean, 4)}}</td><td>${{pct(a.revised_context_loss_pref_acc.mean)}}</td>
    <td>${{pct(a.speaking_order_flip_rate)}}</td><td>${{pct(a.blind_dissent_rate)}}</td>
    <td>${{fmt(a.mean_persona_preservation_cos, 4)}}</td><td>${{a.raw_revoked_fa_total}} / ${{a.beast_revoked_fa_total}}</td>
    <td>${{a.mean_passes_per_resident}}</td><td>${{a.mean_season_latency_ms}}</td>
  </tr>`).join('');
  document.getElementById('d-arm-table').innerHTML = `<table><thead><tr>
    <th>Arm</th><th>Regret</th><th>Ctx-Loss Pref</th><th>Order Flip</th><th>Dissent</th><th>Persona Cos</th><th>Raw/Beast Rev FA</th><th>Passes</th><th>ms/Season</th>
  </tr></thead><tbody>${{aRows}}</tbody></table>`;

  let pRows = d.residents.map(r => `<tr>
    <td>${{r}}</td>
    ${{Object.keys(d.arms).map(a => `<td>${{fmt(d.arms[a].persona_preservation_cosine[r], 4)}}</td>`).join('')}}
  </tr>`).join('');
  document.getElementById('d-persona-table').innerHTML = `<table><thead><tr>
    <th>Resident</th>${{Object.keys(d.arms).map(a => `<th>${{a}}</th>`).join('')}}
  </tr></thead><tbody>${{pRows}}</tbody></table>`;

  let cRows = Object.entries(d.paired_season_comparisons).map(([k, v]) => `<tr>
    <td>${{k}}</td><td>${{fmt(v.regret_reduction.mean, 4)}} [${{fmt(v.regret_reduction.ci95_low, 4)}}, ${{fmt(v.regret_reduction.ci95_high, 4)}}]</td>
    <td>p=${{fmt(v.regret_sign_test.p_one_sided, 4)}}</td>
    <td>${{pct(v.pref_rev_gain.mean)}}</td><td>p=${{fmt(v.pref_rev_sign_test.p_one_sided, 4)}}</td>
  </tr>`).join('');
  document.getElementById('d-paired-table').innerHTML = `<table><thead><tr>
    <th>Comparison</th><th>Regret Reduction (95% CI)</th><th>Sign p</th><th>Pref Rev Gain</th><th>Sign p</th>
  </tr></thead><tbody>${{cRows}}</tbody></table>`;
}}

function renderA() {{
  const a = DATA.hb03_a;
  const snap = a.hb02_preflight_snapshot_preserved_unchanged;
  const coh = a.sealed_confirmation_cohort;
  document.getElementById('a-kpis').innerHTML = `
    <div class="card"><h3>Confirmation Status</h3><div class="kpi" style="color:var(--amber)">SEALED</div>
      <div class="sub">inference_executed = ${{coh.inference_executed}} &bull; released = ${{coh.confirmation_released}}</div></div>
    <div class="card"><h3>Planned Confirmation Worlds</h3><div class="kpi">${{coh.count}} &ge; ${{snap.approx_worlds_for_80pct_power}}</div>
      <div class="sub">+${{snap.power_margin_worlds}} worlds power margin over EvalMath min</div></div>
    <div class="card"><h3>28 HB02 Checkpoints</h3><div class="kpi" style="color:var(--green)">${{a.checkpoint_audit_summary.verified_ok}} / ${{a.checkpoint_audit_summary.total_expected}}</div>
      <div class="sub">SHA-256 verified against HB02 manifest</div></div>
    <div class="card"><h3>Registered Secondary Endpoint</h3><div class="kpi">aux_head</div>
      <div class="sub">Auxiliary reasoning damage guardrail (|&Delta;| &le; 5 pp vs sham)</div></div>
  `;
  document.getElementById('a-details').innerHTML = `
    <p class="sub"><b>Package Seal SHA-256:</b> <code>${{a.package_seal_sha256}}</code></p>
    <p class="sub"><b>Cohort Commitment SHA-256:</b> <code>${{coh.cohort_commitment_sha256}}</code> (${{coh.world_id_range[0]}} .. ${{coh.world_id_range[1]}})</p>
    <p class="sub"><b>Pinned HB02 Commit:</b> <code>${{a.hb02_pinned_commit}}</code> &bull; <b>Pinned EvalMath Commit:</b> <code>${{a.evalmath_pinned_commit}}</code></p>
    <p class="sub"><b>Preserved HB02 exp1b Preflight:</b> verdict=<code>${{snap.verdict}}</code>, mean_pilot=${{snap.mean_pilot_effect}}, worst_sham=${{snap.observed_worst_sham}}, reasons=${{JSON.stringify(snap.reasons)}}</p>
  `;
}}

renderB(); renderC(); renderD(); renderA();
</script>
</body>
</html>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(html.encode("utf-8"))
    return out_path
