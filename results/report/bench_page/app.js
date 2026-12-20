{
// Benchmarks page: everything below is computed from bench.json rows, so a data refresh needs no code change.
const EXCLUDE = new Set(['softq']);
const PALETTE = {novelty_core: '#004D80', novelty: '#0072B2', eigbase: '#009E73', eiggrad: '#56B4E9', unlikely: '#CC79A7',
  fake: '#E69F00', gdw: '#D55E00', kl: '#8C7B6B'};
const EXTRA = ['#7E57C2', '#00897B', '#C0CA33', '#5D4037', '#F06292'];
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
const mean = a => a.reduce((s, x) => s + x, 0) / a.length;
const se = a => a.length < 2 ? NaN : Math.sqrt(a.reduce((s, x) => s + (x - mean(a)) ** 2, 0) / (a.length - 1) / a.length);

let D, RUNS, KS, groups, basesByTask, famOrder, methods;
// W&B-style global toggles: a hidden method disappears from every chart and table.
const HKEY = 'divrl-bench-hidden-v2';
const DEFAULT_HIDDEN_FAMILIES = new Set(['gdw', 'fake']);   // weakest methods everywhere: off unless clicked on
const SAVED = localStorage.getItem(HKEY);
const hidden = new Set(JSON.parse(SAVED || '[]'));
const shown = id => !hidden.has(id);
// Baseline regime: 'tkl' = every method rerun on top of GRPO + tuned KL-to-base (the reference), 'plain' = no KL.
const RKEY = 'divrl-bench-regime';
let REG = localStorage.getItem(RKEY) || 'tkl';
const refName = () => REG === 'tkl' ? 'GRPO + tuned KL' : 'GRPO';
const TASK_SYMBOL = {graph_paths: 'circle', sat: 'square', subset: 'diamond', latin: 'triangle-up', queens: 'x'};

function cssColor(v) {
  const p = document.createElement('span');
  p.style.color = `var(${v})`; p.style.display = 'none';
  document.body.appendChild(p);
  const c = getComputedStyle(p).color; p.remove(); return c;
}

function pk(k) { const i = KS.indexOf(k); return r => r.passk[i] * 100; }
function metricDefs() {
  const m = [];
  for (const k of [1, 8, 64, 512]) if (KS.includes(k)) m.push({id: 'p' + k, label: `pass@${k}`, get: pk(k), pts: true});
  m.push({id: 'coverage', label: 'Coverage', get: r => r.coverage});
  m.push({id: 'kl', label: 'KL(U‖P)', get: r => r.kl, lower: true});
  return m;
}
const fmtLvl = (m, v) => !isFinite(v) ? '—' : m.pts ? v.toFixed(1) : v.toFixed(2);
const fmtD = (m, v) => !isFinite(v) ? '—' : (v >= 0 ? '+' : '−') + Math.abs(v).toFixed(m.pts ? 1 : 2);

function methodLabel(r) {
  if (r.weight === 1 || r.weight === undefined) return r.family_label;
  return r.family === 'kl' ? `${r.family_label} (β=${r.weight})` : `${r.family_label} ×${r.weight}`;
}
function color(fam) {
  if (fam === 'grpo') return cssColor('--ink');
  if (PALETTE[fam]) return PALETTE[fam];
  return EXTRA[famOrder.indexOf(fam) % EXTRA.length];
}

function rowsOf(task, base, method, reg = REG) { return groups.get(`${reg}|${task}|${base}|${method}`) || []; }
function level(task, base, method, get) {
  const v = rowsOf(task, base, method).map(get);
  return {m: v.length ? mean(v) : NaN, se: se(v), n: v.length};
}
function delta(task, base, method, get) {
  const g = new Map(rowsOf(task, base, 'grpo').map(r => [r.seed, r]));
  const v = rowsOf(task, base, method).filter(r => g.has(r.seed)).map(r => get(r) - get(g.get(r.seed)));
  return {m: v.length ? mean(v) : NaN, se: se(v), n: v.length};
}
function methodsAt(task, base) {
  return methods.filter(m => m.method !== 'grpo' && rowsOf(task, base, m.method).length && shown(m.method));
}
function methodsAtAll(task, base) {
  return methods.filter(m => m.method !== 'grpo' && rowsOf(task, base, m.method).length);
}
function baseRec(task, base) { return D.bases[`${task}/${base}`]; }

function prep() {
  KS = D.ks;
  RUNS = D.runs.filter(r => !EXCLUDE.has(r.family));
  famOrder = [...Object.keys(D.families || {}), ...RUNS.map(r => r.family)].filter((f, i, a) => a.indexOf(f) === i);
  groups = new Map();
  const mm = new Map();
  for (const r of RUNS) {
    const k = `${r.regime || 'plain'}|${r.task}|${r.base}|${r.method}`;
    if (!groups.has(k)) groups.set(k, []);
    groups.get(k).push(r);
    if (!mm.has(r.method)) mm.set(r.method, {method: r.method, family: r.family, weight: r.weight, label: methodLabel(r)});
  }
  methods = [...mm.values()].sort((a, b) => famOrder.indexOf(a.family) - famOrder.indexOf(b.family) || a.weight - b.weight);
  basesByTask = {};
  for (const b of Object.values(D.bases)) {
    if (!RUNS.some(r => r.task === b.task && r.base === b.base)) continue;
    (basesByTask[b.task] ||= []).push(b);
  }
  for (const t in basesByTask) basesByTask[t].sort((a, b) => a.passk[0] - b.passk[0]);
}
const taskIds = () => [...Object.keys(D.tasks), ...Object.keys(basesByTask)].filter((t, i, a) => a.indexOf(t) === i && basesByTask[t]);
const tlabel = t => D.tasks[t] || t;
// Benchmark suites (scripts/sweep.py CORE_BASES): core bases lead each per-base section; the rest sit in a collapsed backup set.
const coreList = () => taskIds().flatMap(t => basesByTask[t].filter(bb => bb.suite === 'core').map(bb => ({t, bb})))
  .sort((a, b) => a.bb.suite_order - b.bb.suite_order);
const backupList = () => taskIds().flatMap(t => basesByTask[t].filter(bb => bb.suite !== 'core').map(bb => ({t, bb})));
const bkOpen = {};   // section -> backup <details> open, kept across re-renders
function suiteHtml(sec, render) {   // render({t, bb}) -> the html for one base
  const core = coreList(), bk = backupList();
  if (!core.length) return bk.map(render).join('');
  let html = `<h3 class="task">Core suite</h3>` + core.map(p => `<p class="basehd"><b class="corehd">${esc(tlabel(p.t))}</b> · ${baseHd(p.bb)}</p>` + render(p)).join('');
  let last = null, inner = '';
  for (const p of bk) {
    if (p.t !== last) { inner += `<h3 class="task">${esc(tlabel(p.t))}</h3>`; last = p.t; }
    inner += `<p class="basehd">${baseHd(p.bb)}</p>` + render(p);
  }
  return html + `<details class="backup" data-sec="${sec}"${bkOpen[sec] ? ' open' : ''}><summary>Backup set: ${bk.length} more bases</summary>${inner}</details>`;
}
function wireBackup(host, sec, onOpen) {
  host.addEventListener('toggle', e => { if (!e.target.matches('details.backup')) return; bkOpen[sec] = e.target.open; if (e.target.open && onOpen) onOpen(); }, true);
}

// ---------- summary ----------
function asOf(lastMod) {
  const t = D.generated_at ? new Date(D.generated_at) : lastMod ? new Date(lastMod) : null;
  const nb = Object.values(basesByTask).reduce((s, a) => s + a.length, 0);
  const when = t && !isNaN(t) ? new Intl.DateTimeFormat('en-US', {timeZone: 'America/Los_Angeles', year: 'numeric', month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit', timeZoneName: 'short'}).format(t) : 'unknown';
  $('asof').textContent = `Data as of ${when} · ${RUNS.length} RL runs over ${Object.keys(basesByTask).length} tasks and ${nb} base models.`;
}

function findings() {
  // Plain-language summary of the no-KL runs: directions and rankings only; exact figures live in the tables and charts.
  const saved = REG; REG = 'plain';
  try { findingsPlain(); } finally { REG = saved; }
}
function findingsPlain() {
  const out = [];
  const cov = r => r.coverage, p1 = pk(1);
  const list = a => a.length < 2 ? a.join('') : a.slice(0, -1).join(', ') + ' and ' + a[a.length - 1];
  const weakest = taskIds().map(t => [t, basesByTask[t][0].base]).filter(([t, b]) => rowsOf(t, b, 'grpo').length);
  const a = weakest.map(([t, b]) => ({t, bc: baseRec(t, b).coverage, gc: level(t, b, 'grpo', cov).m,
    bp: baseRec(t, b).passk[0] * 100, gp: level(t, b, 'grpo', p1).m}));
  const drops = a.filter(x => x.gc < x.bc), rises = a.filter(x => x.gc >= x.bc);
  if (drops.length) {
    const acc = a.filter(x => x.gp > x.bp).length > a.length / 2;
    let s = `Plain GRPO makes the model ${acc ? 'more accurate but ' : ''}narrower: starting from each task's weakest base, it finds fewer of the possible solutions than the base model did on ${drops.length === a.length ? 'every task' : `${drops.length} of ${a.length} tasks`}`;
    s += rises.length ? `. The exception is ${list(rises.map(x => tlabel(x.t)))}.` : '.';
    out.push(s);
  }
  const bonus = m => m.family !== 'grpo' && m.family !== 'kl' && m.weight === 1;
  const b = weakest.map(([t, bs]) => {
    const c = methodsAtAll(t, bs).filter(bonus).map(m => ({m, d: delta(t, bs, m.method, cov).m, d1: delta(t, bs, m.method, p1).m})).filter(x => isFinite(x.d));
    c.sort((x, y) => y.d - x.d);
    return {t, best: c[0]};
  }).filter(x => x.best).sort((x, y) => y.best.d - x.best.d);
  if (b.length) {
    const none = b.filter(x => x.best.d <= 0), help = b.filter(x => x.best.d > 0);
    let s = 'Adding a diversity bonus brings back some of that variety';
    if (help.length >= 3) s += `. It helps most on ${list(help.slice(0, 2).map(x => tlabel(x.t)))} and least on ${tlabel(help[help.length - 1].t)}`;
    else if (help.length) s += ` on ${list(help.map(x => tlabel(x.t)))}`;
    s += none.length ? `; on ${list(none.map(x => tlabel(x.t)))} no bonus beats GRPO.` : '.';
    const hurt = help.filter(x => x.best.d1 < -1);
    s += hurt.length ? ` The best bonus costs some pass@1 on ${list(hurt.map(x => tlabel(x.t)))}.` : ' The best bonus costs little or no pass@1 for it.';
    out.push(s);
  }
  for (const t of taskIds().filter(t => basesByTask[t].length >= 2)) {
    const bl = basesByTask[t].filter(bb => rowsOf(t, bb.base, 'grpo').length);
    if (bl.length < 2) continue;
    const top = bl[bl.length - 1].base;
    const best = methodsAtAll(t, top).filter(bonus).map(m => ({m, v: level(t, top, m.method, cov).m})).sort((x, y) => y.v - x.v).slice(0, 3).map(x => x.m);
    if (!best.length) continue;
    const gap = bb => { const v = best.map(m => level(t, bb.base, m.method, cov).m).filter(isFinite); return v.length ? mean(v) - level(t, bb.base, 'grpo', cov).m : NaN; };
    const g0 = gap(bl[0]), g1 = gap(bl[bl.length - 1]);
    if (!isFinite(g0) || !isFinite(g1)) continue;
    const trend = g0 <= 0 && g1 <= 0 ? 'never really appears, whatever the base model'
      : g1 < g0 * 0.5 ? 'shrinks as the base model gets stronger' : g1 > g0 * 1.5 ? 'grows as the base model gets stronger' : 'stays roughly the same across base models';
    const r1 = mean(best.map(m => delta(t, top, m.method, p1).m).filter(isFinite));
    const acc = !isFinite(r1) ? '' : Math.abs(r1) < 1 ? ' At the strongest base they leave pass@1 about where GRPO has it.' : r1 > 0 ? ' At the strongest base they also raise pass@1 a little.' : ' At the strongest base they lower pass@1 a little.';
    out.push(`On ${tlabel(t)}, trained from ${bl.length} base models of different strength, the strongest bonuses' diversity advantage over GRPO ${trend}.${acc}`);
  }
  const settings = Object.entries(basesByTask).flatMap(([t, bl]) => bl.map(bb => [t, bb.base])).filter(([t, bs]) => rowsOf(t, bs, 'grpo').length);
  const fam = methods.filter(m => m.family !== 'grpo' && m.weight === 1).map(m => {
    const v = settings.map(([t, bs]) => delta(t, bs, m.method, cov).m).filter(isFinite);
    return {m, v: v.length ? mean(v) : NaN, n: v.length};
  }).filter(x => x.n >= settings.length / 2).sort((x, y) => y.v - x.v);
  if (fam.length >= 3) out.push(`Across all task and base combinations, ${fam[0].m.label} does the most for diversity on average, while ${list(fam.slice(-2).map(x => x.m.label))} do the least.`);
  const ul = $('findings');
  ul.textContent = '';
  for (const s of out) { const li = document.createElement('li'); li.textContent = s; ul.appendChild(li); }
}

function findingsDetailed() {
  const out = [];
  const cov = r => r.coverage, p8 = KS.includes(8) ? pk(8) : pk(KS[0]), p512 = pk(KS[KS.length - 1]), p1 = pk(1);
  const weakest = taskIds().map(t => [t, basesByTask[t][0].base]).filter(([t, b]) => rowsOf(t, b, 'grpo').length);
  // (a) GRPO vs base
  const a = weakest.map(([t, b]) => ({t, b, bc: baseRec(t, b).coverage, gc: level(t, b, 'grpo', cov).m,
    b512: p512(baseRec(t, b)), g512: level(t, b, 'grpo', p512).m}));
  const drops = a.filter(x => x.gc < x.bc).sort((x, y) => x.gc / x.bc - y.gc / y.bc);
  const rises = a.filter(x => x.gc >= x.bc);
  if (drops.length) {
    const w = drops[0];
    let s = `GRPO collapses diversity: at each task's weakest base it lowers solution coverage below the base model on ${drops.length} of ${a.length} tasks. The sharpest case is ${tlabel(w.t)}, where coverage falls ${w.bc.toFixed(2)} → ${w.gc.toFixed(2)} and pass@${KS[KS.length - 1]} ${(w.b512 / 100).toFixed(2)} → ${(w.g512 / 100).toFixed(2)}.`;
    if (rises.length) s += ` The exception is ${rises.map(x => `${tlabel(x.t)} (base coverage only ${x.bc.toFixed(2)}, GRPO ${x.gc.toFixed(2)})`).join(', ')}.`;
    out.push(s);
  }
  // (b) best bonus at the weakest base, per task
  const bonus = m => m.family !== 'grpo' && m.family !== 'kl' && m.weight === 1;
  const b = weakest.map(([t, bs]) => {
    const c = methodsAtAll(t, bs).filter(bonus).map(m => ({m, d: delta(t, bs, m.method, cov), d8: delta(t, bs, m.method, p8)}));
    c.sort((x, y) => y.d.m - x.d.m);
    return {t, best: c[0]};
  }).filter(x => x.best).sort((x, y) => y.best.d.m - x.best.d.m);
  if (b.length) out.push(`At each task's weakest base, the best bonus's gain over GRPO varies a lot by task: ` +
    b.map(x => `${tlabel(x.t)} ${fmtD({}, x.best.d.m)} coverage, ${fmtD({pts: 1}, x.best.d8.m)} pts pass@8 (${x.best.m.label})`).join('; ') + '.');
  // (c) base-quality trend for tasks with several bases
  for (const t of taskIds().filter(t => basesByTask[t].length >= 2)) {
    const bl = basesByTask[t].filter(bb => rowsOf(t, bb.base, 'grpo').length);
    if (bl.length < 2) continue;
    const top = bl[bl.length - 1].base;
    const best = methodsAtAll(t, top).filter(bonus).map(m => ({m, v: level(t, top, m.method, cov).m})).sort((x, y) => y.v - x.v).slice(0, 3).map(x => x.m);
    if (!best.length) continue;
    const parts = bl.map(bb => {
      const vs = best.map(m => level(t, bb.base, m.method, cov).m).filter(isFinite);
      const lo = Math.min(...vs), hi = Math.max(...vs);
      return `${(bb.passk[0]).toFixed(2)} → ${level(t, bb.base, 'grpo', cov).m.toFixed(2)} vs ${lo === hi ? lo.toFixed(2) : lo.toFixed(2) + '–' + hi.toFixed(2)}`;
    });
    const r8 = best.map(m => delta(t, top, m.method, p8).m), r1 = best.map(m => delta(t, top, m.method, p1).m);
    const rng = (v, f) => { const lo = Math.min(...v), hi = Math.max(...v); return lo.toFixed(1) === hi.toFixed(1) ? fmtD(f, lo) : `${fmtD(f, lo)} to ${fmtD(f, hi)}`; };
    out.push(`On ${tlabel(t)} the effect depends on base quality. Coverage of GRPO vs the three strongest bonuses (${best.map(m => m.label).join(', ')}), by base pass@1: ${parts.join('; ')}. At the strongest base they change pass@8 by ${rng(r8, {pts: 1})} pts vs GRPO while pass@1 moves ${rng(r1, {pts: 1})} pts.`);
  }
  // (d) average coverage gain by family
  const settings = Object.entries(basesByTask).flatMap(([t, bl]) => bl.map(bb => [t, bb.base])).filter(([t, bs]) => rowsOf(t, bs, 'grpo').length);
  const fam = methods.filter(m => m.family !== 'grpo' && m.weight === 1).map(m => {
    const v = settings.map(([t, bs]) => delta(t, bs, m.method, cov).m).filter(isFinite);
    return {m, v: v.length ? mean(v) : NaN, n: v.length};
  }).filter(x => x.n >= settings.length / 2).sort((x, y) => y.v - x.v);
  if (fam.length >= 3) {
    const lo = fam.slice(-2), hi = fam[0];
    out.push(`Averaged over the ${settings.length} task/base settings, ${lo.map(x => `${x.m.label} (${fmtD({}, x.v)})`).join(' and ')} give the smallest coverage gains over GRPO; ${hi.m.label} gives the largest (${fmtD({}, hi.v)}).`);
  }
  const ul = $('findings');
  ul.textContent = '';
  for (const s of out) { const li = document.createElement('li'); li.textContent = s; ul.appendChild(li); }
}

const baseHd = bb => `${esc(bb.base)} · base pass@1 ${bb.passk[0].toFixed(2)}${REG === 'tkl' && bb.tuned_kl !== undefined ? ` · tuned KL β=${bb.tuned_kl}` : ''}`;

// ---------- leaderboard: every task, every base ----------
const lbSort = {};   // per table "task|base" -> {id, dir}; default: coverage, biggest gain first
function lbTable(t, b) {
  const M = metricDefs(), cov = M.find(m => m.id === 'coverage');
  const st = lbSort[`${t}|${b}`] || {id: 'coverage', dir: 1}, sm = M.find(m => m.id === st.id) || cov;
  const head = `<thead><tr><th>Method</th><th>Seeds</th>${M.map(m => `<th class="sortable${m.id === sm.id ? (st.dir > 0 ? ' desc' : ' asc') : ''}" data-sort="${m.id}" data-t="${esc(t)}" data-b="${esc(b)}" tabindex="0" role="button" aria-sort="${m.id === sm.id ? (st.dir > 0 ? 'descending' : 'ascending') : 'none'}" title="Sort by change vs the baseline in ${esc(m.label)}">${esc(m.label)}</th>`).join('')}</tr></thead>`;
  const br = baseRec(t, b);
  const rows = [`<tr class="lvl"><td>Base model</td><td></td>${M.map(m => `<td>${fmtLvl(m, m.get(br))}</td>`).join('')}</tr>`];
  const g = rowsOf(t, b, 'grpo');
  rows.push(`<tr class="lvl"><td>${REG === 'tkl' ? `GRPO + tuned KL (β=${br.tuned_kl ?? '?'})` : 'GRPO'}</td><td>${g.length}</td>${M.map(m => { const l = level(t, b, 'grpo', m.get); return `<td>${fmtLvl(m, l.m)}${isFinite(l.se) ? `<span class="se">±${fmtLvl(m, l.se)}</span>` : ''}</td>`; }).join('')}</tr>`);
  // impact = change vs GRPO in the improving direction (lower KL is better)
  const imp = m => { const v = delta(t, b, m.method, sm.get).m; return isFinite(v) ? (sm.lower ? -v : v) : -Infinity; };
  const others = methodsAt(t, b).map(m => ({m, k: imp(m)})).sort((x, y) => st.dir * (y.k - x.k));
  for (const {m} of others) {
    const n = delta(t, b, m.method, cov.get).n;
    rows.push(`<tr><td>${esc(m.label)}</td><td>${n}</td>${M.map(mt => {
      const d = delta(t, b, m.method, mt.get);
      let cls = '';
      if (isFinite(d.se) && d.se > 0 && Math.abs(d.m) >= 3 * d.se) cls = (d.m > 0) !== !!mt.lower ? 'up' : 'down';
      return `<td class="${cls}">${fmtD(mt, d.m)}${isFinite(d.se) ? `<span class="se">±${fmtLvl(mt, d.se)}</span>` : ''}</td>`;
    }).join('')}</tr>`);
  }
  if (!g.length) rows.push(`<tr><td colspan="${M.length + 2}">No ${REG === 'tkl' ? 'tuned-KL' : 'GRPO'} runs for this base yet, so no deltas.</td></tr>`);
  return `<div class="scroll"><table class="stack">${head}<tbody>${rows.join('')}</tbody></table></div>`;
}
function wireLbSort() {
  const go = th => { const k = `${th.dataset.t}|${th.dataset.b}`, cur = lbSort[k] || {id: 'coverage', dir: 1};
    lbSort[k] = {id: th.dataset.sort, dir: cur.id === th.dataset.sort ? -cur.dir : 1}; leaderboard(); };
  $('lb-host').addEventListener('click', e => { const th = e.target.closest('th[data-sort]'); if (th) go(th); });
  $('lb-host').addEventListener('keydown', e => { const th = e.target.closest('th[data-sort]'); if (th && (e.key === 'Enter' || e.key === ' ')) { e.preventDefault(); go(th); } });
}
function leaderboard() {
  $('lb-host').innerHTML = suiteHtml('lb', p => lbTable(p.t, p.bb.base));
}

// ---------- plotting helpers ----------
function baseLayout(over) {
  const ink = cssColor('--ink'), mute = cssColor('--mute'), rule = cssColor('--rule');
  const narrow = document.querySelector('main').clientWidth < 560;
  const ax = {gridcolor: rule, linecolor: rule, zerolinecolor: mute, tickfont: {color: mute, size: 12}, title: {font: {color: mute, size: 13}}, automargin: true};
  return Object.assign({
    paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)',
    font: {family: 'Archivo, system-ui, sans-serif', color: ink, size: 13},
    margin: {l: 56, r: 12, t: 16, b: 50}, height: narrow ? 340 : 360,
    showlegend: false,
    hoverlabel: {font: {family: 'Archivo, system-ui, sans-serif'}},
    xaxis: {...ax}, yaxis: {...ax}
  }, over);
}
const CFG = {displayModeBar: false};
function draw(div, traces, layout) { if (window.Plotly) Plotly.react(div, traces, {...layout, width: div.clientWidth}, CFG); }

// ---------- base quality ----------
function bqMetrics() {
  const M = metricDefs();
  return ['coverage', 'p8', 'p512', 'kl', 'p1'].map(id => M.find(m => m.id === id)).filter(Boolean);
}
function baseQuality() {
  const host = $('bq-plots'), M = bqMetrics(), m = M.find(x => x.id === $('bq-metric').value) || M[0];
  const tasks = taskIds().filter(t => basesByTask[t].length >= 2);
  if (!tasks.length) { host.innerHTML = '<p class="empty">No task has more than one base model in the data yet.</p>'; return; }
  const want = tasks.map(t => 'bq-' + t);
  if (host.dataset.k !== want.join()) {
    host.innerHTML = tasks.map(t => `<h3>${esc(tlabel(t))}</h3><div class="plot" id="bq-${esc(t)}"></div>`).join('');
    host.dataset.k = want.join();
  }
  for (const t of tasks) {
    const bl = basesByTask[t], xs = bl.map(b => b.passk[0]);
    const span = xs[xs.length - 1] - xs[0] || 1;
    const ms = methods.filter(mm => shown(mm.method) && bl.filter(b => rowsOf(t, b.base, mm.method).length).length >= 2);
    const traces = !shown('__base') ? [] : [{x: xs, y: bl.map(b => m.get(b)), name: 'Base model', mode: 'lines+markers', text: bl.map(b => b.base),
      line: {dash: 'dash', color: cssColor('--mute'), width: 1.5}, marker: {size: 5},
      hovertemplate: `Base model %{text}<br>${m.label} %{y:.${m.pts ? 1 : 2}f}<extra></extra>`}];
    ms.forEach((mm, i) => {
      const pts = bl.map(b => ({b, l: level(t, b.base, mm.method, m.get)})).filter(p => p.l.n);
      const j = (i - (ms.length - 1) / 2) * span * 0.006;
      traces.push({x: pts.map(p => p.b.passk[0] + j), y: pts.map(p => p.l.m), name: mm.label, mode: 'lines+markers',
        line: {color: color(mm.family), width: mm.family === 'grpo' ? 2.5 : 1.8, dash: mm.weight === 1 ? 'solid' : 'dot'}, marker: {size: 6},
        error_y: {type: 'data', array: pts.map(p => isFinite(p.l.se) ? p.l.se : 0), visible: true, thickness: 1, width: 3},
        text: pts.map(p => `${p.b.base}, n=${p.l.n}`),
        hovertemplate: `${esc(mm.label)} (%{text})<br>${m.label} %{y:.${m.pts ? 1 : 2}f}<extra></extra>`});
    });
    draw($('bq-' + t), traces, baseLayout({xaxis: {...baseLayout().xaxis, title: {text: 'Base model held-out pass@1', font: {color: cssColor('--mute'), size: 13}}, tickformat: '.2f'},
      yaxis: {...baseLayout().yaxis, title: {text: m.label + (m.pts ? ' (%)' : '') + (m.lower ? ' — lower is more even' : ''), font: {color: cssColor('--mute'), size: 13}}}}));
  }
}

// ---------- bonus strength ----------
function bonusStrength() {
  const host = $('bs-plots'), which = $('bs-metric').value;
  const get = which === 'p1' ? pk(1) : r => r.coverage, pts = which === 'p1';
  const panels = [];
  for (const t of taskIds()) for (const bb of basesByTask[t]) {
    const b = bb.base, ms = methodsAt(t, b), fams = {};
    for (const m of ms) (fams[m.family] ||= []).push(m);
    const sweep = Object.entries(fams).filter(([f, l]) => f !== 'kl' && new Set(l.map(m => m.weight)).size >= 2);
    if (sweep.length) panels.push({t, b, kind: 'mult', fams: sweep});
    if (fams.kl) panels.push({t, b, kind: 'kl', fams: [['kl', fams.kl]]});
  }
  $('bs-ctl').hidden = !panels.length;
  if (!panels.length) { host.innerHTML = `<p class="empty">${REG === 'tkl' ? 'No ×2 / ×4 runs on top of the tuned KL for the methods shown. Switch the baseline to plain GRPO to see the full bonus-weight and KL-coefficient sweeps.' : 'No ×2 / ×4 or KL-penalty runs for the methods shown.'}</p>`; delete host.dataset.k; return; }
  const ids = panels.map(p => `bs-${p.t}-${p.b}-${p.kind}`);
  if (host.dataset.k !== ids.join()) {
    host.innerHTML = panels.map((p, i) => `<h3>${esc(tlabel(p.t))} · ${esc(p.b)}${p.kind === 'kl' ? ' · KL penalty' : ''}</h3><div class="plot" id="${esc(ids[i])}"></div>`).join('');
    host.dataset.k = ids.join();
  }
  panels.forEach((p, i) => {
    const traces = p.fams.map(([f, l]) => {
      l = [...l].sort((a, c) => a.weight - c.weight);
      const d = l.map(m => delta(p.t, p.b, m.method, get));
      return {x: l.map(m => m.weight), y: d.map(v => v.m), name: l[0].label.replace(/ ×\d+$| \(β=.*\)$/, ''), mode: 'lines+markers',
        line: {color: color(f), width: 1.8}, marker: {size: 7},
        error_y: {type: 'data', array: d.map(v => isFinite(v.se) ? v.se : 0), visible: true, thickness: 1, width: 3},
        hovertemplate: `%{fullData.name} at ${p.kind === 'kl' ? 'β=' : '×'}%{x}<br>Δ ${pts ? 'pass@1' : 'coverage'} %{y:+.${pts ? 1 : 3}f}<extra></extra>`};
    });
    const ws = [...new Set(p.fams.flatMap(([, l]) => l.map(m => m.weight)))].sort((a, c) => a - c);
    const L = baseLayout();
    draw($(ids[i]), traces, baseLayout({
      xaxis: {...L.xaxis, type: 'log', tickvals: ws, ticktext: ws.map(w => p.kind === 'kl' ? String(w) : '×' + w), title: {text: p.kind === 'kl' ? 'KL coefficient β' : 'Bonus weight multiplier', font: L.xaxis.title.font}},
      yaxis: {...L.yaxis, zeroline: true, title: {text: `Δ ${pts ? 'pass@1 (pts)' : 'coverage'} vs ${refName()}`, font: L.yaxis.title.font}}}));
  });
}

// ---------- pass@k: every task, every base ----------
function passk() {
  const host = $('pk-host'), L = baseLayout();
  const pid = p => `pk-${p.t}-${p.bb.base}`;
  const panels = [...coreList(), ...backupList()].map(p => ({...p, id: pid(p)}));
  const key = panels.map(p => p.id).join();
  if (host.dataset.k !== key) { host.innerHTML = suiteHtml('pk', p => `<div class="plot" id="${esc(pid(p))}"></div>`); host.dataset.k = key; }
  const bkShut = !bkOpen.pk;
  for (const {t, bb, id} of panels) {
    if (bkShut && bb.suite !== 'core' && coreList().length) continue;   // drawn when the backup set is opened
    const b = bb.base, traces = [];
    for (const m of methodsAt(t, b)) {
      const d = KS.map(k => delta(t, b, m.method, pk(k)));
      traces.push({x: KS, y: d.map(v => v.m), name: m.label, mode: 'lines+markers', line: {color: color(m.family), width: 1.8, dash: m.weight === 1 ? 'solid' : 'dot'}, marker: {size: 5},
        error_y: {type: 'data', array: d.map(v => isFinite(v.se) ? v.se : 0), visible: true, thickness: 1, width: 2},
        hovertemplate: `${esc(m.label)}, k=%{x}<br>%{y:+.1f} pts<extra></extra>`});
    }
    draw($(id), traces, baseLayout({
      xaxis: {...L.xaxis, type: 'log', tickvals: KS, ticktext: KS.map(String), title: {text: 'k (samples)', font: L.xaxis.title.font}},
      yaxis: {...L.yaxis, zeroline: true, title: {text: `Δ pass@k vs ${refName()} (pts)`, font: L.yaxis.title.font}}}));
  }
}

function famGroups() {
  const g = new Map();
  for (const m of methods) { if (!g.has(m.family)) g.set(m.family, []); g.get(m.family).push(m); }
  return [...g.entries()].map(([fam, ms]) => ({fam, ms, label: fam === 'grpo' ? refName() : ms[0].label.replace(/ ×\d+$| \(β=.*\)$/, '')}));
}
const variantLabel = m => m.family === 'kl' ? `β=${m.weight}` : `×${m.weight}`;
function chips() {
  const base = `<span class="cg"><button type="button" class="chip fam${shown('__base') ? '' : ' off'}" data-id="__base" aria-pressed="${shown('__base')}"><i style="border-color:${cssColor('--mute')};border-top-style:dotted"></i>Base model</button></span>`;
  const groups = famGroups().map(({fam, ms, label}) => {
    const on = ms.filter(m => shown(m.method)).length, c = color(fam);
    const cls = on === 0 ? ' off' : on < ms.length ? ' part' : '';
    const head = `<button type="button" class="chip fam${cls}" data-fam="${esc(fam)}" aria-pressed="${on > 0}" title="Show or hide all ${esc(label)} variants; double-click to show only this method"><i style="border-color:${c}"></i>${esc(label)}</button>`;
    if (ms.length === 1) return `<span class="cg">${head.replace('data-fam', 'data-id="' + esc(ms[0].method) + '" data-fam')}</span>`;
    return `<span class="cg">${head}${ms.map(m => `<button type="button" class="chip var${shown(m.method) ? '' : ' off'}" data-id="${esc(m.method)}" aria-pressed="${shown(m.method)}" title="${esc(m.label)}"><i style="border-color:${c};${m.weight === 1 ? '' : 'border-top-style:dotted'}"></i>${esc(variantLabel(m))}</button>`).join('')}</span>`;
  });
  $('chips').innerHTML = base + groups.join('') + '<span class="chipctl"><button type="button" data-all="1">All</button><button type="button" data-all="0">None</button></span>';
}
function refresh() { localStorage.setItem(HKEY, JSON.stringify([...hidden])); chips(); leaderboard(); plotsAll(); }
function setRegime(r) {
  REG = r; localStorage.setItem(RKEY, r);
  for (const x of $('regime').querySelectorAll('button')) x.setAttribute('aria-pressed', String(x.dataset.r === r));
  for (const id of ['bq-plots', 'bs-plots', 'pk-host']) delete $(id).dataset.k;
  for (const el of document.querySelectorAll('.refname')) el.textContent = refName();
  $('findings-tkl').hidden = r !== 'tkl'; $('findings').hidden = r === 'tkl';
  refresh();
}
function wireChips() {
  let clickT = 0;
  const famMs = fam => methods.filter(m => m.family === fam).map(m => m.method);
  $('chips').addEventListener('click', e => {
    const b = e.target.closest('button'); if (!b) return;
    if (b.dataset.all) { hidden.clear(); if (b.dataset.all === '0') ['__base', ...methods.map(m => m.method)].filter(id => id !== 'grpo').forEach(id => hidden.add(id)); refresh(); return; }
    clearTimeout(clickT);
    clickT = setTimeout(() => {
      if (b.classList.contains('var') || !b.dataset.fam) { const id = b.dataset.id; hidden.has(id) ? hidden.delete(id) : hidden.add(id); }
      else { const ids = famMs(b.dataset.fam), anyOn = ids.some(shown); ids.forEach(id => anyOn ? hidden.add(id) : hidden.delete(id)); }
      refresh();
    }, 220);
  });
  $('chips').addEventListener('dblclick', e => {   // solo: show only this method's variants (plus GRPO, the reference)
    const b = e.target.closest('button[data-fam], button[data-id]'); if (!b || b.dataset.id === '__base') return;
    clearTimeout(clickT);
    const keep = new Set(b.classList.contains('var') ? [b.dataset.id] : famMs(b.dataset.fam));
    hidden.clear(); for (const id of ['__base', ...methods.map(m => m.method)]) if (!keep.has(id) && id !== 'grpo') hidden.add(id);
    refresh();
  });
}

function plotsAll() { baseQuality(); bonusStrength(); passk(); frontier(); tkDraw(); }

// ---------- matched pass@1: methods on the tuned KL vs the KL-coefficient frontier (always the tuned-KL regime) ----------
const FR = () => D.frontier || [];
function frGap(f, method) {
  const g = f.gaps[method]; return g && g.length ? {m: mean(g), se: se(g), n: g.length} : {m: NaN, se: NaN, n: 0};
}
function frTable() {
  const fs = FR(), cols = methods.filter(m => m.weight === 1 && m.family !== 'grpo' && m.family !== 'kl' && shown(m.method) && fs.some(f => f.gaps[m.method]));
  const head = `<thead><tr><th>Task · base</th><th>Tuned β</th>${cols.map(m => `<th>${esc(m.label)}</th>`).join('')}</tr></thead>`;
  const ord = [...coreList(), ...backupList()];
  const nCore = ord.filter(p => p.bb.suite === 'core' && fs.some(f => f.task === p.t && f.base === p.bb.base)).length;
  const rows = ord.map(p => fs.find(f => f.task === p.t && f.base === p.bb.base)).filter(Boolean).map((f, i) =>
    (nCore && i === 0 ? `<tr class="suite"><td colspan="${cols.length + 2}">Core suite</td></tr>` : '') +
    (nCore && i === nCore ? `<tr class="suite"><td colspan="${cols.length + 2}">Backup set</td></tr>` : '') +
    `<tr><td>${esc(tlabel(f.task))} · ${esc(f.base)}</td><td>${f.tuned_kl}</td>${cols.map(m => {
      const d = frGap(f, m.method);
      if (!d.n) return '<td>—</td>';
      const cls = isFinite(d.se) && d.se > 0 && Math.abs(d.m) >= 3 * d.se ? (d.m > 0 ? 'up' : 'down') : '';
      return `<td class="${cls}">${fmtD({}, d.m)}${isFinite(d.se) ? `<span class="se">±${d.se.toFixed(3)}</span>` : ''}</td>`;
    }).join('')}</tr>`);
  $('fr-table').innerHTML = `<div class="scroll"><table class="stack">${head}<tbody>${rows.join('')}</tbody></table></div>`;
}
function frPlot() {
  const sel = $('fr-base'), f = FR().find(x => `${x.task}|${x.base}` === sel.value); if (!f) return;
  const L = baseLayout(), mute = cssColor('--mute'), p1 = pk(1), cov = r => r.coverage;
  const traces = [
    {x: f.eff.map(p => p[0] * 100), y: f.eff.map(p => p[1]), name: 'KL frontier', mode: 'lines', line: {color: mute, width: 1.5, dash: 'dash'}, hoverinfo: 'skip'},
    {x: f.grid.map(g => g[1] * 100), y: f.grid.map(g => g[2]), name: 'GRPO + KL grid', mode: 'markers+text', text: f.grid.map(g => 'β=' + g[0]),
      textposition: 'top center', textfont: {size: 10, color: mute}, marker: {size: 8, color: color('kl'), symbol: f.grid.map(g => g[0] === f.tuned_kl ? 'star' : 'circle'), line: {width: 0}},
      hovertemplate: 'GRPO + KL %{text}<br>pass@1 %{x:.1f}<br>coverage %{y:.3f}<extra></extra>'}];
  for (const m of methods.filter(m => m.family !== 'grpo' && m.family !== 'kl' && shown(m.method) && f.gaps[m.method])) {
    const a = level(f.task, f.base, m.method, p1), c = level(f.task, f.base, m.method, cov), g = frGap(f, m.method);
    traces.push({x: [a.m], y: [c.m], name: m.label, mode: 'markers', marker: {size: 10, color: color(m.family), symbol: m.weight === 1 ? 'circle' : 'circle-open', line: {width: 1.5, color: color(m.family)}},
      error_x: {type: 'data', array: [isFinite(a.se) ? a.se : 0], thickness: 1, width: 2, color: color(m.family)},
      error_y: {type: 'data', array: [isFinite(c.se) ? c.se : 0], thickness: 1, width: 2, color: color(m.family)},
      hovertemplate: `${esc(m.label)} on β=${f.tuned_kl}<br>pass@1 %{x:.1f}<br>coverage %{y:.3f}<br>gap above frontier ${fmtD({}, g.m)} ± ${isFinite(g.se) ? g.se.toFixed(3) : '—'}<extra></extra>`});
  }
  draw($('fr-plot'), traces, baseLayout({height: 420,
    xaxis: {...L.xaxis, title: {text: 'Held-out pass@1 (%)', font: L.xaxis.title.font}},
    yaxis: {...L.yaxis, title: {text: 'Coverage', font: L.yaxis.title.font}}}));
}
function frontier() { if (!FR().length) return; frTable(); frPlot(); }
// Methods section: tint each algorithm with the color its lines have in the charts.
function paintAlgos() {
  for (const el of document.querySelectorAll('#methods [data-fam]')) {
    const f = el.dataset.fam;
    el.style.setProperty('--c', f === 'grpo' ? 'var(--ink)' : PALETTE[f] || color(f));
  }
}

// ---------- thickets (data: thickets.json, from results/thicket/summary.json) ----------
let TK = null, tkSteps = 400;
const TK_ARMS = [
  {id: 'base', label: 'Base model', c: '#8a8d91'},
  {id: 'single', label: 'Single (1 policy, all data)', c: '#D55E00'},
  {id: 'thicket', label: 'Thicket (8 policies, disjoint shards)', c: '#0072B2'},
  {id: 'clones', label: 'Clones (8 policies, same shard)', c: '#56B4E9'}];
const TK_ENV = {graph_weak: 'Graph paths', latin_p17: 'Latin p17', latin_p40: 'Latin p40',
  queens_p15: '10-queens p15', sat_p15: '3-SAT p15', subset_p14: 'Subset sum p14'};
const TK_METRICS = [
  {id: 'vote', label: 'Majority-vote accuracy'}, {id: 'pass1', label: 'pass@1'},
  {id: 'cov', label: 'Coverage (any of 128 correct)'}, {id: 'distinct', label: 'Distinct correct solutions'},
  {id: 'rho', label: 'Error correlation ρ (lower = more diverse)', lower: true},
  {id: 'eff_mix', label: 'Effective solutions, mixture'}, {id: 'jsd', label: 'JSD between members'}];
const TK_DIFF = [{id: 'vote', label: 'Vote'}, {id: 'pass1', label: 'pass@1'}, {id: 'cov', label: 'Coverage'}, {id: 'rho', label: 'ρ', lower: true}];
const tkEnvs = () => Object.keys(TK_ENV).filter(e => TK.cells.some(c => c.env === e));
const tkCell = (env, arm) => TK.cells.find(c => c.env === env && c.arm === arm && c.steps === (arm === 'base' ? 0 : tkSteps));
const tkDiff = (env, vs) => TK.diffs.find(d => d.env === env && d.vs === vs && d.steps === tkSteps);
function tkBars() {
  const m = TK_METRICS.find(x => x.id === $('tk-metric').value) || TK_METRICS[0], envs = tkEnvs();
  const traces = TK_ARMS.map(a => {
    const cs = envs.map(e => tkCell(e, a.id));
    return {type: 'bar', name: a.label, x: envs.map(e => TK_ENV[e]), y: cs.map(c => c ? c[m.id][0] : null),
      error_y: {type: 'data', array: cs.map(c => c ? c[m.id][1] : 0), color: cssColor('--mute'), thickness: 1.2, width: 3},
      marker: {color: a.c}, hovertemplate: `${a.label}<br>%{x}: %{y:.3f} ± %{error_y.array:.3f}<extra></extra>`};
  });
  draw($('tk-plot'), traces, baseLayout({barmode: 'group', bargap: 0.22, bargroupgap: 0.05,
    yaxis: {...baseLayout().yaxis, title: {text: m.label, font: {color: cssColor('--mute'), size: 13}}, rangemode: 'tozero'}}));
}
function tkEff() {
  const envs = tkEnvs(), tr = [];
  for (const a of TK_ARMS) for (const k of ['eff_mem', 'eff_mix']) {
    const cs = envs.map(e => tkCell(e, a.id));
    tr.push({type: 'bar', name: `${a.label}, ${k === 'eff_mem' ? 'one member' : 'mixture'}`, offsetgroup: a.id,
      x: envs.map(e => TK_ENV[e]), y: cs.map(c => c ? c[k][0] : null),
      error_y: {type: 'data', array: cs.map(c => c ? c[k][1] : 0), color: cssColor('--mute'), thickness: 1.2, width: 2},
      marker: {color: a.c, opacity: k === 'eff_mem' ? 1 : 0.38},
      hovertemplate: `${a.label}<br>${k === 'eff_mem' ? 'one member' : 'mixture'}, %{x}: %{y:.2f}<extra></extra>`});
  }
  // mixture bar drawn behind the member bar in the same slot: member is never larger
  const ordered = tr.filter((_, i) => i % 2 === 1).concat(tr.filter((_, i) => i % 2 === 0));
  draw($('tk-eff'), ordered, baseLayout({barmode: 'group', bargap: 0.22,
    yaxis: {...baseLayout().yaxis, type: 'log', title: {text: 'Effective solutions (log scale)', font: {color: cssColor('--mute'), size: 13}}}}));
}
function tkTable() {
  const envs = tkEnvs();
  const head = `<thead><tr><th>Task</th>${TK_DIFF.map(m => `<th>${esc(m.label)}<br>− single</th><th>${esc(m.label)}<br>− clones</th>`).join('')}</tr></thead>`;
  const cell = (m, d) => {
    if (!d) return '<td>—</td>';
    const [v, s] = d[m.id];
    let cls = '';
    if (s > 0 && Math.abs(v) >= 3 * s) cls = (v > 0) !== !!m.lower ? 'up' : 'down';
    return `<td class="${cls}">${v >= 0 ? '+' : '−'}${Math.abs(v).toFixed(3)}<span class="se">±${s.toFixed(3)}</span></td>`;
  };
  const rows = envs.map(e => `<tr><td>${esc(TK_ENV[e])}</td>${TK_DIFF.map(m => cell(m, tkDiff(e, 'single')) + cell(m, tkDiff(e, 'clones'))).join('')}</tr>`);
  $('tk-diffs').innerHTML = `<div class="scroll"><table class="stack">${head}<tbody>${rows.join('')}</tbody></table></div>`;
}
function tkDraw() { if (!TK) return; tkBars(); tkEff(); tkTable(); }
async function tkBoot() {
  $('tk-metric').innerHTML = TK_METRICS.map(m => `<option value="${m.id}">${esc(m.label)}</option>`).join('');
  $('tk-legend').innerHTML = TK_ARMS.map(a => `<span><i style="background:${a.c}"></i>${esc(a.label)}</span>`).join('');
  $('tk-metric').addEventListener('change', tkBars);
  $('tk-steps').addEventListener('click', e => {
    const b = e.target.closest('button[data-s]'); if (!b) return;
    tkSteps = +b.dataset.s;
    for (const x of $('tk-steps').querySelectorAll('button')) x.setAttribute('aria-pressed', String(x === b));
    tkDraw();
  });
  try {
    const r = await fetch('thickets.json', {cache: 'no-cache'});
    if (!r.ok) throw new Error('HTTP ' + r.status);
    TK = await r.json();
  } catch (e) { $('tk-plot').innerHTML = `<p class="empty">Could not load thickets.json (${esc(e.message)}).</p>`; return; }
  tkDraw();
  if (location.hash === '#thickets') $('thickets').scrollIntoView();
}

// ---------- boot ----------
async function boot() {
  let res;
  try {
    res = await fetch('bench.json', {cache: 'no-cache'});
    if (!res.ok) throw new Error('HTTP ' + res.status);
    D = await res.json();
  } catch (e) { $('asof').textContent = 'Could not load bench.json (' + e.message + ').'; return; }
  prep();
  if (SAVED === null) for (const m of methods) if (DEFAULT_HIDDEN_FAMILIES.has(m.family)) hidden.add(m.method);
  paintAlgos();
  asOf(res.headers.get('Last-Modified'));
  findings();
  const frOpt = ps => ps.filter(({t, bb}) => FR().some(f => f.task === t && f.base === bb.base))
    .map(({t, bb}) => `<option value="${esc(t)}|${esc(bb.base)}">${esc(tlabel(t))} · ${esc(bb.base)} (β=${bb.tuned_kl})</option>`).join('');
  $('fr-base').innerHTML = coreList().length ? `<optgroup label="Core suite">${frOpt(coreList())}</optgroup><optgroup label="Backup set">${frOpt(backupList())}</optgroup>` : frOpt(backupList());
  $('fr-base').selectedIndex = 0;
  $('fr-base').addEventListener('change', frPlot);
  $('regime').addEventListener('click', e => { const b = e.target.closest('button[data-r]'); if (b && b.dataset.r !== REG) setRegime(b.dataset.r); });
  for (const x of $('regime').querySelectorAll('button')) x.setAttribute('aria-pressed', String(x.dataset.r === REG));
  for (const el of document.querySelectorAll('.refname')) el.textContent = refName();
  $('findings-tkl').hidden = REG !== 'tkl'; $('findings').hidden = REG === 'tkl';
  $('bq-metric').innerHTML = bqMetrics().map(m => `<option value="${m.id}">${esc(m.label)}</option>`).join('');
  chips(); wireChips(); wireLbSort();
  wireBackup($('lb-host'), 'lb'); wireBackup($('pk-host'), 'pk', passk);
  leaderboard();
  $('bq-metric').addEventListener('change', baseQuality);
  $('bs-metric').addEventListener('change', bonusStrength);
  plotsAll();
  const themeObs = new MutationObserver(plotsAll);
  themeObs.observe(document.documentElement, {attributes: true, attributeFilter: ['data-theme']});
  matchMedia('(prefers-color-scheme: dark)').addEventListener('change', plotsAll);
  let rw = document.querySelector('main').clientWidth, raf = 0;
  const ro = new ResizeObserver(() => { const w = document.querySelector('main').clientWidth; if (w === rw) return; rw = w; cancelAnimationFrame(raf); raf = requestAnimationFrame(plotsAll); });
  ro.observe(document.querySelector('main'));
  if (location.hash) { const el = document.getElementById(location.hash.slice(1)); if (el) el.scrollIntoView(); }
}
boot();
tkBoot();
}
