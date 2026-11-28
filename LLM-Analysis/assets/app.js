/* vLLM-Ascend · DeepSeek-V4.1 推理分析
 * 数据来自 assets/data.js（由源码与公开规格生成）。
 * 约定：所有耗时/吞吐都是 roofline 估算，不是 NPU 实测；页面上用 amber 标注。
 */
(function () {
  'use strict';
  const D = window.DATA || {};
  const M = D.model || {};
  const $ = (s, r) => (r || document).querySelector(s);
  const $$ = (s, r) => Array.from((r || document).querySelectorAll(s));
  const nf = (v, d = 1) => (v == null || !isFinite(v) ? '—' : Number(v).toFixed(d));
  const gi = (v) => (v == null ? '—' : v.toFixed(v >= 100 ? 0 : 1));
  const esc = (s) => String(s == null ? '' : s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

  /* ---------------- tabs ---------------- */
  const pages = $$('.tabs button');
  const panels = $$('.stage > section.page');
  function showTab(name) {
    pages.forEach((b) => b.setAttribute('aria-selected', String(b.dataset.page === name)));
    panels.forEach((p) => (p.hidden = p.id !== 'page-' + name));
    if (history.replaceState) history.replaceState(null, '', '#' + name);
  }
  pages.forEach((b) => b.addEventListener('click', () => showTab(b.dataset.page)));
  const initial = (location.hash || '').replace('#', '');
  if (initial && pages.some((b) => b.dataset.page === initial)) showTab(initial);

  if (D.meta) {
    $('#meta-commit').textContent = D.meta.commit || '';
    $('#foot-build').textContent = 'build ' + (D.meta.build || '');
  }

  /* ---------------- roofline engine ---------------- */
  const HW = {};
  (D.hw || []).forEach((h) => (HW[h.name] = h));
  const DEV = () => HW[D.defaultDevice] || (D.hw || [])[0] || { name: 'Ascend', hbm_gb: 64, bw_tbps: 1.6, bf16_tflops: 300 };

  const QUANT = {
    bf16: { w: 2, a: 2, name: 'BF16' },
    w8a8: { w: 1, a: 1, name: 'W8A8 · INT8' },
    w4a8: { w: 0.5, a: 1, name: 'W4A8' },
    mxfp8: { w: 1, a: 1, name: 'MXFP8' },
    int8: { w: 1, a: 1, name: 'INT8' },
    fp8: { w: 1, a: 1, name: 'FP8' },
  };

  // 每层权重参数量（按模块），TP/EP 分片规则见 D.sharding
  function layerParams(cfg) {
    const h = cfg.hidden, ql = cfg.q_lora_rank || 0, kvl = cfg.kv_lora_rank;
    const nh = cfg.num_attention_heads, qn = cfg.qk_nope_head_dim, qr = cfg.qk_rope_head_dim, vh = cfg.v_head_dim;
    const attn = {
      q_a_proj: h * ql, q_b_proj: ql * nh * (qn + qr), kv_a_proj: h * (kvl + qr),
      kv_b_proj: kvl * nh * (qn + vh), o_proj: nh * vh * h,
    };
    const moe = {
      gate: h * cfg.n_routed_experts,
      experts: cfg.n_routed_experts * 3 * h * cfg.moe_intermediate_size,
      shared: (cfg.n_shared_experts || 0) * 3 * h * cfg.moe_intermediate_size,
    };
    const dense = { mlp: 3 * h * (cfg.intermediate_size || 0) };
    return { attn, moe, dense };
  }

  function weightBytes(dp, tp, ep, quantKey) {
    const cfg = M;
    const q = QUANT[quantKey] || QUANT.w8a8;
    const L = layerParams(cfg);
    const sum = (o) => Object.values(o).reduce((a, b) => a + b, 0);
    const attnP = sum(L.attn) / Math.max(1, tp);
    const moeP = L.moe.gate / Math.max(1, ep) + L.moe.experts / Math.max(1, ep) + L.moe.shared / Math.max(1, tp);
    const denseP = L.dense.mlp / Math.max(1, tp);
    const perLayerTok = cfg.num_dense_layers || 0;
    const moeLayers = cfg.num_hidden_layers - perLayerTok;
    const perRankParams =
      attnP * cfg.num_hidden_layers + moeP * moeLayers + denseP * perLayerTok +
      (cfg.vocab_size * cfg.hidden) / Math.max(1, tp) * (cfg.tie_word_embeddings ? 1 : 2);
    return perRankParams * q.w;
  }

  function kvBytesPerToken(dtypeKey) {
    const q = QUANT[dtypeKey] || QUANT.bf16;
    const cfg = M;
    // MLA: 每 token 缓存 k_pe + c_kv(latent)，按 vllm-ascend 的 MLA cache 口径
    // MLA 的 latent（num_kv_heads=1）不做 TP 切分，每卡一份；另加 indexer.k_cache（128 维 INT8）与 SWA 窗口
    const mla = (cfg.kv_lora_rank + cfg.qk_rope_head_dim) * q.w;
    // → 512 + 64 = 576 元素/token/层
    const indexer = 128 * 1 + (cfg.index_head_dim ? 2 : 0);
    const swa = (cfg.kv_lora_rank + cfg.qk_rope_head_dim) * q.w; // sliding window 内额外一份
    return (mla + indexer) * cfg.num_hidden_layers + swa;
  }

  function decodeStepMs(dev, ctx, bs, quantKey, tp, ep) {
    const q = QUANT[quantKey] || QUANT.w8a8;
    const full = weightBytes(1, tp, ep, quantKey);          // 每 rank 全量权重
    const expertsPerRank = M.n_routed_experts / ep;
    const frac = Math.min(1, (bs * M.num_experts_per_tok) / Math.max(1, expertsPerRank));
    const wBytes = full * frac;                              // 小 batch 只读被路由到的 expert
    const selCtx = Math.min(ctx, (M.index_topk || 512) + (M.sliding_window || 128));
    const kv = kvBytesPerToken('bf16') * selCtx * bs;        // DSA 只读 top-k + 滑窗
    const bytes = wBytes + kv;
    const bw = (dev.bw_tbps || 1.6) * 1e12 * 0.62; // 有效带宽系数
    const tMem = (bytes / bw) * 1e3;
    const flops = 2 * activeParams(tp, ep) * (bs || 1); // token 级 GEMM 的 FLOPs 近似
    const tComp = (flops / ((dev.bf16_tflops || 300) * 1e12 * 0.35)) * 1e3;
    const tComm = commMs(tp, ep);
    return { tMem, tComp, tComm, total: Math.max(tMem, tComp) + tComm, bytes };
  }

  function activeParams(tp, ep) {
    const L = layerParams(M);
    const sum = (o) => Object.values(o).reduce((a, b) => a + b, 0);
    const attnP = sum(L.attn) / Math.max(1, tp);
    const moeP = L.moe.gate / Math.max(1, ep) + (L.moe.experts * (M.num_experts_per_tok / M.n_routed_experts)) / Math.max(1, ep) + L.moe.shared / Math.max(1, tp);
    return attnP * M.num_hidden_layers + moeP * (M.num_hidden_layers - (M.num_dense_layers || 0)) + (L.dense.mlp / Math.max(1, tp)) * (M.num_dense_layers || 0);
  }

  function commMs(tp, ep) {
    // 经验值：单次 AllReduce / AllToAll 时延（us），仅用于量级对比
    const ar = 18 + 12 * Math.log2(Math.max(2, tp)) ** 2;
    const a2a = 26 + 16 * Math.log2(Math.max(1, ep)) ** 2;
    return (2 * ar + 2 * a2a) / 1000;
  }

  /* ---------------- 1. operator diagram ---------------- */
  const KIND = { attn: 'k-attn', moe: 'k-moe', comm: 'k-comm', norm: 'k-norm', cache: 'k-cache', out: 'k-out' };
  let curPhase = 'decode', curView = 'flow', selId = null;

  function renderOps() {
    const svg = $('#ops-svg');
    const g = (D.ops || {})[curPhase];
    svg.innerHTML = '';
    if (!g) { svg.innerHTML = '<text x="40" y="60" fill="#8ea7b9">缺少数据</text>'; return; }
    const showShapes = $('#ops-shapes').checked;
    const showPct = $('#ops-share').checked;
    if (showPct) {
      const T = curPhase === 'decode' ? 1 : 8192;
      const dev = DEV();
      const bw = (dev.bw_tbps || 1.6) * 1e12 * 0.62;
      const fl = (dev.bf16_tflops || 300) * 1e12 * 0.35;
      const wq = (QUANT.w8a8 || { w: 1 }).w;
      const ms = (g.nodes || []).map((n) => {
        if (n.kind === 'comm') {
          const nm = (n.name || '').toLowerCase();
          if (nm.includes('dispatch') || nm.includes('combine')) return commMs(1, 16) / 2;
          return commMs(8, 16);
        }
        const p = n.p || 0, b = n.b || 0;
        return (p * wq + b * T) / bw * 1e3 + (p * 2 * T) / fl * 1e3;
      });
      const sum = ms.reduce((a, c) => a + c, 0) || 1;
      g.nodes.forEach((n, i) => (n.pct = (ms[i] / sum) * 100));
    }
    const NS = 'http://www.w3.org/2000/svg';
    const mk = (t, attrs, txt) => {
      const e = document.createElementNS(NS, t);
      for (const k in attrs || {}) e.setAttribute(k, attrs[k]);
      if (txt != null) e.textContent = txt;
      return e;
    };

    (g.lanes || []).forEach((ln) => {
      const r = mk('rect', { class: 'lane', x: ln.x, y: ln.y, width: ln.w, height: ln.h, rx: 14 });
      svg.appendChild(r);
      svg.appendChild(mk('text', { class: 'lane-title', x: ln.x + 18, y: ln.y + 26 }, ln.title));
      if (ln.sub) svg.appendChild(mk('text', { class: 'lane-sub', x: ln.x + 18, y: ln.y + 46 }, ln.sub));
    });

    // wires first (under nodes)
    (g.wires || []).forEach((w) => {
      const a = g.nodes.find((n) => n.id === w[0]), b = g.nodes.find((n) => n.id === w[1]);
      if (!a || !b) return;
      const x1 = a.x + a.w, y1 = a.y + a.h / 2, x2 = b.x, y2 = b.y + b.h / 2;
      const mid = (x1 + x2) / 2;
      const p = mk('path', {
        class: 'wire' + (w[2] === 'hot' ? ' hot' : ''),
        d: `M${x1},${y1} C${mid},${y1} ${mid},${y2} ${x2},${y2}`,
        'marker-end': 'url(#arw)',
      });
      svg.appendChild(p);
      if (showShapes && w[3]) {
        svg.appendChild(mk('text', { class: 'shape-label', x: mid - 10, y: (y1 + y2) / 2 - 6 }, w[3]));
      }
    });

    const defs = mk('defs', {});
    defs.innerHTML = '<marker id="arw" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="#4d7893"/></marker>';
    svg.appendChild(defs);

    (g.nodes || []).forEach((n) => {
      const grp = mk('g', { class: 'node ' + (KIND[n.kind] || '') + (selId === n.id ? ' sel' : ''), 'data-id': n.id });
      grp.appendChild(mk('rect', { x: n.x, y: n.y, width: n.w, height: n.h, rx: 9 }));
      const lines = [];
      lines.push(mk('text', { class: 'n-name', x: n.x + 8, y: n.y + 16 }, n.name));
      if (n.sub) lines.push(mk('text', { class: 'n-shape', x: n.x + 8, y: n.y + 31, style: 'fill:#7fa6bb;font-size:9px' }, n.sub));
      if (showShapes && n.shape) lines.push(mk('text', { class: 'n-shape', x: n.x + 8, y: n.y + (n.sub ? 45 : 31) }, n.shape));
      if (showPct && n.pct != null) {
        lines.push(mk('text', { class: 'n-pct', x: n.x + 8, y: n.y + n.h - 7 }, nf(n.pct, 1) + '%'));
      }
      lines.forEach((l) => grp.appendChild(l));
      grp.addEventListener('click', () => { selId = n.id; renderOps(); showOpDetail(n); });
      svg.appendChild(grp);
      // 自动缩字号：浏览器里用真实排版宽度，避免长算子名溢出
      if (typeof grp.getBBox === 'function') {
        Array.from(grp.querySelectorAll('text')).forEach((t) => {
          let fs = parseFloat(t.getAttribute('font-size') || getComputedStyle(t).fontSize) || 11;
          let guard = 0;
          while (t.getComputedTextLength && t.getComputedTextLength() > n.w - 14 && fs > 7.5 && guard++ < 12) {
            fs -= 0.5;
            t.setAttribute('font-size', fs + 'px');
          }
        });
      }
    });
  }

  function showOpDetail(n) {
    const box = $('#ops-detail');
    const rows = [
      ['调用', n.call ? `<code>${esc(n.call)}</code>` : null],
      ['输入', n.in], ['输出', n.out], ['shape', n.shape], ['源码', n.src ? `<code>${esc(n.src)}</code>` : null],
      ['公式', n.formula ? `<code>${esc(n.formula)}</code>` : null], ['说明', n.note],
      ['估算占比', n.pct != null ? nf(n.pct, 2) + '% · ' + (n.kind === 'comm' ? '通信' : 'roofline') : null],
    ].filter((r) => r[1]);
    box.innerHTML = `<h3>${esc(n.name)}${n.sub ? ' · ' + esc(n.sub) : ''}</h3>` +
      `<dl class="kv">${rows.map((r) => `<dt>${r[0]}</dt><dd>${r[1]}</dd>`).join('')}</dl>`;
  }

  $$('[data-phase]').forEach((b) => b.addEventListener('click', () => {
    curPhase = b.dataset.phase; $$('[data-phase]').forEach((x) => x.classList.toggle('on', x === b)); renderOps();
  }));
  $$('[data-view]').forEach((b) => b.addEventListener('click', () => {
    curView = b.dataset.view; $$('[data-view]').forEach((x) => x.classList.toggle('on', x === b));
    renderOps();
  }));
  ['#ops-shapes', '#ops-share'].forEach((s) => $(s).addEventListener('change', renderOps));
  renderOps();

  /* ---------------- 2. KV cache ---------------- */
  function renderKV() {
    const hbm = +$('#kv-hbm').value || 64;
    const dtype = $('#kv-dtype').value;
    const tp = Math.max(1, +$('#kv-tp').value || 1);
    const q = QUANT[dtype] || QUANT.bf16;
    const cfg = M;
    const blk = (D.kv && D.kv.block_size) || 128;
    const rows = (D.kv && D.kv.tensors) || [];
    const body = $('#kv-body');
    const groups = {};
    rows.forEach((r) => {
      (groups[r.group] = groups[r.group] || []).push(r);
    });
    body.innerHTML = Object.entries(groups).map(([gname, list]) => {
      const items = list.map((t) => {
        // per-token bytes: 以元素数 × 精度
        const elems = t.elems_per_token != null ? t.elems_per_token : null;
        const bpt = elems != null ? elems * q.w : null;
        const perBlock = bpt != null ? bpt * blk : null;
        return `<div class="tensor"><span>${esc(t.tensor)} <small>${esc(t.dtype || '')}</small></span>
          <span>${bpt != null ? gi(bpt / 1024) + ' KB/token' : '—'}${perBlock != null ? ' · ' + gi(perBlock / 1024) + ' KB/block' : ''}</span></div>`;
      }).join('');
      return `<div class="kvgroup"><h4>${esc(gname)} <span class="pill">${list.length} tensor</span></h4>${items}
        <p class="note">${esc(list[0].note || '')}</p></div>`;
    }).join('');

    const perTok = kvBytesPerToken(dtype);
    const usable = Math.max(0, (hbm - (M.weight_gib_default || 0)) ) * 1024 ** 3 * 0.85;
    const toks = perTok > 0 ? usable / perTok : 0;
    $('#kv-formula').innerHTML = `<h3>口径</h3>
      <div class="row"><span class="r-l">block_size</span><span class="r-r">${blk}</span></div>
      <div class="row"><span class="r-l">每 token KV（全层，未切 TP）</span><span class="r-r">${gi(kvBytesPerToken(dtype) / 1024)} KB</span></div>
      <div class="row"><span class="r-l">每 token KV（MLA 不切 TP，单卡一份）</span><span class="r-r">${gi(perTok / 1024)} KB</span></div>
      <div class="row"><span class="r-l">单卡可放 token（扣权重后 * 0.85）</span><span class="r-r">${Math.round(toks).toLocaleString()}</span></div>
      <p class="note">${esc((D.kv && D.kv.note) || '')}</p>`;
  }
  ['#kv-hbm', '#kv-dtype', '#kv-tp'].forEach((s) => $(s).addEventListener('input', renderKV));
  renderKV();

  /* ---------------- 3. memory calculator ---------------- */
  function renderMem() {
    const hbm = +$('#mem-hbm').value || 64;
    const dp = Math.max(1, +$('#mem-dp').value || 1);
    const tp = Math.max(1, +$('#mem-tp').value || 1);
    const ep = Math.max(1, +$('#mem-ep').value || 1);
    const quant = $('#mem-quant').value;
    const util = (+$('#mem-util').value || 85) / 100;
    const reserve = +$('#mem-reserve').value || 0;
    const q = QUANT[quant] || QUANT.w8a8;

    const wB = weightBytes(dp, tp, ep, quant);
    const wGiB = wB / 1024 ** 3;
    const budget = hbm * util - reserve;
    const kvGiB = Math.max(0, budget - wGiB);
    const perTok = kvBytesPerToken('bf16');
    const tokens = perTok > 0 ? (kvGiB * 1024 ** 3) / perTok : 0;
    const ctx = 32768;

    $('#mem-cards').innerHTML = [
      card('单 rank 权重', gi(wGiB) + ' GiB', `${nf(wGiB * 1024, 0)} MB · ${q.name}`),
      card('可分配 KV', gi(kvGiB) + ' GiB', `${gi(kvGiB * 1024, 0)} MB`),
      card('等效上下文', Math.round(tokens).toLocaleString() + ' tok', `按单请求占满；${Math.floor(tokens / ctx)} 路 × ${ctx / 1024}K`),
    ].join('');

    const parts = [
      ['权重', wGiB, '#58aaff'],
      ['KV cache', Math.max(0, kvGiB), '#36d8d2'],
      ['预留', reserve, '#a77bff'],
    ];
    const total = hbm * util;
    $('#mem-bar').innerHTML = parts.map(([n, v, c]) => `<span title="${n} ${gi(v)} GiB" style="width:${Math.max(0, (v / total) * 100)}%;background:${c}"></span>`).join('');
    $('#mem-legend').innerHTML = parts.map(([n, v, c]) => `<span><i style="background:${c}"></i>${n} ${gi(v)} GiB</span>`).join('') +
      `<span><i style="background:#0f2130;border:1px solid #29445a"></i>空闲 ${gi(hbm - total)} GiB</span>`;
    $('#mem-note').textContent = `每卡 ${hbm} GiB × 利用率 ${(util * 100).toFixed(0)}% = ${gi(total)} GiB 可用；DP${dp} / TP${tp} / EP${ep}。账上 ${gi(wGiB + kvGiB + reserve)} GiB。`;

    const L = layerParams(M);
    const rowsList = [
      ['Attention（MLA + DSA indexer）', Object.values(L.attn).reduce((a, b) => a + b, 0) / tp, M.num_hidden_layers],
      ['路由 gate', L.moe.gate / ep, M.num_hidden_layers - (M.num_dense_layers || 0)],
      ['Routed experts', L.moe.experts / ep, M.num_hidden_layers - (M.num_dense_layers || 0)],
      ['Shared expert', L.moe.shared / tp, M.num_hidden_layers - (M.num_dense_layers || 0)],
      ['Dense MLP', L.dense.mlp / tp, M.num_dense_layers || 0],
      ['Embedding + lm_head', (M.vocab_size * M.hidden) / tp, 1],
    ];
    $('#mem-rows').innerHTML = '<table><thead><tr><th>模块</th><th>参数 / rank</th><th>GiB</th><th>层数</th></tr></thead><tbody>' +
      rowsList.map(([n, p, l]) => `<tr><td>${esc(n)}</td><td class="mono">${(p * l / 1e9).toFixed(2)} B</td><td class="mono">${gi((p * l * q.w) / 1024 ** 3)}</td><td class="mono">${l}</td></tr>`).join('') +
      '</tbody></table>';

    function card(t, v, s2) {
      return `<article class="panel"><h3>${t}</h3><div style="font-size:26px;font-weight:800;color:var(--cyan)">${v}</div><p class="note">${s2}</p></article>`;
    }
  }
  ['#mem-hbm', '#mem-dp', '#mem-tp', '#mem-ep', '#mem-quant', '#mem-util', '#mem-reserve'].forEach((s) => $(s).addEventListener('input', renderMem));
  renderMem();

  /* ---------------- 4. P/D simulation ---------------- */
  function renderPD() {
    const inLen = +$('#pd-in').value || 16384;
    const outLen = +$('#pd-out').value || 1024;
    const ttftMax = +$('#pd-ttft').value || 2;
    const tpotMax = (+$('#pd-tpot').value || 20) / 1000;
    const pCards = +$('#pd-p').value || 8;
    const dCards = +$('#pd-d').value || 8;
    const dev = DEV();
    const tp = 8, ep = 16;

    const active = activeParams(tp, ep);
    const q = QUANT.w8a8;
    const bw = (dev.bw_tbps || 1.6) * 1e12 * 0.62;
    const flops = (dev.bf16_tflops || 300) * 1e12 * 0.35;
    // prefill: compute bound 2*P*T
    const prefillS = (2 * active * inLen) / flops + commMs(tp, ep) / 1000;
    const prefillPerCard = prefillS; // 已按 TP/EP 分片
    const ttft = prefillS * Math.ceil(inLen / (inLen || 1));
    // decode: memory bound
    const kvTok = kvBytesPerToken('bf16');
    const selCtx = Math.min(inLen + outLen, (M.index_topk || 512) + (M.sliding_window || 128));
    const decMs = (bs) => {
      const full = weightBytes(1, tp, ep, 'w8a8');
      const expertsPerRank = M.n_routed_experts / ep;
      const frac = Math.min(1, (bs * M.num_experts_per_tok) / Math.max(1, expertsPerRank));
      const bytes = full * frac + kvTok * selCtx * bs;
      return Math.max((bytes / bw) * 1e3, (2 * active * bs) / flops * 1e3) + commMs(tp, ep);
    };
    const maxBatchTPOT = (() => {
      let lo = 1, hi = 2048;
      for (let i = 0; i < 40; i++) {
        const mid = (lo + hi) / 2;
        if (decMs(mid) / 1000 <= tpotMax) lo = mid; else hi = mid;
      }
      return Math.max(1, Math.floor(lo));
    })();
    const maxBatchTTFT = (() => {
      let lo = 1, hi = 512;
      for (let i = 0; i < 30; i++) {
        const mid = (lo + hi) / 2;
        if ((prefillS * Math.ceil(mid / 64)) <= ttftMax) lo = mid; else hi = mid;
      }
      return Math.max(1, Math.floor(lo));
    })();
    const bs = Math.max(1, Math.min(maxBatchTPOT, maxBatchTTFT));
    const pQps = (pCards * bs) / prefillS;
    const dQps = (dCards * bs) / (outLen * decMs(bs) / 1000);
    const qps = Math.min(pQps, dQps);

    $('#pd-cards').innerHTML = [
      c('TTFT', (prefillS * 1000).toFixed(0) + ' ms', `输入 ${inLen} tok，单批`),
      c('TPOT', decMs(bs).toFixed(1) + ' ms', `batch ${bs}，含 KV 读`),
      c('端到端 QPS', qps.toFixed(1), `P 卡 ${pCards} / D 卡 ${dCards}，瓶颈 ${pQps < dQps ? 'P' : 'D'}`),
    ].join('');
    function c(t, v, s2) { return `<article class="panel"><h3>${t}</h3><div style="font-size:26px;font-weight:800;color:var(--amber)">${v}</div><p class="note">${s2}</p></article>`; }

    // chart: batch 1..128 → TPOT
    const W = 1600, H = 520, pad = { l: 70, r: 30, t: 30, b: 46 };
    const pts = [];
    let maxY = 0;
    for (let b = 1; b <= 128; b++) { const v = decMs(b); pts.push([b, v]); maxY = Math.max(maxY, v); }
    const x = (b) => pad.l + ((b - 1) / 127) * (W - pad.l - pad.r);
    const y = (v) => H - pad.b - (v / (maxY * 1.1)) * (H - pad.t - pad.b);
    const gridY = 5;
    let svg = '';
    for (let i = 0; i <= gridY; i++) {
      const v = (maxY * 1.1 * i) / gridY;
      svg += `<line x1="${pad.l}" x2="${W - pad.r}" y1="${y(v)}" y2="${y(v)}" stroke="#1d3446"/>`;
      svg += `<text x="${pad.l - 10}" y="${y(v) + 4}" text-anchor="end" fill="#6c8598" font-size="11">${v.toFixed(0)}</text>`;
    }
    [1, 16, 32, 48, 64, 80, 96, 112, 128].forEach((b) => {
      svg += `<text x="${x(b)}" y="${H - pad.b + 20}" text-anchor="middle" fill="#6c8598" font-size="11">${b}</text>`;
    });
    svg += `<path d="${pts.map((p, i) => (i ? 'L' : 'M') + x(p[0]) + ',' + y(p[1])).join('')}" fill="none" stroke="#36d8d2" stroke-width="2.2"/>`;
    svg += `<line x1="${pad.l}" x2="${W - pad.r}" y1="${y(tpotMax * 1000)}" y2="${y(tpotMax * 1000)}" stroke="#ffc066" stroke-dasharray="6 5"/>`;
    svg += `<text x="${W - pad.r}" y="${y(tpotMax * 1000) - 8}" text-anchor="end" fill="#ffc066" font-size="11">TPOT 上限 ${(tpotMax * 1000).toFixed(0)} ms</text>`;
    svg += `<line x1="${x(bs)}" x2="${x(bs)}" y1="${pad.t}" y2="${H - pad.b}" stroke="#a77bff" stroke-dasharray="4 4"/>`;
    svg += `<text x="${x(bs) + 6}" y="${pad.t + 14}" fill="#a77bff" font-size="11">batch ${bs}</text>`;
    svg += `<text x="${W / 2}" y="${H - 8}" text-anchor="middle" fill="#8ea7b9" font-size="12">batch size（每 D 实例）</text>`;
    $('#pd-chart').innerHTML = svg;
    $('#pd-note').textContent = `P 侧 ${(prefillS * 1000).toFixed(0)} ms/批，D 侧 ${decMs(bs).toFixed(1)} ms/步；QPS = min(P, D) = ${qps.toFixed(1)}。全部为 roofline 估算。`;
  }
  ['#pd-in', '#pd-out', '#pd-ttft', '#pd-tpot', '#pd-p', '#pd-d'].forEach((s) => $(s).addEventListener('input', renderPD));
  renderPD();

  /* ---------------- 5. card comparison ---------------- */
  function renderCards() {
    const bs = +$('#cards-bs').value || 32;
    const ctx = +$('#cards-ctx').value || 32768;
    const rows = (D.hw || []).map((d) => {
      const r = decodeStepMs(d, ctx, bs, 'w8a8', 8, 16);
      const fits = weightBytes(1, 8, 16, 'w8a8') / 1024 ** 3 < d.hbm_gb * 0.85;
      return { d, r, fits };
    });
    const max = Math.max(...rows.map((x) => x.r.total));
    $('#cards-body').innerHTML = `<div class="panel"><table><thead><tr><th>设备</th><th>HBM</th><th>带宽</th><th>BF16</th><th>算力时间</th><th>访存时间</th><th>通信</th><th>单步合计</th><th>相对</th><th>权重放得下</th></tr></thead><tbody>` +
      rows.map(({ d, r, fits }) => `<tr><td><b>${esc(d.name)}</b><br><small style="color:var(--dim)">${esc(d.note || '')}</small></td>
        <td class="mono">${d.hbm_gb} GiB</td><td class="mono">${d.bw_tbps} TB/s</td><td class="mono">${d.bf16_tflops} TF</td>
        <td class="mono">${r.tComp.toFixed(2)} ms</td><td class="mono">${r.tMem.toFixed(2)} ms</td><td class="mono">${r.tComm.toFixed(2)} ms</td>
        <td class="mono" style="color:var(--cyan)">${r.total.toFixed(2)} ms</td>
        <td><div style="height:8px;background:#122636;border-radius:4px"><div style="height:8px;width:${(r.total / max) * 100}%;background:linear-gradient(90deg,#36d8d2,#58aaff);border-radius:4px"></div></div></td>
        <td>${fits ? '✓' : '<span style="color:var(--red)">✗</span>'}</td></tr>`).join('') + '</tbody></table>' +
      `<p class="note">batch ${bs}、上下文 ${ctx} tok、W8A8、TP8/EP16。单步时间 = max(算力, 访存) + 通信；系数：带宽 62%、算力 35%。</p></div>`;
  }
  ['#cards-bs', '#cards-ctx'].forEach((s) => $(s).addEventListener('input', renderCards));
  renderCards();

  /* ---------------- 6. pipeline ---------------- */
  function renderPipe() {
    const phase = $('#pipe-phase').value;
    const tp = +$('#pipe-tp').value || 8, ep = +$('#pipe-ep').value || 16;
    const dev = DEV();
    const W = 1600, H = 760, pad = { l: 40, r: 30, t: 30, b: 30 };
    const segs = ((D.pipe || {})[phase] || []).map((s) => {
      const ms = s.ms != null ? s.ms : 0;
      return { ...s, ms };
    });
    const total = segs.reduce((a, b) => a + b.ms, 0) || 1;
    let x = pad.l;
    const rows = [];
    let svg = `<text x="${pad.l}" y="18" fill="#8ea7b9" font-size="12">${phase === 'decode' ? 'Decode 单步' : 'Prefill 单批'} · 合计 ${total.toFixed(1)} ms（roofline）· TP${tp} / EP${ep}</text>`;
    const y = 60, h = 46;
    segs.forEach((s) => {
      const w = (s.ms / total) * (W - pad.l - pad.r);
      const color = s.kind === 'comm' ? '#62d993' : s.kind === 'attn' ? '#a77bff' : s.kind === 'moe' ? '#ffc066' : '#58aaff';
      svg += `<rect x="${x}" y="${y}" width="${Math.max(1, w)}" height="${h}" rx="4" fill="${color}" opacity=".78" stroke="#0a1621"/>`;
      if (w > 46) svg += `<text x="${x + 5}" y="${y + 18}" fill="#04121a" font-size="10.5">${esc(s.name)}</text>`;
      if (w > 46) svg += `<text x="${x + 5}" y="${y + 34}" fill="#04121a" font-size="10" font-family="monospace">${s.ms.toFixed(1)}ms</text>`;
      rows.push({ ...s, w });
      x += w;
    });
    // legend
    const leg = [['compute', '#58aaff'], ['attn', '#a77bff'], ['moe', '#ffc066'], ['comm', '#62d993']];
    leg.forEach(([n, c], i) => {
      svg += `<rect x="${pad.l + i * 120}" y="${y + h + 16}" width="10" height="10" rx="2" fill="${c}"/>`;
      svg += `<text x="${pad.l + i * 120 + 16}" y="${y + h + 25}" fill="#8ea7b9" font-size="11">${n}</text>`;
    });
    // per-op table
    $('#pipe-table').innerHTML = '<div class="panel"><h3>分段</h3><table><thead><tr><th>算子</th><th>类别</th><th>时间</th><th>占比</th></tr></thead><tbody>' +
      rows.map((r) => `<tr><td class="mono">${esc(r.name)}</td><td>${r.kind}</td><td class="mono">${r.ms.toFixed(2)} ms</td><td class="mono">${((r.ms / total) * 100).toFixed(1)}%</td></tr>`).join('') + '</tbody></table></div>';
    $('#pipe-svg').innerHTML = svg;
  }
  ['#pipe-phase', '#pipe-tp', '#pipe-ep'].forEach((s) => $(s).addEventListener('input', renderPipe));
  renderPipe();

  /* ---------------- 7. sources ---------------- */
  function renderSources() {
    $('#src-code').innerHTML = ((D.sources) || []).map((s) =>
      `<div class="row"><span class="r-l"><a href="${s.url}" target="_blank" rel="noopener">${esc(s.label)}</a></span><span class="r-r">${esc(s.note || '')}</span></div>`).join('');
    $('#src-sessions').innerHTML = ((D.sessions) || []).map((s) =>
      `<div class="row"><span class="r-l"><a href="${s.url}" target="_blank" rel="noopener">${esc(s.label)}</a><br><small style="color:var(--dim)">${esc(s.note || '')}</small></span></div>`).join('');
  }
  renderSources();
})();
