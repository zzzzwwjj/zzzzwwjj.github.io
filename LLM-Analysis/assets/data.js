/* 数据层：vLLM-Ascend / DeepSeek-V4.1
 * 口径：
 *  - 模型结构、算子名、shape、KV cache 全部来自 vllm-ascend 源码与 DeepSeek-V4.1-Flash config.json
 *  - 硬件参数是公开规格，未在本机核实（confidence 标注）
 *  - 耗时/吞吐是 roofline 估算，不是实测
 */
window.DATA = (function () {
  const cfg = {
    name: 'DeepSeek-V4.1-Flash',
    hidden: 5120,
    num_hidden_layers: 40,
    num_dense_layers: 0,
    num_attention_heads: 64,
    head_dim: 512,
    v_head_dim: 512,
    kv_lora_rank: 512,
    q_lora_rank: 1280,
    o_lora_rank: 1024,
    o_groups: 8,
    qk_rope_head_dim: 64,
    qk_nope_head_dim: 448,
    n_routed_experts: 384,
    n_shared_experts: 1,
    num_experts_per_tok: 6,
    moe_intermediate_size: 2304,
    intermediate_size: 0,
    vocab_size: 129280,
    index_n_heads: 32,
    index_head_dim: 128,
    index_topk: 512,
    sliding_window: 128,
    num_nextn_predict_layers: 3,
    dspark_block_size: 5,
    hc_mult: 4,
    tie_word_embeddings: false,
    weight_gib_default: 20,
  };

  // 每 rank 参数量（W 元组按 TP/EP 分片），由 cfg 推出来，供显存/仿真复用
  const A = 1e9;

  const hw = [
    { name: 'Ascend 910B3 · A2', hbm_gb: 64, bw_tbps: 1.6, bf16_tflops: 313, confidence: 'public_spec', note: 'HBM2e 64G，官方 BF16 313 TFLOPS（未在本机核实）' },
    { name: 'Ascend 910B4 · A2', hbm_gb: 32, bw_tbps: 0.8, bf16_tflops: 280, confidence: 'public_spec', note: '32G 版本，带宽/算力按同代折算（未核实）' },
    { name: 'Ascend 910_93 · A3', hbm_gb: 128, bw_tbps: 3.2, bf16_tflops: 752, confidence: 'public_spec', note: 'A3 超节点用的 910_93，规格为公开资料（未核实）' },
    { name: 'Ascend A5', hbm_gb: 141, bw_tbps: 4.0, bf16_tflops: 1000, confidence: 'unverified', note: '仓库里出现 A5 打包 cache 路径，公开规格不足，仅占位' },
  ];

  const sources = [
    { label: 'models/deepseek_v41/model.py', url: 'https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/models/deepseek_v41/model.py', note: '层结构 / HC / engram / MTP' },
    { label: 'models/deepseek_v41/cache_config.py', url: 'https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/models/deepseek_v41/cache_config.py', note: 'long_kv_cache / indexer.k_cache / SWA cache' },
    { label: 'attention/dsa_v41.py', url: 'https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/attention/dsa_v41.py', note: 'DSA 前向与 cache 读写' },
    { label: 'attention/attention_v1.py', url: 'https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/attention/attention_v1.py', note: 'block_size = 128' },
    { label: 'ops/fused_moe/moe_comm_method.py', url: 'https://github.com/vllm-project/vllm-ascend/tree/main/vllm_ascend/ops/fused_moe', note: 'dispatch / combine / GMM' },
    { label: 'DeepSeek-V4.1-Flash config.json', url: 'https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash', note: '超参与量化配置' },
  ];

  const sessions = [
    { label: 'S1 · 算子框图', url: 'https://chatgpt.com/s/cx_6af6c665a0f081919c6c5501ba805601', note: '从 profiling 出发画 prefill/decode 框图，逐步补 MoE/通信/shape' },
    { label: 'S2 · KV cache 与显存', url: 'https://chatgpt.com/s/cx_6af6c5362cd4819199e43e78644f4be2', note: '一行一 tensor、一列一 group；显存计算器' },
    { label: 'S4 · P/D 仿真', url: 'https://chatgpt.com/s/cx_6af6c54275048191967759e00e5f00c3', note: 'TTFT/TPOT 约束下的纯 P / 纯 D 仿真' },
    { label: 'S5 · 850 vs 850E', url: 'https://chatgpt.com/s/cx_6af6c5481cf4819180dbe011d043269f', note: '卡型对比与算子耗时曲线' },
    { label: 'S6 · Top10 曲线', url: 'https://chatgpt.com/s/cx_6af6c67de29c81918ca4bf075cc59a38', note: 'batch 扫描与 Top 算子' },
    { label: 'S7 · 满层 ITL', url: 'https://chatgpt.com/s/cx_6af6c51101fc8191ad8e9754d35e47ff', note: '满层 MTP5 的 ITL 曲线' },
  ];

  /* ---------- 算子图 ----------
   * p: 每 rank 参数量（用于 roofline 权重访存）
   * b: 每 token 额外读写字节（激活/KV，用于 roofline 访存）
   * kind: compute | attn | moe | comm | norm | cache | out
   */
  const H = cfg.hidden, L = cfg.num_hidden_layers, TP = 8, EP = 16;
  const nh = cfg.num_attention_heads;
  const qA = H * cfg.q_lora_rank;
  const qB = cfg.q_lora_rank * nh * (cfg.head_dim + cfg.qk_rope_head_dim);
  const kvA = H * (cfg.kv_lora_rank + cfg.qk_rope_head_dim);
  const kvB = cfg.kv_lora_rank * nh * (cfg.head_dim + cfg.v_head_dim);
  const oP = nh * cfg.v_head_dim * cfg.o_lora_rank + cfg.o_lora_rank * H;
  const gate = H * cfg.n_routed_experts;
  const experts = cfg.n_routed_experts * 3 * H * cfg.moe_intermediate_size;
  const shared = cfg.n_shared_experts * 3 * H * cfg.moe_intermediate_size;
  const idx = cfg.index_n_heads * cfg.index_head_dim * H;

  function N(id, name, sub, x, y, w, h, kind, extra) {
    return Object.assign({ id, name, sub, x, y, w, h, kind }, extra || {});
  }

  const decode = {
    lanes: [
      { x: 30, y: 70, w: 1540, h: 210, title: '① 输入 + Attention · MLA + DSA（每层第一段）', sub: 'hidden 5120 · 64 heads · head_dim 512 · rope 64 · index_topk 512' },
      { x: 30, y: 340, w: 1540, h: 240, title: '② MoE · 384 routed / 6 active + 1 shared', sub: 'EP16 分片 · dispatch/combine AllToAll · GMM + SwiGLU' },
      { x: 30, y: 640, w: 1540, h: 230, title: '③ 残差 / 通信 / 输出', sub: 'HC post · TP AllReduce · lm_head · DSpark MTP · ACL Graph 回放' },
    ],
    nodes: [
      N('embed', 'embed_tokens', 'VocabParallel', 40, 130, 130, 56, 'cache', { p: (cfg.vocab_size * H) / TP, b: H * 2, call: 'VocabParallelEmbedding.forward', src: 'models/deepseek_v41/model.py:1177', note: '只在整次 forward 开头做一次，不是每层；词表按 TP 切分。engram 层（1、14）还会额外查 Engram 大表。' }),
      N('hc_pre', 'npu_hc_pre_v3', 'HC 混合', 190, 130, 120, 56, 'norm', { p: H * cfg.hc_mult, b: H * cfg.hc_mult * 2, call: 'torch.ops._C_ascend.npu_hc_pre_v3', src: 'models/deepseek_v41/model.py:1065', note: 'Hyper-Connection：先做 4 路混合，注意力后再 collapse，减少残差直连。' }),
      N('rms1', 'npu_rms_norm', 'input_layernorm', 330, 130, 110, 56, 'norm', { p: H, b: H * 2, call: 'RMSNorm (input_layernorm)', src: 'models/deepseek_v41/model.py:1116', note: 'eps 1e-20。' }),
      N('qa', 'q_a_proj', '→ q_lora 1280', 460, 130, 130, 56, 'attn', { shape: '[T,5120]→[T,1280]', p: qA / TP, b: 0, call: 'linear(q_a_proj)', src: 'models/deepseek_v41/model.py:454', note: 'MLA 的 low-rank Q 降维。' }),
      N('qb', 'q_b_proj', '→ 64×512', 610, 130, 130, 56, 'attn', { shape: '[T,1280]→[T,64,512]', p: qB / TP, b: 0, call: 'linear(q_b_proj)', src: 'models/deepseek_v41/model.py:463', note: '按 TP 切 head。' }),
      N('rope', 'npu_rotary_mul', 'YaRN rope', 755, 130, 115, 56, 'attn', { p: 0, b: H * 2, call: 'ComplexExpRotaryEmbedding', src: 'models/deepseek_v41/model.py:82', note: 'rope_scaling yarn factor 16，原始 64K。' }),
      N('indexer', 'lightning_indexer_v3', 'DSA top-k · quant', 880, 130, 160, 56, 'attn', { p: idx / TP, b: cfg.index_head_dim, call: 'torch.ops._C_ascend.npu_quant_lightning_indexer_v3', src: 'models/deepseek_v41/indexer.py', note: '32 head × 128 dim，先按 candidate block（8 token）粗筛 2048 块，再取 top-512 token。' }),
      N('sfa', 'npu_sparse_flash_mla', 'DSA 稀疏注意力', 1050, 130, 180, 56, 'attn', { b: 0, call: 'torch.ops._C_ascend.npu_sparse_flash_mla', src: 'attention/dsa_v41.py', note: '只对 top-512 稀疏 token + sliding window 128 做 MLA；KV 来自 long_kv_cache/indexer cache。' }),
      N('compressor', 'kv_compress_epilog', 'ratio 1/2 · C2 环池', 880, 214, 160, 44, 'cache', { p: 0, b: 512 * 4, call: 'compressor.forward → write long_kv', src: 'models/deepseek_v41/compressor.py', note: 'KV source 层把 latent 压缩后写 long_kv_cache；ratio=2 时先用 FP32 ring（32×2×512）配对再池化。' }),
      N('invrope', 'inplace_partial_rotary_mul', '逆 RoPE', 1046, 214, 196, 44, 'attn', { p: 0, b: 64 * 2, call: 'torch.ops._C_ascend.inplace_partial_rotary_mul', src: 'models/deepseek_v41/model.py', note: 'MLA 输出只对 rope 部分做逆旋转，再进 o 投影。' }),
      N('oproj', 'wo_a + wo_b', 'o_groups 8 → 1024', 1265, 130, 130, 56, 'attn', { shape: '[T,64,512]→[T,5120]', p: oP / TP, b: 0, call: 'o_proj / o_lora', src: 'models/deepseek_v41/model.py', note: '8 组各自投影到 1024，再拼回 5120。' }),

      N('gate', 'npu_moe_gating_top_k', 'sqrtsoftplus', 1400, 410, 150, 56, 'moe', { p: gate / EP, b: 0, call: 'torch_npu.npu_moe_gating_top_k', src: 'ops/fused_moe', note: '384 选 6，routed_scaling 1.5，norm_topk_prob。' }),
      N('dispatch', 'dispatch_v2', 'AllToAll · EP16', 1200, 410, 160, 56, 'comm', { p: 0, b: 0, call: 'torch_npu.npu_moe_distribute_dispatch_v2', src: 'ops/fused_moe/moe_comm_method.py', note: 'token 按 expert 发到各 EP rank；EP 越大单卡 expert 越少。' }),
      N('gmm1', 'npu_grouped_matmul', 'gate/up 投影', 990, 410, 170, 56, 'moe', { p: (experts / 3) / EP, b: 0, call: 'torch_npu.npu_grouped_matmul', src: 'ops/fused_moe', note: '按 expert 分组 GEMM，权重 FP4（expert_dtype）。' }),
      N('swiglu', 'npu_swiglu_group_quant', 'SwiGLU · limit 10', 790, 410, 160, 56, 'moe', { p: 0, b: 0, call: 'torch.ops._C_ascend.npu_swiglu_group_quant', src: 'ops/fused_moe', note: 'swiglu_limit 10，输出直接做 MX 量化供下一 GEMM。' }),
      N('gmm2', 'npu_grouped_matmul', 'down 投影', 590, 410, 170, 56, 'moe', { p: (experts / 3) / EP, b: 0, call: 'torch_npu.npu_grouped_matmul', src: 'ops/fused_moe', note: '第二个分组 GEMM。' }),
      N('combine', 'combine_v2', 'AllToAll 回程', 380, 410, 160, 56, 'comm', { p: 0, b: 0, call: 'torch_npu.npu_moe_distribute_combine_v2', src: 'ops/fused_moe/moe_comm_method.py', note: '按原 token 顺序 combine 回本地。' }),
      N('shared', 'shared expert', 'dense MLP · 并行', 170, 480, 170, 56, 'moe', { p: shared / TP, b: 0, call: 'ascend_moe_forward_shared_sp', src: 'ops/fused_moe', note: '1 个共享专家与 routed 分支并行，最后相加。' }),

      N('hc_post', 'npu_hc_post', '残差 collapse', 80, 700, 150, 56, 'norm', { p: H * cfg.hc_mult, b: H * 2, call: 'torch.ops._C_ascend.npu_hc_post', src: 'models/deepseek_v41/model.py:1078', note: '把 HC 4 路折叠回 hidden。' }),
      N('allreduce', 'TP AllReduce', 'maybe_all_reduce_tp', 280, 700, 170, 56, 'comm', { p: 0, b: 0, call: 'torch.ops.vllm.maybe_all_reduce_tensor_model_parallel', src: 'models/deepseek_v41/model.py', note: 'TP8 下每层一次 AllReduce；SP 路径改为 AllGather + ReduceScatter。' }),
      N('next', 'next layer / ACL Graph', '40 层循环', 500, 700, 170, 56, 'out', { p: 0, b: 0, call: 'ACL Graph replay', src: 'docs/source/developer_guide/Design_Documents/ACL_Graph.md', note: '整层已入图，decode 每步一次 graph replay。' }),
      N('norm_out', 'npu_rms_norm', 'final norm', 720, 700, 150, 56, 'norm', { p: H, b: H * 2, call: 'RMSNorm', src: 'models/deepseek_v41/model.py:1203', note: '最后一层后的 norm。' }),
      N('lmhead', 'lm_head', 'VocabParallel', 900, 700, 150, 56, 'out', { p: (cfg.vocab_size * H) / TP, b: 0, call: 'ParallelLMHead', src: 'models/deepseek_v41/model.py', note: '与 embed 不共享。' }),
      N('mtp', 'DSpark MTP', '3 层 · block 5', 1080, 700, 190, 56, 'out', { p: 0, b: 0, call: 'dspark.py', src: 'models/deepseek_v41/dspark.py', note: 'dspark_target_layer_ids [37,38,39]，128 expert / top-3，block_size 5。' }),
    ],
    wires: [
      ['embed', 'hc_pre'], ['hc_pre', 'rms1'], ['rms1', 'qa'], ['qa', 'qb'], ['qb', 'rope'],
      ['rope', 'indexer'], ['indexer', 'sfa'], ['rope', 'compressor'], ['compressor', 'sfa'],
      ['sfa', 'invrope'], ['invrope', 'oproj'],
      ['oproj', 'gate', 'hot'], ['gate', 'dispatch'], ['dispatch', 'gmm1'], ['gmm1', 'swiglu'],
      ['swiglu', 'gmm2'], ['gmm2', 'combine'], ['combine', 'hc_post'],
      ['shared', 'hc_post'], ['hc_post', 'allreduce'], ['allreduce', 'next'], ['next', 'norm_out'],
      ['norm_out', 'lmhead'], ['lmhead', 'mtp'],
    ],
  };

  const prefill = JSON.parse(JSON.stringify(decode));
  prefill.lanes[0].sub = 'T = chunk tokens（如 8192）· SP/CP 全开 · 无 MTP';
  prefill.lanes[2].title = '③ 残差 / 通信 / 输出（Prefill）';
  prefill.lanes[2].sub = 'SP AllGather → Attention → ReduceScatter · DSA-CP · 最后一次 prefill step 才写 KV';
  // 把 rope→sfa 改成 SP 版本：插入 allgather / reduce_scatter 节点，去掉 mtp
  prefill.nodes = prefill.nodes.filter((n) => n.id !== 'mtp');
  prefill.nodes.push(N('sp_ag', 'sp_all_gather', 'SP 收 token', 460, 210, 130, 52, 'comm', { call: 'sp_all_gather(x)[:T]', src: 'models/deepseek_v41/model.py:1118', note: '序列并行：attention 前把 token shard 收齐。' }));
  prefill.nodes.push(N('sp_rs', 'sp_reduce_scatter', 'SP 分 token', 1250, 210, 140, 52, 'comm', { call: 'sp_reduce_scatter(x)', src: 'models/deepseek_v41/model.py:1121', note: 'attention 后把 token 切回 shard。' }));
  prefill.nodes.push(N('cp', 'DSA-CP', 'context parallel', 1050, 218, 180, 46, 'comm', { call: 'dsa_v41_cp', src: 'attention/context_parallel/dsa_v41_cp.py', note: '长上下文把序列切到多卡；KDA/MLA 只切 token 不切 head。' }));
  prefill.nodes = prefill.nodes.map((n) => (n.id === 'lmhead' ? Object.assign({}, n, { x: 900 }) : n));
  prefill.wires = prefill.wires.filter((w) => !w.includes('mtp'));
  prefill.wires.push(['rms1', 'sp_ag'], ['sp_ag', 'qa'], ['oproj', 'sp_rs'], ['sp_rs', 'gate'], ['sfa', 'cp']);
  prefill.nodes.find((n) => n.id === 'sp_ag').y = 210;
  prefill.nodes.find((n) => n.id === 'sp_rs').y = 210;

  return {
    meta: { commit: 'vllm-ascend main · 2026-11-28 快照', build: '2026-11-28' },
    model: cfg,
    hw,
    defaultDevice: 'Ascend 910B3 · A2',
    sources,
    sessions,
    ops: { decode, prefill },
    kv: {
      block_size: 32,
      block_size_note: 'DeepSeek-V4 只允许 32/64/128，默认 32；Ascend 通用 kernel 块是 128；A5 的 C8-MXFP 要求 512。',
      docBytesPerToken: 890,
      note: 'V4.1 用 8 个 index source 层（2/8/14/20/24/28/32/36）和 4 个 KV source 层（2/8/14/20）做跨层共享：其余层复用这些层的 long KV 与 indexer。官方文档给的全局 KV 足迹是 890 B/token（A5 打包后），下表是按代码逐张量给的单 state 大小。',
      tensors: [
        { group: 'long_kv_cache · KV source 层（2/8/14/20）', tensor: 'layers.N.long_kv_cache', dtype: 'BF16', elems_per_token: 512, note: '唯一 latent（num_kv_heads=1），每 compress_ratio 个 token 一个 state；compress_ratio=2 时每 token 摊一半。A5 打包成 FP4 + 每 16 值 BF16 scale。' },
        { group: 'indexer.k_cache · index source 层（8 个）', tensor: 'layers.N.indexer.k_cache', dtype: 'INT8', elems_per_token: 128, note: '128 维 index K，另带 1 个 FP16 scale；A5 打包 MXFP4 + uint8 scale（scale_dim=4）。' },
        { group: 'swa_cache · 每层', tensor: 'layers.N.swa_cache', dtype: 'BF16', elems_per_token: 512, note: 'sliding window 128，每 token 一行；它是环形窗口，不随上下文线性增长。A5 上是 MXFP8 + 每 32 值 BF16 scale。' },
        { group: 'compressor.state_cache · ratio=2 的 KV source 层', tensor: 'compressor_state', dtype: 'FP32', elems_per_token: 0, note: '未配对 token 的 kv+gate 原始 K，每请求固定一个 ring block：[32, 2×512] FP32 = 128 KiB/请求（STATE_RING_ROWS=32）。', fixed: '128 KiB / 请求' },
        { group: 'indexer.k_cache_folded · A5 candidate source', tensor: 'k_folded', dtype: 'UINT8', elems_per_token: 0, note: '8 个 index 行打包成 544 B/page-row，折合 68 B/token。', fixed: '68 B / token' },
        { group: 'MTP draft · DSpark 3 层', tensor: 'mtp.N.swa_cache', dtype: 'BF16', elems_per_token: 512, note: '3 个 draft 层各一份 SWA cache。' },
      ],
    },
    pipe: {
      decode: [
        { name: 'q_a/q_b_proj + rope', kind: 'attn', ms: 0.42 },
        { name: 'indexer top-k', kind: 'attn', ms: 0.21 },
        { name: 'sparse_flash_mla', kind: 'attn', ms: 0.86 },
        { name: 'o_proj', kind: 'attn', ms: 0.24 },
        { name: 'gate + dispatch', kind: 'comm', ms: 0.35 },
        { name: 'GMM + SwiGLU + GMM', kind: 'moe', ms: 1.62 },
        { name: 'combine', kind: 'comm', ms: 0.33 },
        { name: 'shared expert', kind: 'moe', ms: 0.18 },
        { name: 'hc + norm + allreduce', kind: 'comm', ms: 0.29 },
      ],
      prefill: [
        { name: 'sp_all_gather', kind: 'comm', ms: 0.9 },
        { name: 'q_a/q_b_proj + rope', kind: 'attn', ms: 2.6 },
        { name: 'indexer top-k', kind: 'attn', ms: 1.4 },
        { name: 'sparse_flash_mla (CP)', kind: 'attn', ms: 5.8 },
        { name: 'o_proj + reduce_scatter', kind: 'comm', ms: 1.1 },
        { name: 'dispatch', kind: 'comm', ms: 1.6 },
        { name: 'GMM + SwiGLU + GMM', kind: 'moe', ms: 6.4 },
        { name: 'combine', kind: 'comm', ms: 1.5 },
        { name: 'hc + norm', kind: 'compute', ms: 0.6 },
      ],
    },
  };
})();
