"use client";

import { useMemo, useState } from "react";
import type { ModelWeightData, WeightLoadProgress } from "./modelscope.ts";
import { calculatePdCapacity, PD_DEFAULTS, PD_SCENARIOS, pdOptionsError, type PdOptions } from "./pd-capacity.ts";

const GIB = 1024 ** 3;
const gib = (bytes: number) => `${(bytes / GIB).toFixed(2)} GiB`;

type Inspect = { tp: number; dp: number; tokens: number; sequences: number };

export function PdPlanner({ data, progress, error, onRetry, onInspect }: {
  data: ModelWeightData | null; progress: WeightLoadProgress | null; error?: string;
  onRetry: () => void; onInspect: (settings: Inspect) => void;
}) {
  const [options, setOptions] = useState<PdOptions>({ ...PD_DEFAULTS });
  const optionsError = pdOptionsError(options);
  const result = useMemo(() => data?.struct.mistral4 && !optionsError
    ? calculatePdCapacity(data.tensors, data.struct, options) : null, [data, options, optionsError]);
  const update = (key: keyof PdOptions, value: string) => setOptions(current => ({ ...current, [key]: Number(value) }));
  const segments = result ? [
    { label: "权重", value: result.decode.weight, color: "var(--rose)" },
    { label: "运行时估算", value: result.decode.runtime, color: "var(--violet)" },
    { label: "额外预留", value: result.decode.reserve, color: "var(--amber)" },
    { label: "可用于 KV + Index", value: result.decode.available, color: "var(--cyan)" },
    { label: "预算外留白", value: options.memoryGiB * GIB - result.decode.budget, color: "var(--line)" },
  ] : [];
  return (
    <section className="pd-panel breakdown-card" aria-labelledby="pd-title">
      <div className="panel-heading pd-heading">
        <div><span className="eyebrow">PREFILL / DECODE · 32 CARDS</span><h2 id="pd-title">PD 分离并发容量</h2><p>Mistral Large 4 · FP8 权重 + FP8 KV · DSpark 关闭</p></div>
        <span className="unit-pill">显存上限估算</span>
      </div>
      <div className="pd-topology" aria-label="32 卡 PD 分配">
        <div><span className="pd-role">P</span><div><strong>Prefill · 2 台 × 8 卡</strong><small>16 卡 · TP {options.prefillTp} / DP {16 / options.prefillTp} / EP 16</small></div></div>
        <span className="pd-transfer">KV 传输 →</span>
        <div><span className="pd-role decode">D</span><div><strong>Decode · 2 台 × 8 卡</strong><small>16 卡 · TP {options.decodeTp} / DP {16 / options.decodeTp} / EP 16</small></div></div>
      </div>
      <div className="pd-controls">
        <label className="field"><span>单卡可见显存（GiB）</span><input type="number" min="1" step="0.1" value={options.memoryGiB} onChange={e => update("memoryGiB", e.target.value)} /></label>
        <label className="field"><span>总显存预算（%）</span><input type="number" min="1" max="100" value={options.budgetPercent} onChange={e => update("budgetPercent", e.target.value)} /></label>
        <label className="field"><span>额外预留 / 卡（GiB）</span><input type="number" min="0" step="0.5" value={options.extraReserveGiB} onChange={e => update("extraReserveGiB", e.target.value)} /></label>
        {(["prefillTp", "decodeTp"] as const).map((key, index) => <label className="field" key={key}><span>{index === 0 ? "P 端 TP" : "D 端 TP"}</span><select aria-label={index === 0 ? "P 端 TP" : "D 端 TP"} value={options[key]} onChange={e => update(key, e.target.value)}>{[2, 4, 8, 16].map(tp => <option key={tp} value={tp}>TP {tp} · DP {16 / tp}</option>)}</select></label>)}
      </div>
      {optionsError && <p className="validation-note" role="alert">{optionsError}</p>}
      {!result && !optionsError && <div className="pd-loading" role="status">{error ? <><span>权重读取失败：{error}</span><button className="reset" onClick={onRetry}>重试</button></> : <span>{progress?.phase === "shards" ? `正在读取官方权重分片 ${progress.done} / ${progress.total}…` : "正在读取官方结构与权重，完成后展示并发上限…"}</span>}</div>}
      {result && <>
        <div className="pd-memory-heading"><h3>D 端：每卡剩余缓存空间</h3><strong data-testid="pd-available">{gib(result.decode.available)}</strong></div>
        <div className="pd-memory-bar" aria-label="D 端单卡显存分配">{segments.map(segment => <div key={segment.label} title={`${segment.label} ${gib(segment.value)}`} style={{ width: `${Math.min(100, segment.value / (options.memoryGiB * GIB) * 100)}%`, background: segment.color }} />)}</div>
        <div className="pd-memory-legend">{segments.map(segment => <span key={segment.label}><i style={{ background: segment.color }} />{segment.label}<strong>{gib(segment.value)}</strong></span>)}</div>
        {(!result.prefill.weightsFit || !result.decode.weightsFit) && <p className="validation-note" role="alert">当前预算装不下{!result.prefill.weightsFit ? " P" : ""}{!result.decode.weightsFit ? " D" : ""} 侧权重与预留，并发为 0；请调整 TP 或显存预算。</p>}
        <div className="pd-scenarios" aria-live="polite">
          {result.scenarios.map(scenario => <article className="pd-scenario" key={scenario.id} data-testid={`pd-scenario-${scenario.id}`}>
            <span className="eyebrow">INPUT + OUTPUT</span><h3>{scenario.label}</h3>
            <div className="pd-concurrent"><strong data-testid={`pd-concurrent-${scenario.id}`}>{scenario.concurrent}</strong><span>路并发</span></div>
            <p className="pd-capacity-label">D 端显存可承载的活跃请求</p>
            <dl>
              <div><dt>每请求峰值 KV + Index / 卡</dt><dd>{gib(scenario.decodeCache)}</dd></div>
              <div><dt>D 端每个 TP 组</dt><dd>{scenario.decodePerGroup} 路 × {result.decode.dp} 个 DP 组</dd></div>
              <div><dt>P 端可驻留输入槽位</dt><dd>{scenario.prefillSlots} 路</dd></div>
              <div><dt>D 端峰值上下文</dt><dd>{(scenario.inputTokens + scenario.outputTokens).toLocaleString("zh-CN")} tokens</dd></div>
            </dl>
            {scenario.concurrent === 0 && <p className="validation-note">当前 P 或 D 侧无法容纳至少一个完整请求。</p>}
            <button className="pd-inspect" disabled={!scenario.concurrent} onClick={() => onInspect({ tp: result.decode.tp, dp: result.decode.dp, tokens: scenario.inputTokens + scenario.outputTokens, sequences: scenario.decodePerGroup })}>查看此场景的单卡明细 ↓</button>
          </article>)}
        </div>
        <details className="pd-assumptions"><summary>计算口径与 P 端显存</summary>
          <p>P、D 各加载一份完整模型，在各自 16 卡中按 EP=16 分摊专家。P 每卡权重 {gib(result.prefill.weight)}，运行时估算 {gib(result.prefill.runtime)}，可用缓存 {gib(result.prefill.available)}。P/D 侧的模型不共用权重显存。</p>
          <p>并发 = min(128, floor(每卡可用缓存 ÷ 每请求峰值缓存)) × D 侧 DP。MLA KV 与 Index 在 TP 组内复制，因此不再乘 TP。P 槽位与 D 并发不相加；P 可驻留槽位不代表 P 吞吐。</p>
          <p>默认按 96 GiB/卡、总预算 90%、额外预留 2 GiB/卡估算。额外预留用于 KV 传输及未建模开销；预算外 10% 留白与运行时估算分别展示。可修改为设备实测容量与预算。</p>
          <p>运行时沿用工具的 Ascend 估算：Chunked Prefill / Max batched tokens 4096，Max BS 128，5 张 ACLGraph，CANN/PTA 1 GiB，含通信、激活与 Device OS。P/D 的 Shared Expert、Embedding、LM Head、O-Proj TP 均跟随各自 TP。</p>
          <p>1K=1024 token。D 为每个请求预留完整输入 + 1K 输出；P 保留输入；缓存容量向上对齐到 128-token 块。不假设跨请求前缀共享，不含 DSpark、DCP/PCP 或额外专家副本。若 KV 池对所有层做统一 padding，实际可用并发可能更低；预留量应按部署框架实测修正。</p>
          <p>结果是缓存驻留的显存上限；端到端吞吐与可满足时延指标的并发还取决于 P 端计算、KV 传输和 D 端解码速度。</p>
        </details>
      </>}
      <p className="field-note pd-brief">两侧独立 EP=16 · TP 组内缓存复制 · 按完整输入＋输出预留 · 显存容量不等于吞吐</p>
      <span className="pd-sr-only">对比场景：{PD_SCENARIOS.map(s => s.label).join("、")}</span>
    </section>
  );
}
