import type { KvCacheInput, KvCacheBreakdown, KvCacheModelInfo } from "./kv-cache-model.ts";

export type Mistral4CacheConfig = {
  layers: number;
  kvLoraRank: number;
  ropeHeadDim: number;
  indexHeadDim: number;
  kvSourceLayers: number[];
  indexerTypes: string[];
  draftLayers: number;
  draftDepth: number;
  draftWindows: number[];
};

/** 参数来自实时 config.json + params.json，不能把 64 个 attention heads 当作 KV heads。 */
export function extractMistral4CacheConfig(
  config: Record<string, unknown>, params?: Record<string, unknown>,
): Mistral4CacheConfig {
  const text = config.text_config as Record<string, unknown>;
  const positive = (value: unknown, field: string): number => {
    if (typeof value !== "number" || !Number.isInteger(value) || value <= 0) {
      throw new Error(`Mistral Large 4 配置缺少有效的 ${field}`);
    }
    return value;
  };
  const layers = positive(text?.num_hidden_layers, "num_hidden_layers");
  const sources = text.kv_source_layers;
  const indexers = text.indexer_types;
  if (!Array.isArray(sources) || sources.length !== layers
    || sources.some((source, i) => !Number.isInteger(source) || source < 0 || source > i || sources[source] !== source)) {
    throw new Error("Mistral Large 4 kv_source_layers 必须引用自身或之前的缓存拥有层");
  }
  if (!Array.isArray(indexers) || indexers.length !== layers || indexers[0] !== "full"
    || indexers.some(mode => mode !== "full" && mode !== "shared")) {
    throw new Error("Mistral Large 4 indexer_types 无效");
  }
  const mtp = params?.mtp as Record<string, unknown> | undefined;
  const draftLayers = mtp ? positive(mtp.n_layers, "mtp.n_layers") : 0;
  const draftDepth = mtp ? positive(mtp.depth, "mtp.depth") : 0;
  const draftWindows = mtp ? String(mtp.ragged_attention).split(",").map(Number) : [];
  if (draftWindows.length !== draftLayers || draftWindows.some(w => !Number.isInteger(w) || w <= 0)) {
    throw new Error("Mistral Large 4 DSpark 窗口配置无效");
  }
  return {
    layers, kvLoraRank: positive(text.kv_lora_rank, "kv_lora_rank"),
    ropeHeadDim: positive(text.qk_rope_head_dim, "qk_rope_head_dim"),
    indexHeadDim: positive(text.index_head_dim, "index_head_dim"),
    kvSourceLayers: sources, indexerTypes: indexers,
    draftLayers, draftDepth, draftWindows,
  };
}

export function mistral4CacheInfo(config: Mistral4CacheConfig): KvCacheModelInfo {
  return {
    layers: config.layers, sparseLayers: config.indexerTypes.filter(t => t === "full").length,
    kvHeads: 1, headDim: config.kvLoraRank + config.ropeHeadDim,
    indexHeadDim: config.indexHeadDim, source: "local",
  };
}

/**
 * vLLM MLA 布局：NoPE 层仍保留 RoPE 槽位；latent KV 和 Index key 均在 TP 间复制。
 * BF16: (512 + 64) × 2；fp8_ds_mla: 512 + 64 × 2 + 4 × 4 = 656 B。
 * Index: 128 FP8 + 1 FP32 scale = 132 B。按 token payload 估算，不含页对齐/页表。
 */
export function calculateMistral4Cache(input: KvCacheInput & { mistral4: Mistral4CacheConfig }): KvCacheBreakdown {
  const c = input.mistral4;
  const tokens = Math.max(0, Math.floor(input.tokens));
  const sequences = Math.max(0, Math.floor(input.sequences));
  if (input.kvPrecision === "fp4_int4") throw new Error("Mistral Large 4 当前支持 BF16 或 FP8 MLA cache");
  const fp8 = input.kvPrecision === "fp8_int8";
  const kvStride = fp8
    ? c.kvLoraRank + c.ropeHeadDim * 2 + Math.ceil(c.kvLoraRank / 128) * 4
    : (c.kvLoraRank + c.ropeHeadDim) * 2;
  const indexStride = c.indexHeadDim + Math.ceil(c.indexHeadDim / 128) * 4;
  const cacheLayers = new Set(c.kvSourceLayers).size;
  const indexLayers = c.indexerTypes.filter(mode => mode === "full").length;
  // DSpark 是一个完整的 draft backbone；depth 是一次提议的 token 数，不能按层裁剪。
  const draftEnabled = (input.mtpLayers ?? 0) > 0;
  if (draftEnabled && !c.draftLayers) throw new Error("缺少 DSpark params.json 配置");
  const draftLayers = draftEnabled ? c.draftLayers : 0;
  // Draft 的 dense MLA 不走 sparse packed cache，按 BF16 保守预留。
  const draftStride = (c.kvLoraRank + c.ropeHeadDim) * 2;
  const draftCapacity = draftEnabled
    ? c.draftWindows.reduce((sum, window) => sum + Math.min(tokens, window + c.draftDepth), 0) : 0;
  const mtpKvCache = sequences * draftCapacity * draftStride;
  const kvCache = tokens * sequences * cacheLayers * kvStride + mtpKvCache;
  const indexCache = tokens * sequences * indexLayers * indexStride;
  return {
    kvCache, indexCache, total: kvCache + indexCache, mtpKvCache,
    kvCopies: 1, kvBytesPerElement: fp8 ? 1 : 2, indexBytesPerElement: 1,
    effectiveKvLayers: cacheLayers + draftLayers, effectiveIndexLayers: indexLayers,
    kvFormula: `${tokens} × ${sequences} × ${cacheLayers} 个独立 latent KV × ${kvStride} B（${fp8 ? "FP8 latent + BF16 RoPE + FP32 scales" : "BF16，含 NoPE RoPE 槽位"}）；TP 复制${draftEnabled ? `；DSpark BF16：${sequences} × (${c.draftWindows.map(w => `min(${tokens}, ${w} + ${c.draftDepth})`).join(" + ")}) × ${draftStride} B` : ""}`,
    indexFormula: `${tokens} × ${sequences} × ${indexLayers} 个 full indexer × (${c.indexHeadDim} FP8 + ${indexStride - c.indexHeadDim} scale bytes)；shared 层复用 top-k；TP 复制`,
  };
}
