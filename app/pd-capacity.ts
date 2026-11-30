import type { ModelStructure } from "./config-model.ts";
import { calculateKvCache } from "./kv-cache-model.ts";
import { calculateRuntimeMemory } from "./runtime-memory.ts";
import { calculateWeightFromTensors, type WeightTensor } from "./weight-calc.ts";

const GIB = 1024 ** 3;
export const PD_PRESET_ID = "pd-96x32";
export const PD_MODEL = "Mistral-Large-4-1T-A52B";
export const PD_DEFAULTS = {
  memoryGiB: 96, budgetPercent: 90, extraReserveGiB: 2,
  prefillTp: 4, decodeTp: 4,
};
export type PdOptions = typeof PD_DEFAULTS;
export const PD_SCENARIOS = [
  { id: "16k", label: "16K + 1K", inputTokens: 16384, outputTokens: 1024 },
  { id: "128k", label: "128K + 1K", inputTokens: 131072, outputTokens: 1024 },
] as const;
export type PdScenarioId = typeof PD_SCENARIOS[number]["id"];

export function pdOptionsError(o: PdOptions): string | undefined {
  if (!Number.isFinite(o.memoryGiB) || o.memoryGiB <= 0) return "单卡显存必须大于 0 GiB";
  if (!Number.isFinite(o.budgetPercent) || o.budgetPercent <= 0 || o.budgetPercent > 100) return "总显存预算须大于 0 且不超过 100%";
  if (!Number.isFinite(o.extraReserveGiB) || o.extraReserveGiB < 0) return "额外预留须为非负数";
  if (![2, 4, 8, 16].includes(o.prefillTp) || ![2, 4, 8, 16].includes(o.decodeTp)) return "每侧 TP 可选 2、4、8、16";
}

/** 每侧独立 EP=16；每个 TP 组内 KV/Index 复制，只在 DP 组间累加槽位。 */
export function calculatePdCapacity(tensors: WeightTensor[], struct: ModelStructure, options: PdOptions) {
  const error = pdOptionsError(options);
  if (error) throw new Error(error);
  if (!struct.mistral4) throw new Error("PD 预设需要 Mistral Large 4 的真实结构参数");
  const budget = options.memoryGiB * options.budgetPercent / 100 * GIB;
  const reserve = options.extraReserveGiB * GIB;
  const side = (tp: number) => {
    const dp = 16 / tp;
    const weight = calculateWeightFromTensors(tensors, { tp, ep: 16, attentionTp: tp,
      oprojTp: tp, embeddingTp: tp, lmHeadTp: tp, sharedExpertTp: tp, mistral4: true,
      mtp: { layers: 0, mainLayers: struct.numLayers } }).perDeviceWeight;
    const runtime = calculateRuntimeMemory({ hiddenSize: struct.hiddenSize,
      maxBatchedTokens: 4096, dp, ep: 16, topK: struct.topK, expertCount: struct.expertCount,
      maxBS: 128, graphCount: 5, cannGiB: 1 });
    return { tp, dp, ep: 16, cards: 16, weight, runtime: runtime.total, budget, reserve,
      available: Math.max(0, budget - weight - runtime.total - reserve),
      weightsFit: weight + runtime.total + reserve <= budget };
  };
  const prefill = side(options.prefillTp);
  const decode = side(options.decodeTp);
  const scenarios = PD_SCENARIOS.map(scenario => {
    const cache = (tokens: number) => calculateKvCache({ modelId: "mistral-large-4", mistral4: struct.mistral4,
      tokens: Math.ceil(tokens / 128) * 128, sequences: 1, kvPrecision: "fp8_int8",
      indexPrecision: "fp8_int8", mtpLayers: 0 })!.total;
    const prefillCache = cache(scenario.inputTokens);
    const decodeCache = cache(scenario.inputTokens + scenario.outputTokens);
    const prefillPerGroup = Math.min(128, Math.floor(prefill.available / prefillCache));
    const decodePerGroup = Math.min(128, Math.floor(decode.available / decodeCache));
    // P 不能常驻权重、或装不下一个输入时，D 的空闲缓存不代表可用 PD 服务。
    const serviceFits = prefillPerGroup > 0 && decodePerGroup > 0;
    return { ...scenario, prefillCache, decodeCache, prefillPerGroup, decodePerGroup,
      prefillSlots: prefillPerGroup * prefill.dp, decodeSlots: decodePerGroup * decode.dp,
      concurrent: serviceFits ? decodePerGroup * decode.dp : 0 };
  });
  return { prefill, decode, scenarios };
}
