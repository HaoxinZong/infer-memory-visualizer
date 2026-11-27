// 在线验证实际获取链路；只读取 config/params/index 和 safetensors header，不下载完整权重。
import assert from "node:assert/strict";
import { fetchModelWeightData, modelscopeResolveUrl } from "../app/modelscope.ts";
import { calculateWeightFromTensors } from "../app/weight-calc.ts";
import { calculateKvCache } from "../app/kv-cache-model.ts";

const owner = "mistralai";
const name = "Mistral-Large-4-1T-A52B";
const data = await fetchModelWeightData(owner, name);
const index = await (await fetch(modelscopeResolveUrl(owner, name, "consolidated.safetensors.index.json"))).json();
const p = { tp: 1, ep: 1, attentionTp: 1, oprojTp: 1, embeddingTp: 1, lmHeadTp: 1, sharedExpertTp: 1, mistral4: true };
const full = calculateWeightFromTensors(data.tensors, p);
assert.equal(full.fullWeight, index.metadata.total_size);
assert.equal(full.perDeviceWeight, full.fullWeight);
const disabled = calculateWeightFromTensors(data.tensors, { ...p, mtp: { layers: 0, mainLayers: data.struct.numLayers } });
const cache = calculateKvCache({ modelId: "mistral-large-4", mistral4: data.struct.mistral4,
  tokens: 1024, sequences: 2, kvPrecision: "bf16_fp16", indexPrecision: "fp8_int8", tpSize: 8 });
console.log(JSON.stringify({ shards: data.shardCount, tensors: data.tensors.length,
  weightBytes: full.fullWeight, dsparkWeightBytes: full.fullWeight - disabled.fullWeight, cache }, null, 2));
