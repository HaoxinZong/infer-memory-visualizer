import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { extractModelStructure } from "../app/config-model.ts";
import { calculateKvCache, getKvCacheModelInfo } from "../app/kv-cache-model.ts";
import { MODEL_INDEX, brandOf, kvCacheModelIdOf } from "../app/model-index.ts";
import { calculateWeightFromTensors, classifyTensor, mistral4ParallelError } from "../app/weight-calc.ts";
import { dtypeBytes } from "../app/safetensors.ts";

const fixture = name => JSON.parse(readFileSync(new URL(`./fixtures/mistral-large-4-${name}.json`, import.meta.url)));
const config = fixture("config");
const params = fixture("params");
const struct = extractModelStructure(config, params);
const common = { modelId: "mistral-large-4", mistral4: struct.mistral4,
  tokens: 1024, sequences: 2, kvPrecision: "bf16_fp16", indexPrecision: "fp8_int8" };
const snapshot = fixture("weight-groups");
// 聚合真实 header 的同名/同 dtype/同 shape 组，恢复每一个张量，避免提交数 MB 重复专家名。
const tensors = snapshot.groups.flatMap(g => Array.from({ length: g.count }, () => ({ ...g })));
const single = { tp: 1, ep: 1, attentionTp: 1, oprojTp: 1, embeddingTp: 1, lmHeadTp: 1, sharedExpertTp: 1, mistral4: true };

test("Mistral registry and real language config preserve MLA and sharing layout", () => {
  assert.equal(MODEL_INDEX.find(v => v.brand === "Mistral").owner, "mistralai");
  assert.equal(brandOf("Mistral-Large-4-1T-A52B"), "Mistral");
  assert.equal(kvCacheModelIdOf("Mistral-Large-4-1T-A52B"), "mistral-large-4");
  assert.deepEqual([struct.hiddenSize, struct.numLayers, struct.attentionHeads, struct.expertCount, struct.topK], [6144, 72, 64, 128, 4]);
  assert.equal(struct.hasVision, true);
  assert.deepEqual(getKvCacheModelInfo(common.modelId, struct.mistral4), {
    layers: 72, sparseLayers: 44, kvHeads: 1, headDim: 576, indexHeadDim: 128, source: "local",
  });
  assert.equal(new Set(struct.mistral4.kvSourceLayers).size, 63);
  assert.equal(calculateKvCache({ ...common, mistral4: undefined }), null);
});

test("Mistral BF16 MLA counts 63 caches once, fixed FP8 index includes scales", () => {
  const r = calculateKvCache(common);
  assert.equal(r.kvCopies, 1);
  assert.equal(r.kvCache, 148_635_648); // 1024 × 2 × 63 × 576 × 2
  assert.equal(r.indexCache, 11_894_784); // 1024 × 2 × 44 × 132
  assert.equal(r.total, 160_530_432);
  assert.equal(r.effectiveKvLayers, 63);
  assert.equal(r.effectiveIndexLayers, 44);
  for (const tpSize of [1, 2, 4, 8, 64]) {
    assert.equal(calculateKvCache({ ...common, tpSize }).total, r.total);
  }
  const fp8 = calculateKvCache({ ...common, kvPrecision: "fp8_int8", indexPrecision: "fp4_int4" });
  assert.equal(fp8.kvCache, 84_639_744); // 656 B/token, including BF16 RoPE + FP32 scales
  assert.equal(fp8.indexCache, r.indexCache);
  assert.throws(() => calculateKvCache({ ...common, kvPrecision: "fp4_int4" }), /BF16.*FP8/);
  for (const empty of [{ tokens: 0 }, { sequences: 0 }]) {
    assert.equal(calculateKvCache({ ...common, ...empty, mtpLayers: 3 }).total, 0);
  }
});

test("DSpark enables the whole three-layer backbone with BF16 sliding caches and no extra index", () => {
  const base = calculateKvCache({ ...common, tokens: 10000 });
  for (const mtpLayers of [1, 2, 3, 8]) {
    const r = calculateKvCache({ ...common, tokens: 10000, mtpLayers });
    assert.equal(r.effectiveKvLayers, 66);
    assert.equal(r.indexCache, base.indexCache);
    assert.equal(r.mtpKvCache, 14_176_512); // 2 sequences × 3 layers × (2048 + depth 3) × 1152 B
    assert.equal(r.kvCache - base.kvCache, r.mtpKvCache);
  }
  const short = calculateKvCache({ ...common, tokens: 1, mtpLayers: 3 });
  assert.equal(short.mtpKvCache, 2 * 3 * 1152);
});

test("cache sharing is read dynamically and invalid references are rejected", () => {
  const changed = structuredClone(config);
  changed.text_config.kv_source_layers = Array.from({ length: 72 }, (_, i) => i);
  const r = calculateKvCache({ ...common, mistral4: extractModelStructure(changed, params).mistral4 });
  assert.equal(r.kvCache, 1024 * 2 * 72 * 1152);
  changed.text_config.kv_source_layers[0] = 1;
  assert.throws(() => extractModelStructure(changed, params), /kv_source_layers/);
});

test("all 54 official shards reconcile exactly, including FP8 scale tensors and DSpark", () => {
  assert.equal(tensors.length, 56_563);
  for (const g of snapshot.groups) {
    assert.equal(g.bytes, g.shape.reduce((a, b) => a * b, 1) * dtypeBytes(g.dtype), g.name);
  }
  const r = calculateWeightFromTensors(tensors, single);
  assert.equal(r.fullWeight, 1_060_548_427_328);
  assert.equal(r.perDeviceWeight, snapshot.totalSize);
  const disabled = calculateWeightFromTensors(tensors, { ...single, mtp: { layers: 0, mainLayers: 72 } });
  assert.equal(r.fullWeight - disabled.fullWeight, 4_199_938_048);
  for (const layers of [1, 2, 3]) {
    assert.equal(calculateWeightFromTensors(tensors, { ...single, mtp: { layers, mainLayers: 72 } }).fullWeight, r.fullWeight);
  }
});

test("Mistral names and per-module TP split independently; MLA compressor and indexer replicate", () => {
  for (const [name, module] of [
    ["tok_embeddings.weight", "embedding"], ["output.weight", "lm_head"],
    ["layers.0.feed_forward.w1.weight", "dense_mlp"],
    ["layers.1.shared_experts.w1.weight", "shared_expert"],
    ["layers.1.experts.0.w1.qscale_weight", "routed_expert"],
  ]) assert.equal(classifyTensor(name), module);
  const p = { ...single, tp: 4, ep: 32, attentionTp: 4, oprojTp: 4, embeddingTp: 4, lmHeadTp: 4 };
  const result = calculateWeightFromTensors(tensors, p);
  for (const [field, module] of [["oprojTp", "attention"], ["embeddingTp", "embedding"], ["lmHeadTp", "lm_head"], ["sharedExpertTp", "shared_expert"]]) {
    const changed = calculateWeightFromTensors(tensors, { ...p, [field]: 8 });
    assert.ok(changed.breakdown[module].perDevice < result.breakdown[module].perDevice);
    for (const other of Object.keys(result.breakdown).filter(m => m !== module)) {
      assert.equal(changed.breakdown[other].perDevice, result.breakdown[other].perDevice);
    }
  }
  const compressor = result.breakdown.attention.groups.find(g => g.name.includes("wkv_a_with_mqa"));
  const indexQ = result.breakdown.attention.groups.find(g => g.name.includes("indexer.wq_b"));
  const output = result.breakdown.attention.groups.find(g => g.name.endsWith("attention.wo.weight"));
  assert.equal(compressor.divisor, 1);
  assert.equal(indexQ.divisor, 1);
  assert.equal(output.divisor, 4);
  assert.equal(result.breakdown.routed_expert.perDevice, result.breakdown.routed_expert.full / 32);
  assert.equal(mistral4ParallelError(struct, p), undefined);
  for (const invalid of [{ ep: 2 }, { ep: 3 }, { attentionTp: 128 }, { oprojTp: 3 }, { embeddingTp: 3 }, { lmHeadTp: 3 }, { sharedExpertTp: 5 }, { tp: 1.5 }]) {
    assert.ok(mistral4ParallelError(struct, { ...p, ...invalid }));
  }
});
