import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { extractModelStructure } from "../app/config-model.ts";
import { calculatePdCapacity, PD_DEFAULTS, pdOptionsError } from "../app/pd-capacity.ts";
import { calculateRuntimeMemory } from "../app/runtime-memory.ts";

const fixture = name => JSON.parse(readFileSync(new URL(`./fixtures/mistral-large-4-${name}.json`, import.meta.url)));
const struct = extractModelStructure(fixture("config"), fixture("params"));
const tensors = fixture("weight-groups").groups.flatMap(g => Array.from({ length: g.count }, () => ({ ...g })));

test("96 GiB × 32 PD preset budgets each 16-card side separately and counts only independent DP caches", () => {
  const result = calculatePdCapacity(tensors, struct, PD_DEFAULTS);
  assert.equal(result.decode.cards + result.prefill.cards, 32);
  assert.equal(result.prefill.ep, 16);
  assert.equal(result.decode.ep, 16);
  assert.equal(result.decode.weight, 74_935_448_896);
  assert.equal(result.decode.runtime, 7_557_924_992);
  assert.equal(result.decode.reserve, 2 * 1024 ** 3);
  assert.equal(result.decode.budget, 96 * .9 * 1024 ** 3);
  assert.deepEqual(result.scenarios.map(s => s.concurrent), [36, 4]);
  assert.deepEqual(result.scenarios.map(s => s.prefillSlots), [40, 4]);
  assert.deepEqual(result.scenarios.map(s => s.decodeCache), [820_543_488, 6_226_477_056]);
  assert.deepEqual(result.scenarios.map(s => s.decodePerGroup), [9, 1]);
  for (const scenario of result.scenarios) {
    const used = result.decode.weight + result.decode.runtime + result.decode.reserve;
    assert.ok(used + scenario.decodePerGroup * scenario.decodeCache <= result.decode.budget);
    assert.ok(used + (scenario.decodePerGroup + 1) * scenario.decodeCache > result.decode.budget);
    assert.equal(scenario.concurrent, scenario.decodePerGroup * result.decode.dp);
  }
});

test("P/D parallel settings change independently, FP8 MLA cache does not divide by TP", () => {
  const baseline = calculatePdCapacity(tensors, struct, PD_DEFAULTS);
  const tp2 = calculatePdCapacity(tensors, struct, { ...PD_DEFAULTS, decodeTp: 2 });
  assert.deepEqual(tp2.prefill, baseline.prefill);
  assert.deepEqual(tp2.scenarios.map(s => s.decodeCache), baseline.scenarios.map(s => s.decodeCache));
  assert.deepEqual(tp2.scenarios.map(s => s.concurrent), [24, 0]);
  assert.ok(tp2.decode.weight > baseline.decode.weight);
  const otherP = calculatePdCapacity(tensors, struct, { ...PD_DEFAULTS, prefillTp: 8 });
  assert.deepEqual(otherP.decode, baseline.decode);
  assert.deepEqual(otherP.scenarios.map(s => s.concurrent), baseline.scenarios.map(s => s.concurrent));
});

test("an infeasible P side cannot report a usable PD service despite spare D slots", () => {
  const result = calculatePdCapacity(tensors, struct, { ...PD_DEFAULTS, prefillTp: 2, decodeTp: 16, budgetPercent: 80 });
  assert.equal(result.prefill.weightsFit, false);
  assert.equal(result.prefill.available, 0);
  assert.ok(result.scenarios[0].decodeSlots > 0);
  assert.equal(result.scenarios[0].concurrent, 0);
});

test("reserve and budget are explicit; invalid inputs do not yield plausible capacity", () => {
  const baseline = calculatePdCapacity(tensors, struct, PD_DEFAULTS);
  const extra = calculatePdCapacity(tensors, struct, { ...PD_DEFAULTS, extraReserveGiB: 3 });
  assert.equal(baseline.decode.available - extra.decode.available, 1024 ** 3);
  const full = calculatePdCapacity(tensors, struct, { ...PD_DEFAULTS, budgetPercent: 100, extraReserveGiB: 0 });
  assert.deepEqual(full.scenarios.map(s => s.concurrent), [100, 12]);
  for (const invalid of [{ memoryGiB: 0 }, { memoryGiB: NaN }, { budgetPercent: 101 }, { extraReserveGiB: -1 }, { decodeTp: 3 }]) {
    assert.ok(pdOptionsError({ ...PD_DEFAULTS, ...invalid }));
    assert.throws(() => calculatePdCapacity(tensors, struct, { ...PD_DEFAULTS, ...invalid }));
  }
});

test("shared runtime estimator preserves the existing single-card arithmetic", () => {
  const r = calculateRuntimeMemory({ hiddenSize: 6144, maxBatchedTokens: 4096,
    dp: 4, ep: 16, topK: 4, expertCount: 128, maxBS: 128, graphCount: 5, cannGiB: 1 });
  assert.equal(r.activation, 301_989_888);
  assert.equal(r.hccl, 1_348_790_528);
  assert.equal(r.total, 7_557_924_992);
});
