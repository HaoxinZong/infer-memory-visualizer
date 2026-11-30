/** 与单卡明细共用的 Ascend 运行时估算，单位全部为 bytes。 */
export function calculateRuntimeMemory(input: {
  hiddenSize: number; maxBatchedTokens: number; dp: number; ep: number;
  topK: number; expertCount: number; maxBS: number; graphCount: number; cannGiB: number;
}) {
  const { hiddenSize: H, maxBatchedTokens: T, dp, ep, topK: K, expertCount, maxBS } = input;
  const align = (value: number, boundary: number) => Math.ceil(value / boundary) * boundary;
  const localExperts = expertCount > 0 && ep > 0 ? expertCount / ep : 0;
  const hiddenResidual = 4 * T * H;
  const moeBuffers = K > 0 ? 8 * dp * T * K / ep * H : 0;
  const activation = hiddenResidual + moeBuffers;
  const hcclDP = Math.max(Math.ceil(((dp + 1) * 4) / 1024 ** 2), 50) * 2e6;
  const hcclTP = 400e6;
  const hcclEP = 400e6;
  const alignedDispatch = Math.ceil((align(2 * H, 32) + 64) / 480) * 512;
  const alignedCombine = align(2 * H, 512);
  const epDispatch = localExperts * maxBS * ep * alignedDispatch;
  const epCombine = K * maxBS * alignedCombine;
  const hcclMC2 = 2 * (epDispatch + epCombine);
  const hccl = hcclDP + hcclTP + hcclEP + hcclMC2;
  const graph = input.graphCount / 5 * .27e9;
  const cann = input.cannGiB * 1024 ** 3;
  const deviceOS = 4.25 * 1024 ** 3;
  return { activation, hiddenResidual, moeBuffers, hccl, hcclDP, hcclTP, hcclEP,
    hcclMC2, epDispatch, epCombine, alignedDispatch, alignedCombine, graph, cann,
    deviceOS, localExperts, total: activation + hccl + graph + cann + deviceOS };
}
