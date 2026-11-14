# 二次幂 CC 分解缺项的公共回退

起点 bc9a40dd1f1d8f7d553d667d2f1e4557227b4de1。此前扩大 CC 的适用范围时，保留了分解表缺项即返回 CS_NONE 的分支。单精度和半精度共用的表缺少 524288 项，导致复数计划失败，也影响内部使用 524288 点复数变换的 1048576 点实数计划。

在 node_factory.cpp 中统一二次幂回退。查表且列、行内核可用时保留现有分解，否则使用既有 TRTRT。使用原有 Stockham 长度上限和递归规则，沿用现有实数融合条件。

用 DTK 26.04 编译修改前后的 NodeFactory，复用 EXP137 已生成的真实内核注册表。主机检查使用 gfx936、gfx906 属性和 32、64 KiB 共享存储预算，覆盖三种精度、批量 1／3。64 KiB 条件下，24 个受影响组合恢复到 TRTRT 的 512×1024 分解，两段行内核均存在。其余 264 个组合的选路、分解和内核可用性结果一致，包括既有双精度 CC 与 gfx906 的 CRT。以上是主机选路结果，设备数值执行另行验证。

## 主机证据

- experiments/EXP-137/artifacts/preflight/pow2-cc-fallback-20261114/probe.cpp，SHA256 893cd3759ce68652301fd91e5f6999f5f70057131421cf753b4cfacdc69911fc
- experiments/EXP-137/artifacts/preflight/pow2-cc-fallback-20261114/probe.py，SHA256 9d2e9229dbea1bb823f9522cc7bc877da2769def73f34b7ed118c07cc4275c75
- experiments/EXP-137/artifacts/preflight/pow2-cc-fallback-20261114/before.csv，SHA256 3e91b01e07ad1d20cdf1b32169c7f70624bf0caee4a570e8a4a7cf37c1acdc6e
- experiments/EXP-137/artifacts/preflight/pow2-cc-fallback-20261114/after.csv，SHA256 159a00119f0c2d6a53c8475034587fecfe658e54f04d62529c4a454abb09da8e
- experiments/EXP-137/artifacts/preflight/pow2-cc-fallback-20261114/host-planner-validation.log，SHA256 4843ab3585dc2917904c0f718bd517c9ada29e5414614ca0c272055895428ea2
