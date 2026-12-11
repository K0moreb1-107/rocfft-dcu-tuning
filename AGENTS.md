# 远程 rocFFT 优化测量约定

本文件是 `/public/home/zhangkewei/zr` 下 rocFFT 优化实验的规则。
用简体中文维护。

## 任务提交

提交任务不锁定源码、工作区或任务依赖。
不在构建前后检查源码是否变化，也不据此阻断任务。

## 验证与发布

性能测试前只验证两件事：结果正确；实际执行的是预期优化路径。通过即可测性能。
完整验证只在发布稳定版前、经我明确指示时执行，检查结果、路径、内存、回调、边界。
完整验证要控制耗时：同类检查合并到一次运行，能复用的不重算。

构建与验证分两次提交，编译失败应在数分钟内返回，不放入同一条任务链。
验证先跑一至两个代表尺寸，失败立即返回；通过后再跑全量。
全量必须跑完全部用例，汇总全部错误后一次输出（用例、阶段、错误、非零退出码）。
验证可在同一节点内多卡或多进程并行，用例各自使用独立目录；正式计时仍独占单卡。
验证矩阵取覆盖实际优化路径的最小集合，完整矩阵只在稳定发布前执行。

## 性能测量

默认协议 `FFT-event-cufft261201-chunked-v4`：双精度、一维、批量一、非原位、默认计划；入口为 `tools/fft_measurement/run_chunked_v4.py` 与 `jobs/run_v4_measure.slurm`。
固定 10 次预热、20 次正式计时（对齐 A800 `test_fft_261201` 口径）；调整次数须另登记源码版本，不能只改配置。
分块持久进程批量执行（常规 200 例／块，`N >= 4M` 为 100 例／块），每块使用固定复用缓冲池、每次运行独立 `/dev/shm` RTC 缓存（退出清理）、首尾双锚点（`d2z_1d 65536`、`z2z_1d 2097152`）监测漂移；单卡独占节点。
正确性采用计时窗口外的 GPU 端解析单频 `<1e-9` 校验：候选 100% 校验，官方抽样校验；支持按块断点续跑及二分崩溃隔离，失败／崩溃单列 `errors.csv` 不混入通过统计。
官方 ROCm 7.2.2（`gfx936`）基线采用静态存档：`results/reference/official_rocm722/gfx936/official_1d_v4_10_20.csv`（配套 `manifest.json` 锁定 `official_lib_sha256`、`gpu_arch` 与 `10/20` 口径）。
需要官方数据时一律先读该存档，禁止重复测量已存档条目；仅当所需 `(func, N, batch)` 不在表中时，才按 `v4` 口径补测官方并原子追加写入存档（不覆盖已有行，不写入 `FAIL`/`CRASH`）。
A800 参考默认使用 `results/reference/a100/test_fft_261201/a800_summary.csv`（按精确 N、类型及 `10/20` 匹配，无匹配留空）；相对性能＝A800 中位数／当前中位数 × 100%。
只用逐次样本中位数：加速比＝对照中位数／当前中位数，不剔除慢点；保留未舍入 20 次样本与独立错误表。
显式指定的 v1／v2／v3 配置仍沿用原入口（`manage.py measure`）与原协议（`10/30`）；历史结果保持原样，不与 `v4` 混算。
诊断用 `manage.py diagnose`：固定脚本、输入和库，独占单卡；分析器耗时单列。
对照可直接用已验证的稳定安装，不必重建；提前排队时性能任务只依赖待验证构建的验证结果。
如涉及与非官方历史候选版本同机头对头复测，须在同一独占单卡紧邻执行并在报告中写明对照版本。
细则见 `docs/technical/FFT_MEASUREMENT_PROTOCOL.md`。提交任务后停止，等我检查。

## 加速比

与上一有效版本（prev）：

    speedup_prev = T_prev / T_exp
    improvement_prev_percent = (T_prev - T_exp) / T_prev * 100

与固定基线（base）：

    speedup_baseline = T_base / T_exp
    improvement_baseline_percent = (T_base - T_exp) / T_base * 100

分子分母使用同一口径的耗时。

## 记录要求

每次优化使用唯一 EXP-NNN 编号，并在下一次实验前登记到 `VKFFT_ROCFFT_OPTIMIZATION_DIRECTIONS.md`。
记录内容：提交号、分支、上一有效结果、目标条件、修改文件、任务号、正确性结果、原始数据路径、中位数耗时、两个加速比、最终决定。
源码／构建身份、协议、设备、原始样本和校验值一并保存。
记录完成前保留原始证据。

## 文档与目录

权威说明和最新记录只维护在顶层 `/public/home/zhangkewei/zr`。
AGENTS.md 保持简洁；未经我同意不得写入。
顶层是工作区，不是 rocFFT 的 CMake 根目录。
新验证数据、调优 CSV、分析输出、辅助程序和任务日志，不得写进顶层或工具源码旁。
构建、安装、缓存放 `experiments/EXP-NNN/artifacts/`；运行证据放 `runs/<run-id>/`。
通用工具在 `tools/`，任务入口在 `jobs/`；入口路径见 `EXPERIMENT_LAYOUT.md`。
运行 `python3 tools/check_top_level.py` 检查意外条目；该检查只读，不自动删除或移动。
`gfx926_rocfft_solution_map.dat` 是显式保留的运行配置例外。
历史脚本和证据保持原样；环境过时的入口归档，不静默修复。
出现新依赖、冲突或无法解释的状态时先问我。

## 产物与任务管理

用 `manage.py`，配置放 `configs/experiments/`；默认只读预览，加 `--execute` 才提交。
管理程序不改源码检出状态。
新优化从当前稳定源码开 EXP 分支。
统一预览必须显示具体库身份、进程数和事件数。
提前排队时固定已提交构建、输入校验值和成功依赖；验证成功后再核对库身份并开始计时。
`configs/installations.json` 是安装身份来源；目录名不能证明身份。
历史或未知安装不得静默变为官方、上一版本或候选。
候选构建保留源码状态、CMake 参数、编译器和最终库校验值。

## 代码书写
写代码时严格学习官方代码的写法、风格、思路、码风等，特别是书写门控代码时，要注意避免冗余，需要尽量精简、便于维护

## Git 维护

`main` 为稳定分支，日常开发用顶层检出。
每次实验从 `main` 开独立 EXP-NNN 分支，记录起始提交和验收标准。
默认串行；任务排队、构建或运行期间不得切分支。
只有我明确同意才能建临时工作树，放 `worktrees/EXP-NNN`，用完归档。
源码修改与实验记录一并提交。
正确性、性能及跨尺寸验收通过后才晋升稳定版。
保留不可变标签；不改写历史、不强推稳定分支、不丢弃失败记录。
未提交的源码不能当作已验证版本。

## 当前有效版本

稳定分支：main；已合并 exp-147-odd-k1-coalesce（含 EXP-145 v2 递归半谱与复数块列优化、EXP-147 TRTRT 叶子解映射与大奇数 K1 合并预转置）。
稳定工作区：/public/home/zhangkewei/zr
有效标签：stable-main-exp147-odd-k1-coalesce-20261211
已验证构建源码：EXP-147 v2 `739bcb993e1ccea28f357ba371967e698ae76390`（rocFFT 子树 `829100b33df3874221e4a9f48a3375a16f21aa93`）
范围：在 EXP-144 v4b 基础上累计纳入 `2^22..2^24` 奇数实数递归半谱与大尺寸复数内层 SBCC（含 289 列回退修复）、TRTRT Stockham 叶子 `gfx936` 解映射、`N >= 2^22 && k1_tpb < 4` 大奇数合并预转置 `OddTransposePre`（`role15`）及 `z2d row=0` 单次加载回调修复（关闭 `PACKED_STORE`）。
已批准的稳定安装：experiments/EXP-147/artifacts/install/EXP-147-odd-k1-coalesce-v2-build-20261210（`ROCFFT_CC_REAL_FUSION=ON`、`ROCFFT_TRTRT_REAL_FUSION=ON`、`ROCFFT_TRTRT_ODD_REAL_FUSION=ON`、`ROCFFT_RECURSIVE_ODD_REAL=ON`、`ROCFFT_RECURSIVE_BLOCK_ROW=ON`、`ROCFFT_TRTRT_ODD_PRE_TRANSPOSE=ON`、`ROCFFT_TRTRT_PACKED_STORE=OFF`，SHA256 `2f72c57f9e18b4a16bbb99ec75411e05ff011186123b783fd6c0f40700734d98`）
完整验证：1401200（Smoke 3/3、公开接口 317/317、回调全 1× 63/63、GPU 实际核调度 21/21 逐项核实，库侧 0 错误；DP 最大误差 `5.108e-15`、SP `1.640e-07`）；`v4` `2^16~2^24` 全量 5,074 例奇数实变换配对基准：1396200（对 v4b 几何平均 `1.3441×`、对官方 `2.8001×`，A800 ≥75% `3,160 → 4,921`，`2^22..2^24` `1,976/1,976` 全达标；定向 138 例 1395941，诊断 1396189）。
晋升记录：experiments/EXP-147/records/stable-promotion-20261211/promotion.json

## 历史材料

历史脚本、补丁、记录和证据按实验归入 `experiments/EXP-NNN/`。
退役工作树快照放 `archives/worktrees/`，保留原名和失效 Git 标记；不要在其中开发。
历史脚本不改写；再次使用前核对路径和依赖。
归档台账、构建与仓库位置、迁移映射见 `EXPERIMENT_LAYOUT.md`、`WORKTREE_ARCHIVES.md`、`docs/technical/LEGACY_PATH_ADAPTATION.md`。

## 用例矩阵

默认 15 用例矩阵不变。
实验可预登记非空、不重复的 `{N, func}` 清单，并写明 `case_scope`。
大偶数 CC 覆盖：实数 N ≥ 65536；每种奇偶组合和配对尾块各取多个尺寸。
正式计时前确认实际融合；测量时不得强制加载路径。
扩展矩阵使用该次登记的协议和重复次数，仍须覆盖默认路径。
实数融合验收须覆盖旧式折叠列和新增路径；回调逐元素恰好一次，复数回调覆盖共轭顺序。
构建可携带已提交的 `post_build_validation` 脚本和输入校验值；验证成功后才能基于该构建正式测量。

## 存储与缓存

正确性参考数组是临时缓存，检查后按清单清理；保留生成代码、参数、校验值和原始证据。
提交前估算空间峰值并留余量。
归档源码和证据只读共享；需要修改时复制为独立文件。详见 `docs/technical/STORAGE_CLEANUP_20261020.md`。