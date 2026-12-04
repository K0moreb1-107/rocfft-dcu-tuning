# EXP142 正式构建准备

当前实验的起点为 EXP141 `42f776897da1bca32beb8e8e493fd6a2ccbf3c32`，生产实现提交为 `34f807f36af3ff693d90edff4c68abd42964655b`，分支为 `exp-142-pingpong-streaming`。

两条路径共用 `ResolveSbrrExecutionPlan`。普通 SBRR 满足资源条件时使用 LDS 双缓冲分段。双缓冲超出 LDS 容量且寄存器压力较高时，用因子子集的乘积选择更大的 TPT。设备验收分别核对实际内核的方案、线程、网格和动态 LDS；观察未采用变体的长度是否沿用对应计划。

## 离线预检

从远端 `/public/home/zhangkewei/zr` 执行。每次指定新的产物目录。

~~~sh
python3 experiments/EXP-142/scripts/verify_exp142.py \
  --output experiments/EXP-142/artifacts/preflight/repro-34f807f3-repeat
~~~

入口使用已登记的 EXP141 `1194554` 的编译数据库和 CMake 生成规则重新编译。探针源码随实验脚本提交。生成器嵌入文件从当前源码生成，探针和链接对象一起在本次预检目录内重新生成。保留 17 项主机方案检查、18 份 RTC 源码的 gfx936 代码对象与汇编编译及四个相关生产编译单元的复编结果。每条命令、日志、输入校验值及 RTC 资源元数据随预检保存。主机方案检查覆盖分段、TPT 提升和保留原配置的对照。

登录节点的 DTK HIPRTC 探针在驱动初始化时报错。离线检查通过 hipcc 生成 gfx936 AMDGPU 代码对象，并用 DTK 的 bundler 提取对应目标。运行时 RTC 及实际派发由正式设备验收核对。前两次复跑产物按原路径保留。

本次复跑中，18 个变体的私有段和 VGPR 溢出均为 0，其中 4 个变体记录到 SGPR 溢出。完整资源字段与逐条编译日志随 `preflight.json` 保存，索引见同目录的 `evidence.json`。

## 构建入口

~~~sh
python3 manage.py build --config configs/experiments/EXP-142-sbrr-streaming-build-20261124.json
~~~

构建配置沿用 EXP141 的 DTK 26.04、`gfx936` Release 及 CC/TRTRT 实数融合参数。构建、安装及日志均使用 `EXP-142-sbrr-streaming-build-20261124` 的独立路径。只读预览保存在同目录的 `build-preview.json`。输入和输出的校验值见 `evidence.json`。

同类 EXP141 构建目录约 82 MiB，安装约 15 MiB。本轮构建、安装、临时缓存和日志合计按 256 MiB 估算。预览路径所在文件系统检查时可用约 189 GiB。

## 构建后的验收

- 冒烟优先用 `z2z N=252875` 观察 595 点双缓冲叶核，用 `z2z N=4321800` 观察 2401 点高 TPT 叶核。计划记录需确认实际调度及屏蔽条件。严格数值误差要求 `<1e-9`。
- 冒烟通过后，按实际派发补齐代表性的正逆向与原路径对照，再用已独立验证的父源码构建在同一张独占 gfx936 上做紧邻交替的 v3 正式计时。EXP141 构建 `1194554`、验证 `1200598`、性能 `1200599` 提供此前已验证的历史记录。
