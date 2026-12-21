# RoboTwin 2.0 无 Skill 评测

完整评测与 [HexaShell Table 9](https://arxiv.org/html/2610.23479v3) 的无 Skill 学习轮采用相同的 50 题 × 10 个学习集种子，参考成绩为 411/500（82.2%）。先导评测只含六项双臂任务，不能用其成功率直接比较全套表现。

## 2026-12-20 完整评测结果

**原生通过 416/500（83.2%）**，其中 24 题为 10/10。19:22（北京时间）收齐回执。先导评测 25/30 和补测 391/470 全部计入，每题 10 个不同的学习集种子。已核对两端回执、8224 次模型回复和 102679 步动作。两次通信中断都发生在执行首个 Cell 之前，未产生动作，各按原种子重试一次，只有重试回执计分。

最初六项双臂任务扩到每题 10 轮后共通过 49/60（81.7%）。滚筒 9/10、抬锅 10/10、交接积木 9/10、交接麦克风 9/10、放面包 5/10、扫码 7/10。放面包通过的 5 轮均未出现两只夹爪的指令开度同时低于 0.5 的动作步，原生分数无法证明完成了双手持锅放面包的过程。

84 次失败中，19 次达到原生步数上限，65 次收到模型的 `FINISH`，其中 13 次刚好在第 40 次回复结束。失败最多的四项为 `place_dual_shoes`（0/10）、`pick_diverse_bottles`（1/10）、`put_bottles_dustbin`（2/10）和 `pick_dual_bottles`（3/10），合计 34 次失败。

客户端目录为 `runs/robotwin30-20261220/`。其中 `manifest.json` 与 `manifest-500.json` 相同，`report.md` 和 `status.json` 为全套结果，`audit.md` 和 `frames.html` 为逐轮核对报告及画面。先导评测单独保存在 `pilot-` 前缀的同名文件中。

## 2026-12-20 六项双臂任务先导结果

**原生通过 25/30（83.3%）**。30 个任务与种子组合各执行一次，共 557 次模型回复、5959 步动作。首轮滚筒种子 0 单独启动，其余 29 轮由队列调度。所有回执均核对通过，提示词哈希一致。

| 任务 | 学习集种子 | 每轮动作上限 | 原生通过 | 失败种子 |
|---|---|---:|---:|---|
| grab_roller | 0, 1, 2, 3, 6 | 400 | 4/5 | 1 |
| lift_pot | 1, 5, 7, 11, 14 | 400 | 5/5 | — |
| handover_block | 0, 3, 5, 6, 7 | 800 | 5/5 | — |
| handover_mic | 0, 1, 2, 4, 5 | 600 | 5/5 | — |
| place_bread_skillet | 0, 2, 8, 21, 25 | 500 | 3/5 | 2, 21 |
| scan_object | 9, 20, 22, 30, 34 | 500 | 3/5 | 22, 30 |

**双臂行为复核**。两项交接的 10 轮均出现双夹爪闭合指令重叠。放面包的 5 轮中没有观察到一手持锅、另一手放面包。通过的种子 0、8 分别由右手、左手单独抓取，种子 25 由两手先后搬运。原生判定只检查面包与锅功能点的水平位置偏差及两者高度，无需夹持锅柄或松开面包。

五次失败中，放面包种子 2 用尽 500 步。其余四次由模型给出 `FINISH`，其中扫码种子 22 在最后一次回复结束。两次扫码失败的末次观察中，扫码器均已脱手。记录保存在本地 `runs/robotwin30-20261220/`。

## 对齐范围

- 使用 HexaShell 的 RoboTwin 仿真适配器、场景修正、机器人描述和运动学链。采用 `demo_randomized`、专家已筛过的 `learn` 初态及 `seen` 指令。建场后从初态开始，专家轨迹不提供给模型。
- 每轮独立开启 GPT-6-Astra high 会话，上限 40 次回复、7200 秒。客户端用 `o200k_base` 检查可见回复，超过 8192 token 则丢弃该回复并计一次。这和模型服务端限制生成预算有差异。
- SimpleHarness 使用通用提示、持久 Python Cell、双臂逆运动学和同步插值。提供头部和两腕 RGB、相机内外参及机器人本体状态。禁用深度、仿真分割、SAM3 和历史 Skill，不向模型提供物体真值位姿。各轮之间不传递代码或记忆。
- 每个 14 维关节和夹爪指令计一步，由 RoboTwin 原生判定结束。原生成功只代表满足任务条件。例如，交接积木检查目标位置和右夹爪开合，无法单独证明发生过手间交接。动作记录及 RGB 可用于单独复核，不能改写原生计分。

## 复查与运行

在仓库根目录安装 `.[robotwin]` 对应的 Python 依赖。固定版本的 HexaShell 适配器目录为 `$ADAPTER`（含 `seeds.json`、`protocol.py` 和 `sim.py`），`$RUNTIME` 指向解包的 `rlinf-robotwin-runtime==0.1.1`。下面的命令校验这三个文件的 SHA-256、全 50 题的步数和种子，生成新清单，不调用模型。

```sh
python -B -m unittest discover -s tests -p 'test_robotwin.py'
python -B tools/robotwin/manifest.py "$ADAPTER" \
  "$RUNTIME/robotwin/configs/task/_eval_step_limit.yml" manifest-check.json --size 500
cmp manifest-check.json runs/robotwin30-20261220/manifest.json
```

实际推理依赖实验室主机配置。客户端沿用 `runs/llm4robot8-20261218/client.py` 的受限模型配置。两台主机共享资源，路径见 `tools/robotwin/launch.sh`，需要 RoboTwin 资产、SAPIEN 3.0.0b1、mplib 0.2.1、可用的 Vulkan 和隔离 Cell 容器。运行目录中的 `hosts.local.json` 是按八卡、两卡排序的两项数组，每项包含 `host`、`port`、`base` 和 `known_hosts`。本地连接信息及原始日志不入库。

在已配置的客户端运行或恢复同一清单时执行以下命令。调度器只读取当前 `manifest.json`，持有排他锁，收齐清单中的回执后退出，不会自动扩展。

```sh
cd runs/robotwin30-20261220
source env.sh
python -Bu ../../tools/robotwin/queue_trials.py
```

调度器每 15 秒生成 `report.md` 和 `status.json`。按任务和种子核验客户端及仿真端回执，已计分轮次不会重跑。没有记录模型回复且没有回执的启动故障最多重试一次。已有回复但无回执的轮次进入待核查列表。每轮的 `turns.jsonl` 记录模型输入与代码，仿真端 `episodes/<轮次>/` 保留相机帧、动作和原生回执。

全部结束后，将仿真端各轮的 JSON、JSONL 及 `*-head.png` 保持目录结构同步到客户端运行目录的 `episodes/` 下，执行 `python -B ../../tools/robotwin/audit.py`。它会核对两端的回执、模型观察、执行代码、连续动作步和结束原因，生成 `audit.md`。有头部相机帧时还会生成 `frames.html`，需与 `episodes/` 放在一起打开。每张图来自对应回复之前，不能用末次观察替代终局判定。
