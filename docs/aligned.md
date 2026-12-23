# RoboTwin 与 RoboDojo 共用双臂接口

2026-12-21。新入口独立于既有评测目录。旧队列保持暂停，旧数据与新配置分开统计。没有加载历史任务 Skill。

## 复用范围

- SimpleHarness 在 [控制器](../simpleharness/manipulation/aligned.py) 和 [视觉模块](../simpleharness/perception/aligned_vision.py) 中处理双臂候选、相对位姿、实测反馈、RGB 定位和跟踪。两个环境都走 [同一个策略循环](../simpleharness/core/episode.py)，每轮保留原始指令和上轮反馈。
- 沿用 LLM4Robot 的 R5 双手相对变换、成对圆弧、联动目标、平面区域转角和轴线拟合算法。按平台重新做可达性检查。换抓分步执行，先确认另一侧支撑，再松开、重新观测、接近和夹紧。没有迁移 R5 的专用手型、基于深度的障碍几何或自动连续换抓流程。
- [运动规划](../simpleharness/manipulation/aligned_motion.py) 引用 HexaShell 的机械臂参数、正逆运动学、直线和摆动路径及 v2 速度曲线。RoboTwin 还复用其 TwinSim。SimpleHarness 选择目标和轨迹、同步两臂并检查反馈。此版本的论文记录应注明底层依赖。
- 远端依赖来自 `runs/robodojo340-20261220/hexashell`。运动学文件 `motion/ik.py` 的 SHA-256 为 `3b2885e725b8df3425df8264ef3a5ea2373d8f11d210dbfaa95e06daa7eba852`。RoboTwin 模拟器文件的 SHA-256 与旧清单一致。

| 项目 | RoboTwin | RoboDojo |
| --- | --- | --- |
| 入口 | [TwinSource 和单回合主程序](../simpleharness/adapters/robotwin/policy.py) | [XPolicyLab Model](../simpleharness/adapters/robodojo/model.py) |
| 预算 | 40 次回复，7200 秒 | 100 次回复，5400 秒 |
| 默认相机 | 模拟器给出的相机参数 | 基准配置和 URDF，观测提供相机矩阵时优先使用 |
| 桌高 | RGB 平面估计，证据不足返回未知，规划器使用标称值 | 基准标称值 0.765 米 |
| 抓取证据 | 实测开度换算指间距，检测夹空或开度下降 | 原版仅记录限幅指令。[夹爪估计版](shared-harness.md#robodojo-夹爪估计)另估计指间距、接触和滑落。搬运、旋转、换抓松手仍要逐次显式确认视觉证据 |

两边均使用三路 RGB 和机器人本体读数。头部相机可选重新拟合，需要至少 10 个训练点和 4 个独立检查点，像素由调用方提供。默认没有主动采点。跟踪丢失后需重新指定特征。区域转角依赖连续可见的边缘与正确的高度平面，要求相邻观测转角小于 45°。遮挡时须提交空区域以中断累计。

## 2026-12-22 轨迹结束后的到位等待

RoboTwin 和 RoboDojo 的共用控制器在位姿轨迹末尾检查目标臂的实测关节角。每个目标臂最大关节误差不超过 0.01 rad 时视为到位。若关节误差小于 0.05 rad，同时末端位置和姿态误差分别小于 5 毫米和 1°，该臂也无需继续等待。只要还有一侧未满足上述条件，双臂同步保持原来的最终关节与夹爪指令，最多追加 8 个原生控制步，且不超过剩余预算。任一未到位的目标臂连续两步各关节变化都小于 0.001 rad 时结束等待。每步仍检查跟踪异常、夹持丢失和适用的双臂相对位姿、转轴偏移。纯夹爪指令和显式等待不追加步数。

执行预览的 `steps` 是计划步数，`settle_limit` 是可追加上限。实际 `steps_used` 已包含 `settle_steps`。发生等待时可比较 `pre_settle_error_m` 与 `error_m`。正常结束时 `settle_reason` 区分关节到位（`converged`）、末端足够接近（`pose_close`）、停滞（`stalled`）和达到上限（`limit`）。保护中断和环境终止优先。动作 `ok` 仍要求末端位置误差小于 12 毫米、姿态误差小于 6° 且没有触发保护。停滞本身无法证明碰撞或抓取成功。结果应与旧批次分开统计。

用 RoboDojo 的 `robodojo-shared-grip-rgb-20261222` 三局历史记录逐段复算。133 次纯移动中，排除 5 次已有跟踪、滑落或视觉告警的动作，余下 128 次按原始起点和目标重算计划，使用原始终点关节回读判断是否需要等待。只看关节误差将触发 80 次，加入末端精度条件后触发 35 次，其中包含全部 15 次 `tcp_error` 和 113 次合格动作中的 20 次。此条件参考了这三局数据。记录没有追加指令后的响应，无法据此估计实际额外步数或成功率增益。

## 2026-12-22 运动规划与 RGB 抓取检查

这版仅接入 RoboTwin 和 RoboDojo 的共用入口。沿用 RGB、相机标定与本体读数，无 SAM、深度或任务 Skill。旧批次保持冻结，后续评测需用新目录记录本版哈希。

- 规划失败时，先在原目标上增加两个逆运动学初值，仍需满足原有到达、关节、桌面、步数和双臂间距约束。拒绝信息会标出失败侧和原因。双臂间距采用轨迹采样，无法覆盖全部环境障碍。
- `robo.suggest(poses, linear=False)` 只做规划，返回 `candidate` 和 `reason`。目标手均已张开时，可预览固定位置调整倾角、仅将碰桌侧抬高 1 至 5 毫米，或经预抓取位置直线接近。要求直线时不绕行。正式移动被拒后，若有候选，当前帧的 `robo.state()['suggestion']` 会给出方案。改变目标需重新检查接触点与周围物体，再显式执行。预览不进入动作记忆。
- 夹紧刚体后用 `robo.watch(arm, pixel, z=None, pair=None)` 指定头部画面中物体上的纹理点。可提供已知高度或另一视角的对应点，默认用多视角纹理匹配。小幅试移后检查 `robo.state()['load_motion']`。根据实测末端位姿预测特征的投影，在每段动作结束时与 RGB 实际位置比较。投影偏差超过 6 像素时报告 `visual_motion_mismatch`。预测位移不足 10 像素且未发现明显偏差时返回未知。匹配歧义、超出局部搜索范围或遮挡时需要重新指定。张开或重新标定后清除跟踪，也可用 `robo.watch(arm, None)` 关闭。
- 投影一致只提供辅助证据，不能排除沿视线滑动，也不会授权松开另一只手。阈值针对当前图像分辨率，真机需重新检查相机同步、标定和像素误差。真机接口仍为只读。

在 32 局 RoboDojo 低分任务日志中，[回放脚本](../experiments/replay_rejections.py) 找到 204 次被拒的正式 `act` 请求，排除了预览。按原始关节状态和剩余步数重算，原姿态新增通过 0 次，调整倾角后可规划 71 次，抬高后可规划 9 次，另有 124 次没有候选。每次独立回放，不串接修正动作。80/204（39.2%）只表示可提供备选路径的请求占比。没有执行接触、检查实际抓取或重算任务分数。

在已安装固定版本运动学依赖的项目根目录可复算这批请求。

```bash
OPENBLAS_NUM_THREADS=1 python -B -m experiments.replay_rejections \
  runs/robodojo-shared-grip-recovery-20261222/episodes
```

## 验证记录

- 本地 unittest 发现 405 项，404 项通过，1 项因缺少可选 H2 主机跳过。新增 14 项在远端通过。旧 X5 批次冻结文件校验通过。
- 两个平台各取一条历史首帧，使用安装的机械臂模型和无网络的隔离执行器，关节读数按发出命令理想回传。相同双臂接近目标分别需要 10 步和 12 步。检查覆盖预览、候选、同步动作、旋转和搬运。历史 RoboTwin 图像缺少外参，离线接口检查用合成相机，不能验证历史像素定位精度。
- RoboTwin 的 `grab_roller-0-sh30a1` 第 2 轮使用历史观测输出的两个端点，分别沿连线取 22% 和 78%，目标高度 0.91 米，闭合轴与连线垂直。原姿态的四种空手腕向组合采样间距约 55 毫米，均低于当前 75 毫米门限。固定两手目标位置，使用 `robo.tilts` 倾斜 −10° 后得到 13 步候选，采样间距 79.8 毫米。采样间距不代表完整碰撞检测。
- RoboDojo 从先前配对的 18 轮中筛出 14 段空手直线关节前缀。以第 30 步指令的原正运动学位置为目标，允许对称夹爪翻转。7 段保持闭合轴方向，合计规划 73 步。其余 7 段在原姿态下受限，允许改变倾角后另有 7 个候选，最大调整 40°。需核查周围物体与接近方向，替代姿态不会自动执行。
- 上述结果仅验证规划和回读逻辑。尚未验证实际接触、滑脱、仿真耗时、真机安全或任务成功率。

## 只做离线复查

在远端 SimpleHarness 项目根目录使用以下命令。固定脚本只读取记录、计算运动学和调用隔离执行器。

```bash
export PYTHONPATH="$PWD:$PWD/runs/robodojo340-20261220"
export R5_REFERENCE="$PWD/../llm4robot-continual-20261206"
export OPENBLAS_NUM_THREADS=1
python -B -m unittest discover -s tests -p test_aligned.py
python -B -m experiments.offline_check \
  runs/robodojo-x5-340-20261221/episodes/stack_bowls-0-10-a1 \
  runs/robotwin30-20261220/episodes/grab_roller-0-sh30a1
```

[旧轨迹复算脚本](../experiments/replay.py) 接受 X5 评测目录和一组回合目录名。配对名单来自本地 `runs/robodojo-x5-340-20261221/diagnostics/paired.json` 中的 `new.run`。

## 后续接入

旧启动器与冻结批次未改动。新批次需要单独指定入口。RoboTwin 使用原运行环境和文件描述符 4、5，主程序换成 `simpleharness/adapters/robotwin/policy.py`。RoboDojo 在独立的 XPolicyLab 评测目录中使用新 model.py，通信和部署配置沿用 `tools/robodojo/x5/deploy.py` 和 `deploy.yml`，确保 HexaShell 依赖在策略进程的 Python 路径中。保留各自基础提示词，RoboDojo 采用 `x5_prompt.txt`。共用说明由首轮数据包注入。检查回执中的 `backend=simpleharness-aligned`、`motion=hexashell-v2`、说明及执行器哈希。批量评测尚未切换。
