# SimpleHarness 共用执行与评测范围

2026-12-23 · `shared-v1` · 四个仿真适配器和一个真机只读接口。

## 从哪里读代码

```mermaid
flowchart TD
    A["平台入口提供任务、观测和预算"] --> B["episode.loop 每轮组装指令、图像、状态和动作记录"]
    B --> C["策略回复一段 Python 或 FINISH"]
    C -->|Python| D["隔离执行器处理 robo 调用"]
    D --> E["episode.execute 转发给各平台的 dispatch"]
    E --> F["RoboTwin / RoboDojo 共用 Controller"]
    E --> G["LLM4Robot 仿真 R5"]
    E --> H["LIBERO-Pro Panda"]
    F --> I["双臂规划、同步和逐步监控"]
    I --> J["平台执行并回传观测与结果"]
    G --> J
    H --> J
    J -->|更新状态及动作记录| B
    J -->|结束| K["平台原生判定和结果核查"]
    C -->|FINISH| K
    L["真机传感器"] --> M["RealObservations 仅校验与读取"]
```

1. 从 [episode.py 的 loop 和 execute](../simpleharness/core/episode.py) 开始。四个平台共用这一层。双臂的 [工具绑定](../simpleharness/core/bindings.py) 和 [使用说明](../simpleharness/core/guide.txt) 展示了 RoboTwin、RoboDojo 中策略能做哪些操作。
2. 顺着一次 `robo.carry` 读 [Controller.dispatch 和 execute](../simpleharness/manipulation/aligned.py)。[反馈模块](../simpleharness/feedback/grip.py) 计算两手目标、检查支撑和滑落，[运动规划](../simpleharness/manipulation/aligned_motion.py) 生成同步轨迹，[视觉模块](../simpleharness/perception/aligned_vision.py) 提供定位和物体运动检查。RoboDojo 另有 [X5 夹爪估计](../simpleharness/adapters/robodojo/dojo_grip.py)。
3. 查看 [campaign.py](../experiments/campaign.py) 如何区分批次，再看 [audit.py](../experiments/audit.py) 如何核对回执。RoboTwin 历史 500 轮与 160 轮复测走过 [旧控制器](../simpleharness/legacy/robotwin.py) 和 [旧反馈扩展](../simpleharness/legacy/robotwin_feedback.py)。这些成绩只代表对应历史配置。

## 源码目录

| 目录 | 主要内容 |
| --- | --- |
| [core](../simpleharness/core/) | [episode.py](../simpleharness/core/episode.py) 管理每轮决策和动作记录，[worker.py](../simpleharness/core/worker.py) 处理隔离执行与通信，[advisor.py](../simpleharness/core/advisor.py) 提供可选建议 |
| [perception](../simpleharness/perception/) | RGB 定位、几何、相机标定、跟踪 |
| [manipulation](../simpleharness/manipulation/) | [aligned.py](../simpleharness/manipulation/aligned.py) 协调两臂，[aligned_motion.py](../simpleharness/manipulation/aligned_motion.py) 规划路径，[primitives.py](../simpleharness/manipulation/primitives.py) 提供通用操作 |
| [feedback](../simpleharness/feedback/) | 实测夹爪状态、松手保护和运动进度 |
| [adapters](../simpleharness/adapters/) | 按平台组织控制与观测，Panda 在 [libero/panda.py](../simpleharness/adapters/libero/panda.py)，R5 的工具和几何文件在 [llm4robot](../simpleharness/adapters/llm4robot/) |
| [legacy](../simpleharness/legacy/) | 用于复现历史 RoboTwin 基线和反馈版的控制器 |
| [experiments](../experiments/) | 评测配置、批跑、离线消融、动作回放和回执核查 |
| [tools](../tools/) | 宿主机脚本、原生平台启动入口和旧命令兼容入口 |

新代码直接从子包导入，例如 `from simpleharness.manipulation.aligned import Controller`。旧导入 `simpleharness.aligned` 指向同一个模块。旧命令 `python -m tools.aligned.audit` 仍可使用，当前入口是 `python -m experiments.audit`。在编辑器打开旧路径的文件时，请按上表切换到实际源码。

迁移改变了用于校验的源码哈希。复现旧批次时使用该批次冻结的源码。新批次在客户端和主机部署同一份 `simpleharness/`、`tools/` 和 `experiments/`，保留仓库中的相对符号链接，单独创建评测目录。历史 `runs/` 及其 `profile.json` 保持原样。

## 平台与反馈

[策略循环](../simpleharness/core/episode.py) 保留任务指令、最近五次实际消耗控制步的动作摘要、预算和回执。预览、查询和未执行的请求保留在调用日志里。[反馈模块](../simpleharness/feedback/grip.py) 使用夹爪命令与实测开度判断可能接触、疑似夹空和开度突降。搬运时检测到疑似滑落后，系统会拦截另一只手的松开指令，包括直接开爪。等待、重读状态或视觉确认都不能解除保护。滑落侧须有张开的实测记录，随后重新夹紧并出现可能接触的信号。开度无法确认物体身份或任务成功。所有成绩取自各平台的原生判定。

| 平台 | 调用入口 | 观测和控制差异 |
|---|---|---|
| RoboTwin | [TwinSource](../simpleharness/adapters/robotwin/policy.py) | 三路 RGB、相机参数和实测开度。按原生关节步检查反馈。 |
| RoboDojo | [原版](../simpleharness/adapters/robodojo/model.py) · [夹爪估计版](../simpleharness/adapters/robodojo/grip_model.py) | 三路 RGB，无实测开度。原版状态未知，新版根据限幅指令估计开度和接触。搬运、带载旋转和换抓松手仍需逐次确认视觉支撑。 |
| LLM4Robot 仿真 | [R5 适配器](../simpleharness/adapters/llm4robot/policy.py) | RGB-D、已拟合的固定相机、实测开度和原生笛卡尔运动。保留 I 版几何、跟踪及换抓工具。仅 L3-03 可原生同步，反馈粒度为一次原生命令。 |
| LIBERO-Pro | [Panda 适配器](../simpleharness/adapters/libero/policy.py) | 单臂，固定和腕部 RGB，可选对齐深度，使用 H2 的控制步计数。夹爪方向在适配器转换。 |
| LLM4Robot 真机 | [RealObservations](../simpleharness/adapters/real_observations.py) | 只读。调用方提供同一坐标系下的两手实测位姿、夹爪读数、相机和时间戳。拒绝过期、不同步或同一相机时间戳重复、倒退的输入。没有连接实体控制器、下发动作或验证物理效果。 |

RoboTwin 和 RoboDojo 的底层运动学与 v2 路径时序依赖外部 HexaShell，RoboTwin 还使用 TwinSim。详见[双臂接口说明](aligned.md)。共用逻辑不抹平传感器、运动学、模型、提示词或步数差异。三个双臂平台共用反馈和搬运逻辑，单臂平台不暴露双臂动作。

## 看图与定位

在 RoboTwin、LLM4Robot 仿真和启用 `--precision-motion` 的 LIBERO-Pro 共用入口中，用 `robo.look(camera, crop=(top, left, bottom, right), zoom=2)` 请求局部 RGB。三者使用[同一裁剪实现](../simpleharness/perception/inspection.py)。坐标取原始像素，右边和下边界不包含在内。每轮最多 8 张，合计不超过 4,194,304 像素。图片只随下一轮观测返回一次，按 `image_order` 排列。`look_views` 给出来源相机和采集步。动作前的局部图只供回看。定位仍用当前完整画面的像素，读取 `robo.locate(camera, (row, col))['xyz']` 前要确认结果有效。

- RoboTwin 保留原三路 RGB 和原来的多视角定位。附加裁剪不提供深度。批跑客户端和仿真端需同时更新。
- R5 仿真使用 `native_hw` 指定的原始分辨率。真机端只读，使用 `RealObservations.read` 返回的同步快照调用 `views.look(camera, crop=..., zoom=2)`，直接得到像素副本。几何查询沿用 `views.pixel_to_3d`。快照不会刷新传感器时间戳。
- LIBERO-Pro 还接受本回合保存的帧编号，保留全局 `look`。仅在同一控制步、机器人状态未变且已测得全开稳定时复用重复的全开指令。夹紧、部分松开、超时后的重试都保留原有等待。复核时，历史腕部图用于辨认物品，当前图用于检查最终位置。原生评测负责判定成功。

## 接入与隔离

- 新版按显式入口启用。旧 RoboTwin、RoboDojo 队列保持原来的入口。新队列需要独立目录、冻结的任务清单和对应适配器。启动旧队列不会切换版本。
- LLM4Robot 的批跑客户端和主机通过 `SH_HARNESS=shared-v1` 与 `R5_STAGE=I` 选择共用执行循环。仍需原有 R5 环境及通过检查的相机拟合文件。原始资产和修改啮合的开发设置单独统计。
- LIBERO-Pro 通过 [run_rgb.py](../tools/run_rgb.py) 的 `--shared-harness` 选择入口，需要 H2、Panda 运动环境和隔离执行器。按实验协议单独指定 RGB 或 RGB-D。
- 隔离执行器依赖本机已有的 Docker 镜像及 `R5_REFERENCE`。仓库不包含外部模拟器、机器人资产、凭据、标定存档或原始实验数据。
- [check_shared](../experiments/audit.py) 统计前应传入整组回执。LIBERO-Pro 组内控制预算统一，280 步和 520 步分开。RoboTwin 和 RoboDojo 按任务核对原生步数上限。LLM4Robot 按决策数、回复数与时间预算分组。原生判分、初态、模型及推理强度仍须单独核对。

### 双臂批跑入口

两套新目录位于 `runs/` 下。客户端的 `pause` 文件保留时，新入口会直接退出。历史目录沿用原来的入口与回执，不自动迁移成绩。

| 目录名 | 从客户端该目录调用的脚本 | 主机端策略 |
|---|---|---|
| `robotwin-shared-v1-20261221` | [tools/robotwin/queue_trials.py](../tools/robotwin/queue_trials.py) | `simpleharness/adapters/robotwin/policy.py` |
| `robodojo-shared-v1-20261221` | [experiments/dojo_batch.py](../experiments/dojo_batch.py) | `simpleharness/adapters/robodojo/model.py` |
| `robodojo-shared-grip-recovery-20261222` | [experiments/dojo_batch.py](../experiments/dojo_batch.py) | `simpleharness/adapters/robodojo/grip_model.py` |

### RoboDojo 夹爪估计

`robodojo-shared-grip-` 前缀启用[夹爪反馈](../simpleharness/adapters/robodojo/dojo_grip.py)。执行循环仍为 `shared-v1`，适配器和首轮 API 说明分别有独立摘要。回执标记 `grip_estimated=true`、`grip_measured=false`。禁止与旧版合并计分。

- 每只手的 `command` 保留发出的目标。公开观测 `*_ee_joint_state[0]` 记录为 `applied_command`。移动另一只手或等待时延续目标。未读取物体位姿、接触真值或奖励。
- X5 控制器将指令限制在实际开度归一化值上下 0.2 内。若指令被限幅，按限幅方向反推开度，否则按读数近似。两指行程合计 108 mm，指垫偏置 19.3 mm。偏置与闭合、卡滞阈值参考 HexaShell 的 `world.py` 和 `motion/rig.py`。换控制器或上真机时须重新核对这些参数。
- `gap_estimate_m` 是估计间距，实测字段 `gap` 保留为空。持续闭合时，连续两步出现稳定阻力才将 `holding_estimate` 设为真。张开或疑似夹空为假，过渡、卡滞、疑似滑落等情况可能为未知。夹到桌沿也可能产生阻力，薄物体可能被判空。
- 保持夹紧时，相对首次稳定接触的估计间距缩小超过 12 mm，或支撑手夹空，会触发 `suspected_slip`。主动松手不触发该侧滑落。开度不变的滑动仍需用图像检查。
- 回执中带有 `capabilities.slip_recovery=next_turn` 的版本遇到新的滑落警报会中止当前运动并打断本轮脚本。即使脚本捕获异常，本轮也不能再执行运动。下一轮提供新图像和 `slip_stop` 涉及的手臂列表。检查物体和剩余支撑后，可用 `robo.gripper(arm,1)` 分别开爪，再接近和夹紧。双手同时报警时也可恢复。重新张开会清除该手的滑落标记，`last_event` 保留历史。交接用的 `robo.release` 仍要求对侧支撑。此改动只用于 RoboDojo 的估计反馈。
- 初版 `robodojo-shared-grip-20261222` 采用持续互锁，单独保留。修复版复用同一组 11 题 × 5 个初态，适配器、执行脚本和说明摘要均已更新。两批成绩分开统计，按相同初态与无夹爪估计版比较。

[campaign.py](../experiments/campaign.py) 依赖已有的任务清单、主机配置、模拟器资产和外部 HexaShell 环境。新建批次时，在项目根目录分别用 `python -B -m experiments.campaign client <目录名>` 和 `python -B -m experiments.campaign host <目录名>` 创建客户端及主机目录。共享盘只需创建一次主机目录。脚本拒绝覆盖已有目录。

可在每台执行主机项目根目录运行 `python -B -m experiments.campaign check <目录名>`。检查使用部署解释器加载策略和运动控制器，不启动模拟器。派发前核对两端的执行循环、适配器、隔离脚本和接口说明摘要。X5 策略环境可从 `runs/robodojo340-20261220` 加载已有的 HexaShell，缺失依赖或 IK 文件摘要不符时中止。

RoboDojo 的 `XPolicyLab/setup_policy_server.py` 须在新批次目录保存独立副本。若用软链接指向旧批次，Python 会优先从旧目录加载 `XPolicyLab.py` 和策略，即使新目录的 `model.py` 指向正确。预检会核对启动脚本实际位置，并通过 XPolicyLab 的加载函数验证策略。首次部署时可用 `smoke` 开头的标签进行一步固定脚本验证，核对返回的 `harness_version`、`motion` 和原生步数。此类回执不计入自主评测。

## 离线复查

安装项目及测试依赖后可在项目根目录运行 `python -B -m unittest discover -s tests`。四个仿真适配器已用固定脚本验证调用链，H2 工具和机器人状态可由测试替身提供。没有据此计算新版成功率。真机测试只检查合成观测的时间与开度逻辑。

持有本地历史回执时可运行 `python -B -m experiments.audit`。下表只描述历史版本。

| 记录 | 历史成功次数 | 解释 |
|---|---:|---|
| RoboTwin 无 Skill 全套 | 416/500 | 原版 50 题，各 10 个种子。 |
| RoboTwin 反馈子集 | 96/160 | 按原版表现筛出的 16 题。相同初态原版 86/160。34 轮改善、24 轮退步。用这批替换原版相应结果得到 426/500，限于事后分析。 |
| LLM4Robot 双臂五题 | 13/25 | 原始种子 0 共 19 轮，开发种子共 6 轮。动作决策、回复和时间预算有四种组合。 |
| RoboDojo X5 | 11/34 | 暂停时 34 条有效回执。该入口未启用新反馈，另有 3 条待核查、10 条暂停、293 条待评。 |

同一口径的比较需要固定平台内的任务、初态、资产、传感器、模型与预算。先前挑选的子集适合做配对诊断。若要报告统一版完整成功率，需要完整覆盖预先选定的评测清单。

## RoboTwin 双臂协同配对测试

[当前冻结的无 Skill 版本](phase1-noskill-20261223.md) · [策略开关](../simpleharness/adapters/robotwin/ablation.py)

在共享入口中，`robotwin-shared-basic-` 前缀选择对照组，隐藏 `robo.pair`、`robo.matches` 和 `robo.carry`。完整组使用 `robotwin-shared-full-` 前缀。两组均保留同步运动、夹持反馈和保护逻辑。下方离线脚本使用独立的分组，不能把 `no-carry` 的结果记入 `basic`。

## RoboTwin 离线消融检查

[开关实现](../experiments/offline_ablation.py) · [固定动作和断言](../tests/test_robotwin_ablation.py)

| 组别 | 策略可用能力 | 仍保留 |
|---|---|---|
| `full` | 原有动作和反馈 | 支撑和滑落保护 |
| `no-carry` | 移除 `robo.carry` 并拦截同名请求 | `dual`、`sync`、夹持反馈和底层保护 |
| `no-grip` | 隐藏开度、间距、接触判断和最近事件，夹持异常仅返回通用停止或拒绝 | 夹爪指令、RGB、关节状态、协同搬运和底层保护 |

在仓库根目录运行以下命令。测试使用合成观测、简化运动学和固定的抬升动作，不调用模型或仿真器。

```bash
OPENBLAS_NUM_THREADS=1 python -B -m unittest discover -s tests -p 'test_robotwin_ablation.py' -v
```

检查三组的初态和指令轨迹是否一致，验证夹爪信息在状态、动作结果和记忆中的可见性，并注入一次左侧间距突降，检查另一侧松手请求是否被拦截。关闭搬运工具时，固定脚本指定等价的双臂目标。三组只用于离线检查，未接入批跑队列。实际任务中策略能否自行构造等价动作、成功率如何变化，还需要配对仿真验证。
