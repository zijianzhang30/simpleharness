# 三个平台的双臂接口

下表针对 BiForge 完整双臂配置。主入口共用 [决策循环](../simpleharness/core/episode.py) 和 [夹持反馈](../simpleharness/feedback/grip.py)。RoboTwin 和 robosuite 还共用 [逐步控制器](../simpleharness/manipulation/aligned.py)。独立的单臂接口、历史冻结包、RoboTwin 基础消融组和对照方法有各自的工具集合。

| 能力 | [LLM4Robot](../simpleharness/adapters/llm4robot/policy.py) | [RoboTwin](../simpleharness/adapters/robotwin/policy.py) | [robosuite 双臂](../simpleharness/adapters/robosuite/biforge_full.py) |
|---|---|---|---|
| 执行与反馈 | R5，每条原生命令后 | X5，每个控制步 | 七关节 Panda，每个控制步 |
| 视觉 | RGB-D | RGB | RGB |
| 同步移动 | 由原生能力限制，当前仅 L3-03 | 支持 | 支持 |
| 新闭爪反馈 | 命令结束后测量 | 最多额外 8 步 | 最多额外 20 步 |
| 无活动手指 | 按本体状态检查 | 按本体状态检查 | 固定工具拒绝夹爪命令 |

## 如何跨平台调用

使用 `robo` 的以下公共接口。优先用关键字传递可选参数，尤其是 `preview` 和 `limit`。先检查本轮的 `capabilities`。

| 接口 | 共同约定和差异 |
|---|---|
| `state`、`observe`、`look`、`locate` | 查看状态、图像、指定 RGB 裁剪和定位。R5 可用深度，另外两边可指定平面或跨视角对应点。裁剪附在下一轮，保留取图时的步数 |
| `move`、`gripper`、`sync`、`dual` | 世界坐标以米为单位。跨平台姿态用 WXYZ 四元数。夹爪命令 0 闭合、1 张开。状态中 gap 是实测米数。双目标执行要求同步可用 |
| `pair`、`preview`、`matches` | 读取双臂快照，检查目标，匹配左右候选。动作后重新取快照。匹配结果的 candidates 含 i、j 和 poses。R5 按端点和间隙筛选并保留原有 options，另两边按轨迹成本排序。候选仍须检查能否执行 |
| `carry`、`release` | 默认仅预演。显式传入 preview=False 才执行。共同搬运要求可同步且两边有支撑。放开一手前检查另一手。实测支撑不足时不能靠 verified=True 放行 |
| `turn`、`refine_axis` | 旋转前可用观测点修正轴。turn 默认预演。R5 兼容原 execute 关键字，不能同时传 execute 和 preview。各本体的默认容差和反馈字段有差别 |
| `route` | 参数不可直接互换。R5 检查一只手的一组候选姿态，另外两边对目标字典规划轨迹 |

`act`、`wait`、`approaches`、`watch` 等逐步控制器工具只在后两边提供。R5 使用原生动作、深度跟踪和专用约束工具。禁止将同步不可用时的两次单臂移动记录为同步执行。

## 夹持判断

夹爪收紧时的间距不能作为抓稳基准。逐步控制器等待连续两次读数变化都不超过 1 毫米，原来已承重的手继续监测。抓稳后，短动作之间保留同一次闭爪的夹距参照。夹距累计缩小超过 12 毫米，或闭合间距降到 4 毫米及以下，都需要检查是否失抓。空手可以重新张开，已锁定的失抓信号需要实测张开再重新夹持。

`possible_contact` 只表示可能接触。发生运动错误且夹距继续缩小时，`support_recheck` 标明需要复核的手。保持支撑并检查画面，再用等待或安全的短命令获取稳定读数。仅读取旧状态不能解除复核。真实接触和任务成功由环境独立判定。

## 测试和版本

`python -m pytest -q tests/test_three_platform_control.py tests/test_aligned_robosuite.py tests/test_shared_harness.py` 可检查工具导出、预演、夹持变化和来源记录。使用合成测量，不需要模型、GPU 或仿真评测。

[robosuite 完整入口](../experiments/robosuite_full_episode.py) 对应 robosuite 1.5.2，使用独立的冻结方法目录，依赖外部运行环境、隔离执行器和相应的上游运动库。可用 SIMPLEHARNESS_LAB、SIMPLEHARNESS_PROFILE_GUARD、ROBOSUITE_PYTHON 指定本机配置。ROBOSUITE_METHOD_SOURCE 选择待验证的完整方法目录，默认是该批次下的 method-base。主仓库更新不会覆盖已有目录。

新批次的执行器检查必须与待发布的方法目录和入口文件摘要匹配。旧目录保持只读复用，代码变化时另用新标签。BiForge 回执分别保留核心、适配器、提示和执行器的摘要，以及实际传感器与能力。历史成绩应按当时版本解释。
