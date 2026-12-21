# 通用操作反馈与自标定

这组算法只读公开的观测和运动学预览。任务名、成功判定器、物体真值以及历史任务 Skill 都不进入规划。RoboTwin 的 `feedback` 配置已经接入仿真执行。其余平台当前提供离线或只读接口，尚未在这些平台闭环运行新版策略。

## 相机与坐标系

所有三维点在同一个右手坐标系中，以米计，工作面近似水平，Z 向上。每张图的光学坐标为 X 向右、Y 向下、Z 向前。像素采用零起始的行、列，整数表示像素中心。使用当前分辨率已校正畸变的图像。腕相机外参必须与图像采集时的手腕姿态对应。

- `simpleharness.calibrated_views.fit_fixed` 复用原有固定相机自标定。输入为测得的机器人三维点及对应图像点，至少 10 个拟合姿态和 4 个独立验证姿态。沿用 [LIBERO 自标定](self-calibration.md) 的 `agentview` 记录格式，像素坐标从栅格边沿算起。返回供新接口使用的整数中心相机模型和原始拟合报告。可用 `cache` 和 `rig` 复用拟合，但仍需新验证点。其他机型应单独实现地标采集，不能沿用 Panda 的运动或手指检测假设。
- `simpleharness.observation_adapters.r5_camera` 读取经过质量检查的 R5 固定相机标定。LIBERO 既有相机可直接使用 `Camera` 和 `WristMount.at`。RoboDojo 的 `dojo_camera` 将相机朝向转换为光学坐标。RoboTwin 这轮继续使用 SAPIEN 内外参并修正像素中心约定。自动测桌高不会重新拟合相机。
- `View` 记录标定来源、时间戳、RGB 和可选的配准光轴深度。`Views` 在构造时检查各帧的时差和年龄。每次决策前基于同一时钟重新构造，抓取后重测。有效深度、已知平面、指定对应点三角化、水平纹理块自动匹配是不同的定位方式。匹配不唯一或视角分歧时返回未知。
- `Views.table` 在配置的高度范围内寻找占主导的水平面。有深度时先检查三维点的高度分布。无深度时把多个图像块投影到一系列水平面，筛选相关性和空间覆盖。只有已知桌子远边的世界 Y 坐标时才使用桌沿估计。大面积平面物体、弱纹理或遮挡可能导致错误，不能把这一数值当作机械限位。

```python
from simpleharness.calibrated_views import View, Views

# 由采集端提供相机、同步的 RGB 与可选深度，以及当前的时钟读数。
batch = Views({"fixed": View(camera, rgb, timestamp, "checked_fit", depth_m)},
              now_s=now, max_age_s=allowed_age, max_skew_s=allowed_skew)
table = batch.table("fixed", bounds=work_surface_range)
point = batch.pixel_to_3d("fixed", (row, col), bounds=object_height_range)
```

## 手臂状态和动作预检

`simpleharness.manipulation` 不包含执行器。单臂可用 `Hand`、`grip_status` 和 `choose_route`。双臂可用 `translate` 以共同中点平移，默认保持末端相对偏移，独立物体才传第二只手减第一只手的相对向量。搬运同时检查夹爪间隙变化。间隙是接触线索，无法确认物体身份、方向或是否滑动。

`choose_route` 的平台回调只生成可执行候选及采样函数。每条候选含实际路径、动作步数、代价和按归一化时间采样的工具点。默认保留目标身份，仅在调用者明确允许时互换。按联合动作时长及关节行程排序，并检查采样工具点间距和剩余步数。此检查不覆盖完整连杆、静止手臂、物体或环境碰撞，也不保证两次采样之间的安全。

| 入口 | 当前适配范围 |
|---|---|
| RoboTwin | 仿真闭环。三路 RGB，`robo.locate`、`robo.route` 和 `robo.carry`。后两个默认只预览。 |
| RoboDojo | 只读 CameraInfo 和 Status 接口。执行的夹爪指令只作估计，不作为实测开度。 |
| LLM4Robot | 读 R5 固定相机拟合与双臂状态。由平台传入归一化开度到米的标定函数。 |
| LIBERO-PRO | 固定与腕相机以及单臂状态。可用历史 RGB-D 回放检查反投影。 |
| 真机 | 仅建议离线或只读验证。需接入实测标定、时间同步、机器人控制器的完整碰撞检查、速度和力限制、失效停止。未测试下发运动。 |

## 验证和复现

```sh
python -B -m unittest discover -s tests
cd runs/robotwin-feedback-20261220
source env.sh
python -B ../../tools/robotwin/audit.py
```

仿真诊断目录独立于原 500 轮。客户端与主机都使用 `feedback` 配置。使用同一客户端的 `queue_trials.py` 可恢复未完成回合。约定及主机依赖见 [RoboTwin 评测](robotwin.md)。本轮没有训练新模型。两个成功对照和八个历史失败初态只用于检查回归，不能替代全套成功率或单个算法的消融实验。

### 2026-12-20 检查记录

- 在八卡和两卡主机上执行 RoboTwin 仿真推理。初步检查命令为 `bash tools/robotwin/launch.sh 0 place_dual_shoes 0 feedback-smoke01 feedback`，通过标准输入发送像素定位、路径预检、零位移同步和空载搬运请求。按预期拒绝空抓搬运。模型验证由独立目录的 `source env.sh && python -Bu ../../tools/robotwin/queue_trials.py` 发起。
- 用 `bash runs/robotwin-feedback-20261220/independent.sh 0` 和同一命令的参数 1 在仿真 GPU 上采集新的静止帧。运行 `PYTHONPATH=. python -B runs/robotwin-feedback-20261220/table_check.py`，最终未参与调整的 12 个初态均返回高度，绝对误差中位数 0.11 毫米，最大 1.79 毫米。模拟器高度仅在事后评分时使用。此前用于调试的另外 32 个场景中有 4 个因证据不足返回未知。以上均为仿真几何检查。
- 用 `PYTHONPATH=. python -B runs/robotwin-feedback-20261220/check_adapters.py` 回放 LIBERO-PRO 的 968 次固定相机和 737 次腕相机反投影，复现存档数值。R5 读取已有固定相机拟合，核对 21 个状态记录及相机投影。RoboDojo 通过原接口的 54 次投影对照。另用原标定工具从 LIBERO 的空夹爪图像重新拟合固定相机，一组 18 个拟合点和 6 个验证点的验证误差中位数为 1.14 像素。姿态不足、手臂漂移或验证误差超限的历史标定集会被拒绝。
- 本次是几何算法，无训练阶段。单元测试 384 项通过，1 项因缺少可选 H2 主机跳过。以上本地实验脚本和记录位于运行目录，未随源代码入库。
