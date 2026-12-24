# 用 RGB-D 检查容器分格

LIBERO-Pro 共享入口在开启 `--review-actions` 且有标定和对齐深度时提供两个只读接口。检查 `capabilities.compartments` 即可确认可用性。几何计算只依赖 NumPy、相机标定和当前帧的光轴深度，长度单位为米，世界坐标 Z 轴向上。

## 使用方法

在物体遮挡容器之前，让模型按 RGB 画面给出紧贴完整外沿的像素框。像素用行、列表示，右边界和下边界不计入框中。

```python
layout = robo.compartments("agentview", (top, left, bottom, right))
print(layout)
```

- `openings` 中每个候选格含中心 `center_xy_m`、开口投影 `rim_pixel_rc`、壁间跨度 `span_uv_m` 和可见壁高 `wall_z_m`。壁高按 −u、+u、−v、+v 排列，表示世界坐标中的 Z 值。壁间跨度包含估计误差和壁厚，预留夹爪和物体的间隙。
- `axes_uv` 给出两条局部轴在世界 XY 平面上的单位向量。`aligned_pairs` 列出共用一道隔板、两侧边界对齐的格子对，按对应轴坐标递增排列。结合图像和指令判断容器朝向，编号仅对当前布局有效。
- `insufficient_evidence` 表示看不到足够的边界或内部落差。换角度观察并重新测量。中心只有 XY 坐标，下降高度需要单独测量。

容器保持静止时，选取当前画面中物体上的多个点，逐个对照之前选定的格子。容器移动或标定变化后重新测量。

```python
for pixel in object_pixels:
    print(robo.check_region(layout["id"], opening_index, "wrist", pixel))
```

`inside_xy` 和 `outside_xy` 表示单点在水平投影中的位置。`margin_m` 为沿局部轴到最近边界的带符号余量，格内为正，格外为负。边界 10 毫米以内返回 `near_wall`，无深度返回 `unknown`。即使某个点落在格内，仍须检查物体整体、支撑、松手和稳定性。模型在复核时可看到同一控制步的最近一次检查，任务成绩始终由原生评测器给出。

## 适用范围

[几何模块](../simpleharness/perception/compartments.py)从深度突变和竖直面提取边界，拟合一组正交方向，用逐段可见证据组合矩形，再检查开口内部是否有落差。适用于直立的矩形容器，候选边长范围为 34 至 600 毫米。曲面、严重遮挡、反光缺深度、过大的取景框或已放入的物体都可能导致误判。仅接入 [LIBERO-Pro](../simpleharness/adapters/libero/policy.py)。[离线测试](../tests/test_compartments.py)覆盖部分隔板、旋转、镜像、深度噪声和跨帧核对。真机精度和任务成功率仍待验证。
