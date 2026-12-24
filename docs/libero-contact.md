# LIBERO-Pro 接触动作

在原有双视角 RGB-D 评测命令上启用以下选项。默认关闭，不加载历史 Skill。

```sh
--shared-harness --adaptive-motion --motion-diagnostics --review-actions --contact-motion
```

## 先看物体，再看手

1. 用 `robo.panel(camera, (top, left, bottom, right))` 框紧竖直面板。输入为像素行列，输出为世界坐标，长度单位为米。平面朝向相机，端点是可见范围。铰链所在位置需要结合固定支撑判断。取景包含多块板、遮挡严重或深度质量较差时可能拟合错误。返回 `insufficient_evidence` 时换视角或缩小选框。
2. 在无接触区域用普通移动接近。用 `robo.preview(xyz, rot=None)` 检查可达性和标称步数。预览不改变仿真状态或动作记忆，不能保证无碰撞、接触稳定或运动一定完成。
3. 平移用 `robo.slide(delta, speed=.6)`，世界坐标位移长度为 2 到 20 厘米。推门用 `robo.swing(hinge_xy, degrees, speed=.6)`，从上往下看正角为逆时针。每段扫过 1 到 90 度，弧长 1 到 25 厘米。动作保持夹爪指令，沿弧线推门时不随门旋转手腕。两者都支持 `preview=True`。控制器执行前会再次检查路径点与剩余步数。
4. 停滞后核对新画面。对比同一块板的法向和位置，观察抽屉或门的实际变化。回执的 `advance_m` 是手沿目标方向的位移，弧线时沿首尾连线投影。即使该值为正，物体也可能没有动。
5. 直线动作停滞且夹距稳定、无滑落迹象时，若手前进至少 18 毫米、横向偏差不超过 8 毫米，可获得短回退候选。检查支撑与间隙后，用 `robo.retreat(preview=True)` 预览，显式调用 `robo.retreat()` 才会沿实测位移反向退最多 3 厘米。状态变化后重新规划。

仅在 LIBERO-Pro 的 Panda 仿真入口接入。几何模块只使用标定、深度和手部状态。实际评测使用仿真深度与存档标定，真机上的噪声、力控和碰撞安全仍需独立验证。

[面板测量](../simpleharness/perception/panel.py) · [路径和位移](../simpleharness/manipulation/contact.py) · [模型接口](../simpleharness/adapters/libero/policy.py) · [离线测试](../tests/test_contact_motion.py)
