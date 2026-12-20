# L3-02 开发仿真的接触材料

SimpleHarness 的 L3-02 开发仿真默认加载 [r5_stud_max.usda](r5_stud_max.usda)。机械臂、两只夹爪和螺母都沿用原始资产，螺杆与其他材料接触时，摩擦合成方式由 `average` 改为 `max`。这会影响它与夹爪、台面和支撑物的接触。螺杆与螺母原有静摩擦系数都是 0.25，动摩擦系数都是 0.20。对这两个相同系数求平均或最大值，数值相同。完整旋松过程仍需验证。

参数只作用于运行时 USD 会话层。交付文件没有修改。其他任务使用原始资产。使用客户端 `runs/llm4robot8-20261218/batch.py` 或在服务器上直接启动时均可设置环境变量。

| R5_CONTACT_PROFILE | L3-02 行为 | 用途 |
|---|---|---|
| `stock` | 不叠加额外材料 | 原始环境对照、正式可比评测 |
| `studmax` | 只改变杆的摩擦合成方式 | 本地开发默认值 |
| `grip_v1` | 杆使用原始材料，两臂四个指尖显式绑定静摩擦 1.2、动摩擦 1.0 | 复现早期指尖实验 |

三种配置互斥。旧变量 `R5_PAD_PROFILE` 在没有设置 `R5_CONTACT_PROFILE` 时仍可用于选择 `grip_v1` 或 `stock`。两个调整版的实验都需单独汇报，不与原始榜单成绩混算。它们没有经过实机标定。

客户端将版本写入 `settings.json` 的启动参数。调整版在仿真主机的 `generation.json` 中记录 `modified_simulation`、`contact_profile`、`contact_sha256`。具体设置保存在 `stud_material.json` 或 `finger_material.json`。

[只改螺杆的实验](../../../runs/r5-stud-controls-20261219/report.md) · [抓点与指尖对照](../../../runs/r5-lift-controls-20261219/report.md)

## L3-02 初始啮合深度

`R5_NUT_START=one_turn` 是 `studmax` 的开发默认值。原始螺杆、螺母尺寸和 1.5 mm 螺距不变。校验归档初态后，沿螺杆局部正 Z 轴将螺母外移约 9 mm，保留 1.5 mm 啮合。移动量对应六个完整螺距，保留螺纹相位。仅在重置时设置位姿。相机、控制器、接触计算与原生评测沿用原实现。

`R5_NUT_START=original` 保留约 10.5 mm 啮合，适用于复现此前的 H 版实验。`stock` 和 `grip_v1` 默认使用 `original`。复现实验时建议同时指定两项参数。正式原始资产对照应使用 `R5_CONTACT_PROFILE=stock R5_NUT_START=original`。其他任务不使用螺母初态选项。

检查输出中的 `initial_layout.json`、`scene.json` 和 `generation.json`，核对初始位姿、材料与参数。修改初态或材料的实验只作为开发结果。转满一圈后，螺母内侧边缘在理想状态下刚到杆端。原生双握移除还需要沿轴越过杆端 0.3 mm 以上，且两件之间的接触力低于 0.005 N。
