# LLM4Robot L3-02 拧螺母实验约定

从 2026-12-20 起，组内的 L3-02 开发和方法对比统一使用 **1.5 mm 浅啮合 + 螺杆 `studmax`**。表格、视频和论文中标为 **L3-02（修改场景，1.5 mm，studmax）**。原版基准单独评测，保留此前的原版成绩。

## 场景

| 项目 | 组内默认 | 原版对照 |
|---|---|---|
| 初始啮合深度 | 1.5 mm | 约 10.5 mm |
| 螺距 | 1.5 mm | 1.5 mm |
| 螺杆摩擦合并方式 | `max` | `average` |
| 螺杆、螺母静摩擦 / 动摩擦系数 | 0.25 / 0.20 | 0.25 / 0.20 |
| `R5_SUITE` | `december` | `original16` |
| `R5_NUT_START` | `one_turn` | `original` |
| `R5_CONTACT_PROFILE` | `studmax` | `stock` |

重置时沿螺杆轴向把螺母向外移 9 mm，保留一个螺距的啮合。同步更新任务描述中的螺母初始高度。仅在仿真会话中修改螺杆的摩擦合并方式，螺母、夹爪和原始资产保持不变。两个零件的摩擦系数相同，合并方式的变化主要影响螺杆与夹爪等其他材料的接触。详见[初态实现](../simpleharness/adapters/llm4robot/r5_nut_start.py)和[材料说明](../tools/llm4robot/assets/README.md)。

## 对比和计分

- SimpleHarness、PyRUA-Lean、HexaShell、ASPIRE 各测 5 次。每种方法依次覆盖归档初态 `73000` 至 `73004`，每个初态计一次有效回合。动作决策上限统一为 120。模型交互次数和超时另记。
- 四种方法共用 [`development_reset`](../tools/llm4robot/run_pyrualean_r5.py)，在各自启动器内传入相同的 `PYRUALEAN_SEED` 和以上场景参数。核对 `effective_config.json` 的种子、`initial_layout.json` 的啮合深度与布局哈希、`stud_material.json` 的材料哈希与实际参数。同一种子在四种方法下应有相同的布局哈希。
- **组内五题对比以旋拧并分离为成功。** 无需转满 360°，允许分离时松开夹爪。`one_turn` 仅描述初始啮合。原生成绩另列。
- 这轮 ASPIRE 的 5 次螺母评测均读取同一份固定 CaP 经验，按带任务 Skill 标注。SimpleHarness、PyRUA-Lean 和 HexaShell 均关闭任务 Skill。
- 仅采纳有效、已完成且有实际动作的自主评测回执。有效失败保留，启动失败或缺回执单列待查。引导诊断、不同预算和原版结果分开统计。
- 历史回合 `L3-02_long80-73002` 在约 145.6° 时脱落，原生通过，计为成功。该回合上限为 60 次动作决策，单独保留在历史记录中。

### 旋拧并分离的判定

这项组内指标是在查看实验结果后选定的。四种方法共用同一批已核验的回执。五题汇总仅替换螺母这一题的计分，其他四题沿用原生判定。

| 指标 | 回合结束时的条件 | 含义 |
|---|---|---|
| 旋拧并分离 | `rotation_witness` 和 `nut_detached` 同时为真 | 拾起后，双握期间累计有效旋转超过 2°、轴向上升超过 0.05 mm，最终已分离。允许分离时松开夹爪。 |
| 只看分离 | `nut_detached` 为真 | 包含可能滑落或碰落的情况。仅凭分离无法确认是旋拧造成的。 |

原生评测要求曾在双握、有旋转及上升证据时越过杆端并分离。只看最后一帧的夹持状态无法还原这个过程。分析失败时应核对动作被拒、开爪、分离和重新夹持的先后顺序。

从仓库根目录更新本地对照表。

```bash
python -B tools/llm4robot/score_nut_removal.py --comparison runs/hexashell-noskill-20261220/slots.csv > runs/hexashell-noskill-20261220/comparison.md
python -B tools/llm4robot/score_nut_removal.py runs/hexashell-noskill-20261220/slots.csv > runs/nut15-20261220/removal.md
```

### 2026-12-20 复测记录

本轮共 20 个回合。SimpleHarness 使用 I 版、80 轮模型交互和 4800 秒策略预算。HexaShell 沿用 40 轮模型交互上限。ASPIRE 使用 RGB 在线控制，旧进程曾在 90 分钟时超时且没有回执，本轮将其进程超时放宽到 5 小时。各方法的模型交互和耗时预算不同，比较时应注明统一的是场景、初态和动作决策上限。

组内五题总分见 `runs/hexashell-noskill-20261220/comparison.md`。本地队列的 `runs/nut15-20261220/report.md` 和同目录的 `status.json` 保留原生结果。这些运行文件仅存放在实验工作区。

## 复现 SimpleHarness

按[部署说明](llm4robot.md)配置主机和 `R5_KNOWN_HOSTS` 后，从仓库根目录运行。示例只跑一个初态，复测时为每次运行使用新标签。

```bash
cd runs/llm4robot8-20261218
R5_SUITE=december R5_DEV_SEED=73000 R5_GPU=0 \
R5_NUT_START=one_turn R5_CONTACT_PROFILE=studmax \
R5_MAX_DECISIONS=120 R5_POLICY_TURNS=80 R5_POLICY_SECONDS=4800 \
R5_STAGE=I R5_GOAL_CHECK=1 python -Bu batch.py nut15-example-73000 L3-02
```

在仿真主机的仓库根目录审计完整轨迹。

```bash
python -B tools/llm4robot/score_one_turn.py runs/eval/L3-02_nut15-example-73000
```

复现原版时改用表中原版三项参数和 `R5_DEV_SEED=0`，另取新标签。原版全套报告继续使用原版 L3-02，其他任务的设置不变。
