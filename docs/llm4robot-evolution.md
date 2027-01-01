# LLM4Robot Skill 进化与加载

这个分支提供两种进化流程和五份冻结的 Astra Skill。Astra 6.3 负责综合历史经验，Sol 6.2 负责执行。两种流程都保持模型权重不变。

## 加载已评测的版本

从源码仓库根目录运行。下面的命令离线核对正文和助手的 SHA-256，打印每题的版本回执。

```bash
python -m experiments.llm4robot_evolution
python -m unittest discover -s tests -p 'test_llm4robot*.py'
```

| 任务 | 起点 | 写作参考轨迹（成功 / 失败） | 冻结文件 |
| --- | --- | ---: | --- |
| 套杯 | 静态 E | 2 / 2 | [L1-04](../skills/astra/L1-04/) |
| 拔笔帽 | 静态 E | 11 / 1 | [L2-01](../skills/astra/L2-01/) |
| 抽书 | 静态 E | 19 / 9 | [L2-02](../skills/astra/L2-02/) |
| 拧螺母 | J V4 | 52 / 48 | [L3-02](../skills/astra/L3-02/) |
| 旋转推书 | S V2 | 13 / 98 | [L3-03](../skills/astra/L3-03/) |

上表是写作时的输入分布。终评没有参与写作。两个难题的轨迹包含多个开发版本，部分来自后来发现有碰撞误拦的环境。历史推书反馈按两书最终进框标注。后续复核还要求两书共同旋转至少 300°。复核不会追溯改变已生成的 Skill。

每个目录包含 `SKILL.md`、`helpers.py` 和 `metadata.json`。正文和助手保留评测版本的文件内容。公开元数据记录起点、来源数量和摘要，省略内部回合名和运行路径。

```python
from simpleharness.core.skills import load_variant

skill = load_variant("L3-03", "executable", "astra")
print(skill.receipt())
print([name for name, args, doc in skill.functions])
```

在运行 [LLM4Robot 适配器](../simpleharness/adapters/llm4robot/policy.py) 的进程中同时设置以下两个变量。分布式运行时需要在仿真端设置。

```bash
export SH_SKILL_MODE=executable
export SH_SKILL_VARIANT=astra
```

`static` 是默认版本。原有静态 A–H 的内容和分组保持不变。恢复无 Skill 时取消两个变量。Astra 只支持完整模式。适配器把流程、物理知识、异常恢复及函数签名加入初始提示，把函数实现注册到 Cell 的 `skill` 命名空间。模型按需调用。回执中的 `task_skill` 记录两个内容摘要。

[历史批处理脚本](../experiments/llm4robot_skill_trials.py) 支持 E 组加 `--variant astra`，仍依赖原有的外部仿真环境和主机配置。该入口保留其历史固定布局和 `studmax` 设置。切换 Skill 不会改变物理配置。若复核后期实验，需在外部运行环境中单独匹配引擎、资产、布局、判分规则以及螺母的一圈啮合和 `grip_v1`（静摩擦 1.2，动摩擦 1.0）。

## 从已有经验生成新版本

[进化模块](../experiments/llm4robot_evolution.py) 将实验算法从集群启动脚本中分离。调用方提供模型和仿真回调。仓库不包含模型登录、原始轨迹、仿真资产或历史作业调度。这里的回调接口和写作指令经过整理，重新生成时文本可能不同。需要复用已评测的内容时请直接加载上面的冻结目录。

### 综合提炼

`pooled(parent, traces, instruction, writer, review=None)` 对比本任务的成功与失败，综合改写一版，随后冻结。可选的 `review(answer)` 用于复查文字中的物理建议。螺母版有一次这样的复查。前三题保留原有助手，两个难题允许从预先审核的几何函数中选择。写作模型输出的任意 Python 源码不会被安装。

- `parent` 是完整的 `TaskSkill`。前面三题可以用 `load_variant(task, "executable")` 取得。两道难题的历史起点只记录摘要，调用者可传入自己的起点。
- 每条 `Trace` 要有独立核验的物理结果、回合摘要和执行器当时可见的动作与观察片段。调用者负责核验原始回执、排除资产异常和终评姿态、去重并统一判分。程序还检查任务、阶段、摘要和保留种子。
- `writer(packet)` 接收任务指令、父版本、公开轨迹摘要、成功标签和可选函数目录，返回包含 `procedure`、`physical_knowledge`、`recovery` 和可选 `catalog_helpers` 的字典。历史图像如需引用，应通过公开观察传入。新版本可用 `freeze(child, folder)` 保存，再通过 `load_skill(task, "executable", root=folder)` 加载。

### 六组独立进化

`independent(root, instruction, writer, evaluate)` 用于拧螺母和旋转推书。流程、物理、恢复、代码、自适应、联合六个方向共享起点，之后各自保留或回退，最多三代。前四组只改指定模块，自适应每代自己选一个模块，联合可同时修改多个模块。

1. 每代在 73004、73005 执行当前版本。只有这两轮的执行证据交给写作模型。模型返回 `edits` 列表，包含字段、行号、替换内容和证据引用。空列表保留原版。
2. 在 73000–73003 对比父版本和候选。多成功至少两轮则采用。多一轮则双方重新配对测四轮，候选仍领先才采用。持平或退化则保留父版本。
3. 选版后在 73006、73007、73008、73100、73101 各测三次。同一任务中相同的提示内容和助手共享终评。终评只用于报告。

`evaluate(skill, phase, seed, repeat)` 返回一条 `Trace`。调用方应按传入的 Skill 执行，在返回前核对提示与助手回执，并在整个调用期间固定评分和仿真配置。独立进化返回各方向最终的 Skill、逐代决策和按内容标识去重的终评结果。综合提炼与六组独立进化的样本来源、起点和选择规则不同，不能把两者的分数差直接归因于写作模型。
