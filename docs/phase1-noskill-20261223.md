# SimpleHarness 无 Skill 基线 · 2026-12-23

版本 `phase1-noskill-20261223`。此版冻结了源码和两个 RoboTwin 实验组的接口，未加载历史程序、任务笔记或经验检索库。回合内的动作记忆、夹爪反馈、几何工具和可选标定仍可用。后续仿真范围为 RoboTwin、LIBERO-Pro 和 LLM4Robot。

## 已验证的改动

- [操作说明](../simpleharness/core/guide.txt)明确区分共持物体和分别持物。共持时保持相对位姿，分别持物时可指定右手位置减左手位置的目标向量。模型先预览，再显式执行。两组都保留对物体身份、相对顺序和目标位置的检查。
- [RoboTwin 夹持反馈](../simpleharness/manipulation/aligned.py)对新发起的闭合命令检查实测开口。连续两次变化均不超过 1 mm 才视为稳定，最多与关节到位等待共用 8 个附加控制步，均计入原生预算。稳定只说明开口停止变化，仍要用图像确认物体。等待期间另一只承重手的滑落保护持续生效。
- 超出等待预算时会报告 `grip_unsettled`。继续搬运前可用 `robo.wait(3)` 再检查，或在确认支撑后单独打开夹空的一侧。已建立夹持后双侧同时出现滑落警报时，仍保持原有松手限制。
- [消融开关](../simpleharness/adapters/robotwin/ablation.py)允许 full 组使用 pair、matches 和 carry，basic 组去掉这三个接口和对应的引导。同步运动和反馈保护在两组一致。R5 和 LIBERO-Pro 保留各自的原生控制器。

## 验证边界

472 项离线测试通过。[夹爪测试](../tests/test_aligned_settle.py)使用历史回合的开口读数和合成中间值。测试覆盖空抓后单侧重抓、另一侧承重时的滑落中断、步数上界与超限恢复。

远端检查读取双瓶种子 10 和抬锅种子 1 的初始图像及关节状态，使用合成相机参数、固定动作、已安装的运动规划库、隔离执行器和理想关节反馈。每项检查执行 10 步。没有调用模型或重新运行物理仿真。本版本尚无原生成功率。此前的六回合评测使用不同的快照，不能计入此版本。

## 复现

仓库内的[文件清单](phase1-noskill-20261223.sha256)记录了 259 个源码、资源及测试文件的 SHA-256。实验机的完整快照还包含 5 个依赖本地环境的启动和检查脚本。它们与原始日志和压缩包一起保留在实验机上。

从仓库根目录执行以下检查。还原该版本时，先检出对应的 Git 提交。模拟器、依赖、模型配置和历史数据另行提供。完整测试使用了可选的 H2 库，需在 Python 环境中能导入 `pyrualean`。

```bash
sha256sum --check --quiet docs/phase1-noskill-20261223.sha256
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m unittest discover -s tests -v
```
