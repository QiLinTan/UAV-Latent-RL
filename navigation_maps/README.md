# F1–G1 无人机局部导航开发地图

基于感知冻结提交 `47b77a524297fe354753c25f4bc41b0a4edcbb75`，独立增加 84 个开发实例。未修改原训练池、Suite A–D、奖励、控制器或模型。使用已知参考航点控制 CF2X 在 PyBullet 中逐图飞行，检查通行、雷达与碰撞几何。**这些是地图验收记录，不能作为 RV1、T3、T5 的自主导航成绩。**

![四类场景的实测仿真轨迹](flight-checks.png)

## 任务与实测结果

| 组别 | 设计 | 参考飞行到达 | 该组最小采样净空 |
|---|---|---:|---:|
| F1 | 五档通道宽度 × 左右镜像 × 无柱、隐藏柱、提前可见柱 | 30/30 | 0.1301 m |
| F2 | 五组配置 × 上越设备、下穿管道、侧绕、连续三项 | 20/20 | 0.2808 m |
| F3 | 八组树干布局 × 仅树干、低枝、低枝加倒木 | 24/24 | 0.3999 m |
| G1 | Koutzi 五段巷道 × 原始截段、添加模拟落石 | 10/10 | 0.1791 m |

- [场景包](scenes.zip)含 84 个 JSON、5 个裁剪 OBJ 和[来源及修改说明](ASSETS.md)。ZIP SHA-256 为 `7aa03ecdac5c5e0fbf4adceb59ef5d44d4931cf646e58b9c625d1e5a8182e766`。
- [逐局总表](summary.csv)含 JSON 哈希、参考路径净空下界、初始立柱命中数、到达时间、终点误差、采样最小净空、扫描数与控制步数。[轨迹](tracks.csv.gz)共 23,371 条，含初始、每 8 个控制步和末端位置。时间为 control_tick / 120，坐标与净空单位为米。更密集的 120 Hz NPZ 由脚本生成。净空取机体中心到障碍表面的距离减 0.062 m，地面平面单独按实际接触检查。
- 运行环境为 Ubuntu 22.04 / Python 3.10、PyBullet 3.2.7、项目冻结的 Gym-PyBullet-Drones 2.0.0+snapshot.20260907.asset1 和 CPU PyTorch。依赖说明见[感知清单](../PERCEPTION_FREEZE_MANIFEST.md)。普通 PyPI 版无人机包不保证通过控制器的源码一致性检查。
- 调用冻结的 RangeImageEnv。水平与垂向速度指令上限 0.8、±0.3 m/s，决策、控制、物理频率为 15、120、240 Hz。雷达 32 × 128，360° 水平、±30° 垂直、8 m 量程。到达半径 0.20 m，时限 50 s。共记录 185,938 个控制步。每个布局只验收一条航线。
- F1 在复位时检查隐藏柱零回波、可见柱有回波，飞行中要求隐藏柱出现。柱位改变也会改变绕行几何，不能单独归因为可见性。F2 最后一项在侧视图中投影重叠，实际沿侧面通过。F3 的低枝、倒木是箱体近似。G1 真实网格截段来自同一模型，落石为附加圆柱，不是实测落石。截段外围雷达覆盖区可能重叠。

## 在仓库根目录复现

激活已有冻结环境后，在 Linux / WSL 中运行。使用空输出目录，避免混用结果。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python tools/perception_reproduce.py verify
python -m zipfile -e navigation_maps/scenes.zip work_f1g1
python navigation_maps/run.py work_f1g1/maps work_f1g1/check --geometry-only
python navigation_maps/run.py work_f1g1/maps work_f1g1/pilot --match G1_02_debris
python navigation_maps/run.py work_f1g1/maps work_f1g1/full
python navigation_maps/audit.py work_f1g1/maps work_f1g1/verified.csv work_f1g1/full
python navigation_maps/plot.py work_f1g1/maps work_f1g1/full work_f1g1/plot.png
```

也可以运行 `python navigation_maps/build.py fresh_maps` 重建 74 个非矿井实例，追加 `--obj /path/to/kg_mine_small.obj` 或 `--download` 重建全套。下载模式按 Git blob 校验原始数据。固定包复现无需联网。路径折线以不超过 4 cm 步长采样，扣除半个采样步长与机体半径后要求至少 10 cm 余量。飞行时记录真实动力学状态与碰撞终止，按 120 Hz 对实际轨迹重新计算净空。

## 使用边界

- 仅向策略传入传感器和机体观测。JSON 中的 qa_waypoints、几何真值、扫描命中物体编号及净空仅供验证。使用独立留出布局报告正式泛化成绩，按布局配对分析，不能将配对变体当作完全独立样本。
- G1 必须通过 run.py 的 open_case 在上下文中创建及复位。该适配器仅在当前进程上下文内替换地图载入器，按静态凹三角网格处理巷道，用禁用碰撞过滤的独立球体测距。每个进程只运行一个环境，避免多线程共享。直接用默认凸网格会填住矿道。
- 原始检查点不包含在内。仅验收地图不需要 PERCEPTION_ARCHIVE。涉及原策略的回归测试需要按感知清单另行恢复检查点。
