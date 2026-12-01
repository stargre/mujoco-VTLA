# MuJoCo-LIBERO-VTLA

独立的 VTLA 论文复现开发项目，目标论文：[VTLA: Vision-Tactile-Language-Action Model with Preference Learning for Insertion Manipulation](https://doi.org/10.1016/j.birob.2026.100333)。

**当前是可审查的 MuJoCo 适配开发版本，尚未完成论文复现。** 已提供有实际逻辑的仿真、接触触觉、数据、Qwen2-VL、SFT/DPO、推理与实验入口；哪些实测通过、哪些未运行，以 [测试报告](docs/TEST_REPORT.md) 为准。当前触觉是接触高度场中间版本，非 TacFlex/GelStereo 完整光学模拟。正式版全文尚未完整取得；DP baseline 尚未实现。没有训练后的 VTLA 权重、28k 数据或任务成功率结果。

本项目不依赖原项目 Python 包，不包含任务规划器、技能选择或云端 Qwen API。原仓库只做只读环境参考，没有迁移其规划代码；新项目独立开发。MuJoCo/Panda 是平台适配：论文原始仿真是 Isaac Gym。

先阅读：

- [论文分析与版本核对](docs/PAPER_ANALYSIS.md)
- [阶段验收计划与触觉方案调研](docs/REPRODUCTION_PLAN.md)
- [论文模块对应代码](docs/IMPLEMENTATION_MAPPING.md)
- [差异和限制](docs/REPRODUCTION_LIMITATIONS.md)
- [服务器完整运行教程](docs/SERVER_GUIDE.md)
- [许可证和来源](THIRD_PARTY_NOTICES.md)

## 服务器先运行什么

推荐 Ubuntu 22.04，Conda，NVIDIA GPU/驱动及 EGL 库。仿真和训练两个环境分开。

```bash
git clone https://github.com/stargre/mujoco-VTLA.git
cd mujoco-VTLA
conda env create -f environments/sim.yml
conda activate vtla-sim
bash scripts/install_sim.sh
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export MUJOCO_EGL_DEVICE_ID=0
bash scripts/run_stages.sh
```

run_stages.sh 按顺序测试，到首个失败立即停止。它只运行到 **100 样本工程验证**，不会自动下载 7B、开始训练或宣称光学触觉已复现。若抓取/指垫接触失败，请保留日志，不能绕过 Stage3 标记直接采集。

训练、偏好学习和跨环境推理详见教程。你在服务器生成的 `data/`、`outputs/`、`checkpoints/`、`models/` 与 `third_party/` 都被 Git 忽略。

## 工程结构

```text
vtla/          三维动作、MuJoCo/LIBERO、Panda插入、触觉、VGTE、Qwen与指标
scripts/       安装、分阶段测试、采集、训练、偏好、推理、评估
configs/       SFT/DPO配置（公开参数与工程默认值见论文分析）
environments/  独立仿真/训练环境
tests/         契约与真实MuJoCo可选集成测试
docs/          中文规格、差异、教程、实际测试记录
```

所有“通过”必须来自实际执行。单元测试中的小型图像 fixture 只测试排列/校验逻辑，不是采集样本，不用于训练。真实采集入口只接受 MuJoCo 物理接触产生的传感数据。
