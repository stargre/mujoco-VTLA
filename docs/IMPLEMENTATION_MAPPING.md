# 论文模块—代码对应关系

所有代码位于新仓库。下表的“已实现”仅指有实际逻辑，不等于运行验收通过。运行状态见 TEST_REPORT.md。

| Stage | 论文模块 | 实现文件 | 验证 / 状态 |
|---|---|---|---|
| 0 | 来源、版本、公式、假设 | PAPER_ANALYSIS.md、REPRODUCTION_LIMITATIONS.md | 正式版全文未完成 |
| 1 | 平台适配 / 非原论文模块 | vtla/bootstrap.py、libero_env.py；environments/sim.yml；scripts/install_sim.sh、doctor.py、smoke_libero.py | 固定官方任务、初始状态、Panda、OSC、腕摄；服务器 EGL 待测 |
| 2 | 触觉接触/变形/成像 | vtla/tactile.py；scripts/test_tactile_physics.py | 实际 mj_contactForce、局部坐标、弹性高度场、法线光照；中间版本 |
| 3 | §3.1 / 正式版 §3 插入 | vtla/geometry.py、insertion_env.py；scripts/smoke_insertion.py | 真正几何孔、自由轴、Panda 指垫、15 次；夹持稳定性待验证 |
| 4 | 随机采样与动作监督 | vtla/actions.py、data.py；scripts/collect.py、prepare_data.py | mm/mm/deg 内部修正，独立 OSC 转换，校验和/episode split |
| 5 | VGTE / Qwen2-VL | vtla/vgte.py、model.py | 双 2×2、左/右/腕、原生视觉塔和 merger；7B 权重运行待测 |
| 6 | SFT/NTP | configs/sft.yaml；scripts/install_train.sh、train.py | 实际调用 LLaMA-Factory v0.9.2 full SFT；不自造替代网络 |
| 7 | 偏好 / DPO | scripts/preferences.py；configs/dpo.yaml；vtla/losses.py | 同输入两温度采样、解析/距离排序、SFT reference、标准 DPO |
| 8 | 闭环 | scripts/infer.py；vtla/model.py | Observation 限定输入，非法预测终止，无 GT 修复 |
| 9 | 仿真实验/指标 | scripts/evaluate.py、experiments.py；vtla/metrics.py | 共用种子、间隙、50 trials；无 checkpoint 不产生结果 |
| 9 | Diffusion Policy | 尚未实现 | 必须对接官方 DP，不能将占位器称为 baseline |

## 数据边界

`InsertionEnv.truth()` 仅由采集标注和环境评价调用。`QwenPolicy.generate()` 的参数是 Observation，仅包含腕图、左右触觉、时间、语言与已知形状说明，没有 pose/error/depth/action 字段。环境 success 判定可以用 GT，但绝不传入模型 prompt。

原始：`data/raw/<sample_id>/{wrist,left_0..3,right_0..3}.png + sample.json`。时间单位秒，图像 RGB uint8，标签字段 action_mm_mm_deg。原始 metadata 存储 GT，不复制进 prompt。训练：`data/train/{train,id_test,ood_test}.json + images/ + dataset_info.json`。图像路径为导出机器的绝对路径，移动数据后应在服务器重新 prepare_data。

正式复现仍需确认角度序列单位、物体尺寸、坐标系及公开数据。当前世界 XY/yaw 修正、12 mm 深度、96 边圆孔和预置夹持属于单独记录的平台适配。
