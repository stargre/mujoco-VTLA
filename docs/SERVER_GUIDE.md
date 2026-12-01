# 服务器运行教程

## 0. 获取代码与准备条件

```bash
git clone https://github.com/stargre/mujoco-VTLA.git
cd mujoco-VTLA
git rev-parse HEAD
nvidia-smi
```

推荐 Ubuntu22.04，系统 EGL/OpenGL 运行库，GPU 驱动。代码尚未在服务器验证，不要预期第一次运行即可完成28k或论文训练。遇到问题请保留报错前后的日志和 `pip freeze`。

如果缺 EGL 库，在有管理员权限的服务器安装 `libegl1 libgl1 libgles2 libglvnd0`，具体包名依发行版确认。没有 NVIDIA EGL 时可另行使用 `MUJOCO_GL=osmesa` 做 CPU 调试，需系统 OSMesa 库；这不是本项目当前已验证配置。

## 1. 精确仿真环境与 LIBERO smoke

```bash
conda env create -f environments/sim.yml
conda activate vtla-sim
bash scripts/install_sim.sh
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export MUJOCO_EGL_DEVICE_ID=0
mkdir -p outputs
python -m pytest tests -q 2>&1 | tee outputs/unit-tests.log
python scripts/doctor.py
python scripts/smoke_libero.py
```

安装脚本固定 Python3.8.13 / MuJoCo2.3.7 / Robosuite1.4.0 / LIBERO `8f1084e3132a39270c3a13ebe37270a43ece2a01`，第三方库只克隆到被忽略目录。使用旧版 torch1.11/cu113 支持 LIBERO init state 文件读取；与训练环境完全隔离。`pip check` 的冲突必须先解决，不能忽略后继续宣称成功。

预期文件为 `outputs/stage1/result.json` 和 initial/final 腕图。判据为 status=passed、20步可执行、图像形状正确、success函数可调用。零动作的 episode_success=false 不表示 smoke 失败，也不表示完成任务。

## 2. 接触触觉中间版本测试

```bash
python scripts/test_tactile_physics.py
```

比较 no_contact、center、offset、strong 的真实 MuJoCo 接触力、最大形变和图像。只要断言失败就停止。输出位于 `outputs/stage2/`。这一步使用独立接触探针，双指安装在下一阶段检查；它不验证 TacFlex/GelStereo 光学保真度。

## 3. Panda 自定义插入环境

```bash
python scripts/smoke_insertion.py
```

该环境是独立 robosuite 扩展，**不是 LIBERO 官方任务**。五形状编译与双指接触都必须实测，尤其检查 `held_distance_m`、`fingerpad_forces_n`、腕图和 collision。当前 reset 的持轴位置与关节值尚未经服务器实机理验证，失败可能需要调整，不能通过删除断言掩盖。自动 smoke 尚不覆盖全部15次失败、完美对齐插入、全部间隙与夹持稳定性；这些仍属于未完成集成验收。

## 4. 100样本验证，再扩容

```bash
python scripts/collect.py --count 100 --seed 0 --output data/raw --allow-intermediate-tactile
python scripts/prepare_data.py --raw data/raw --output data/train
```

采样是随机修正的真实物理尝试，GT只用来标注碰撞观测。不是专家数据成功率评估。每样本有9张RGB图、四个时刻、语言、三维修正、种子和物理配置。导出过程验证哈希、图像、时间和OOD形状隔离。当前还未自动判定图像饱和、剪切触觉保真或人工确认标签坐标，需检查样例后才扩容。

```bash
# 新种子避免与已有sample_id冲突；count是本次新增目标数量
python scripts/collect.py --count 1000 --seed 1 --output data/raw --allow-intermediate-tactile
python scripts/collect.py --count 28000 --seed 2 --output data/raw --allow-intermediate-tactile
python scripts/prepare_data.py --raw data/raw --output data/train
# 单独导出两个消融版本，不覆盖VTLA训练集
python scripts/prepare_data.py --raw data/raw --output data/vla --modality vla
python scripts/prepare_data.py --raw data/raw --output data/tla --modality tla
```

这里累计样本数将超过28k；若需要精确总量，使用新数据目录并调整采集目标/固定 manifest 后再划分。当前采集默认五形状交替采样，因此 `--count 28000` 包含OOD，只能称28k混合原始样本，不能称28k训练样本。正式论文的精确train/test ID尚不可用。

## 5. 独立模型环境

```bash
conda env create -f environments/train.yml
conda activate vtla-train
bash scripts/install_train.sh
python -m pytest tests -q
```

LLaMA-Factory固定v0.9.2，安装脚本写出实际commit及pip freeze。基础模型用Qwen2-VL-7B-Instruct，不会切换Qwen2.5或其他模型。首次运行需联网下载或预先放在服务器本地，再修改 configs 中路径。下载后的基础模型不是VTLA checkpoint。

## 6. SFT

```bash
# 先生成并审查最终配置，有效batch64
python scripts/train.py --stage sft --world-size 1 --allow-provisional --write-only
cat outputs/train/sft-resolved.yaml
# 正式full SFT入口；多卡用可整除64的卡数，例如8
python scripts/train.py --stage sft --world-size 8 --allow-provisional
# 小规模LoRA调试（单独目录，不能声称完整复现）
python scripts/train.py --stage sft --world-size 1 --debug-lora --allow-provisional
# 完整训练中断恢复，按实际checkpoint路径
python scripts/train.py --stage sft --world-size 8 --resume checkpoints/sft/checkpoint-100 --allow-provisional
```

full SFT训练7B语言模型需要大量GPU显存，原视觉塔与merger冻结。当前没有启用DeepSpeed；若OOM，可在训练环境单独安装与CUDA匹配的DeepSpeed并把经过检查的zero3配置加入YAML，不能仅增加梯度累积就认为解决全部模型/优化器内存。bf16需硬件支持；不支持时显式设bf16=false、fp16=true，并记录差异。

学习率5e-4、batch64、10epoch来自论文；其他工程默认值及助手token监督见 PAPER_ANALYSIS。开始训练前应在实际LLaMA-Factory运行日志确认 `visual` 和 `visual.merger` 无可训练参数，语言模型有梯度。当前未执行这一7B验收，不能以配置值代替实际检查。LLaMA-Factory保存checkpoint、trainer状态、loss曲线；外层另保存 stdout 日志。LoRA调试模型需先使用LLaMA-Factory的 export 合并为完整Qwen模型后才能给当前QwenPolicy加载，不能把adapter目录当完整checkpoint。

## 7. 生成偏好与DPO

```bash
python scripts/preferences.py --checkpoint checkpoints/sft --raw data/raw --dataset-dir data/train --count 1000
python scripts/train.py --stage dpo --pairs 1000 --world-size 8 --allow-provisional
python scripts/preferences.py --checkpoint checkpoints/sft --raw data/raw --dataset-dir data/train --count 2400
python scripts/train.py --stage dpo --pairs 2400 --world-size 8 --allow-provisional
```

只有train样本用于生成偏好。每输入由真实SFT模型以两种温度生成；非法输出与平手不凑数，审计记录写 `preference_audit.json`。数量不足直接报错，需要更多训练输入，不能复制成足量。Policy和Reference路径均为同一SFT；reference冻结由LLaMA-Factory DPO流程负责，尚需训练运行检查。使用标准DPO，β=.1、温度.7/1.0和归一L1排序是公开记录的假设。

## 8. 跨环境闭环推理

保持两终端在同一服务器同一代码目录。模型环境与仿真环境通过localhost传递RGB和指令；无GT字段通过桥接。

```bash
# 终端A：训练环境，只加载一次模型
conda activate vtla-train
python scripts/serve_model.py --checkpoint checkpoints/dpo2400 --port 8765
# 终端B：旧版仿真环境
conda activate vtla-sim
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
python scripts/infer.py --model-url http://127.0.0.1:8765 --shape square --clearance 0.6 --seed 0
```

推理模型不访问仿真GT。模型非法输出结束trial并记失败；HTTP/硬件异常使进程报错，不能将其写成论文任务结果。`--checkpoint`本地推理仅供另行验证过的合并环境，默认推荐双进程。当前桥接尚未与真实7B联调。

## 9. 数据评估与任务矩阵

```bash
# 在vtla-train，容差是本次评估显式设置，并非论文已公开阈值
python scripts/evaluate.py --checkpoint checkpoints/dpo2400 --split id_test --tolerance 0.1 0.1 0.1 --output outputs/id.json
python scripts/evaluate.py --checkpoint checkpoints/dpo2400 --split ood_test --tolerance 0.1 0.1 0.1 --output outputs/ood.json
```

任务评估在 vtla-sim，准备JSON映射，例如仅评估当前启动的模型服务：

```bash
echo '{"vtla_dpo2400":"http://127.0.0.1:8765"}' > outputs/checkpoints.json
python scripts/experiments.py --checkpoints outputs/checkpoints.json --trials 50
```

所有方法使用相同种子集合和任务参数。比较其他checkpoint时依次换模型服务，并使用不同output目录；VLA/TLA模型服务要分别使用 --modality vla/tla，训练集和配置dataset_dir也分别指定data/vla与data/tla。实验脚本目前不自动检验服务checkpoint与映射名称一致，应保存启动命令和模型路径，避免误标。

没有DP baseline训练入口，尚不能形成完整论文对比表。未训练模型、未跑trial时，项目不提供任何成功率数字。后续上传实验结果时只选择必要的小型报告，不提交权重、大数据、依赖、环境或敏感配置。
