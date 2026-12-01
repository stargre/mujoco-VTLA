# VTLA 论文核对记录

核对日期：2026-12-01。复现对象是 Chaofan Zhang 等的 VTLA，而不是其他同名 VTLA 项目。

## 证据来源与阅读范围

1. 正式发表版本：[DOI 10.1016/j.birob.2026.100333](https://doi.org/10.1016/j.birob.2026.100333)，Biomimetic Intelligence and Robotics，网页索引标注 Available online 17 April 2026、Journal Pre-proof。正式版优先，但全文直连及 Python 下载均返回 403；已阅读搜索服务返回的正文片段，不能声称已完整读取该版本或逐公式比对完成。
2. [arXiv v1 完整 HTML](https://arxiv.org/html/2505.09577v1)，2025-05-14；读取了正文、公式、表格及附录 A–C。用户提供的同版本 PDF 共 15 页，提取完整正文并渲染检查了方法和模型图示。PDF 第 4 页的数据框没有完整出现在 HTML 纯文本中，必须以 PDF 图示补充。
3. [作者项目页](https://sites.google.com/view/vtla)：展示仿真、实机、VLA/TLA 对比和弱光视频，当前可见页面没有代码、数据集、训练权重下载链接。
4. VTLA 明确引用 [TLA, arXiv:2503.08548v1](https://arxiv.org/html/2503.08548v1) 的动作标注方法；另读了其数据与动作编码部分。TLA 自己的 3×3 拼图和 LoRA 设置不能直接当作 VTLA 的设置。
5. [TacFlex 官方仓库](https://github.com/Zhang-Chaofan/TacFlex) 支持 GelStereo 2.0 等传感器。其依赖是 Isaac Gym preview 4、Python 3.8–3.10、pyrender 0.1.45 等，soft-bubble 示例另需 SOFA 24.06。尚无已验证的 MuJoCo 2.3.7 接口。

检索了完整标题、arXiv ID、作者主页与项目页、GitHub 和 Hugging Face 相关结果。目前**未定位到可确认属于这篇 VTLA 的官方实现、28k 数据或训练后权重**；这是检索状态，不是断言作者从未公开。Qwen2-VL 的基础权重公开，但不是 VTLA 权重。[CanyonChen/VTLA](https://github.com/CanyonChen/VTLA) 等同名项目不能替代本文实现。TLA 项目页的公开声明也不能证明已获得 VTLA 数据。

## 方法规格

| 模块 | 论文依据与要求 | 本项目解释 / 未决项 |
|---|---|---|
| 仿真 | arXiv §3.1：Isaac Gym、自建视觉触觉模拟器；图 2 标注 TacFlex | MuJoCo 是明确平台适配，非原始物理引擎 |
| 机器人 | 实机为 UR3、Robotiq 2F-85、D405 腕摄、双 GelStereo 2.0 | Panda/OSC_POSE 是用户要求的平台适配；不把仿真机器人型号强行等同实机 |
| 传感器 | 两指接触成像，各 4 帧；腕图取轴孔接触时刻；附录 B 实机触觉约 20 FPS | 必须真实接触驱动；当前 height-field 只能称中间版本 |
| 任务 | 持轴、随机 x/y/yaw 初误差、下降、碰撞回撤、最多 15 次 | 插入深度、失败接触阈值等没有完整尺寸规范，代码中的 12 mm 深度属假设 |
| 形状/间隙 | 方、三角、六边形 ID；五边形、圆形 OOD；0.6–2.0 mm | 当前间隙解释为跨面的总尺寸差；圆用 96 边近似，均须确认 |
| 初始误差 | 附录 B 的实机 x/y ±2.5 mm，yaw ±5° | 移植为仿真随机初始化范围，非声称正文给出了相同仿真分布 |
| 数据 | 28,000 装配样本；左右时序触觉、腕图、指令、动作 | 原文件布局未发布；自定义带校验和的原始格式，导出 ShareGPT |
| 动作 | Δx、Δy、Δrz 插入修正，不是七维末端动作 | 内部 mm/mm/deg；控制前转换为 m/rad |
| VGTE | 每指 4 帧形成 2×2 图，再用预训练 ViT+Modality Adapter；触觉在视觉之前 | 左 2×2、右 2×2、腕图、任务文本；格内按时间行优先是实现假设 |
| 基础模型 | §4.1：Qwen2-VL 7B | 使用 Qwen/Qwen2-VL-7B-Instruct；Base/Instruct 未被论文精确限定 |
| SFT | 冻结视觉编码器和 Modality Adapter，只训练语言模型；NTP | 使用原生 Qwen visual tower+merger，不额外发明融合网络 |
| DPO | 同一输入的不同采样预测，按接近真值排序；policy/reference 都从 SFT 初始化，reference 冻结 | 距离、采样温度、β 未公开；配置和公式差异显式标注 |
| 推理 | 接触观测→生成修正→回撤修正→再试 | 模型只接收 Observation，不接触 env/truth/正确标签；无专家兜底 |

## 动作标签及编码核对

TLA 式 (1)–(3) 给出平移容差死区：令误差为 peg−hole，间隙 c，平移上限 δ=1 mm，

`Δx = -sign(ex) * clip(abs(ex)-c/2, 0, 1 mm)`，y 同理；`Δrz=clip(-erz,-1.5°,1.5°)`。

原 TLA 式 (1)/(2) 的第二分支重复印成 `ex>0`/`ey>0`，与第一分支重叠且没有负误差分支。本实现将第二分支解释为 `<0`，作为有据可审计的勘误假设，尚未得到作者确认。

PDF 第 4 页的 VTLA 训练例子明确为 `[-0.9, 0.4, 0.013]`，不是通用七维动作，也不是可以直接照搬的 TLA 整数 token 编码。图 3 的旋转例子约 0.01–0.026，支持其使用弧度的推断；附录 B 图示却给出 `[0.6,-0.9,1.4]`。**两处角度单位/显示是否进行了换算并不明确。** 当前序列化使用浮点 JSON `[mm,mm,rad]`，内部统一 mm/mm/deg，标为待确认；不会把这一解释称为已严格复现。浮点精度暂设 6 位，不新增动作词表。

## 损失与训练

NTP（arXiv 式 1）：`L=-Σ log Pθ(xn|x<n)`。论文对 N 的描述包含输入 token，实际指令训练是否屏蔽用户前缀没有给出配置；当前按 LLaMA-Factory assistant-only supervision，必须作为假设记录。

标准 DPO：`-log σ(β[(logπθ(y+|x)-logπref(y+|x))-(logπθ(y-|x)-logπref(y-|x))])`。

arXiv PDF 式 (2) 把 β 只写在 chosen 的 log-ratio 前。`vtla/losses.py` 同时提供 `standard` 与 `arxiv_printed` 数学形式；生产训练使用 LLaMA-Factory 的标准 sigmoid DPO。正式版该公式未获得可读全文，不能认定已修正。β=0.1 是工程默认值，非论文公开数值。

| 阶段 | 学习率 | 有效 batch | epochs | 核对状态 |
|---|---:|---:|---:|---|
| SFT | 5e-4 | 64 | 10 | arXiv 与正式版 §5.1 索引片段一致 |
| DPO | 5e-6 | 32 | 3 | 同上 |
| DPO 数据 | — | 1,000 / 2,400 对 | — | 两版本可见片段一致；DPO-2k 指 2400，不是 2000 |

优化器、调度、warmup、精度、图像尺寸、随机种子、计算资源等没有完整配置。当前 cosine/warmup .1、bf16、4096 上下文和图像像素上限均为工程选择。LoRA 仅作调试，输出目录独立，绝不等价于 full SFT。

## 域随机化（arXiv 附录 A/表 8）

E ~ U(1e5,5e5) Pa；ν ~ U(.3,.48)；摩擦 U(.2,.7)。持轴 x/z 偏移各 ±1 mm；接触深度 .6–.9 mm。触觉做亮度、对比、饱和度、色相扰动。视觉三方向光源，强度 .2–.6，缩放 .9–1.1，平移 ±10 px，旋转/剪切各 ±3°，另有色彩抖动、Gaussian noise、motion blur。原文未列所有噪声幅度。当前只启用 E/ν/摩擦及初始对准误差，尚未实现完整图像/光源/持轴随机化，不能宣称域随机化完整通过。

## 实验与指标

arXiv §4.2：数据评估 ID 6k、OOD 4k；每仿真任务 50 次。方轴评估间隙 2.0/1.6/1.0/.6 mm；形状泛化用 .6 mm。ID 形状为 square/triangle/hexagon；OOD pentagon/round。原始 episode 列表、完整 28k 中的 train/test 分配未公开，当前按 episode hash 留出 25% ID、全部 OOD 测试，不能与原数字直接等价。

比较 DP、VLA、TLA、VTLA无DPO、DPO-1k、DPO-2k。DP 应是论文指定的真正 diffusion policy，不以 CNN/MLP 模型假冒；本仓库尚未集成 DP 训练适配器。

GCR 是三方向均正确的比例，但论文没有给出“正确”是符号一致还是数值容差，也未给出零动作处理。实现同时报告方向 GCR 和显式三维容差 GCR，均标记原指标等价性未验证。L1 分别 mm/mm/deg；正式索引将 L1 整体写作 mm，不能把旋转误差当平移量。无效预测计入总分母和失败率；L1 明确只在合法预测上计算。平均尝试数同时报告所有 episode 与仅成功 episode，避免未明确的分母约定。

arXiv 表 4 是 DPO 消融，未完整隔离 VGTE 时间拼图和 token 顺序贡献。图示、表格、正文的数值都只作为论文报告，不会复制为本项目实验结果。

## 已核实的版本差异与尚未核实项

| 项目 | arXiv v1 | 正式版可读索引 | 结论 |
|---|---|---|---|
| 章节 | §3.1 数据；§3.2 VGTE；§3.3 DPO；§4 实验 | §3 数据；§4 模型；§4.1 VGTE；§4.2 DPO；§5 实验 | 章节重组，不能继续以正式版 §3.3 定位 DPO |
| VGTE 图 | 图 3 综合架构，无单独 VGTE 图 | 新图 4 专门展示 VGTE | 正式版新增可见图示，尚未获得原图逐 token 核对 |
| 数据说明 | 2×2，形状划分在实验表中 | 数据段明确三种 ID、两种 OOD、接触时刻腕图及每指 4 帧 | 正式版表述更明确 |
| 随机化 | 附录 A 表 8 | 数据段表 1 | 从补充材料移入正文的可见证据 |
| 训练参数 | 上表参数 | 相同 | 可核对部分一致 |
| 式 2、动作单位、附录与表格全量差异 | 可读 | 全文受限 | 未完成，不能声称版本无其他差异 |

完成正式版全文审阅仍是严格复现的 Stage 0 未决门槛。现有代码允许带显式 provisional 标记进行工程验证，不能据此宣称论文实验完成。
