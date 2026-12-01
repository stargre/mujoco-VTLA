# 分阶段执行及验收

这份清单区分开发完成度和实验验收。不能把单元测试、XML编译或启动脚本成功当作机器人任务成功。

| Stage | 验收门槛 | 当前执行入口 |
|---|---|---|
| 0 | 正式版全文/附录/公式可追溯；原模型不替换；未决参数清单 | 阅读 PAPER_ANALYSIS / LIMITATIONS；L01仍未闭合 |
| 1 | 精确版本、官方 LIBERO task/state、Panda OSC step、腕图、成功函数 | doctor.py → smoke_libero.py |
| 2 | 实接触、非接触基线、位置与力响应；双指模块；声明光学差异 | test_tactile_physics.py；实际双指由 Stage3 验证 |
| 3 | 所有形状、孔非凸碰撞分解、双指持轴、碰撞/回撤、15次和成功条件 | smoke_insertion.py；还需人工检查轨迹与对齐成功测试 |
| 4 | 100有效样本、校验和、时间同步、三维标签、episode隔离、无OOD训练 | collect.py → prepare_data.py；再逐步1000/28000 |
| 5 | 用真实7B processor确认图像 token 顺序与推理输出 | model.py + evaluate.py；不依赖 mock 通过 |
| 6 | full SFT冻结检查、loss下降、保存/恢复checkpoint | train.py --stage sft；训练环境单独管理 |
| 7 | policy/ref同SFT初始化，ref冻结，合法候选，两规模偏好集 | preferences.py → train.py --stage dpo |
| 8 | 同步观测闭环，无GT进入模型、无专家兜底 | infer.py；非法输出记录失败 |
| 9 | 一致种子/形状/间隙，50次/条件，真实记录；DP另接官方实现 | experiments.py + evaluate.py |

按服务器教程运行。后续阶段的源代码存在不代表门槛已通过。当前 optical renderer 只是中间版本，因此采样和训练需要明确 --allow-intermediate-tactile / --allow-provisional，产物必须标注 MuJoCo adaptation。

## 触觉候选方案调研与选择

| 方案 | 主来源与兼容性证据 | 当前验证 / 决策 |
|---|---|---|
| TacFlex | https://github.com/Zhang-Chaofan/TacFlex ：Isaac Gym preview4，pyrender .1.45，Python3.8–3.10 | 接近原传感器，优先研究MuJoCo接触/形变接口；尚未完成移植 |
| TACTO-MuJoCo | https://github.com/utn-air/mujoco-tacto ：README tested Ubuntu22.04、MuJoCo3.2.6；本体不求解真实软接触动力学 | 静态兼容性核对完成，未运行。不能直接升级主仿真环境 |
| MuJoCo-Taxim | https://github.com/utn-air/mujoco-taxim ：DIGIT-only、一次单物体、MuJoCo3；README示例Python3.11/NumPy2.4 | 静态核对完成，未运行。与主栈和GelStereo均有差异，独立环境评估 |
| 自定义接触高度场 | 本项目 tactile.py，依赖原生mj_contactForce，保持2.3.7 | 当前可测试中间路线；缺软胶/纹理/折射标定，不作为最终光学选择 |

尚未验证所有候选的可运行性，所以不能声称已经选出“与原文最接近且验证完成”的最终后端。当前路线只用于打通接触与数据接口。高版本后端如确有必要，应建 vtla-tactile3 独立环境并明确定义数据桥接/许可证，再决定是否升级主栈。
