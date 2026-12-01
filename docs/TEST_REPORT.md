# 实际测试报告

日期：2026-12-01（用户时区Asia/Shanghai）。原始日志带UTC执行时间，位于 [test_logs/report.json](test_logs/report.json)。这是开发机检查，不是服务器EGL或论文成功率实验。

## 本地环境检查

Windows，独立Conda Python3.8.13，MuJoCo2.3.7、NumPy1.22.4、Pillow10.4.0。原Windows默认Python3.7.9不用于验证。新环境中pip联网出现TLS EOF，采用现代Python下载对应cp38 wheel后离线安装，未改动原项目或原有环境。没有安装Robosuite/LIBERO/Torch。

## 单元与MuJoCo几何测试

命令：`python -m pytest tests -q`。实际结果：**24 passed, 1 skipped**。通过项目包括动作死区/单位/拒绝非法输出、VGTE时序与视觉后置、数据校验和及OOD隔离、指标与零成功处理、传感桥拒绝GT字段、五种形状的真实MuJoCo XML编译及step。唯一skip是Torch DPO梯度检查；没有伪装成通过。

此前现代Python环境的19 passed/6 skipped只是早期工具链检查，不替代上述固定版结果。

## 物理接触与触觉中间版本

命令：`python scripts/test_tactile_physics.py`。实际通过。MuJoCo接触力来自mj_contactForce，独立单指探针案例：非接触0 N；中心加载约1 N；偏移加载约1 N、接触x=4 mm；更强加载3 N。中心最大高度场形变约0.445 mm，强加载约1.334 mm。数值来自本次模拟，不是GelStereo标定或论文实验数据。

这是独立组件测试，不表示Stage2的双指安装、光学保真或前序Stage1验收已通过。

## LIBERO smoke与阶段门槛

实际运行 `python scripts/smoke_libero.py`，退出码2，失败原因是固定版LIBERO源码/资产未安装。`doctor.py`也退出2：Robosuite缺失，LIBERO commit不可确认。失败日志保留，不跳过门槛生成Stage1通过记录。

因此严格的逐阶段验收停在Stage1。Stage0正式全文也仍存在未闭合项。后续代码交付供服务器测试，不计为已完成阶段。

## 配置生成检查

实际执行SFT与DPO-2400的 `--world-size 8 --allow-provisional --write-only`，两者成功生成YAML。有效batch分别64（每卡1、累积8、8卡）与32（累积4、8卡）。这仅证明启动配置生成逻辑可执行，不代表LLaMA-Factory加载7B、冻结、训练、checkpoint恢复或DPO reference已通过。

## 尚未执行的验收

- Ubuntu/EGL、完整固定LIBERO任务/初态、Panda OSC与腕图联调。
- Panda自由轴的稳定夹持、双指接触与触觉局部坐标、所有间隙/成功失败/15次回撤。
- 100/1,000/28,000真实采集样本及图像质量人工审查。
- TacFlex光学模块移植；候选TACTO/Taxim运行比较；完整域随机化。
- Qwen2-VL-7B权重加载与token检查、SFT/DPO训练、偏好生成、checkpoint恢复、模型服务桥联调。
- 原始DP、闭环50次任务矩阵、真实ID/OOD论文指标及统计结果。

未执行原因：开发机没有完整的论文/仿真/模型依赖与已验证CUDA训练资源；用户将按 SERVER_GUIDE 在服务器运行。没有生成样本、伪造日志或填充论文表格来替代这些实验。
