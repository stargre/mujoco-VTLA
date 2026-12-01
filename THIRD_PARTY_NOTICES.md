# 来源、许可证与复用边界

- 原参考仓库：https://github.com/stargre/mojoco_libero 。仅通过HTTP GET读取README、环境配置、bootstrap/env源码，未克隆修改或推送该仓库。本仓库的适配器独立编写，未复制其规划代码。原仓库未在可见根目录提供明确LICENSE，因此不直接迁移其受版权保护代码；未来如要复制须先确认授权并保留通知。
- LIBERO：https://github.com/Lifelong-Robot-Learning/LIBERO ，固定提交见安装脚本。源库及资源的LICENSE/版权通知由第三方checkout原样保留，本项目不重新许可第三方资产。
- robosuite：https://github.com/ARISE-Initiative/robosuite ，本项目仅通过API使用，依赖原发行包附带许可证（MIT）。
- MuJoCo：https://github.com/google-deepmind/mujoco ，通过官方Python binding使用，依赖本体附带Apache-2.0许可证。
- Qwen2-VL：https://huggingface.co/Qwen/Qwen2-VL-7B-Instruct ，基础模型Apache-2.0。权重需另下载，不进入Git。
- LLaMA-Factory：https://github.com/hiyouga/LLaMA-Factory ，Apache-2.0。配置依据其v0.9.2的Qwen2-VL full SFT与DPO示例字段独立整理，源码只在ignored目录安装，保留上游许可证。
- TacFlex、TACTO-MuJoCo、MuJoCo-Taxim：仅调研，未复制或捆绑其代码、纹理或模型；不要将调研写成已经集成。
- 论文图像、用户PDF及下载的论文HTML只存本地ignored references目录，不随代码上传。arXiv v1标注CC BY-NC-SA 4.0，未经确认不将论文资产改授代码许可证。

本项目原创代码尚未设置统一开源LICENSE；公开可读不等于已授予任意再分发许可。用户可决定后续添加的许可证，并确保不覆盖第三方权利。依赖使用还应核查各自完整LICENSE及模型条款。
