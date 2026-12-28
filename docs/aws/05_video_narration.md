# MedThread 演示视频说明（v1，成片 1:54）

- 文件：`docs/aws/MedThread_demo.mp4`（1920×1080，30 fps，H.264 + AAC，112.3 s，4.2 MB）
- 旁白：`edge-tts` 英文神经语音 `en-US-AndrewNeural`（rate +3%），每场景 0.5 s 前导 + 0.85 s 尾音
- 画面：生产站点 https://ypono2dvhn--medthread.amplify.app/?demo=1 的 1080p 实机截图（首页结果 / 冲突卡 / 时间线 / 危机短回路 / 否定句验证），加 3 张自制卡片（标题、问题、架构、收尾）
- 字幕：截图场景底部烧录英文字幕条；开头与结尾卡片均印有 “This demo was made for the AWS Amplify Your Ideas Competition.”
- 生成脚本：旁白 `docs/aws/build_audio.py`（文本与场景一一对应）；组帧与合成脚本位于工作区 `.workbuddy/video/`（`build_frames.py`、`build_video.py`）

## 分镜与旁白

| # | 时长 | 画面 | 旁白（英文原文） |
|---|---|---|---|
| 1 | 10.6 s | 标题卡：MedThread · AWS Amplify Your Ideas Competition | This demo was made for the AWS Amplify Your Ideas Competition. This is MedThread: a medication timeline that a family caregiver can actually check. |
| 2 | 14.1 s | 问题卡：出院小结 / 复诊函 / 冰箱清单三张纸 | When an older parent comes home from hospital, the family does not get one clean medication list. They get a discharge summary dated one day, a clinic letter dated another, a handwritten list on the fridge, and nobody has reconciled them. |
| 3 | 12.2 s | 生产站点首页：2 文档 / 6 事件 / 5 冲突 | MedThread reads the dates written in the text, not the day a note was filed. Here it found two documents, six dated events, and five conflicts, using fixed rules, not a language model. |
| 4 | 18.6 s | 冲突卡区（HIGH 停用仍在清单、HIGH 青霉素过敏、MEDIUM 新药漏记等） | Metformin was stopped on December 18, yet it is still on the current list. Amoxicillin belongs to the same class as her recorded penicillin allergy. And the most recent blood pressure, 186 over 122, is an emergency. Every card cites the exact sentence it came from. |
| 5 | 9.3 s | 时间线区（from the sentence / inherited from previous line） | Each sentence lands on the day it actually happened. And every date shows its source: from the sentence itself, or inherited from the line before it. |
| 6 | 17.3 s | 架构卡：确定性引擎 → 时间线/冲突卡；Bedrock 仅可选叙述 | The key idea is that the language model never computes a date and never decides a conflict. A deterministic TypeScript engine does that. Amazon Bedrock, with DeepSeek, can only narrate the findings that the engine already proved. And if the model is unavailable, the app still works. |
| 7 | 10.6 s | 危机短回路：`I took too many pills last night.` → Safety check 固定卡片 | Before any model is called, code screens for overdose and self-harm, and answers with a fixed message and real emergency numbers. No inference, no delay. |
| 8 | 8.0 s | 否定句：`Patient denies suicidal ideation.` → 不触发危机卡，仅走规则 | And a note that says the patient denies suicidal ideation is not flagged. Negation is handled in code. |
| 9 | 11.6 s | 收尾卡：Live app / GitHub / #social-good / #AWSAmplifyCompetition | MedThread. Live on AWS Amplify, open source on GitHub, in the social good category. One timeline for every pill, every date, and every discharge letter. |

## 合规要点（对照官方规则）

- 时长 1:54 < 3:00
- 0:00–0:09 旁白清晰说出 “AWS Amplify Your Ideas Competition”
- 视频描述第一行须为 `#AWSAmplifyCompetition`（上传时填写）
- 托管平台仅限 YouTube / Vimeo / Facebook Video / Youku，且公开可见
