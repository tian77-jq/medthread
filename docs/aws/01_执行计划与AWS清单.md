# MedThread 执行计划与 AWS 注册清单

> 赛事：AWS Amplify Your Ideas｜赛道：#social-good｜截止：2027-01-16 15:59（北京时间）
> 今日：2026-12-28｜剩余 19 天｜主攻引擎：MedAgent（新应用、新仓库、新品牌）

## 一、合规底线（先看这条）

- 8 项强制材料第 8 条：**app 必须此前未发布**；决赛阶段会核验 Builder Center / LinkedIn / GitHub 等公开主页。
- 因此：**不复用 MedAgent 仓库、不复用其名称与 UI、不引用其已提交材料**；只复用设计思想与规则，代码在 MedThread 仓库重新实现。
- 新仓库：`github.com/tian77-jq/medthread`（public，含 README）。

## 二、AWS 注册清单（阻塞项，只有你能做）

> 关键：**必须注册全球站 aws.amazon.com 账号**，不要注册 aws.amazon.cn（中国区由光环新网/西云数据运营，没有 Amplify Gen3 / Bedrock，且赛事要求 Amplify 免费层）。中国大陆居民在资格上允许参赛（排除名单只有中国香港，无中国大陆）。

1. 打开 https://aws.amazon.com/free/ → Create a Free Account
   - 邮箱、密码、AWS account name（如 `medthread`）
   - 国家/地区按真实居住地填；需要一张支持外币的 Visa/Mastercard 做 1 美元预授权验证
   - 电话验证（可收短信的手机号）
   - Support plan 选 **Basic（免费）**
2. 账号开通后，**先设预算告警**：Billing → Budgets → 创建 $5 月度成本告警，防止意外扣费
3. 区域固定用 **us-east-1（N. Virginia）**：后续 Amplify / Bedrock 都在这个区
4. Bedrock 模型访问：Bedrock 控制台 → Model access → 申请 Anthropic Claude（或 Amazon Nova）；新账号可能要填 use case 表单，**审核有等待期，今天就提交**
5. 建 CLI 凭证（二选一，推荐第一种）：
   - IAM → Users → Create user `medthread-dev` → 勾选 `AdministratorAccess`（赛事期间图快，赛后可删）→ Security credentials → Create access key → 选 CLI
   - 或 `aws configure sso`
6. 安装 **AWS CLI v2**（Windows MSI，需 ≥ 2.35，`aws amplifygen3` 与 `agent-toolkit` 命令才存在）：
   - 验证：`aws --version`、`aws sts get-caller-identity`（能返回 Account/ARN 即凭证有效）
   - 本机配置：`aws configure` 填入 key / secret / `us-east-1` / `json`
7. 装 Amplify skill（**第 1 项强制材料的证据**）：
   ```bash
   aws agent-toolkit add-skill --skill-name aws-amplify
   ```
   执行后**立刻截图 + 保存终端日志**到 `docs/proof/01-agent-toolkit-amplify-skill.png`；后续 `aws amplifygen3 create/deploy` 的每条命令也保留日志与截图
8. 注册 **builder.aws.com** 账号（与 AWS 账号分开），并在赛事页点报名/加入；最终提交在 Builder Center 完成
9. 本机还需 Docker Desktop（Amplify Gen3 本地跑后端默认用 Docker）；不做本地后端可跳过，但建议装
10. 本机现状：Node v22.23.4 ✓、npm 10.9.9 ✓、无 `~/.aws`、无 AWS CLI ✗

**给我凭证的方式**：`aws configure` 在本机执行后告诉我“配好了”，不要在对话里贴 key。

## 三、倒排期

| 日期 | 任务 | 交付物 |
|---|---|---|
| 12/28（今天） | 资格核验、项目筛查、方案拍板、引擎落地 8/8 测试 | 本仓库 + 本文档 |
| 12/29–12/30 | 你完成 AWS 注册/CLI/skill 留证/Bedrock 申请；我补英文合成病历语料 3 份 + 引擎边界用例 | proof 截图、语料 |
| 12/31–1/4 | Next.js 脚手架 + 英文优先响应式 UI（输入区、时间线、冲突卡、证据展开） | 可本地运行 |
| 1/5–1/7 | Bedrock 叙述层（只复述确定性结果）+ 错误/空状态 + Amplify Gen3 后端（Postgres/Auth） | 本地全链路 |
| 1/8–1/10 | `aws amplifygen3 create` → deploy production；公网 URL 冒烟；延迟与失败兜底；成本核算 | production URL + 部署日志 |
| 1/11–1/13 | 3 分钟演示视频（英文旁白+字幕）、500+ 词英文文章（含 aha、学到的、运行成本）、README 定稿、仓库清理 | 视频 + 文章 |
| 1/14 | Builder Center 提交：8 项材料逐项核对、打 #social-good 标签 | 提交完成截图 |
| 1/15 | 缓冲：修复、复测公网可达性、补漏 | — |

## 四、8 项强制材料对照

| # | 官方要求 | 计划产出 |
|---|---|---|
| 1 | Amplify skill 安装在 AWS Agent Toolkit 并使用过的证明 | `docs/proof/` 截图 + 终端日志（`aws agent-toolkit add-skill`、`aws amplifygen3` 调用记录） |
| 2 | 部署在 AWS Amplify 免费层 | `aws amplifygen3 deploy --env production`，附 `amplify.jsonc` |
| 3 | 公网可访问的在线应用 | production URL，评审期（至 2 月下旬）保持在线 |
| 4 | GitHub 仓库（代码 + README） | `tian77-jq/medthread`，README 含本地运行步骤 |
| 5 | 3 分钟内演示视频 | 12/29 定脚本，1/11–1/13 录制 |
| 6 | 500+ 词文章（概述/问题/aha/技巧/所学与改进/运行成本） | 英文，1/13 完成 |
| 7 | 一个赛道标签 | `#social-good` |
| 8 | 原创未发表 | 全新仓库、全新品牌、全新 UI；不复用任何已发布材料 |

## 五、风险与对策

| 风险 | 影响 | 对策 |
|---|---|---|
| Bedrock 新账号模型访问审核慢 | 叙述层无法上线 | 今天提交申请；备选 Amazon Nova；再备选规则模板叙述（无模型也能演示） |
| Amplify Gen3 是新发布产品，API 可能变动 | 部署失败 | 架构压到最简：Next.js + Amplify Hosting；后端只用 Postgres + Data API；保留纯前端降级模式 |
| `*.amplifyapp.com` 中国大陆可达性不稳定 | 你录视频/自测受影响 | 第一周实测；必要时录制走代理；评委在海外不受影响 |
| 1/11–1/15 与 SGLang 黑客松赛期重叠 | 精力冲突 | SGLang 侧只做赛期最小动作，AWS 侧 1/11 前完成主体 |
| 医疗合规质疑 | 评分受损 | 全站声明“不是诊断，不替代医生”；只用合成病历；危机拦截不调模型；RBAC/隐私设计写入文章 |
| 资格细节（奖金/额度跨境） | 只影响获奖后 | 不影响参赛，暂不处理 |
