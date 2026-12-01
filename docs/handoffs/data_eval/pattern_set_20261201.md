# wkq 图案集合匹配训练与验证 · 2026-12-01

正式单件入口继续使用原 seed 42 Transformer。实验模式 pattern-set 用冻结 SigLIP 2 的完整句子、整框裁剪和原排序分，对每个候选计算关于图案的匹配分，按训练侧留出的全局阈值选择零至多件。用途限于六种图案的开发探索。GUI 未改动。

## 输入、训练和隔离

工作区基线 8945d0b，正式 grounding 源码 0fbe6d2，S0 b7146787a1fc、阈值 0.3，dev250 候选 SHA-256 4daf79030f88bc285d35272cc8e7160e0143d99216b05740a3569f946bb186bd。实验目录为 /root/autodl-tmp/fashion-grounding/workspaces/data_eval/outputs/20261201-pattern-set-r01。plan.json 固定原始输入哈希、训练实例、图片组与候选，SHA-256 abcdbf33a248e344cf76be5448f72ec602711e7b6c9d402cd247e4af12a15df5。

从 Fashionpedia 训练池筛选整件服饰的官方单一图案标签，排除 crowd、面积小于 3500 或框短边小于 40 的实例。六类依次为纯色、格纹、波点、花卉、条纹、豹纹。训练使用 1,303 张照片的 1,317 个实例，每类依次 240、239、238、240、240、120 件。复用 11 月 29 日 fit 侧的冻结整框特征，新图按 mask 外接框编码。文字侧由 60 条属性训练短语和 18 条无图案限定的短语学习投影；推理不查询词表。视觉侧先拟合岭回归，再以匹配/不匹配候选－短语对的平衡二元交叉熵更新 160 步。查询投影和视觉证据内积作为原排序的残差。训练侧 74 张图、400 条查询按集合 micro-F1 选融合系数与阈值。新模型系数 8、阈值 -12.475927352905273；原 Transformer 对照阈值 -10.597555160522461。分数不是概率。

各划分已按 image ID、group ID、图像文件 SHA-256 核对隔离；训练池留出的评价图也排除既有排序拟合和 11 月细节试验用图。S0 开发图与本轮训练、选参、内部留出没有组或文件哈希交集。开发评测用官方实例属性生成双语查询并冻结，未进行独立人工逐条审核。未触及正式测试。全程 CPU，在 data_eval 独立工作区执行。使用 data_eval 环境准备数据与核查，复用 grounding-v1 已安装的只读编码器及 torch 运行时，无依赖变更。

## 实测

| 评估 | 原 Transformer | 新图案分支 |
|---|---:|---:|
| 真实冻结 S0、111 张 dev 图、500 条查询，集合 micro-F1 | 55.68% | 74.60% |
| 同一范围，实例精确率 / 召回率 | 45.34% / 72.13% | 64.77% / 87.94% |
| 同一范围，集合全对 | 125/500 | 281/500 |
| 同一范围，多目标集合全对 | 84/186 | 138/186 |
| 同一范围，零目标正确 | 29/222 | 119/222 |
| 同图有不同图案的 27 张图、164 条查询，micro-F1 | 47.06% | 60.99% |
| 训练池独立留出，GT 已标注候选，142 图、774 条，micro-F1 | 54.73% | 70.30% |
| 同一 GT 面板，集合全对 | 138/774 | 345/774 |
| Fashionpedia 原 642 条人工已审核单件查询，严格选对 | 592/642 | 591/642 |
| 上述 642 条，所选 mask IoU ≥ 0.5 | 606/642 | 606/642 |
| MHP 原 4 组 16 条未独立审核图案草稿，新 S0，严格选对 | 11/16 | 10/16 |

S0 评估先给两个模型整图全部预测候选，再按归档同类一对一 mask IoU≥0.5 关联评价。506 次正目标中覆盖 464 次，42 次漏检计入分母。3,134 次候选－查询组合中，1,054 次有明确可判定属性。新分支返回的 1,591 次命中有 904 次属性未知；精确率、集合全对和零目标均以可判定部分为限，不能解释为整张照片的真实精确率。438/506 次正目标为纯色，豹纹仅一个正实例、两种语言。尚缺跨品类豹纹包和围巾的独立标注。S0 的 F1 提升 18.92 个百分点，按图片配对 bootstrap 2,000 次，95% 区间 +16.45 至 +21.11。中文 F1 为 60.00% → 69.12%，英文 50.42% → 81.18%。GT 面板的 F1 提升 15.56 个百分点，图片配对 95% 区间 +13.78 至 +17.31；冻结 SigLIP 单独阈值基线 F1 为 57.29%。

既有 642 条单件任务有 4 次纠正和 5 次新增错误，同类多件子组 61→58/76。MHP 4 组中有 2 次纠正、3 次新增错误；11 月融合试验为 13/16。建议新模式用于图案探索，单件生产模式沿用原模型。下一步优先独立复核未知候选，补配饰属性和限制类别的困难负例，再检验自然人写的双语描述、其他图案和袖型。

## 产物与复跑

adapter.npz 的 SHA-256 为 62a870d662f388e55ea13eeca31baf977d2b64366336a3c0019ceadca1d0571d。selection.json 记录选参，challenge-metrics.json 和 s0-results.json 分别记录 GT 和真实 S0 面板，regression/ 下两份 adapter-evaluation.json 保留逐条主任务回归。pattern-validation.jpg 展示 GT 面板的改对和退化；s0-prediction-examples.jpg 展示真实 S0 预测；regression/mhp-draft-changed.jpg 展示 MHP 正反例。示例按结果选取，不作为额外统计。

在新目录中复跑请使用独立输出路径，保留已冻结的结果。prepare.py → encode.py → train_eval.py → audit.py 依次准备划分、CPU 编码、训练、验证。s0_eval.py --freeze 和 --score 依次运行开发集 S0 诊断。脚本目录需在 Python 路径中，grounding 源码位置为服务器 workspaces/grounding/src。复用训练后的权重时可直接调用 predict_patterns.py，选中原尺寸 mask 独立保存。以下命令在实验目录中从真实图片重新提取特征，已验证与归档结果选择一致（示例输出目录须为新目录）。

```bash
B=/root/autodl-tmp/fashion-grounding
cd "$B/workspaces/data_eval/outputs/20261201-pattern-set-r01"
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 "$B/envs/grounding-v1/bin/python" predict_patterns.py \
  --candidates "$B/shared/candidates/combo-u28318-dev250-20261119-r01/selected_candidates/candidates_predicted.json" \
  --image-id 1000011243 --query '哪些衣物带有条纹？' --mode pattern-set --output new-prediction
```
