# wkq 语义实验源码与结果 · 2026-12-01

三轮试验均在 Fashionpedia 或 MHP v2 的开发面板上评价。生产用的单件模型、三个新种子平均值及逐种子运行明细请分别按下表读取。[架构、指标口径及分工](../../../docs/handoffs/data_eval/semantic_architecture_20261201.md)

| 问题 | 实现 | 指标与服务器归档 |
|---|---|---|
| 一句图案描述能否选中多件？ | [图案匹配头](20261201-pattern-set-r01/model.py) · [训练](20261201-pattern-set-r01/train_eval.py) · [集合推理](20261201-pattern-set-r01/predict_patterns.py) | [真实 S0 对照](20261201-pattern-set-r01/s0-summary.json) · [训练侧留出面板](20261201-pattern-set-r01/challenge-metrics.json) · [权重与逐条结果校验值](20261201-pattern-set-r01/server-artifacts.json) |
| 只加深、加宽候选 Transformer 能改善什么？ | [架构](20261201-depth-ablation-r01/depth_models.py) · [加宽实现](20261201-depth-ablation-r01/wide_models.py) · [协议](20261201-depth-ablation-r01/protocol.txt) | [单件对照](20261201-depth-ablation-r01/depth-ablation-results.json) · [图案多种子](20261201-depth-ablation-r01/pattern-all-seed-summary.json) · [服务器归档](20261201-depth-ablation-r01/server-artifacts.json) |
| 整框、mask 前景与逐词局部匹配怎样取舍？ | [匹配头](20261201-token-patch-r01/local_api.py) · [训练](20261201-token-patch-r01/train_local.py) · [集合推理](20261201-token-patch-r01/predict_local.py) | [三种子评价](20261201-token-patch-r01/evaluation-summary.json) · [难例](20261201-token-patch-r01/hard-results.json) · [袖长](20261201-token-patch-r01/sleeve/summary.json) · [服务器归档](20261201-token-patch-r01/server-artifacts.json) |

[统一实验登记表](../../registry.csv)含 7 条此次登记的真实 S0 图案集合评价，运行 ID 以 `wkq-pattern-` 开头。原图案分支固定种子 42；前景平均与逐词匹配各有 42、43、44 三条记录。逐条元数据在[运行结果目录](../../results)。主指标是可判定实例的集合 micro-F1，每份记录列出预测文件及权重的 SHA-256、筛选规则和评价分母。

## 在 AutoDL 回放一次集合推理

每个同名的服务器目录位于 `/root/autodl-tmp/fashion-grounding/workspaces/data_eval/outputs/`。仓库保存实验脚本、协议、选择结果与汇总 JSON。训练和推理还需归档的权重、候选、官方图像与已冻结的 SigLIP 2 快照。每个 `server-artifacts.json` 的 `root` 是服务器绝对目录，`files` 给出已列入索引的文件大小和 SHA-256。每次将结果写入一个新目录。

```bash
B=/root/autodl-tmp/fashion-grounding
W="$B/workspaces/data_eval"
OUT=$(mktemp -d "$W/outputs/pattern-replay-XXXXXX")
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 \
  "$B/envs/grounding-v1/bin/python" "$W/outputs/20261201-token-patch-r01/predict_local.py" \
  --candidates "$B/shared/candidates/combo-u28318-dev250-20261119-r01/selected_candidates/candidates_predicted.json" \
  --image-id 1000015744 --query '哪些衣物带有条纹？' --mode pooled --seed 42 \
  --output "$OUT/prediction"
```

此图有 5 个 S0 候选，预期命中 `image-1000015744-query-010`。已命中的每件衣物导出一个原尺寸 PNG，并在 `prediction.json` 中记录 ID、分数和框。该命令读取已生成的候选包；全新图片须先用 S0 生成相同格式的候选。

复跑训练时保留三个目录的原名和同级关系。部分脚本用 `__file__` 定位同级脚本和输出，并读取下列归档依赖。请在 wkq 自己的新运行目录中准备输入并写入结果。

- 冻结的 grounding 工作区、`configs/grounding_transformer_20261120.json`、该配置指向的模型及 SigLIP 2 本地快照。参考[正式实现](https://github.com/rickyliuchunyu/comp4471-fashion-grounding/tree/0fbe6d2)。
- wkq 的 `outputs/20261120-ranker-architecture-r01`、`20261120-ranker-stability-r01`、`20261120-candidate-context-r01` 及 `20261120-mhp-combo-crossed-r01/mhp_combo.pkl`。训练回放还需对应的输入清单、候选、图像及特征缓存。
- `shared/processed/fp_train_full_eligible_v1`、冻结 S0 候选，以及 `runs/grounding/detail-feature-pilot-20261129-r01` 的既有输入。服务器上的图像、逐条预测和大缓存保留原位。
