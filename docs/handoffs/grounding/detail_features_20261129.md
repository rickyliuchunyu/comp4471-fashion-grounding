# 图案与袖长细节特征试验

2026-11-29，wyz，grounding 开发对照。冻结锚点为种子 42 的候选 Transformer 与原 SigLIP 2 权重。比较整框原图、掩码去背景整框、掩码覆盖率尽量高的 60% 局部裁剪，以及三种特征拼接。各视图用相同样本训练线性属性分类器。正则化、融合视图及加分系数只由训练池内按图分组留出的选参子集决定。最终选参为融合视图、加分系数 16。用于区分同类别候选时，只重排原排序第一名所在的预测类别。文本命中属性只从中英文查询读取。

| 属性 | 拟合 / 选参 / 留出实例 | 整框 | 掩码整框 | 60% 局部 | 融合 |
|---|---:|---:|---:|---:|---:|
| 图案五类 | 1,100 / 360 / 320 | 280/320 | 281/320 | 273/320 | 284/320 |
| 长短袖 | 280 / 76 / 76 | 71/76 | 72/76 | 59/76 | 73/76 |

图案来自 Fashionpedia 官方整件单一图案属性。袖长来自原始袖子部件，按部件掩码与整件掩码的唯一匹配关系生成弱标签，归属要求至少 85% 的袖子像素落在一个候选内，第二名最多 20%。长短袖共 432 件，371 件有两个同标签的部件支持。两项实验的拟合、选参、留出按图组隔离。留出与先前合并训练清单的组和文件哈希隔离。图案融合减整框的配对 bootstrap 95% 区间为 −1.56 至 +4.05 个百分点，袖长为 0.00 至 +6.58。图案有 3 组严格同图留出对照，加属性得分后整框和融合都达 3/3 组双语四问全对。袖长没有严格同图留出对照。

主 Fashionpedia dev 使用冻结的 642 条人工审核查询。两个试验都保持严格选对 **592/642**，逐条选中候选一致。图案加分实际触发 7 条，短／长袖查询中有 72 条明确词命中，但 0 条具备同类候选重排条件。跨图、同类的属性对照只测区分属性的程度，组合可能重复使用同一衣物，不能作为正式端到端定位指标。

## MHP 草稿诊断

用已存在的 MHP 开发图和 GT 掩码，仅依据类别、大小、色差和纹理差异筛出 24 张待复核图。先看裁剪，再为 4 个图案差异清楚的组写 16 条双语查询，固定后才运行。这里只做开发诊断，标签待独立审核。

| 候选 | Transformer | + 整框属性试验 | + 融合属性试验 | 有目标候选的查询 |
|---|---:|---:|---:|---:|
| 官方 GT | 12/16 | 14/16 | 15/16 | 16/16 |
| 新版分割 | 11/16 | 12/16 | 13/16 | 14/16 |

新版分割候选的双语四问全对分别为 1/4、2/4、2/4。28,318 次组合 S0 候选和主排序权重沿用冻结版。样本数量和人工审核覆盖限制正式选型，因此本轮发布试验和对照，生产排序继续用已验证的 Transformer。

## 复跑与交接

独立运行目录为 `/root/autodl-tmp/fashion-grounding/runs/grounding/detail-feature-pilot-20261129-r01`。两次特征提取在现有 `grounding-v1` 的 RTX 3090 上通过团队锁完成，分别用 61.5 与 24.7 秒，CPU 拟合。已有 27 项 grounding 回归测试通过。

```bash
cd /root/autodl-tmp/fashion-grounding/workspaces/grounding
B=/root/autodl-tmp/fashion-grounding
P="$B/envs/grounding-v1/bin/python"
R="$B/runs/grounding/detail-feature-pilot-20261129-r01"
export PYTHONPATH=src:. HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
NEW_RUN="$B/runs/grounding/detail-refit-$(date +%Y%m%d-%H%M%S)"
CUDA_VISIBLE_DEVICES="" "$P" scripts/fit_detail_feature_study.py \
  --plan "$R/plan.json" --features "$R/features.npz" \
  --dev configs/grounding_transformer_dev_20261120.json \
  --archive "$B/runs/grounding/transformer-handoff-20261120-r01/fp_combo/predicted" \
  --output "$NEW_RUN"
```

袖长复跑使用同目录的 `sleeve-plan.json` 和 `sleeve-features.npz`。筹备和提取入口分别为 `scripts/prepare_detail_feature_study.py` 与 `scripts/prepare_sleeve_feature_study.py`。实际提取命令、模型及输入哈希见 [运行证据](detail_features_20261129_evidence.json)。

wkh 可以先查看运行目录的 `mhp-detail-review-1.jpg`、`mhp-detail-review-2.jpg` 和 `mhp-detail-review-queue.json`。编号 01、02、04、09 有预填的双语草稿及逐条预测，位于 `mhp-pattern-replay/`。Fashionpedia 另有 2 组未用图留在 `pattern-review-queue.json`，色差较大，优先用于初筛。需要人的工作是核对两件是否独立、图案或袖型能否唯一换目标，再从候选清单中补齐同图、同类、相近颜色的对照。正式测试集没有用于这些实验。
