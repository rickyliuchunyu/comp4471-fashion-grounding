from pathlib import Path
import json,statistics
out=Path(__file__).resolve().parent
def get(path):return json.loads((out/path).read_bytes())
names=['depth-1','depth-3','wide-3']
sets={'fp':get('fp_combo-scores.json'),'mhp':get('mhp_combo-scores.json')}
report={'protocol':(out/'protocol.txt').read_text(),'formal_selection':sets,'fit':get('fit-diagnostic.json'),'strict_paired_intervals':get('paired_depth.json'),'pattern':{},'seeds':{}}
tab={}
for name in names:
 sel=[get(f'{name}/seed-{s}/selection.json') for s in (42,43,44)]
 report['seeds'][name]=sel
 vals=[]
 for seed in (42,43,44):
  prefix='pattern-'+('wide' if name=='wide-3' else 'narrow')+('' if seed==42 else f'-seed{seed}')
  m='baseline' if name=='depth-1' else 'optimized'
  r=get(prefix+'-depth-s0.json')
  f=[100*r[k][m]['metrics']['micro_f1'] for k in ('plain','adapter')]
  vals.append(f)
 report['pattern'][name]=dict(zip((42,43,44),vals))
 tab[name]=[sel[0]['parameters']]+[100*statistics.mean(sets[ds][f'{name}/{s}/full']['strict'] for s in (42,43,44))/den for ds,den in [('fp',642),('mhp',1036)]]+[statistics.mean(x[i] for x in vals) for i in range(2)]
print(tab)
(out/'depth-ablation-results.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
intro="""# wkq · 候选 Transformer 容量对照 · 2026-12-01

在固定 SigLIP 2、S0 候选、监督、采样、损失和更新次数下，比较候选排序头的深度与宽度。正式分支仍用已验收的一层模型。目标是量化现有训练配方下扩容的实际影响。

| 排序头 | 可训练参数 | Fashionpedia 严格选对率 | MHP 严格选对率 | 图案集合 F1（仅排序） | 图案集合 F1（加同一图案分支） |
|---|---:|---:|---:|---:|---:|
"""
labels=['1 层 × 64 维，4 头','3 层 × 64 维，4 头','3 层 × 128 维，8 头']
for label,name in zip(labels,names):
 p,a,b,c,d=tab[name];intro+=f'| {label} | {p:,} | {a:.2f}% | {b:.2f}% | {c:.2f}% | {d:.2f}% |\n'
details="""
表中均为种子 42、43、44 的算术平均。训练用 5,220 条拟合查询，490 次更新、batch 32；每 98 步按原有 64 张图的 384 条内部查询选检查点。固定比较的是更新次数与训练配方，大模型每步的计算量更高，尚未为各结构单独选择学习率或训练时长。一层三个种子的权重张量最大绝对差均为零，和历史版本一致。

主模型评分使用固定系数 [5,0,10] 的校准；单件指标为已人审 Fashionpedia 642 条和 MHP 开发草稿 1,036 条的严格选对率。加宽模型相对原版，差值分别为 +0.21 和 −0.19 个百分点；固定三个种子按图片配对的 95% 区间分别为 [−0.30,+0.71]、[−0.69,+0.27]。未校准单件分数见配套 JSON 的 raw 条目。

图案采用同一批 111 张真实 S0 开发图、500 条双语属性查询，分数阈值由每个条件在同一 74 张选参图上分别确定。集合评价只统计可判定的实例，漏候选的正目标留在分母。带图案分支时，一层→加深且加宽的分种子 F1 为 74.60→75.70、75.02→76.62、75.61→73.85%，其中一个种子退化。裸排序的图案平均增益为 2.18 个百分点，配上已有图案监督分支后均值增益约 0.32 个百分点。本次未使用正式测试集。

约 3.75 亿参数的 SigLIP 2 在训练排序头时冻结，读取已缓存的文本句向量和每件候选的整框向量。候选交互的维度和层数是可测试的一个限制；本轮没有改变候选如何呈现局部纹理、袖口或领型。建议后续在同一协议中单独对照全局向量和 query-conditioned 局部视觉 token，并补同图近色、仅细节不同的双语实例。局部表示的收益尚未验证。

服务器实验目录为 /root/autodl-tmp/fashion-grounding/workspaces/data_eval/outputs/20261201-depth-ablation-r01。数据工作区 HEAD 8945d0b，原语义发布代码 0fbe6d2，冻结 S0 权重摘要 b7146787a1fc。各 seed 的 selection.json 记录采样顺序、拟合/选参文件、checkpoint 哈希与训练秒数；depth_models.py、wide_models.py、train_depth.py、train_wide.py、eval_depth.py、pattern_seeds.py 保留实际代码，fp_combo-choices.json、mhp_combo-choices.json 和各 pattern-*-s0-predictions.json 保留逐查询选择。
"""
(out/'depth-ablation.md').write_text(intro+details,encoding='utf8')
