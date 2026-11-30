"""Summarize the isolated calibration search and render its scientific figures."""
import json
import html
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
data = json.loads((HERE/'results.json').read_text())
people = data['people']
summary = data['summary']
best = data['best_val']
labels = {
    'original': 'Original isotonic LUT',
    'uniform6': 'Previous 6-span cubic spline',
    'source_cv': 'Selected by source press CV',
    'pchip_blocks': 'PCHIP through isotonic blocks',
    'pchip_press': 'PCHIP with press-balanced fit',
    'linear_blocks': 'Linear through isotonic blocks',
    'isotonic_press': 'Press-balanced isotonic LUT',
    'affine': 'Affine fit',
}


def label(name):
    if name in labels:
        return labels[name]
    family, degree = name.split('_d')
    layout = ''.join(c for c in family if c.isalpha())
    spans = ''.join(c for c in family if c.isdigit())
    return f'{layout.capitalize()} knots · {spans} spans · degree {degree}'


baseline = np.array([summary['original'][p]['active']['MAE'] for p in people])
rng = np.random.default_rng(20261130)
samples = rng.integers(0,len(people),(10000,len(people)))
ranking = sorted(summary,key=lambda n:summary[n]['macro_active_MAE'])
comparison = []
for name in ranking:
    values = np.array([summary[name][p]['active']['MAE'] for p in people])
    delta = values-baseline
    interval = np.quantile(delta[samples].mean(axis=1),[.025,.975])
    comparison.append(dict(method=name, macro_active_MAE=float(values.mean()),
                           improved_people=int((delta < -1e-6).sum()),
                           paired_delta_CI95=interval.tolist(),
                           pooled=summary[name]['all']['all'],
                           active=summary[name]['all']['active'],
                           plateau=data['plateau'][name]['rate']))

# Leave one Val person out of method selection as a sensitivity check.
selection = []
for held in people:
    train = [p for p in people if p != held]
    chosen = min(data['configs'],key=lambda n:np.mean([summary[n][p]['active']['MAE'] for p in train]))
    selection.append(dict(person=held,method=chosen,MAE=summary[chosen][held]['active']['MAE'],
                          original_MAE=summary['original'][held]['active']['MAE']))
result = dict(best_val=best,ranking=comparison,person_holdout=selection,
              person_holdout_MAE=float(np.mean([v['MAE'] for v in selection])),
              fit_seconds=data['fit_seconds'],fit_counts=data['fit_counts'],
              elapsed_seconds=data['elapsed_seconds'],source_cv_choices=data['selection_counts'])
(HERE/'summary.json').write_text(json.dumps(result,indent=2))

colors = {'original':'#536d91','uniform6':'#be792b',best:'#087b61','source_cv':'#93529c'}
selected = list(dict.fromkeys(['original','uniform6',best,'source_cv']))
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,2,figsize=(12.5,4.6))
fig.subplots_adjust(left=.08,right=.98,bottom=.23,top=.79,wspace=.25)
fig.suptitle('Task103 calibration search · fixed Val',fontsize=18,fontweight='bold',y=.97)
fig.text(.08,.865,'34 historical sources · 52 target recordings · 8 people · identical target support',color='#536673')
x=np.arange(len(people))
for name in selected:
    axes[0].plot(x,[summary[name][p]['active']['MAE'] for p in people],
                 marker='o',ms=4,color=colors[name],label=label(name))
axes[0].set_ylabel('Active-press MAE (N)')
axes[0].set_xticks(x,[f'P{i+1}' for i in x])
axes[0].grid(axis='y',alpha=.2)
axes[0].set_title('Each held-out person')
bands=list(map(str,range(2,6)))
for name in selected:
    axes[1].plot(range(4),[summary[name]['all'][b]['MAE'] for b in bands],
                 marker='o',ms=4,color=colors[name],label=label(name))
axes[1].set_xticks(range(4),['0.5–2 N','2–5 N','5–10 N','≥10 N'])
axes[1].set_ylabel('Paired BSQ MAE (N)')
axes[1].grid(axis='y',alpha=.2)
axes[1].set_title('By reference force')
handles,legend=axes[0].get_legend_handles_labels()
fig.legend(handles,legend,loc='lower center',ncols=2,bbox_to_anchor=(.5,.015),frameon=False)
fig.savefig(HERE/'metrics.png',dpi=160)
plt.close(fig)

fig,axes=plt.subplots(3,2,figsize=(13,11.7))
fig.subplots_adjust(left=.075,right=.98,bottom=.08,top=.89,hspace=.55,wspace=.19)
fig.suptitle('Same six Val presses · calibration comparison',fontsize=18,fontweight='bold',y=.98)
fig.text(.075,.94,'Cases were selected in the previous study. Grey vertical lines mark the original 3 N crossings.',color='#536673')
for axis,case in zip(axes.ravel(),data['cases'],strict=True):
    records={s['key']:s for s in case['series']}
    methods=['bsq','original',best,'source_cv']
    for name in methods:
        series=records[name]
        t=np.array(series['t'])
        y=np.array([np.nan if v is None else v for v in series['y']])
        axis.plot(t,y,color='#202a35' if name=='bsq' else colors[name],
                  lw=1.8 if name=='bsq' else 1.4,ls='--' if name=='original' else '-')
    for mark in case['marks']:
        axis.axvline(mark,c='#c0cdd0',lw=.8)
    axis.set_title(f"{case['stage']} · {case['side']} finger {case['finger']}\n{case['id']}",
                   loc='left',fontsize=10,pad=10)
    a=case['scores']['original']['MAE']
    b=case['scores'][best]['MAE']
    c=case['scores']['source_cv']['MAE']
    axis.text(0,.96,f'MAE original / best Val / source CV   {a:.2f} / {b:.2f} / {c:.2f} N',
              transform=axis.transAxes,fontsize=8,va='top',bbox=dict(facecolor='white',alpha=.8,edgecolor='none'))
    axis.set_xlabel('Recording time (s)')
    axis.set_ylabel('Force (N)')
    axis.grid(axis='y',alpha=.2)
legend=[plt.Line2D([],[],color='#202a35',label='Measured BSQ')]
legend.extend(plt.Line2D([],[],color=colors[n],label=label(n)) for n in ['original',best,'source_cv'])
fig.legend(handles=legend,loc='lower center',bbox_to_anchor=(.5,.005),ncols=2,frameon=False)
fig.savefig(HERE/'recordings.png',dpi=155)
plt.close(fig)

fig,axes=plt.subplots(1,3,figsize=(13,4.8))
fig.subplots_adjust(left=.065,right=.98,top=.78,bottom=.23,wspace=.25)
fig.suptitle('Historical AD–BSQ calibration maps',fontsize=18,fontweight='bold',y=.97)
fig.text(.065,.875,'Grey points are the source fitting data. Candidate maps are fitted independently for every source finger.',color='#536673')
for axis,mapping in zip(axes,[data['mappings'][i] for i in [1,4,0]],strict=True):
    axis.scatter(np.array(mapping['ad'])/1000,mapping['bsq'],color='#667480',s=9,alpha=.25)
    for name in selected:
        axis.plot(np.array(mapping['query'])/1000,mapping['curves'][name],
                  color=colors[name],lw=1.6,ls='--' if name=='original' else '-')
    axis.set_title(mapping['source']+f"\nfinger {mapping['finger']}",fontsize=9,loc='left')
    axis.set_xlabel('Raw AD (×1,000)')
    axis.set_ylabel('Force (N)')
    axis.grid(alpha=.2)
legend=[plt.Line2D([],[],color=colors[n],label=label(n)) for n in selected]
fig.legend(handles=legend,loc='lower center',bbox_to_anchor=(.5,.005),ncols=2,frameon=False)
fig.savefig(HERE/'mappings.png',dpi=160)
plt.close(fig)
def metric(value):
    return '—' if value is None else f'{value:.4f}'

rows=[]
for item in comparison:
    name=item['method']
    pooled=item['pooled']
    interval=item['paired_delta_CI95']
    rows.append(
        '<tr><td>'+html.escape(label(name))+'</td><td>'+metric(item['macro_active_MAE'])+
        '</td><td>'+metric(pooled['MAE'])+'</td><td>'+metric(pooled['Corr'])+
        '</td><td>'+str(item['improved_people'])+'/8</td><td>'+
        f'{interval[0]:+.4f} 至 {interval[1]:+.4f}'+'</td></tr>')
band_rows=[]
band_names=['静息','发力 ≤0.5 N','>0.5 至 <2 N','2 至 <5 N','5 至 <10 N','≥10 N']
for i,band in enumerate(band_names):
    old=summary['original']['all'][str(i)]
    candidate=summary[best]['all'][str(i)]
    band_rows.append('<tr><td>'+band+'</td><td>'+str(old['points'])+
                    '</td><td>'+metric(old['MAE'])+'</td><td>'+metric(candidate['MAE'])+
                    '</td><td>'+metric(old['Corr'])+'</td><td>'+metric(candidate['Corr'])+'</td></tr>')
source_count=len({r['source'] for r in data['cv']})
fold_count=sum(r['folds'] for r in data['cv'])
report=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Task103 标定方法搜索</title>
<style>
body{{margin:0;background:#f3f6f7;color:#21323a;font:15px/1.7 system-ui,sans-serif}}
main{{max-width:1250px;margin:auto;padding:28px}}
section{{background:white;padding:22px;margin:18px 0;border:1px solid #dbe5e7;border-radius:10px}}
h1{{font-size:30px}}h2{{font-size:21px}}p{{margin:8px 0}}
img{{width:100%;height:auto}}table{{border-collapse:collapse;width:100%;white-space:nowrap;font-variant-numeric:tabular-nums}}
th,td{{border-bottom:1px solid #e3eaec;padding:7px 10px;text-align:right}}th:first-child,td:first-child{{text-align:left}}
.scroll{{overflow:auto}}a{{color:#087b61}}code{{overflow-wrap:anywhere}}
</style><main>
<h1>Task103 标定方法搜索</h1>
<p>固定 Val · 8 人 · 52 条目标录制 · {source_count} 条历史标定来源</p>
<section><h2>本轮结果</h2>
<p>在 {len(data['configs'])} 种候选中，固定 Val 按人等权的发力段 MAE 最低为 <strong>{html.escape(label(best))}</strong>，
MAE 为 {summary[best]['macro_active_MAE']:.4f} N，原标定为 {summary['original']['macro_active_MAE']:.4f} N。</p>
<p>全部点汇总 MAE 为 {summary[best]['all']['all']['MAE']:.4f} N，Pearson Corr 为 {summary[best]['all']['all']['Corr']:.4f}。
分力段、逐人结果与原生曲线如下。</p>
<p>每个来源与手指还进行了整段按压留一验证，共 {fold_count} 个有效折。自动选型仅使用各自历史来源中的按压，
来源只有一次可用按压时采用原查表。自动选型的 Val 按人等权发力 MAE 为 {summary['source_cv']['macro_active_MAE']:.4f} N。</p>
<p>最佳候选是在这 8 人的 Val 上比较得到，区间为固定候选相对原标定的逐人配对 bootstrap，
未校正多候选筛选。另作逐人留一选型，其汇总发力 MAE 为 {result['person_holdout_MAE']:.4f} N。</p>
<p>全部拟合、交叉验证与 Val 统计用时 {data['elapsed_seconds']:.1f} 秒。原数据及完整搜索结果保存在 .1 的独立实验目录。</p>
</section>
<section><h2>逐人与分力段对比</h2><img src="metrics.png" alt="逐人与分力段标定误差">
<div class="scroll"><table><thead><tr><th>BSQ 力段</th><th>点数</th><th>原标定 MAE</th><th>最佳候选 MAE</th><th>原标定 Corr</th><th>最佳候选 Corr</th></tr></thead><tbody>{''.join(band_rows)}</tbody></table></div></section>
<section><h2>历史来源上的拟合曲线</h2><p>灰色散点为实际历史 AD–BSQ 配对。蓝色为原查表，绿色为本轮最佳候选，紫色为来源按压交叉验证自动选型。</p><img src="mappings.png" alt="标定映射对比"></section>
<section><h2>同六条起力、卸力曲线</h2><p>沿用上一轮的六条示例，按压区域和评分点对应原实验。例子的选择依据为上一轮曲率惩罚版本的表现。</p><img src="recordings.png" alt="六条录制的标定力与实测 BSQ"></section>
<section><h2>全部候选</h2><p>排序指标为每人发力段 MAE 的等权平均。全部点 MAE 和 Corr 使用共同的 194,321 个点，包含确认静息。
改善人数比较各人的发力段 MAE，95% 区间比较候选减原标定。</p>
<div class="scroll"><table><thead><tr><th>方法</th><th>逐人发力 MAE</th><th>全部点 MAE</th><th>全部点 Corr</th><th>改善人数</th><th>配对差 95% 区间</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>
</section></main></html>"""
(HERE/'report.html').write_text(report)
print(json.dumps(result,ensure_ascii=False))
