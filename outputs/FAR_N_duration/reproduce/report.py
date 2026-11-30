"""Write the Chinese duration report directly from the locked experiment results."""
import json
from statistics import median
from pathlib import Path
import sys

root=Path(sys.argv[1])
def read(path):
    return json.loads((root/path).read_text(encoding='utf-8-sig'))

s=read('reports/summary.json')
v=read('reports/verification.json')
eng=read('engineering.json')
lock=read('locked.json')
d=s['decision']
p=s['primary_name']
one=s['one_shot_name']
cfg=lock['primary']
cfg1=lock['one_shot']

def cm(x):
    return f'{100*x:+.2f} cm'

def pair(x):
    lo,hi=x['interval']
    return f'{cm(x["median"])}，探索性 95% 区间 {cm(lo)} 至 {cm(hi)}'

def desc(c):
    k,op,n=c
    methods={'fixed':'固定候选速度','relative':'持续相对修正'}
    names={'rotate-30':'−30°','rotate-15':'−15°','rotate+15':'+15°','rotate+30':'+30°',
           'tangent_left':'向左切向修正','tangent_right':'向右切向修正'}
    return f'{methods[k]}，{names[op]}，{n} 拍'

def yes(x):
    return '通过' if x else '未通过'

st=s['confirmation'][p]['targets']
episode=s['whole_episode']['primary']
ep1=s['whole_episode']['one_shot']
dev_runs=read('development/index.json')['runs_per_map']*42
conf_runs=read('confirmation/index.json')['runs_per_map']*42
trace_diff=max(max(x['one_vs_archived_difference'],x['fixed15_vs_archived_difference']) for x in eng['checks'])
names={'side_single':'单障碍侧方','side_multi':'多障碍侧方','narrow':'窄通道','front':'正面障碍','cruise':'正常巡航'}
h=s['post_handoff']['primary']
text=[
'# FAR-N R1.1–R1.2 动作持续时间实验报告','',
'## 结论','',
f'开发集锁定主方案为 **{desc(cfg)}**。在独立确认集的 30 个目标工况中，安全收益为 **{st["wins"]}/30**，明显负收益为 **{st["harm"]}/30**，三秒配对推进差中位数是 **{cm(st["median"])}**。主方案联合准入{yes(d["primary_pass"])}，最佳单拍方案联合准入{yes(d["one_shot_pass"])}，多拍额外收益判据{yes(d["duration_support"])}。','',
'## 方法和工程验证','',
'- 新开发图与新确认图各 42 个，独立种子。各含单障碍侧方 10、多障碍侧方 10、窄通道 10、正面障碍 6、巡航 6。测试从配对脚本进入锚点。第 12 拍起选首次 Parent 的 P 试算修正大于 0.075 m/s 的状态，未触发就取该窗口最大冲突状态；巡航固定在第 15 拍。历史固定 40 图和封存图未参与。',
'- 比较原生 Parent、只保持锚点父指令、固定世界系候选速度和每拍重算的相对修正。开发矩阵含 0、1、3、5、8、15 拍、左右 15°/30° 和左右切向修正。每拍保留 P、Jerk 和底层控制。同一条轨迹在 0.2、0.5、1、2、3 秒读取结果，再计算交还 Parent 后匹配时钟的两秒增量。',
f'- 6 个历史锚点上，0 拍与原生 Parent 逐步一致，两种 1 拍方式逐步一致，历史 1 拍和 15 拍的最大迹线差为 {trace_diff:.2e}。首次工程核对发现旧记录首拍的坐标往返转换会扰动个别投影边界。随后 0 拍直接核对原生 Parent，候选首拍转换统一后复跑。',
f'- 开发 {dev_runs:,} 条短程轨迹，确认 {conf_runs:,} 条短程轨迹。16 张确认图额外跑到原任务终止，完整回合复现对应的首 3 秒。逐条检查 P 安全目标速度包络。F0、F1、F2、F3 的 21、32、35、96 维输入已保存并验证。',
'','[预登记](../preregistration.json) · [工程验证](../engineering.json) · [确认前锁定](../locked.json) · [数据验证](verification.json)','',
'## 开发集持续时间比较','',
f'下表只看主方案同一种修正算子。每格给出三秒配对推进差中位数和安全收益个数，目标工况合计 30 个锚点。','',
'| 拍数 | 固定候选 | 相对修正 | 保持父指令 |','|---:|---:|---:|---:|']
for k in (0,1,3,5,8,15):
    vals=[s['development'][f'{mode}/{k}']['overall'] for mode in ('fixed','relative','sham')]
    text.append(f'| {k} | '+' | '.join(f'{cm(y["median"])}；{y["wins"]}/30' for y in vals)+' |')
text+=['','[开发曲线](figures/01_duration_curve.png)','',
       '## 独立确认','',
       f'确认前锁定的最佳单拍为 **{desc(cfg1)}**。合格收益要求三秒多推进至少 6 cm，同时最低净空不低于 0.10 m、相对净空损失不超过 0.025 m，且无严重终止或求解回退。明显负收益为少推进超过 6 cm。','',
       '| 确认工况 | 主方案三秒中位数 | 主方案安全收益 | 主方案明显负收益 | 最佳单拍安全收益 |',
       '|---|---:|---:|---:|---:|']
for g,label in names.items():
    x=s['confirmation'][p]['scenes'][g]
    y=s['confirmation'][one]['scenes'][g]
    text.append(f'| {label} | {cm(x["median"])} | {x["wins"]}/{x["n"]} | {x["harm"]}/{x["n"]} | {y["wins"]}/{y["n"]} |')
side_only=[r for r in s['confirmation_anchors'][p] if r['scene'].startswith('side_')]
side_signs={sign:[r for r in side_only if r['mirror']==sign] for sign in (1,-1)}
text+=['','对侧方 20 图按首障碍所在的世界 Y 侧分组，用于描述几何依赖。']
for sign,label in ((1,'+Y'),(-1,'−Y')):
    values=side_signs[sign]
    text.append(f'- 首障碍在 {label} 时，固定 −15° 的安全收益为 {sum(r["success"] for r in values)}/{len(values)}，明显负收益为 {sum(r["harm"] for r in values)}/{len(values)}，推进差中位数为 {cm(median(r["gain"] for r in values))}。')
text+=['','分组比较为探索性统计。它尚未验证一个能根据感知自动选方向的规则。']

text += ['',
 f'- 主方案减同一修正的一拍，三秒推进差中位数为 {pair(s["paired"]["primary_vs_same_operator_1"])}。',
 f'- 主方案减同样时长的保持父指令，差为 {pair(s["paired"]["primary_vs_same_time_parent_hold"])}。',
 *([f'- 同一修正的 15 拍减主方案，差为 {pair(s["paired"]["fifteen_minus_primary"])}。']
   if s['long15_name']!=p else ['- 开发阶段选出的主方案已是 15 拍。独立确认比较了该方案、1 拍、同持续时间的相对修正和保持父指令。3、5、8 拍的排序来自开发矩阵。']),
 f'- 交还 Parent 时，主方案配对推进差中位数为 {cm(h["median_gain_at_handoff"])}，接管两秒后为 {cm(h["median_gain_two_s_after"])}；仅接管窗口内的额外推进中位数为 {cm(h["median_additional_paired_progress"])}。',
 '','[按几何分层](figures/02_confirmation.png) · [确认集正反例轨迹](figures/03_confirmation_traces.png) · [统一时钟上的推进](figures/04_evaluation_horizons.png)','',
 '## 完整回合和后续','']
alt=s['confirmation'][one]['targets']
def detail(label,v):
    return f'{label}的绝对及相对净空等安全条件为 {v["safe"]}/{v["n"]}，安全收益 {v["wins"]}/{v["n"]}，明显负收益 {v["harm"]}/{v["n"]}，严重终止 {v["severe"]}，P 回退 {v["p_fallback"]}。'
text.insert(text.index('## 完整回合和后续'),detail('主方案',st)+detail('最佳单拍',alt))
idx=text.index('## 完整回合和后续')
other=('fixed' if cfg[0]=='relative' else 'relative')+'_'+cfg[1]+'_'+str(cfg[2])
comparisons=[('主方案',st),('同拍数的另一种修正方式',s['confirmation'][other]['targets'] if other in s['confirmation'] else st),
             ('同拍数保持父指令',s['confirmation'][s['matched_sham_name']]['targets'])]
text.insert(idx,'在 30 个目标工况上，'+'，'.join(
    f'{label}有 {x["wins"]} 个安全收益和 {x["harm"]} 个明显负收益' for label,x in comparisons)+'。'
    f'预登记要求至少 27 个安全合格工况、至多 6 个明显负收益工况，并至少取得 9 个安全收益。主方案对应为 {st["safe"]}、{st["harm"]}、{st["wins"]}，最佳单拍安全收益为 {alt["wins"]}。')
text.insert(idx,'')

for label,data in [('主方案',episode),('最佳单拍',ep1)]:
    t=data['paired_time']
    rate='无共同到达回合' if t is None else f'{t:+.2%}'
    text.append(f'- {label}在预先指定的 {data["n"]} 张确认图中到达 {data["candidate_success"]}/{data["n"]}，Parent 为 {data["parent_success"]}/{data["n"]}。共同到达时间变化 {rate}，丢失父策略成功 {len(data["lost"])} 例，严重终止或求解回退 {len(data["invalid"])} 例。每飞行秒干预 {data["candidate_interventions_per_flight_s"]:.2f} 次，Parent 为 {data["parent_interventions_per_flight_s"]:.2f} 次。')
    if data['lost'] or data['invalid']:
        text.append('  - 丢失原成功的地图为 '+('、'.join(data['lost']) or '无')+'。严重终止或回退地图为 '+('、'.join(data['invalid']) or '无')+'。')
text+=['','父策略未到达的两张巡航图在两种调整下也都超时。','完整回合使用同一脚本前缀，只在指定锚点施加一次调整窗口，随后由 Parent 接管。几何复杂度采用场景分层，侧方单、多障碍的首障碍参数在同一范围独立采样。结果无法单独估计障碍数量的因果效应，也不验证线上如何自行找到干预机会。']
if d['primary_pass'] or d['one_shot_pass']:
    text+=['','下一轮先在 R1.3 检查现有输入能否跨地图识别通过筛查的调整机会及方向，然后才决定门控。']
else:
    text+=['','首轮停在 R1。下一步先排查负收益集中的几何与初始状态，再决定是否登记更窄的验证假设。F0–F3 已保存，本轮没有启动信息探针、门控、残差训练或续训。']
text+=['','[逐图及配对统计](summary.json) · [开发原始索引](../development/index.json) · [确认原始索引](../confirmation/index.json)',
       '','## 复现','',
       '复制源码和预登记到新的实验目录并保持旧 FAR_N 只读。分别运行 reproduce/run_dev.sh 与 reproduce/run_confirm.sh。后者先写入锁定记录，再创建确认集。验证入口为 reproduce/verify.py。']
(root/'reports'/'R1.1–R1.2动作持续时间实验报告.md').write_text('\n'.join(text)+'\n',encoding='utf-8')

