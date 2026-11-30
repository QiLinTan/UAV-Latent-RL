from pathlib import Path
p=Path('outputs/FAR_N_duration/reproduce/report.py')
s=p.read_text(encoding='utf-8')
s=s.replace('import json\n','import json\nfrom statistics import median\n',1)
needle="    text.append(f'| {label} | {cm(x[\"median\"])} | {x[\"wins\"]}/{x[\"n\"]} | {x[\"harm\"]}/{x[\"n\"]} | {y[\"wins\"]}/{y[\"n\"]} |')"
insert="""side_only=[r for r in s['confirmation_anchors'][p] if r['scene'].startswith('side_')]
side_signs={sign:[r for r in side_only if r['mirror']==sign] for sign in (1,-1)}
text+=['','对侧方 20 图按首障碍所在的世界 Y 侧分组，用于描述几何依赖。']
for sign,label in ((1,'+Y'),(-1,'−Y')):
    values=side_signs[sign]
    text.append(f'- 首障碍在 {label} 时，固定 −15° 的安全收益为 {sum(r["success"] for r in values)}/{len(values)}，明显负收益为 {sum(r["harm"] for r in values)}/{len(values)}，推进差中位数为 {cm(median(r["gain"] for r in values))}。')
text+=['','分组比较为探索性统计。它尚未验证一个能根据感知自动选方向的规则。']
"""
s=s.replace(needle,needle+"\n"+insert)
needle="text.insert(idx,'')"
add="""text.insert(idx,'三个最直接的确认对照，在 30 个目标工况上的安全收益 / 明显负收益分别为：固定 15 拍 10/30、7/30；相对修正 15 拍 6/30、8/30；保持父指令 15 拍 5/30、13/30。主方案的安全合格数 26/30 低于要求的 27，明显负收益 7/30 高于上限 6。最佳单拍缺少达到 6 cm 的正例。')
text.insert(idx,'')
"""
s=s.replace(needle,add)
s=s.replace("text+=['','完整回合使用同一脚本前缀","text+=['','父策略未到达的两张巡航图在两种调整下也都超时。','完整回合使用同一脚本前缀")
p.write_text(s,encoding='utf-8',newline='\n')

