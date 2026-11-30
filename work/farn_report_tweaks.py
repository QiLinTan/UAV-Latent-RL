from pathlib import Path
p=Path('outputs/FAR_N_duration/reproduce/report.py')
s=p.read_text(encoding='utf-8')
s=s.replace(""" f'- 同一修正的 15 拍减主方案，差为 {pair(s["paired"]["fifteen_minus_primary"])}。',
""",""" *([f'- 同一修正的 15 拍减主方案，差为 {pair(s["paired"]["fifteen_minus_primary"])}。']
   if s['long15_name']!=p else ['- 开发阶段选出的主方案已是 15 拍。独立确认比较了该方案、1 拍、同持续时间的相对修正和保持父指令。3、5、8 拍的排序来自开发矩阵。']),
""")
s=s.replace(""" '## 完整回合和后续','']
""",""" '## 完整回合和后续','']
alt=s['confirmation'][one]['targets']
def detail(label,v):
    return f'{label}的绝对及相对净空等安全条件为 {v["safe"]}/{v["n"]}，安全收益 {v["wins"]}/{v["n"]}，明显负收益 {v["harm"]}/{v["n"]}，严重终止 {v["severe"]}，P 回退 {v["p_fallback"]}。'
text.insert(text.index('## 完整回合和后续'),detail('主方案',st)+detail('最佳单拍',alt))
idx=text.index('## 完整回合和后续')
text.insert(idx,'')
""")
s=s.replace("""    text.append(f'- {label}在预先指定的 {data["n"]} 张确认图中到达""","""    text.append(f'- {label}在预先指定的 {data["n"]} 张确认图中到达""")
s=s.replace("""text+=['','完整回合使用同一脚本前缀""","""    if data['lost'] or data['invalid']:
        text.append('  - 丢失原成功的地图为 '+('、'.join(data['lost']) or '无')+'。严重终止或回退地图为 '+('、'.join(data['invalid']) or '无')+'。')
text+=['','完整回合使用同一脚本前缀""")
p.write_text(s,encoding='utf-8',newline='\n')
p=Path('outputs/FAR_N_duration/reproduce/plots.py')
s=p.read_text(encoding='utf-8')
s=s.replace("""for identifier,label,color in [(primary,'Locked primary','#245d84'),(s['matched_single_name'],'Same operator, 1 decision','#d6823b'),
                               (s['long15_name'],'Same operator, 15 decisions','#50775a')]:
""","""plot_options=[(primary,'Locked primary','#245d84'),(s['matched_single_name'],'Same operator, 1 decision','#d6823b'),
              (s['long15_name'],'Same operator, 15 decisions','#50775a')]
seen=set()
for identifier,label,color in plot_options:
    if identifier in seen:
        continue
    seen.add(identifier)
""")
p.write_text(s,encoding='utf-8',newline='\n')

