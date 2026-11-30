from pathlib import Path
p=Path('outputs/FAR_N_duration/reproduce/report.py')
s=p.read_text(encoding='utf-8')
old="text.insert(idx,'三个最直接的确认对照，在 30 个目标工况上的安全收益 / 明显负收益分别为：固定 15 拍 10/30、7/30；相对修正 15 拍 6/30、8/30；保持父指令 15 拍 5/30、13/30。主方案的安全合格数 26/30 低于要求的 27，明显负收益 7/30 高于上限 6。最佳单拍缺少达到 6 cm 的正例。')"
new="""other=('fixed' if cfg[0]=='relative' else 'relative')+'_'+cfg[1]+'_'+str(cfg[2])
comparisons=[('主方案',st),('同拍数的另一种修正方式',s['confirmation'][other]['targets'] if other in s['confirmation'] else st),
             ('同拍数保持父指令',s['confirmation'][s['matched_sham_name']]['targets'])]
text.insert(idx,'在 30 个目标工况上，'+'，'.join(
    f'{label}有 {x["wins"]} 个安全收益和 {x["harm"]} 个明显负收益' for label,x in comparisons)+'。'
    f'预登记要求至少 27 个安全合格工况、至多 6 个明显负收益工况，并至少取得 9 个安全收益。主方案对应为 {st["safe"]}、{st["harm"]}、{st["wins"]}，最佳单拍安全收益为 {alt["wins"]}。')"""
assert old in s
p.write_text(s.replace(old,new),encoding='utf-8',newline='\n')

