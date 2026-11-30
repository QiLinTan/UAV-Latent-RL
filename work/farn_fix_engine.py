from pathlib import Path
p=Path('outputs/FAR_N_duration/reproduce/duration.py')
s=p.read_text(encoding='utf-8')
s=s.replace("            elif j==0:\n                command=first","            elif j==0:\n                command=r1.legal(yaw_rotation(yaw0).T@world/r1.SCALE)")
s=s.replace("""            a=normalized_action_to_world(r1.W['agent'].action(initial),d['yaw'])
            ref,_,_=r1.take(env,initial,a,'B',45)""","""            plain=[]
            for j in range(45):
                initial,_,term,trunc,_=env.step(r1.W['agent'].action(initial))
                p=env.predictive_records[-1]
                for tick in env.last_ticks:
                    plain.append(p['raw']+p['corrected']+tick['command_world']+tick['velocity']+tick['position'])
                if term or trunc:
                    break
            ref=np.asarray(plain,dtype=np.float64)""")
s=s.replace("e1,e2,e3=diff(off,ref),diff(on[:len(old_one)],old_one),diff(end,old_fixed)",
            "e1,e2,e3=diff(off[:,:15],ref),diff(on[:len(old_one)],old_one),diff(end,old_fixed)")
s=s.replace("any(x is None or x>2e-5 for x in (e1,e2,e3))","e1!=0 or any(x is None or x>2e-5 for x in (e2,e3))")
p.write_text(s,encoding='utf-8',newline='\n')

