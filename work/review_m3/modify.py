from pathlib import Path

root = Path('work/review_m3')
p = root/'common.py'
s = p.read_text(encoding='utf-8')
s = s.replace('from features import capture_final_reference, observe, OK','from features import capture_final_reference, observe, OK\nfrom reward import correction_cost')
s = s.replace('reward_scale,telemetry=None):','reward_scale,telemetry=None,weight=0.):')
s = s.replace("    replay.add(obs,info['projected_action'],next_obs,reward*reward_scale,term,trunc,",
"""    cost = correction_cost(p)
    shaped_reward = reward-weight*cost
    if telemetry is not None:
        telemetry.update(intervention_cost=cost,intervention_penalty=weight*cost,shaped_reward=shaped_reward)
    replay.add(obs,info['projected_action'],next_obs,shaped_reward*reward_scale,term,trunc,""")
p.write_text(s,encoding='utf-8')
p = root/'train.py'
s = p.read_text(encoding='utf-8')
s = s.replace('from network import FeatureTD3, verify_migration','from network import FeatureTD3, verify_migration\nfrom reward import shape_existing')
s = s.replace("'common.py','evaluate.py')","'common.py','evaluate.py','reward.py')")
s = s.replace("    parser.add_argument('--replay-dir',type=Path,required=True)",
"""    parser.add_argument('--replay-dir',type=Path,required=True)
    parser.add_argument('--cost-dir',type=Path,required=True)
    parser.add_argument('--arm',choices=('weak','medium'),required=True)""")
s = s.replace("    td = cfg['td3']","""    td = cfg['td3']
    if args.group!='E0':
        raise ValueError('M3 uses the State18 control architecture')
    cost_calibration = json.loads((args.cost_dir/'m3_calibration.json').read_text())
    if cost_calibration['epsilon']!=.025 or cost_calibration['cap']!=1.:
        raise ValueError('incompatible calibration')
    weight = cost_calibration['weights'][args.arm]""")
s = s.replace("feature_schema=FEATURE_SCHEMA,agent_source=", "feature_schema=FEATURE_SCHEMA,reward_arm=args.arm,weight=weight,\n                    sidecars={name:sha(args.cost_dir/name) for name in ('cost_left.npz','cost_right.npz','m3_calibration.json')},agent_source=")
s = s.replace("        del left_payload","""        del left_payload
        shape_existing(left,args.replay_dir/'replay_left.pt',args.cost_dir/'cost_left.npz',weight,cfg['reward_scale'])""")
s = s.replace("            del right_payload","""            del right_payload
            shape_existing(right,args.replay_dir/'replay_right.pt',args.cost_dir/'cost_right.npz',weight,cfg['reward_scale'])""")
s = s.replace("cfg['reward_scale'],telemetry)","cfg['reward_scale'],telemetry,weight=weight)")
s = s.replace("            result=evaluate(model_path,args.group,step>=5000,args.jobs)\n            write(root/f'eval_{step:05d}.json',result)",
"""            full = step>=5000
            result=evaluate(model_path,args.group,full,args.jobs)
            write(root/f'eval_{step:05d}.json',result)""")
p.write_text(s,encoding='utf-8')

