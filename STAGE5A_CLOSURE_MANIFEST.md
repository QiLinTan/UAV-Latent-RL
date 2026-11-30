# Stage 5A 三种子封账冻结清单

本清单固定截至 2026-11-30 的阶段口径与本地资产索引。路径以“速度输出与约束”目录为基准。模型检查点按表中路径在原运行机上核验。

## 感知冻结锚点

相邻“感知”项目的 `work/msgp_conv7_circ16/freeze_packaging/PERCEPTION_FREEZE_MANIFEST.md` 记录代码、评测与审计资产提交 `5694855f3214e8a9a6ba2c4e3d9df444bbd5b581`。同目录的 `perception-v1.0-freeze.bundle` 公布分支 `codex/perception-freeze`，头提交为 `47b77a524297fe354753c25f4bc41b0a4edcbb75`，并公布注释标签 `perception-v1.0-freeze`，其标签对象为 `f8fccdc840d8d5b8c8d6f6d3f363309b3a25b3e7`。恢复该增量冻结包需要前置提交 `9baa005b06b36e076e82ab79eb337b8f687c230c`。冻结包 SHA256 为 `80346c54f845215a44d743a3ea8fb4197c5e4fe5a3ee7b069cfca74e9840000e`。

| 感知考场 | 封存指纹 |
| --- | --- |
| 固定训练及验证森林池 | `f8a871f25663cc0d6141c7cc9e42cefc1d7579b72a50a778833261a659dbdec2` |
| Suite A/B/C | `f970e1a6a2e40b1c5ce54254a860323771b5db11bdac691802f2ff8bd7a698f0` |
| Suite D | `70e7d5ee163c9829f32ae87199cdc718cb5b911364f5bfe91636fd20ba769c5a` |

## 阶段范围和复现入口

| 阶段 | 核心实现或实验入口 |
| --- | --- |
| Stage 1 UK-QP 与前馈 | [基础 QP](uk_qp_stage1/uk_qp_layer.py)、[前馈](uk_qp_ff_stage1/feedforward.py) |
| Stage 2 UK-QP-V2.2 | [前馈执行](uk_qp_v2_ff/execution.py)、[解耦执行](uk_qp_v2_2_decoupled/decoupled_execution.py) |
| Stage 3 物理速度包络 | [包络推导](uk_qp_stage3_speed_calib/envelope_derivation.json)、[速度包络审计](uk_qp_stage3_speed_calib/speed_envelope_audit.json) |
| Stage 3.5 零训练跨层评测 | [跨层资产审计](stage3_5_cross_layer_eval/cross_repo_audit.json)、[原生评测入口](stage3_5_cross_layer_eval/run_cpu.sh)、[汇总主表](stage3_5_cross_layer_eval/master_comparison.csv) |
| Stage 4 GPU 可微安全层与 TD3 | [Diff-UK-QP](stage4_diff_ukqp/diff_uk_qp_gpu.py)、[Track B CUDA](stage4_diff_ukqp/stage4_1b_fast/fused_uk_qp_cuda.cu)、[TD3 接线单测](stage4_2_td3_wiring/wiring_unit_tests.json) |
| Stage 5A Tier 1、Tier 2 | [T3 入口](stage5a_t3_synergy/run_stage5a_tier1.sh)、[T5 入口](stage5a_t5_synergy/run_stage5a_t5_seed43.sh) |
| Stage 5A 三种子封账与 ±Z 诊断 | [三种子封账入口](stage5a_3seed_closure/run_stage5a_3seed_closure.sh)、[封账报告](stage5a_3seed_closure/stage5a_3seed_report.md)、[T3 ±Z](stage5a_t3_synergy/diag_z_halfspace_patch/z_patch_summary.json)、[T5 ±Z 与 XY 越界](stage5a_t5_synergy/diag_t5_240k_zpatch_xy/diagnostic_report.md) |

## 实验契约

- Seed43、Seed44、Seed45 各运行 240,000 transitions。训练期采用原生 `UK-QP-V2.2-Lat`，速度域为水平 `0.8 m/s`、垂直 `±0.3 m/s`。
- T5 使用纯制动项 `0.3885208556164234 m` 与固定延迟 `0.0784 s`。
- 评估使用 9 个 CPU worker，`CUDA_VISIBLE_DEVICES=""`，原生决策时限 `66.67 ms`。Clarabel 模板清理采用 `restore_boundary + periodic_5000`，评估重试次数为 0。
- `PatchedLat (±Z)` 仅用于零重训扩展评估。实现见 [patched_halfspace.py](stage5a_t3_synergy/diag_z_halfspace_patch/patched_halfspace.py)，SHA256 为 `951645ba074e41e3fce52a08dd874c5b5802bee2f243765145cf1bc280ea0f6a`。
- 三个训练模型合计 9,648 局评估，全段与首触前 Jerk 覆盖均为 9,648/9,648。3,361,722 次评估决策中，回退、MaxTime、超过 66.67 ms 和数值异常各为 0。历史 Direct 与 ZeroShot-Lat 的 Jerk 缺项按报告覆盖率保留。

## 三种子核心成绩

固定森林每节点 240 局。括号内为三颗种子到达率的样本均值 ± 样本标准差。

| 模型 | fixed80 80k | fixed80 120k | fixed80 240k |
| --- | ---: | ---: | ---: |
| T5-Diff-UKQP | 228/240（95.0% ± 5.4 个百分点） | 240/240（100.0% ± 0.0） | 240/240（100.0% ± 0.0） |
| T3-Diff-UKQP | 124/240（51.7% ± 32.6 个百分点） | 221/240（92.1% ± 13.7） | 238/240（99.2% ± 0.7） |
| T3-Blackbox-UKQP | 85/240（35.4% ± 30.9 个百分点） | 173/240（72.1% ± 40.8） | 230/240（95.8% ± 4.0） |

240k 封存场景每模型、每口径 672 局。单种子明细与分套件结果见 [三种子主表](stage5a_3seed_closure/stage5a_3seed_master.csv)。

| 模型 | 口径 | 到达 | 碰撞 | 超时 | XY 越界 |
| --- | --- | ---: | ---: | ---: | ---: |
| T5-Diff-UKQP | 原生 | 547 | 54 | 54 | 17 |
| T5-Diff-UKQP | ±Z | 565 | 1 | 89 | 17 |
| T3-Diff-UKQP | 原生 | 547 | 53 | 64 | 8 |
| T3-Diff-UKQP | ±Z | 559 | 8 | 94 | 11 |
| T3-Blackbox-UKQP | 原生 | 514 | 16 | 142 | 0 |
| T3-Blackbox-UKQP | ±Z | 527 | 0 | 145 | 0 |

## 正式报告与本地大文件索引

| 文件 | 字节 | SHA256 |
| --- | ---: | --- |
| `stage3_5_cross_layer_eval/summary_report.json` | 9922772 | `967a456423ff16fddb4609a4b962f1837b685e18e4a9945ae0c4f54ccf1fd0bb` |
| `stage5a_t3_synergy/stage5a_tier1_summary.json` | 7982826 | `1d6629662cc194fe39101234113da535adf6824d62b91ded4c2364ca13764c09` |
| `stage5a_3seed_closure/stage5a_3seed_master.csv` | 636526 | `abfa8a55b4760b451b5f5a5d39800c225b3970e2a8249a35404292a8db6dae6d` |
| `stage5a_3seed_closure/stage5a_3seed_report.md` | 12964 | `c50669141bd61a4d920bb04f192da8178dcda16587b7aec3485ce6e95445afd2` |

两份早期 JSON 报告大于 5 MB，按其原路径保存在本地。对应的轻量主表与诊断数据可用于审阅。

## 45 个训练里程碑

下表原始检查点哈希取自 [正式封账报告](stage5a_3seed_closure/stage5a_3seed_report.md)。`.pt.gz` 的原始哈希对应解压后的 `.pt` 字节，压缩文件另有存储哈希。机器可读来源见 [检查点索引](stage5a_3seed_closure/checkpoint_sha256_manifest.json)。

| 模型 | Seed | Transitions | 本地路径 | 原始 SHA256 | gzip 存储 SHA256 |
| --- | ---: | ---: | --- | --- | --- |
| T5-Diff-UKQP | 43 | 80000 | `stage5a_t5_synergy/runs/t5_diff_ukqp_seed43_240k/checkpoint_080000.pt` | `a4664d7a55c88487e0997f585af3c17f7f08ba9717f03b42fcb75b48d12a6dba` | — |
| T5-Diff-UKQP | 43 | 120000 | `stage5a_t5_synergy/runs/t5_diff_ukqp_seed43_240k/checkpoint_120000.pt` | `565f7c128c27b4fede318354b70da0011ced3892ba2b26a43fd16f99aea08bea` | — |
| T5-Diff-UKQP | 43 | 160000 | `stage5a_t5_synergy/runs/t5_diff_ukqp_seed43_240k/checkpoint_160000.pt` | `da97bae6082664f3d2595473206e9f03f57be7ec331202d0f0884270a221b0ad` | — |
| T5-Diff-UKQP | 43 | 200000 | `stage5a_t5_synergy/runs/t5_diff_ukqp_seed43_240k/checkpoint_200000.pt` | `87879c2db74e4e87246f3da84de2eff45ad98350a0924b9141f469b168b19f61` | — |
| T5-Diff-UKQP | 43 | 240000 | `stage5a_t5_synergy/runs/t5_diff_ukqp_seed43_240k/checkpoint_240000.pt` | `e1a39c8a6422b70ab3b2d4e4c282a4e2b4245660e8f8dd03dd810dc52839e80b` | — |
| T5-Diff-UKQP | 44 | 80000 | `stage5a_3seed_closure/runs/t5_diff_seed44/checkpoint_080000.pt.gz` | `670e345e0880ddc8d981cf171ea3ca89acb9a6b3cc7fef510d9c815c55aac4a6` | `bbaf0e7d30dfbd48880e1ffe34cce10a1826d2efe14fd6a723a31e94f54e7e8a` |
| T5-Diff-UKQP | 44 | 120000 | `stage5a_3seed_closure/runs/t5_diff_seed44/checkpoint_120000.pt.gz` | `140e518b32527a0cd9f2cd3bdd7a440e8f90d9c279c9b6f8495bc5cb74d6b681` | `6d10a7771d305ddc10e2767acdd41687eb3f2b465192ab758dea0591b6cb9997` |
| T5-Diff-UKQP | 44 | 160000 | `stage5a_3seed_closure/runs/t5_diff_seed44/checkpoint_160000.pt.gz` | `4704630d8a5a6246be466e7af6870d5df980de5c010999d640c73fc4375b4daf` | `0ed21ca8d5ddb7a2a4608365613a481145cf8f52daaf267af1fc98bc86669bfe` |
| T5-Diff-UKQP | 44 | 200000 | `stage5a_3seed_closure/runs/t5_diff_seed44/checkpoint_200000.pt.gz` | `57dfb8349363084fcae39e01e561738c9a84cf137974a73d4b895f200d7b14e1` | `2773ec8e8d383278b5a1f86867a55332cf346b1da33be572e48fd09d415283cf` |
| T5-Diff-UKQP | 44 | 240000 | `stage5a_3seed_closure/runs/t5_diff_seed44/checkpoint_240000.pt.gz` | `7d8802a28dc8790d9fef1112bda5cab42c5f854c781bb6efbb09f4de6c445db9` | `7d0b70a56d046dd10de76d7d6f9556672694c9bcaaf7abe36b2c6e132b5ea51c` |
| T5-Diff-UKQP | 45 | 80000 | `stage5a_3seed_closure/runs/t5_diff_seed45/checkpoint_080000.pt.gz` | `ff9c6ca71446edd0d4d75118c1c2cbf6cf26c5a63872b0d964c5c4333c96a5e1` | `664eee0d910c34b4270206730b7e8b0ca55e15599df218a242a1aa0ba3cc4ad2` |
| T5-Diff-UKQP | 45 | 120000 | `stage5a_3seed_closure/runs/t5_diff_seed45/checkpoint_120000.pt.gz` | `0ee618e5c145c53d82b6bad98c1470079e863d2f9d9ec39c8f885ca3f16b5b63` | `f7c0cb1416b42a5ea81b4a15aa8f6139a90df0a256693e6e00aea42459eedd71` |
| T5-Diff-UKQP | 45 | 160000 | `stage5a_3seed_closure/runs/t5_diff_seed45/checkpoint_160000.pt.gz` | `df637a209ccfb45cd8f39591a9906bfd3ffe4863815de4eca46b901cd04640b8` | `c86c106df6bb7fa7f57599b4dea84cbc9923743d11b0b8ef3afb6315c72f2fed` |
| T5-Diff-UKQP | 45 | 200000 | `stage5a_3seed_closure/runs/t5_diff_seed45/checkpoint_200000.pt.gz` | `197180e7597eba0d601c3614ed8fe9060126f2847ba25369312572b24766d143` | `dd008f1193639d72bfab95ebb7bda6138a2d5916b43258c37b39545a26af93bb` |
| T5-Diff-UKQP | 45 | 240000 | `stage5a_3seed_closure/runs/t5_diff_seed45/checkpoint_240000.pt.gz` | `756e7be870e3b48a949c8111e27b26933e8ecd9f5383d36d96fa76f06aabafad` | `8a6a3d405936a4b236218c2a0b0d7b001f9fc12c63e3d500a90f64cf83a9f9e9` |
| T3-Diff-UKQP | 43 | 80000 | `stage5a_t3_synergy/runs/t3_diff_ukqp_seed43_240k/checkpoint_080000.pt` | `ca6b3756f3c321a6cdbbc9541f4f2b2db8a6d4c1058cb79cab8c6daf4a650d7a` | — |
| T3-Diff-UKQP | 43 | 120000 | `stage5a_t3_synergy/runs/t3_diff_ukqp_seed43_240k/checkpoint_120000.pt` | `299495574d79302953f8c8aac3891ae7d9c731cd150a53ee9cc6233664b24bc1` | — |
| T3-Diff-UKQP | 43 | 160000 | `stage5a_t3_synergy/runs/t3_diff_ukqp_seed43_240k/checkpoint_160000.pt` | `a7d3f06a5dd01e78706f690d16c76d82d8b6e33cfdf1fe7a8631313945f6707f` | — |
| T3-Diff-UKQP | 43 | 200000 | `stage5a_t3_synergy/runs/t3_diff_ukqp_seed43_240k/checkpoint_200000.pt` | `5f9b96a2a7de561a0f782a2e7f4ab8d58922e44ca40ae9a188302e6e46f8f4df` | — |
| T3-Diff-UKQP | 43 | 240000 | `stage5a_t3_synergy/runs/t3_diff_ukqp_seed43_240k/checkpoint_240000.pt` | `e82423b112607f5bd0f121c6fdc0d7296c4a83057b1520a2f17173a55f1c6904` | — |
| T3-Diff-UKQP | 44 | 80000 | `stage5a_3seed_closure/runs/t3_diff_seed44/checkpoint_080000.pt.gz` | `45d3ef8b7b83bc94656452160751b0ba7d90763bb8409069866494f1dc6f90af` | `605d1dfc6af864468cc55af85c70db2e61d9680bbf0af7528aaa950ccdd28f44` |
| T3-Diff-UKQP | 44 | 120000 | `stage5a_3seed_closure/runs/t3_diff_seed44/checkpoint_120000.pt.gz` | `ebbdbfd450932a769d6d42dec7554eff7347b9a2a56fb8ca269d251c9639485e` | `1399710f27b0a84e42ea51eda0f8298a8da6329a2abc492290d6e005325ff4da` |
| T3-Diff-UKQP | 44 | 160000 | `stage5a_3seed_closure/runs/t3_diff_seed44/checkpoint_160000.pt.gz` | `8f9782fdf8fe303b4d1d79d097fb0b5ac231bca6de130389d043c9f6db0bf93d` | `d9d330b3e55914abf15a832934aa1cbad4b9c33120dfb456eaa492e92d23c2c7` |
| T3-Diff-UKQP | 44 | 200000 | `stage5a_3seed_closure/runs/t3_diff_seed44/checkpoint_200000.pt.gz` | `7efa62391009d29f7e86dc7bf56bea1cf0bd2b55b525fc551bfa7eeeb783e6c1` | `9fc92e0e2d7eed000a861e3d12e891fccfb7ffe13579c0278b8efd9b43e0aee7` |
| T3-Diff-UKQP | 44 | 240000 | `stage5a_3seed_closure/runs/t3_diff_seed44/checkpoint_240000.pt.gz` | `3d29c2bc47ac76bce6d15ca2e3091481c4aebcd9ca65ec582bf0ba97912844cf` | `806bd6e3d9971aa33fd82fbdde70c81ad67144d552accb35ec8d73aeaba2c926` |
| T3-Diff-UKQP | 45 | 80000 | `stage5a_3seed_closure/runs/t3_diff_seed45/checkpoint_080000.pt.gz` | `9eefd1dacc60e42c1ea6817b70db16b7bcd55188b56fe746c14f90440510e910` | `c1a12358ecbc8ccf01e3b9f9be4c162061072b2271de927ac03c989553e5e3f0` |
| T3-Diff-UKQP | 45 | 120000 | `stage5a_3seed_closure/runs/t3_diff_seed45/checkpoint_120000.pt.gz` | `4909dfaebf6bb2cc22cc26da377f72c49177959a9e2087eb929dc70de5caae9f` | `f2498130602a9203bfd0b03cac4d63af1bee2e054a50514feeb5cbf1e0a6174f` |
| T3-Diff-UKQP | 45 | 160000 | `stage5a_3seed_closure/runs/t3_diff_seed45/checkpoint_160000.pt.gz` | `ae64f9fd60396ffcd42c5ba589fcff392dc7f1c9d2c87f19a7cb2544a7721930` | `e27e38800ae81805a307a69eb8b03345fa01781f89d6dca9f05dfe935090030b` |
| T3-Diff-UKQP | 45 | 200000 | `stage5a_3seed_closure/runs/t3_diff_seed45/checkpoint_200000.pt.gz` | `e06b819884da129e3d6417b96396fc29f4b2d5716a074f641f37fad66029e1a2` | `901622821eebb24110d1b2a620afce68544ccc0ec4dfbe7e9c108f2cb2c87256` |
| T3-Diff-UKQP | 45 | 240000 | `stage5a_3seed_closure/runs/t3_diff_seed45/checkpoint_240000.pt.gz` | `db884aea624563a1e508a230e2e6b85cbdbf21f2c4ad47fbd7a2c1105a25d074` | `ffb959cf302d5c6bcb857b556b5e9891afc0c657084a4ce3e807644c600793e0` |
| T3-Blackbox-UKQP | 43 | 80000 | `stage5a_t3_synergy/runs/t3_blackbox_ukqp_seed43_240k/checkpoint_080000.pt` | `69d91adf2ed1a30fa62134ff92e196f4a1ec1778193ed37a10fadba0a62586fb` | — |
| T3-Blackbox-UKQP | 43 | 120000 | `stage5a_t3_synergy/runs/t3_blackbox_ukqp_seed43_240k/checkpoint_120000.pt` | `b1ac38c9f0e2c723dbc38d6216564eb6a3ff6a06e3c4783bb55d02a8e93a58f5` | — |
| T3-Blackbox-UKQP | 43 | 160000 | `stage5a_t3_synergy/runs/t3_blackbox_ukqp_seed43_240k/checkpoint_160000.pt` | `271e03f8f9c03b2ed413b748720b52cd92ddc58b34f13b4d9241dca6cf8d5e12` | — |
| T3-Blackbox-UKQP | 43 | 200000 | `stage5a_t3_synergy/runs/t3_blackbox_ukqp_seed43_240k/checkpoint_200000.pt` | `b2ff161384e51c6ea9f872b96ee0be4e69338b6fb918e44a707a862367590ee3` | — |
| T3-Blackbox-UKQP | 43 | 240000 | `stage5a_t3_synergy/runs/t3_blackbox_ukqp_seed43_240k/checkpoint_240000.pt` | `5dc7ba7ac502ac57dd3f6199c2971949a0023573c5a8ab51b5cd8e80b3070e20` | — |
| T3-Blackbox-UKQP | 44 | 80000 | `stage5a_3seed_closure/runs/t3_blackbox_seed44/checkpoint_080000.pt.gz` | `11af5412299becab586ed5b4e3a5643818d4d36ce98358ff715fe7bdaf7639c5` | `29cffe525f11360abdf5afad0739e6944976cf4b065c7bcbecaa250cdee8eca7` |
| T3-Blackbox-UKQP | 44 | 120000 | `stage5a_3seed_closure/runs/t3_blackbox_seed44/checkpoint_120000.pt.gz` | `e83c1966646b68b420d89e576e9999eb1e528ca049b9b8d69445e3faec38b030` | `2266aee3e7e55e4f17a3fe6decd46ce49c0c48917f9b897d4e51160a56acafed` |
| T3-Blackbox-UKQP | 44 | 160000 | `stage5a_3seed_closure/runs/t3_blackbox_seed44/checkpoint_160000.pt.gz` | `dae428401b08ee1eada01148f743b2fba2ebc687c74772a6c8496c16f2a43db4` | `cfc7e4691bf249c2ed4db87fcec7db6564abfcc9c143cc9c67f75e1dbd585e0a` |
| T3-Blackbox-UKQP | 44 | 200000 | `stage5a_3seed_closure/runs/t3_blackbox_seed44/checkpoint_200000.pt.gz` | `efeb238071a4c3a259a7a6ba53863460782c5d905b76a7accf4f72b46a42a15c` | `92cc1eba36388e8793b49484516efcdfe8bcb33faa8b017982e3e92f1c937c8d` |
| T3-Blackbox-UKQP | 44 | 240000 | `stage5a_3seed_closure/runs/t3_blackbox_seed44/checkpoint_240000.pt.gz` | `6941c6486edb61a80aef232c60406dc6f79fd478ee04c52e4e485f93d492dc3f` | `63c8fdb8332950b0d56b5d736a14f5767f4ca027e7b8b5e14c36ec7b65a78017` |
| T3-Blackbox-UKQP | 45 | 80000 | `stage5a_3seed_closure/runs/t3_blackbox_seed45/checkpoint_080000.pt.gz` | `1e16c71bd4ce7e12a62b70de4f7c6fc015052a65db79bd5af6c398b089cbbb87` | `17576e74b4e3fc5b6cb3541f607b403aa120de0260a9e85a1b86320eac178b72` |
| T3-Blackbox-UKQP | 45 | 120000 | `stage5a_3seed_closure/runs/t3_blackbox_seed45/checkpoint_120000.pt.gz` | `fa0f73edbf97013bfdfab6ced50e8381031fc4ff45bbe46a7d282ebb1743f4b7` | `d4ff5c42e96af1578bf8f331bc1d21d55136d634314a765fb749d3d4aa2356be` |
| T3-Blackbox-UKQP | 45 | 160000 | `stage5a_3seed_closure/runs/t3_blackbox_seed45/checkpoint_160000.pt.gz` | `e9f498aefda4f91440f84239e77d2e7000e208028b33a236036933cf9853c9a1` | `77b0e20c6d447b7f92259013c8ab62117e0c93e0ea294f3cfbbb3e1590bb2bcf` |
| T3-Blackbox-UKQP | 45 | 200000 | `stage5a_3seed_closure/runs/t3_blackbox_seed45/checkpoint_200000.pt.gz` | `0587075c057525e3723f436c0fd966fa9a874a6f44881d96c6ed370661cbd52a` | `ded3bf913510d761c73f0ae8023ba0bb147483d77a4aa1c43e85d2b6ebf02cd4` |
| T3-Blackbox-UKQP | 45 | 240000 | `stage5a_3seed_closure/runs/t3_blackbox_seed45/checkpoint_240000.pt.gz` | `fdcf2ee31b6f1c974b5cb1dca44dd2eb7ce00912e32eefce8d086c3586aaf182` | `f2e19287fb4d81eeeb597050557957a648fbb1220345b0a3762accc287fe671b` |

## 下一阶段重启入口

- Stage 5B 以 [Stage 3 速度包络审计](uk_qp_stage3_speed_calib/speed_envelope_audit.json) 与 [封账接线](stage5a_3seed_closure/closure_train.py) 为重启起点。拟验证的动态速度包络为水平 `1.50 m/s`、垂直 `±0.56 m/s`。保留本清单所列 Stage 5A 口径作为配对参照。
- 可选的 ZeroShot-Lat 首触前 Jerk 补录覆盖历史 81 个碰撞回合，其中 T3 为 46 局，T5 为 35 局。以 [只读基线索引](stage5a_3seed_closure/seed43_backfill/frozen_baseline_index.json) 配对原始模型、种子和地图，采用 120 Hz 首触前口径，并核对历史终态与碰撞数。若执行，补录结果单独归档并记录覆盖率。
