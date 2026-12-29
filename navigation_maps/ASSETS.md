# Koutzi mine geometry

G1 uses translated and cropped portions of **Koutzi-UG-Mine-small** from
[PERSEPHONE-WORLDS](https://github.com/LTU-RAI/PERSEPHONE-WORLDS),
by Theodoros Antonios Frantzis, Akash Patel, Vignesh Kottayam Viswanathan
and the PERSEPHONE project contributors. The upstream repository identifies
the material as licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

- [Original OBJ](https://github.com/LTU-RAI/PERSEPHONE-WORLDS/blob/main/meshes/Koutzi-UG-Mine-small/meshes/kg_mine_small.obj)
- Git blob 2dd7661ef7bc0287309c8ad2967cca1a00e280b9, 65,816,066 bytes.
- Changes by QiLinTan/UAV-Latent-RL project: five local crops, vertex translation,
  removal of materials, UVs and normals, local face reindexing. No rescaling.
  The derived mine geometry is made available under the same CC BY 4.0 license.
- Added synthetic rock proxies are separate primitives. They do not represent
  actual surveyed rockfalls or the upstream rockfall world. No endorsement is implied.
- The crop coordinates are in the raw OBJ frame. G1 is a simulation asset derived
  from a mine model, not real flight or a reconstruction of a measured mission.
