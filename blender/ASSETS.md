# Assets used by the Blender pass

All external assets are from **Poly Haven** (https://polyhaven.com). Every Poly Haven asset is released under
**CC0 1.0 Universal (public domain)**: https://polyhaven.com/license. No attribution is required; authors are
listed as a courtesy. `fetch_assets.py` downloads them into `assets/<name>/` and writes the exact file URLs to
`assets/manifest.json`. Only JPG images and glTF files are fetched; no .blend files are used. The downloaded
files are not included in this repository; run `python3 -I blender/fetch_assets.py` once.

| asset | type | used for | page | authors | licence |
|---|---|---|---|---|---|
| rock_boulder_dry | texture 2k (diff, rough, disp, nor_gl) | tower blocks, rubble, debris (default stone: Nurnet records limestone/marble for this site) | https://polyhaven.com/a/rock_boulder_dry | Dimitrios Savva, Rico Cilliers | CC0 |
| dark_rock | texture 2k | blocks with `--stone basalt` | https://polyhaven.com/a/dark_rock | Amal Kumar | CC0 |
| withered_grass | texture 2k | dry-grass ground | https://polyhaven.com/a/withered_grass | Charlotte Baglioni | CC0 |
| dry_ground_rocks | texture 2k | trodden earth (platform, haul track, yard, ramp) | https://polyhaven.com/a/dry_ground_rocks | Rob Tuytel | CC0 |
| bark_brown_02 | texture 1k | lever poles, sledge timbers, yoke, tree trunks | https://polyhaven.com/a/bark_brown_02 | Rob Tuytel | CC0 |
| rough_linen | texture 1k (luminance only) | tunic weave | https://polyhaven.com/a/rough_linen | colormass, Rico Cilliers | CC0 |
| hessian_230 | texture 1k (luminance only) | rope fibre, ox hide grain | https://polyhaven.com/a/hessian_230 | colormass, Rico Cilliers | CC0 |
| grass_medium_01 | glTF 1k + dry_diff + alpha | grass tufts (dry colour variant) | https://polyhaven.com/a/grass_medium_01 | Rob Tuytel, Rico Cilliers | CC0 |
| grass_medium_02 | glTF 1k + dry_diff + alpha | grass tufts (dry colour variant) | https://polyhaven.com/a/grass_medium_02 | Rico Cilliers | CC0 |
| shrub_02 | glTF 1k + alpha | shrubs (re-toned darker / olive) | https://polyhaven.com/a/shrub_02 | Rico Cilliers | CC0 |
| wild_rooibos_bush | glTF 1k + alpha | small shrubs (re-toned) | https://polyhaven.com/a/wild_rooibos_bush | James Ray Cock, Jenelle van Heerden | CC0 |
| shrub_04 | glTF 1k + alpha | low ground plants | https://polyhaven.com/a/shrub_04 | Rico Cilliers | CC0 |
| shrub_01 | glTF 1k + alpha | downloaded, not used in still_v1 | https://polyhaven.com/a/shrub_01 | Rico Cilliers | CC0 |

## Made procedurally in `build_scene.py` (no external asset, no licence question)
- People: human-proportioned figures (~1.55-1.70 m) in short belted tunics with bare arms and legs and sandals, in
  plain undyed or earth-coloured wool and linen tones. FOR SHOW; the poses come from the prototype (lean, reach,
  stride, facing).
- Oxen (~1.4 m at the withers), yoke, draught pole, sledge, lashing rope. **HYPOTHESIS element** (S3e_oxen; not in
  MR_P10).
- Ramp: earth-and-rubble with timber sleepers. **HYPOTHESIS element** (S4b_ramp; not in MR_P10, which uses the
  internal stair).
- Rough stone shapes (24 noise-displaced rounded-box variants), small wedge stones in the joints, stone chips.
- Maquis clumps and wild-olive / holm-oak-like trees (noise-displaced icospheres).
- Sky: Blender's built-in Sky Texture (Multiple Scattering), plus a sun lamp.

## Data (not assets)
- Terrain: Copernicus DEM GLO-30 (ESA & Airbus 2022), via the prototype's `render_v2.Terrain`.
- Blocks, rubble core, people positions, sledges, levers, ropes, mauls and the yard pile come from the prototype's
  replay of `output/site_gid4362` (MR_P10, seed 1), exported by `export_scene_data.py`.
- Neighbouring nuraghi: real positions from Nurnet's data, heights from MR_P10 progress (as in render_v2).

## Software
- Blender 5.2.5 LTS, the official Linux x64 tarball from https://download.blender.org/release/Blender5.2/
  (sha256 6a93f1316ea794dec3027129fbc05f48b368184be25a8f993dd0301a6020a204, checked against blender-5.2.5.sha256).
  The scripts find it through the `BLENDER` environment variable (default: `blender` on PATH). GPL; the rendered
  images are not covered by the GPL.
