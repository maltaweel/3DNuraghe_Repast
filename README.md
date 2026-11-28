# One nuraghe, block by block: ABM + 3D replay (PROTOTYPE)

Prototype code only: no data, renders or videos are included.

A Repast4py agent-based model builds one nuraghe block by block (quarry -> haul -> dress -> set). Every stage
change is logged. An Open3D offscreen renderer replays the log as the tower rising course by course, with a day
counter, and writes MP4s and PNG stills. Two example sites are re-run from the island model's output (Nurnet's data)
to show the planned "zoom in" from the island run to one monument, including a three-tower nuraghe.

## Run

```bash
cd viz3d_prototype
./run_all.sh          # 5 model runs (~1 s each) + 7 videos (~30-60 s each); ~5 min in total on 20 CPU cores
```

Single steps:

```bash
.venv/bin/python nuraghe_abm.py --scenario webster|coop_h3|ugas_h6 [--seed N]
.venv/bin/python nuraghe_abm.py --site-gid 4362 [--island-seed 1]       # re-run one site of the island run
./o3d_env.sh .venv/bin/python render3d.py output/webster [--color crew] [--secs 24 --fps 24 --w 1280 --h 720]
./o3d_env.sh .venv/bin/python render3d.py --compare output/webster output/coop_h3 output/ugas_h6
```

### Environment (all inside this folder)
- `uv venv -p 3.12 .venv`; `CC=mpicc CXX=mpicxx uv pip install repast4py mpi4py open3d==0.19.0 pandas pillow`;
  torch (a hard dependency of repast4py) replaced by the CPU-only wheel. Versions are in `requirements.txt`.
- **Renderer: Open3D 0.19, as suggested by the authors.** It renders offscreen here, with two conditions:
  1. The container has no `libEGL.so.1`, so Open3D will not even import. The Debian packages `libegl1` and
     `libegl-mesa0` (the same Mesa version as the system's, 25.0.7) were downloaded with `apt-get download` and
     **extracted into `.venv/egl/`**. Nothing is installed system-wide. `o3d_env.sh` points the loader at them and
     selects EGL surfaceless rendering on Mesa's llvmpipe CPU rasteriser. No GPU and no display are needed.
  2. **Open3D 0.20 does not work here.** Its headless renderer wants Vulkan and aborts with "Unable to create Vulkan
     instance". 0.19 uses EGL/OpenGL 4.5 and works. Speed is 0.05-0.09 s per 1280x720 frame, with shadows.
  No fallback renderer was needed. If the EGL trick is not allowed on another machine, the same replay logic ports to
  pyvista/VTK, but VTK also needs EGL or OSMesa when there is no display.
- Video is made by `ffmpeg` (libx264), with frames piped in raw. No frame files are written to disk.

## Outputs

| scenario | builders | blocks | working days | seasons | total MH | idle builder-h | video |
|---|---|---|---|---|---|---|---|
| `webster`  Webster baseline | 50 | 2,526 | 64 | 1 | 24,143 | 49 | `videos/webster.mp4` (+ `webster_crew.mp4`) |
| `coop_h3`  H3 cooperating villages | 100 | 2,526 | 34 | 1 | 24,143 | 1,029 | `videos/coop_h3.mp4` |
| `ugas_h6`  H6 Ugas mobilised canton | 500 | 2,526 | 17 | 1 | 24,143 | 42,439 | `videos/ugas_h6.mp4` |
| `site_gid1961` NID1504100, 1 tower (island seed 1) | 12 + 2 help | 2,996 | 207 (island: 188) | 3 | 21,403 | 6 | `videos/site_gid1961.mp4` |
| `site_gid4362` NID0643800, 3 towers (island seed 1) | 59 + 4 help | 8,267 | 264 (island: 257) | 3 | 127,840 | 51 | `videos/site_gid4362.mp4` |

- `videos/comparison_common_clock.mp4` shows the three literature scenarios side by side on **one clock**. The Ugas
  tower is finished by day 17, the H3 tower by day 34, and Webster's by day 64.
- Each clip has four PNG stills at 15/40/70/100% of build time, `videos/<scenario>_<pct>pct.png`, and the
  comparison has `comparison_{010,030,100}pct.png`.
- `output/<scenario>/events.csv` holds one row per stage event per block: `quarry_start, quarried, haul_start,
  arrived, dress_start, dressed, build_start, placed`. Columns: block id, tower, time (working hours), day, season,
  mass, crew id/size/lead household. `placed` rows add course, ring, x, y, z0, h, theta, length, depth and volume.
  `courses.csv` is per-course geometry and completion time (and the rubble core). `daily_labour.csv` is busy hours by
  stage per day. `meta.json` holds parameters, summary and tower layout.

The three literature scenarios use the same rates, so their man-hours are identical. Only the workforce changes,
and with it time and idleness. At 500 builders the work is limited by the working front: one setting crew per 3 m
of wall per course, and a course must be finished before the next starts. Idle time then dominates. This
reproduces the S1 reading of H5/H6, "a workforce of 500 builds a single tower within one season".

## What is sourced and what is assumed

Sourced or taken from the spec (SPEC_PROTOCOL_v1.10_FROZEN; SCOPE_v0; AIDI appendix S1):
- 1,350 t per single tower and ~450 kg median blocks (Webster 1991); density 2,386 kg/m³ (NUR 155). Blocks are
  lognormal with sigma 0.6 (PLAN), clipped to 60-2,400 kg (ASSUMPTION in the spec), using the spec A4.3 chunked draw.
- Stage labour comes from Webster 1991: 852, Table 1: 500 / 1,300 / 700 man-days, at 5 / 8 / 8 h per man-day
  (Erasmus 1965; Abrams 1984 via Boswinkel 2021). That gives 2,500 / 10,400 / 5,600 person-hours per tower
  (spec B16.5), split over blocks in proportion to mass (SCOPE rule 6).
- Haul (SCOPE rule 5): crew = ceil(mass / 100 kg); 0.6 m/s loaded and 1.4 m/s empty; 200 m (Borore, Webster).
  Load/unload 0.25 h (spec B16.6). Blocks too heavy for the whole party are split as in spec A4.5.
- Time: 8 h days and 90-day seasons (SCOPE rule 7; NUR 185).
- Stage order: quarry -> haul -> dress -> build (SCOPE rule 2). Dressing happens at the site, after hauling. This
  differs from the quarry -> dress -> haul order in the original request. The SCOPE order was kept because it is the
  parked model's rule.
- Workforces:
  - 50: the engine-B base work party for one tower (S1 "Work party"; SCOPE rule 4).
  - 100: the SCOPE cell "work party 100", read as H3 (Araque Gonzalez 2021; Schirru & Vanzetti 2023;
    Rothenberg 2024).
  - 500: the S1 hypotheses table reading of H5/H6 (Ugas 2005; Lo Schiavo 2009; Perra 2009).
- Geometry:
  - Base Ø 12 m (FREE), height 14 m (Webster 1991), top Ø 6.8 m (Contu 2002) (spec A6.4/A6.6).
  - Course height 0.5 m. This is the spec's alternative key, FREE; the default 0.9 m works too (`course_h`).
  - Heaviest blocks lowest (spec `switch.lift_graded` order mode, FREE).
- Site mode inputs come from the island run `alliance_MOST_REALISTIC_AUDITED_LIT_P10`, seed 1
  (`seed_0001.sites.csv.gz`, read-only): TWR_N, builders, tonnes, stage man-hours (quarry, dress,
  build + lift), help received and transport man-hours. Haul distance and quarry bearing come from
  `cache/sites_haul.csv`, where gid = row index (TWR_N matches on all 7,167 rows). The site data are **Nurnet's data**.

ASSUMPTIONS made for this prototype only (none is in the spec):
- Teams of 2 for quarrying and for dressing each block. The setting crew is the same size as the haul crew. Crews
  take whole households first.
- Task priority is set > haul > dress > quarry. Ticks are 6 minutes.
- The working front allows one setting crew per 3 m of outer wall per course, and a course is closed before the
  next opens.
- Tholos chamber Ø 5 m and 9 m high, with a superellipse corbel profile. The entrance faces SE, 1.2 x 2 m.
  The ring (block) depth is 0.75 m.
- Facing-plus-core masonry. With the spec dimensions the wall section is ~870 m³ and 1,350 t is 566 m³, so the
  blocks fill 65% of it and the rest is drawn as rubble core (DERIVED). If the stone exceeds 95% of the wall, the
  whole layout is scaled up. The 3-tower site was scaled up this way: 4,416 t, fill 0.95.
- Multi-tower layout: a central keep plus TWR_N-1 lateral towers (Ø 8 m, 9 m high, top Ø 5.6 m), abutting the keep.
  The keep is built first, then the laterals together. There is no curtain wall, courtyard or rifascio.
- Site mode:
  - Help received becomes a constant number of extra workers: builders x mh_received / mh_own.
  - Every haul trip is stretched so that the simulated transport man-hours equal the island's mh_transport
    (factor 1.21 and 1.24). The island drags at speeds set by friction on least-cost routes.
- Visual only: the quarry is drawn at most ~34 m from the site edge. The loaded leg is drawn as the first 55% of
  the round trip. The pile and yard layouts are invented. Workers are not drawn.

## Zoom design: island run -> one site -> 3D

1. **Island run** (engine A, e.g. MOST_REALISTIC_AUDITED_LIT_P10) for a seed. It writes per-site rows: TWR_N,
   builders, tonnes, stage man-hours, help received, days. The user picks a site on the map, by Nurnet UID or gid.
2. **Block-level re-run of that site** (`nuraghe_abm.py --site-gid G --island-seed S`). It reads that site's
   inputs for that seed. Geometry follows the Nurnet record's tower count (TWR_N 1 = single tower; 2+ = keep plus
   laterals). Workforce = builders + help. Stage budgets = the island's per-site man-hours, so the zoom spends the
   same labour as the island run, only resolved to blocks, crews and courses. In the two examples the re-run takes
   207 vs 188 days and 264 vs 257 days, so the two levels agree to within 10% without tuning, except the haul
   calibration.
3. **3D replay** of that run's event log (`render3d.py`), or a game engine (below).

Next steps for a closer link:
- pass the island run's help *timeline* (helplog) instead of a constant helper count;
- use the per-site literature rules (stone, friction, lift rule) directly, not only their man-hour totals;
- seed the re-run from the island stream so block masses match the island's draw.

## Toward a Godot version
The event log is the interface, so the renderer can be swapped. In Godot 4:
- load `events.csv` / `meta.json`;
- one `MultiMeshInstance3D` per visual state (placed, setting, yard, haul, quarry), with per-instance transforms
  from the `placed` rows (x, y, z0 + h/2, theta + 90°, length/depth/h) and per-instance colour;
- a timeline slider that filters instances by `t_h`, as `Replay.frame()` does here;
- a free camera, picking a block to show its crew and timings, and terrain from the island DEM.

Static meshes can also be exported per course from Open3D (`o3d.io.write_triangle_mesh(..., .glb)`) and imported
as glTF. The island map could be a Godot scene of site points that opens the per-site replay.

## Limits
- This is a prototype. It is one seed per scenario, with no seed ensembles, and it has not been verified against
  the SCOPE test vectors.
- Lift is not modelled per course height: build hours are proportional to mass, as in Webster's totals. There are
  no ramps, levers, scaffolding or lintels.
- Geometry is schematic. There are no stairs, upper chamber, niches or courtyard, and no real plan from Nurnet
  (only the tower count). Masonry is shown as regular rings, not cyclopean fitting.
- The literature scenarios differ only in workforce, so they show time and idleness, not alternative techniques.
  The literature-family rates (scree, joints, rails, ramps) could be added as further `SCENARIOS` entries.
- Renderer: llvmpipe CPU rendering is fine at this scale (up to ~8k blocks). Shadows are simple PCF. Labels and
  bars are 2D overlays.

---

# v2: real terrain, workers, tools, methods, villages, island zoom

The v1 outputs above are unchanged. The v2 files use new scripts (`render_v2.py`, `methods_v2.py`, `zoom_island.py`)
that replay the **same event logs**. All of them run headless with Open3D 0.19 via `o3d_env.sh`. Added packages:
rasterio, pyshp, scipy.

| video | length | what it shows | render time |
|---|---|---|---|
| `videos/site_gid4362_v2.mp4` | 61 s | Nuraghe Attentu (Ploaghe), 3 towers, MR_P10 seed 1, on real terrain. Sequence: title card, establishing shot, site, slow-motion haul, quarry, eye-level walk, wall close-up, finish | 5.0 min |
| `videos/webster_v2.mp4` | 61 s | Webster baseline (50 builders) at a stand-in single tower in Borore (Nuraghe Sas Casas) | 4.1 min |
| `videos/methods_v2.mp4` | 51 s | 7 tagged method vignettes (MODEL / DEMONSTRATED / HYPOTHESIS / WHAT-IF) | 0.8 min |
| `videos/zoom_island_to_site.mp4` | 72 s | Sardinia in MR_P10 seed 1, nuraghi appearing by year, pause at year 222, zoom onto Nuraghe Attentu, into the block-level build, end card with sources | 5.7 min |

Stills: `videos/<name>_v2_<phase>.png`, `videos/methods_v2_<vignette>.png`, `videos/zoom_island_to_site_<phase>.png`,
and the title cards `*_v2_card.png` and `methods_v2_card.png`.

## What is on screen
- **Header**: the scenario (e.g. "Scenario: MR_P10 (most realistic, 10% cohorts), seed 1 - island run
  MOST_REALISTIC_AUDITED_LIT_P10"), the site (name, commune, Nurnet UID, tower count, type), and the theory reading.
  It also gives the methods the model uses, each with its source.
- **Footer**: the island year (MR_P10), site working day and season, blocks placed, and workers busy and idle.
- **Source panel** (bottom left): what each visible element comes from.
- **Inset** (top right): an overview of site, quarry and haul line.
- **Title card**: three lists, SOURCED / CONJECTURE / FOR SHOW. The same lists are repeated below.

Theory readings shown. The citations are those of the S1 hypotheses table:
- **MR_P10 site**: "MOST_REALISTIC = highest-rated option at each step, with help between communities (AIDI paper,
  S1)".
- **webster**: "Webster 1991 baseline (stage labour, Table 1); work party of 50 = model base. Not H1 household
  self-build (Webster 1991, 2015)". 50 builders is the model's base party, not H1's household of about six, so the
  run is not labelled H1.
- **coop_h3** (on-screen text ready; v2 video not rendered): "H3 village and neighbours cooperating heterarchically
  (Araque Gonzalez 2021; Schirru & Vanzetti 2023; Rothenberg 2024)".
- **ugas_h6** (on-screen text ready; v2 video not rendered): "H6 tribal-cantonal hierarchy with tribute (Ugas 2005),
  read as H5 (Lo Schiavo 2009; Perra 2009)".

## Methods shown in the build videos (model only)
For Nuraghe Attentu (gid 4362; TYPE "Nuraghe complesso"; MR_P10 per-site rules):
- **Quarrying**: bedrock split along joints, 11.1 ph/m³ (spec A6.3; Boswinkel 2021, Table 7.2). Crews with levers are
  drawn.
- **Hauling**: a sledge on dry ground, µ 0.38. The route is 325 m, under the 1 km rails threshold (spec A6.2;
  Boswinkel 2021: 124). The crew is one person per 100 kg, on ropes in front of the sledge.
- **Lifting**: internal stair, with the last metre of each course levered. This is the spec A6.6 stair rule for
  non-corridor types (Laner 1999). Blocks move along the wall from the stair head and are levered into place.
- **Dressing**: two people per block with stone mauls, in the yard.

For the Webster run, Webster gives the lift only as part of the walling total. Levers are drawn and labelled
"method unspecified".

## Methods vignettes (`methods_v2.mp4`) and their tags
| vignette | tag | why |
|---|---|---|
| Sledge dragged by a human crew on dry ground | MODEL | SCOPE rule 5; spec A6.2 (Boswinkel 2021: 124) |
| Ropes and wooden logs as rollers | DEMONSTRATED | NurTime volunteer trial, Gergei, autumn 2023 (L'Unione Sarda, 13 Nov 2023, p. 21, "Funi e tronchi per un menhir"); photo only, no measurements. Rollers are not in the model |
| Oxen pulling a sledge | HYPOTHESIS | Literature-family scenario S3e_oxen (Boswinkel 2021: 52, 110-112), rated 2: cattle traction probably uncommon before the Late Bronze Age. Not in MR_P10; NurTime has not documented it |
| Block levered up the face, course by course | MODEL + DEMONSTRATED | spec A6.6 lever rule for corridor nuraghi (Boswinkel 2021: 124); levering with wooden poles shown by NurTime at Is Perdas, Gergei, 2023 (videos on perdasnovas.it; no measurements) |
| Intramural stair, last metre levered (cut-away) | MODEL | spec A6.6 stair rule (Laner 1999); the rule used for Nuraghe Attentu |
| External earth ramp | HYPOTHESIS | Literature-family S4b_ramp (Boswinkel 2021: 122-123; Laner 1999), rated 1: a full-height ramp needs about as much material as the nuraghe (Laner 1999: 30). Not attributed to NurTime |
| Timber frame with a pulley | WHAT-IF | Not attested for Bronze Age Sardinia; never used by the model |

The build videos show only the MODEL methods. NurTime has published no measured experiments or rates, so nothing
from NurTime enters the model.

## SOURCED / CONJECTURE / FOR SHOW (the title-card lists)

**MR_P10 site (site_gid4362_v2, zoom_island_to_site)**
- SOURCED:
  - Site, tower count (3), type, building stone (limestone/marble): Nurnet's data.
  - Terrain: Copernicus DEM GLO-30, 30 m (ESA & Airbus 2022), at 1x vertical. It is a surface model, so it includes
    tree tops.
  - Builders (59), help received, tonnes and per-stage man-hours: island run MR_P10, seed 1.
  - Quarrying rate: Boswinkel 2021, Table 7.2. Sledge friction: Boswinkel 2021: 124. Lift rule: Laner 1999 (stair)
    and Boswinkel 2021: 124 (lever).
  - Block sizes: Webster 1991 (~450 kg). Haul length: the least-cost route on the DEM (cache/sites_haul.csv).
  - Neighbouring nuraghi: real positions (Nurnet's data), drawn growing by their MR_P10 start and finish days.
- CONJECTURE:
  - MR_P10 itself: the combination of the highest-rated options (AIDI paper). It is a model, not a record.
  - Help is turned into 4 extra workers; haul trips are scaled to the island run's haul hours.
  - Crew rules: 2 people per quarried or dressed block; the setting crew equals the sledge crew; one setting crew
    per 3 m of wall.
  - Tower plan: keep plus abutting lateral towers; chamber 5 m; rubble core.
  - The keep is built first, then the laterals. Building goes course by course, heaviest blocks lowest.
- FOR SHOW:
  - People: one figure per builder. **Clothing inspired by Nuragic bronze figurines (short belted tunic or kilt,
    some short cloaks and round caps, bare arms and legs, sandals, undyed tones); illustrative, not a reconstruction
    of builders' dress.** No weapons or horned helmets.
  - Tools: the shapes and sizes of sledges, ropes, levers, stone mauls and stair steps.
  - **Villages** (round stone huts with conical thatch, a low enclosure wall, hearth smoke, cereal plots, a pen):
    illustrative placement. There is no village layer in the data, so one village is drawn for the builders' own
    community and one beside each real neighbouring nuraghe.
  - Animals (sheep, goats, cattle, a dog) and people at daily tasks (grinding at a quern, carrying a water jar on
    the head, tending a hearth). There are no wheels anywhere.
  - Vegetation (macchia, scattered trees), ground and stone tints, a warm late-day sun, sky, the levelled platform.
  - Layout of the quarry pile and dressing yard. The sledge is drawn on a straight line; the route length is real.
  - Slow-motion moments (30 s of work per frame) and the eye-level walk (1.6 m) are chosen moments of the same run.
  - Island view: markers are enlarged for visibility. The zoom path and the pause year are chosen for the story.

**Webster (webster_v2)**
- SOURCED:
  - Stage labour: Webster 1991, Table 1.
  - 1,350 t and ~450 kg blocks: Webster 1991. Density 2,386 kg/m³: NUR 155.
  - Haul 200 m, 100 kg per person, sledge speeds: SCOPE rule 5.
  - Height 14 m: Webster 1991. Top 6.8 m: Contu 2002.
  - Site location and stone (basalt): Nurnet's data. Terrain: Copernicus DEM GLO-30.
- CONJECTURE:
  - The theory reading, the workforce of 50 and the crew rules.
  - Base 12 m, chamber 5 m.
  - The lift method is not given by Webster.
  - The site is a stand-in (Nuraghe Sas Casas, Borore, the area of Webster's case study). The run is not that
    monument's history.
- FOR SHOW: as above. In addition, the quarry position is made up: the site is on its own outcrop, so the model's
  200 m haul is drawn on an arbitrary bearing.

## Zoom design as built (`zoom_island_to_site.mp4`)
1. Island: the DEM is read decimated to 450 m cells (no full-resolution load), at 1x vertical with hillshade tint.
   All 7,167 nuraghi of Nurnet's data appear orange when MR_P10 starts them and dark when it finishes them
   (`seed_0001.sites.csv.gz`, start_day and finish_day; 90 days = 1 season = 1 year).
2. Pause at year 222: Nuraghe Attentu, 42% of the way through its build, is marked.
3. Log-distance camera zoom from about 390 km down to about 70 m. The island mesh has a hole where the local
   30 m terrain window (±2.5 km) sits.
4. Cut into the block-level re-run at the matching progress (working hour ~860 of 2,108), then orbit, eye-level walk,
   wall close-up, completion.
5. End card with sources and the three lists.

## Full references (as in the AIDI paper's refs.bib)
- Webster, G. S. 1991. Monuments, mobilization and Nuragic organization. *Antiquity* 65(249): 840-856. doi:10.1017/S0003598X0008056X
- Webster, G. S. 2015. *The Archaeology of Nuragic Sardinia*. Equinox.
- Boswinkel, Y. 2021. *Labouring with Large Stones: A Study into the Investment and Impact of Construction Projects on Mycenaean Communities in Late Bronze Age Greece*. Sidestone Press.
- Laner, F. 1999. *Accabadora. Tecnologia delle costruzioni nuragiche*. FrancoAngeli.
- Contu, E. 2002. *Il Nuraghe Santu Antine*. Carlo Delfino.
- Erasmus, C. J. 1965. Monument building: some field experiments. *Southwestern Journal of Anthropology*.
- Richards, J. and Whitby, M. 1997. The engineering of Stonehenge. *Proceedings of the British Academy* 92: 231-256.
- Ugas, G. 2005. *L'alba dei nuraghi*. Fabula.
- Araque González, R. 2021. Monuments of cooperating communities: Sardinian nuraghi and sanctuaries. In *Islands in Dialogue (ISLANDIA)*. Editoriale Artemide.
- Schirru, D. and Vanzetti, A. 2023. Climbing the Giara: a quantitative reassessment of movement and visibility in the Nuragic landscape of the Gesturi plateau (South-Central Sardinia, Italy). *PLOS ONE*.
- Rothenberg, M., Leppard, T. P., Weitzel, E. and Murphy, E. A. 2024. Settlement organization and distribution in Bronze Age Sardinia. *Journal of Field Archaeology*.
- Lo Schiavo, F., Perra, M., Usai, A., Campus, F., Leonelli, V. and Bernardini, P. 2009. Sardegna: le ragioni dei cambiamenti nella civiltà nuragica. *Scienze dell'Antichità*.
- Perra, M. 2009. Osservazioni sull'evoluzione sociale e politica in età nuragica. *Rivista di Scienze Preistoriche*.
- ESA and Airbus 2022. Copernicus DEM (GLO-30). doi:10.5270/esa-c5d3d65.
- Nurnet's data: Nurnet GeoPortal, https://geo.nurnet.net/ (sites, tower counts, types, recorded building stone).
- NurTime demonstrations (no measurements): L'Unione Sarda, 13 Nov 2023, p. 21, "Funi e tronchi per un menhir" (Gergei); Is Perdas, Gergei, 2023 (perdasnovas.it).

## v2 limits (honest)
- **Rendering quality.** Open3D's renderer is good for a readable scientific replay, not photoreal. It has no
  texture maps on these meshes, no grass or foliage detail, no atmospheric haze, and one sun with simple soft (VSM)
  shadows. "Make it look like we are there" at photoreal quality needs Blender (Cycles or EEVEE) or Godot 4 with PBR
  textures, foliage instancing and volumetric sky. The event log, terrain window and per-element source tags carry
  over unchanged.
- **Motion.** Motion is sampled per frame: in normal-speed phases one frame is about 1.4 working hours, so sledges
  jump. Only the slow-motion phases show continuous movement.
- **Geometry.** People and animals are box figures without skeletal animation; there is only a walking stride and a
  lean. The wall-top crew can be crowded, because crews of up to 24 come from the model's 100 kg-per-person rule.
- **Terrain.** Near the site the 30 m DEM is smoothed to 2 m by cubic interpolation, and a building platform is
  levelled. The DEM is a surface model, so vegetation height may be in it.
- **Not rendered.** The v2 videos for coop_h3, ugas_h6 and site_gid1961 were not rendered; the same command works
  for each.

## Data needed to run (not included in this repository)

- Island-model outputs for the zoom and site runs: `runs/.../seed_0001.sites.csv.gz` and `cache/sites_haul.csv`, expected in the parent directory of this folder (`ROOT`), as produced by the Sardinia-wide nuraghe construction model. Site data are Nurnet's data.
- Terrain: Copernicus DEM GLO-30 reprojected to EPSG:25832, and its slope raster. Set `NURAGHE_DEM` and `NURAGHE_SLOPE`, or place them in `ROOT/data/`.
- The standalone literature scenarios (Webster baseline, H3, H6) run without external data.

---

# v3: Blender (Cycles) pass, `blender/`

`blender/` re-renders every 3D shot of the v2 videos (the site part of the island-to-site zoom, the Nuraghe Attentu
build and the seven method vignettes) in Blender with Cycles: textured limestone blocks, terrain with dry grass,
shrubs and trees, procedural people and animals, a physical sky. The replay is unchanged: the same event logs and the
same v2 frame plans, cameras, captions, tags and overlays. Static FOR SHOW elements (curtain wall, courtyard, outer
wall, villages, fields, flocks) are added and labelled as such on the cards. There is also a single test still
(`build_scene.py`). Details, file list and commands: `blender/RENDER.md`; assets and licences: `blender/ASSETS.md`.

Run (from the repository root; needs Blender 5.2.5, the official Linux x64 build, and the prototype venv):

```bash
python3 -I blender/fetch_assets.py                                    # CC0 textures and plants (Poly Haven)
./o3d_env.sh .venv/bin/python -B blender/v3_pipeline.py export        # per-frame data -> blender/data/v3/
./o3d_env.sh .venv/bin/python -B blender/v3_pipeline.py export-village
BLENDER=/path/to/blender python3 -I blender/render_v3.py --step 2 --budget 3600   # Cycles frames; repeat to resume
./o3d_env.sh .venv/bin/python -B blender/v3_pipeline.py compose --frames blender/out/v3_frames --step 2
```

- Paths come from environment variables, not hard-coded: `BLENDER` (executable, default `blender` on PATH),
  `NURAGHE_DEM` / `NURAGHE_SLOPE` (terrain, as above), `NURAGHE_COMBINED_V2` (the v2 video whose opening is reused,
  default `videos/combined_v2.mp4`). Everything else is relative to `blender/`.
- Not included: downloaded assets (`blender/assets/`), exported frame data (`blender/data/`), rendered frames and
  videos (`blender/out/`).
- Cycles on CPU is slow at final quality (minutes per 1080p frame); use `--step 2` and few samples for drafts.
