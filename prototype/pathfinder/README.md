# Path finder: source A → reservoir B → powerhouse C, anywhere in Nepal

> Code written by Claude (AI) as a research assistant. Run it, read it, change it and be able to explain every step. Declare AI assistance as your college requires.

## What it does

1. **You choose where.** Pick any palikas (several are treated as one area, so canals may cross palika borders), whole districts, a province, a lon/lat box, or your own source points. A source point can be a waterfall you found in the rainy season, optionally with its measured flow.
2. **It reads the ground.** It downloads the 30 m Copernicus elevation tiles for that area (only once), fills false pits and traces the streams.
3. **A, the sources.** Automatic sources are stream points with a 5 to 60 km² catchment, at least 600 m apart. Your own points are moved to the stream cell within 90 m.
4. **A → B, the canal.** From each source, `gravity_route()` searches every canal path that falls exactly 1 m per 150 m and follows the contour, up to the maximum length.
5. **B → C, the drop.** Every point the canal reaches is tried as the reservoir B. The powerhouse C is the lowest river point within 500 m. B qualifies only if B is at least 100 m above C.
6. **It picks the best B by your objective.**
   - `power-per-cost` (default): most kW per metre of canal plus penstock.
   - `max-power`: most kW.
   - `reach`: the farthest B that still keeps the 100 m drop, to take water as far as possible.
7. **It reports each scheme.** It gives flow, canal length, head, penstock length, kW, the land the canal can serve by gravity (ha), and which palika A, B and C lie in.

## Run it (from the `prototype/` folder, with the `mhp` environment active)

```bash
python pathfinder/find_paths.py --list GORKHA                         # palika names
python pathfinder/find_paths.py --palika Siranchok Ajirkot            # two palikas together
python pathfinder/find_paths.py --district GORKHA LAMJUNG             # whole districts
python pathfinder/find_paths.py --source 28.1037,84.6930,120          # your source: lat,lon,flow l/s
python pathfinder/find_paths.py --palika Ajirkot --objective reach --max-canal 6000
python pathfinder/find_paths.py --palika Ajirkot --min-head 150 --slope 0.005
python pathfinder/find_paths.py --all-nepal                           # all 77 districts, one by one
python pathfinder/find_paths.py --help                                # every setting and its default
```

Results go to `outputs/pathfinder/<run name>/`:

- `schemes.csv`
- `map.png`
- `profiles.png`, the side view of the top four schemes
- `settings.json`, the exact numbers used in the run
- GeoPackages for QGIS: `A_source`, `B_reservoir`, `C_powerhouse`, `canal`, `penstock`, `area`

## Settings you fix before the run (all on the command line)

| Setting | Default | Meaning |
|---|---|---|
| `--min-head` | 100 m | Minimum drop from B to C (your proposal) |
| `--slope` | 1/150 | Canal gradient from A to B |
| `--max-canal` | 4,000 m | Maximum reach of the canal |
| `--powerhouse-radius` | 500 m | How far from B the powerhouse may sit |
| `--q-spec`, `--design-share` | 5 l/s per km², 0.85 | Placeholder flow. Your own source can give its real flow instead |
| `--max-cut`, `--max-fill` | 4 m, 2 m | Cutting and embankment allowed along the canal |
| `--penstock-cost` | 3 | A metre of penstock costs this many metres of canal |
| `--command-dist`, `--command-drop`, `--command-slope` | 500 m, 150 m, 35° | Land a canal can serve by gravity |
| `--intakes-per-unit` or `--n-sources` | 30 per palika | How many automatic sources to try |

## Tested here, 29 Oct 2026

| Run | Result | Time |
|---|---|---|
| Siranchok and Ajirkot together, defaults | 45 of 60 sources have a layout with a drop of at least 100 m, 3,014 kW in total. Best: 386 kW, canal 855 m, head 343 m. One scheme starts in Ajirkot and has its powerhouse in Sulikot | 65 s |
| Two hand-picked sources, `reach` objective | One works: canal 4,000 m (the full reach), drop 158 m, 93 kW from your 120 l/s, 135 ha servable land. The source is in Sulikot and the powerhouse in Siranchok | 5 s |

## Limits to state honestly

- **Flow is a placeholder** unless you give the flow for your own source.
- **The 30 m DEM limits precision.** The ground under a canal wobbles about 4 m against a 0.2 m drop per cell, so outputs are survey corridors, not final alignments.
- **Window size.** One window is limited to about 30 million cells (roughly 27,000 km²). Larger areas, and all of Nepal, run district by district, with a 3 km buffer so canals can cross borders. All 77 districts would take several hours on a laptop.
- **"Reach" maximises canal length.** It does not yet optimise for the farmland at the far end; the land it can serve is reported in `command_ha`.
