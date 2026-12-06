# Training the building detector

> **Shortcut: fake bases from cut-outs.** Instead of labelling hundreds of real
> screenshots, cut each building out once and let `training/synth/synth.py` paste
> them into thousands of random labelled layouts:
>
> 1. In Village Edit Mode, clear the layout and screenshot the empty lawn (`empty.png`).
>    Without moving the camera, place one of each building (plus each mode/level that
>    looks different, and one wall), at least two empty tiles apart (tall buildings hide the one behind them), and screenshot again
>    (`placed.png`; use `placed2.png` etc. if they don't all fit).
> 2. `python training/synth/synth.py extract empty.png placed.png`
>    then open `training/synth/sprites/numbered.png` and fill in
>    `training/synth/sprites/names.txt` ("1 town_hall", "2 x_bow (air)", ..., "40 wall").
> 3. `python training/synth/synth.py preview`, then check `training/synth/preview.png`.
> 4. `python training/synth/synth.py generate --count 2000`, then `python training/train.py`.
>
> Fake bases don't look exactly like real ones, so also label **10–15 real screenshots**
> to measure the model on real bases. Once a model exists, let it pre-label them and
> only fix its mistakes:
>
> ```bash
> python training/prelabel.py guess shot1.png shot2.png     # -> training/real/*_numbered.jpg, *_part1-4.jpg, *_names.txt
> # fix names / write "skip" in each *_names.txt; for buildings with no box add "missing <name> near <N>"
python training/prelabel.py draw shot1                    # drag a box for each missing building, Enter = save, c = skip
python training/prelabel.py walls shot1 --refresh training/runs/detect/buildings_v5/weights/best.pt
#   click tiles to add/remove walls (drag paints a run), s = save, q = quit, r = reset
# then:
> python training/prelabel.py finish                        # -> training/dataset/{images,labels}/val/real_*
> ```
>
> **Walls** are cut separately from an edit-mode shot with walls only, plus an empty shot of the
> same scenery (check `training/synth/sprites/walls/tiles_<name>.jpg` afterwards):
>
> ```bash
> python training/synth/walls.py extract empty.png walls.png --like cyber_empty.webp
> # add --ghosts if the walls shot shows the blue building squares of an opened layout link,
> # and --ignore x1,y1,x2,y2 for tiles where a building stood in the empty shot only
> ```

The grid detection and wall-ghost reader work without a model. To recognise
buildings in ordinary screenshots and replays you need to train one. Most of
the work is collecting and labelling screenshots.

## 1. Collect images

- Record the first few seconds of replays (before troops deploy), or take
  screenshots of bases at full zoom-out, at your phone's normal resolution.
- Aim for variety: different town hall levels, sceneries and devices.
  **Include every scenery you want to support.** The buildings look the same
  everywhere, but the ground, lighting and decorations behind them change, and a
  model that has only seen the classic lawn will miss or misplace buildings on
  other sceneries. 20–30 labelled images per scenery is a reasonable start.
- Also drop one unlabelled screenshot per scenery into `tests/fixtures/` and add
  its corners to the grid tests, so grid detection is checked on each scenery.
- Dump frames from recordings:

  ```bash
  python -m basebot.cli frames path/to/replay.mp4 training/dataset/raw --every 1.0
  ```

- A first usable model needs about 200–400 images. More rare buildings, more images.

## 2. Label

1. `python training/export_classes.py` writes `training/classes.txt` (the label list).
2. Label in [Label Studio](https://labelstud.io), [CVAT](https://www.cvat.ai) or Roboflow. Draw one box
   per building, tight around the whole sprite **including its base on the ground**,
   because the bot snaps each box's bottom edge to the grid.
3. Use the class names from `classes.txt` exactly (e.g. `x_bow`, `inferno_tower`).
   Skip walls: the edit-mode reader handles those, and labelling 300 walls per image isn't worth it.
4. **Levels (optional):** to get levels, label as `x_bow@13` etc. and add those names to
   `dataset.yaml`. Start without levels; type-only detection is far easier to train.
5. Export in **YOLO** format into:

   ```
   training/dataset/images/train/*.jpg   training/dataset/labels/train/*.txt
   training/dataset/images/val/*.jpg     training/dataset/labels/val/*.txt
   ```

   Put about 15% of the images in `val`.

## 3. Train

```bash
pip install ultralytics
python training/train.py --epochs 100
```

Use a machine with a GPU if you can. On CPU this takes hours. On Windows with an
NVIDIA card, install the CUDA build of PyTorch (the default pip build is CPU-only):

```bash
pip install --force-reinstall --no-deps torch torchvision --index-url https://download.pytorch.org/whl/cu130
python -c "import torch; print(torch.cuda.is_available())"   # must print True
```

Ultralytics then uses the GPU automatically. Then set
`DETECTOR_MODEL=training/runs/detect/buildings/weights/best.pt` in `.env`.

## 4. Check

```bash
python -m basebot.cli scan some_screenshot.png --model training/runs/detect/buildings/weights/best.pt
```

Open `out/<name>_overlay.png` to check that every orange footprint sits on its building.

When the game updates building art, add new screenshots and fine-tune from your
last `best.pt` (`--model path/to/best.pt`).

---

# Corner model (finding the grid on any scenery)

The rule-based grid detector only works on the classic lawn, mainly in edit mode.
Other sceneries have no tile lines, use their own ground patterns, and often
carry that pattern past the base. A small **pose model** learns to find the four
corners of the 44×44 grid on whatever sceneries it has been shown.

**Which corners:** the edge of the **44×44 buildable grid**, i.e. the outermost tiles a
building can stand on. Many sceneries draw a border about **3 tiles further out**
(the green glow on Doomed, the yellow line on Justice, the ring on ClashaMania).
That's the outer map edge, not the corner to label.
`tests/fixtures/sceneries/corners.json` has 13 correct examples.

## 1. Label one screenshot per base by hand

Pick the clearest, most zoomed-in screenshot of a base, open it in any image
viewer that shows pixel coordinates, and write the four corners to a JSON file
named after the base (one file per base):

```json
{ "doomed.webp": {"top": [1003.5, 117], "right": [1738.5, 669], "bottom": [1003.5, 1221], "left": [268.5, 669]} }
```

Tip: the corners always form an isometric rhombus (height ≈ 0.751 × width), so
if you know the centre and the width, the rest follows.

## 2. Copy those corners to every other screenshot of the same base

Screenshots of one base in other sceneries, zoom levels or replays don't need
manual labels. The tool matches the base between images:

```bash
python training/transfer_corners.py labels/mybase.json shots/mybase_doomed.png shots/mybase_*.png
```

Check the overlays in `out/transfer/` before training. The red rhombus must hug the base in every image.

## 3. Export, train, evaluate

```bash
python training/corners/export_dataset.py labels/*.json --images-from shots/
python training/corners/train.py --epochs 150
python training/corners/evaluate.py labels/otherbase.json --images shots/ --corners training/corners/runs/corners/weights/best.pt
```

Then set `CORNER_MODEL=training/corners/runs/corners/weights/best.pt` in `.env`.
`evaluate.py` reports each image's worst corner error in tiles: under 0.5 means
buildings land on the right tile.

**How much data:** screenshots from a single base teach the model that base, not
villages in general. Aim for **at least 10–15 different bases**, each in several
sceneries and at several zoom levels (the scenery preview screen, the normal
village view and replay frames). Export puts every screenshot of a base in the
same split, so validation measures bases the model hasn't seen.
