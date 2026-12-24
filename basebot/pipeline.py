"""Screenshot/replay -> grid -> detections -> layout."""

from __future__ import annotations

import io
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .detect import Detector, GhostWallDetector, YoloDetector
from .catalogue import GRID_SIZE
from .fitgrid import PLACE_MIN_BUILDINGS, grid_from_boxes

# A close-up's grid is fitted to its own confident detections: at least this many.
CLOSEUP_MIN_POINTS = 12
from .frames import LOOK_S, is_video, load_frame, replay_frames
from .grid import GridNotFound, VillageGrid, detect_grid
from .catalogue import WALL_MAX
from .layout import Layout
from .multiscan import align, merge, shifted
from .placement import Candidate, place


# The edit-mode outline reader is for layouts whose walls aren't built (opened from a layout
# link). If the model already sees this many real walls, the reader is skipped.
GHOST_MAX_MODEL_WALLS = 30


@dataclass
class ScanResult:
    frame: np.ndarray
    grid: VillageGrid
    layout: Layout
    notes: list[str] = field(default_factory=list)

    def overlay_png(self) -> bytes:
        """The source frame with the detected grid and buildings drawn on it."""
        out = self.grid.draw(self.frame, every=4)
        for b in self.layout.buildings:
            s = b.size
            corners = self.grid.to_px([(b.x, b.y), (b.x + s, b.y), (b.x + s, b.y + s), (b.x, b.y + s)]).astype(np.int32)
            colour = (255, 255, 0) if b.type == "wall" else (0, 165, 255)
            cv2.polylines(out, [corners], True, colour, 2, cv2.LINE_AA)
        ok, buf = cv2.imencode(".png", out)
        return buf.tobytes() if ok else b""


def centring_shift(candidates: list[Candidate], sure_conf: float) -> tuple[int, int]:
    """Whole tiles to move ``candidates`` by so the confident ones sit centred in the 44x44
    grid: the room left on each side split evenly, as the grid fit does for one screenshot
    (basebot/fitgrid.py: by the buildings alone when there are enough of them, since stray false
    detections outside the base are nearly always walls; the odd outlier ignored)."""
    sure = [c for c in candidates if c.confidence is None or c.confidence >= sure_conf]
    buildings = [c for c in sure if c.type != "wall"]
    use = buildings if len(buildings) >= PLACE_MIN_BUILDINGS else sure
    if not use:
        return 0, 0
    sizes = np.array([c.size for c in use], dtype=float)
    out = []
    for axis in ("fx", "fy"):
        v = np.array([getattr(c, axis) for c in use]) + sizes  # far corners, as fitgrid._place
        keep = np.ones(len(v), bool)
        if len(v) > 40:
            lo_v, hi_v = np.percentile(v, [1, 99])
            keep = (v >= lo_v) & (v <= hi_v)
        lo = np.max(v[keep]) - GRID_SIZE  # where the grid's top corner may go, on this axis
        hi = np.min(v[keep] - sizes[keep])
        out.append(-int(round((lo + hi) / 2)))
    return out[0], out[1]


def moved_grid(grid: VillageGrid, ox: float, oy: float) -> VillageGrid:
    """The grid on which tile (x, y) is ``grid``'s tile (x - ox, y - oy): for candidates moved
    by (ox, oy) tiles, so the overlay still draws them where they were seen."""
    p = grid.to_px([(-ox, -oy), (GRID_SIZE - ox, -oy), (GRID_SIZE - ox, GRID_SIZE - oy), (-ox, GRID_SIZE - oy)])
    return VillageGrid(*(tuple(map(float, q)) for q in p))


class Scanner:
    def __init__(self, detectors: list[Detector], corner_model=None):
        self.detectors = detectors
        self.corner_model = corner_model  # basebot.corners.CornerModel, optional

    def find_grid(self, frame: np.ndarray, boxes=None) -> VillageGrid:
        """Find the 44x44 grid, best method first:

        1. fit the tile lattice to the detected buildings and walls (any scenery, needs
           a normal zoom), using the classic-lawn detector, if it works, to place the grid;
        2. the classic-lawn detector alone (classic lawn / edit mode);
        3. the trained corner model (rougher, but also works zoomed far out).
        """
        return self._find_grid(frame, boxes)[0]

    def _find_grid(self, frame: np.ndarray, boxes=None) -> tuple[VillageGrid, str]:
        """``find_grid``, and what put the grid where it is on the base: "lawn" (the lawn's
        edge or corners were seen), "corners" (the corner model) or "detections" (centred in the
        room the detections leave: right for a whole base, a guess when part of it is cut off)."""
        try:
            lawn = detect_grid(frame)
        except GridNotFound as e:
            lawn, lawn_error = None, e
        if boxes:
            info: dict = {}
            try:
                grid = grid_from_boxes([(k.partition("@")[0], b, c) for k, b, c in boxes], hint=lawn, info=info)
                return grid, "lawn" if info.get("hint_used") else "detections"
            except GridNotFound:
                pass
        if lawn is not None:
            return lawn, "lawn"
        if self.corner_model is not None:
            try:
                return self.corner_model.predict(frame), "corners"
            except GridNotFound:
                pass
        raise lawn_error

    @classmethod
    def default(cls, model_path: str | Path | None = None, corner_model_path: str | Path | None = None) -> "Scanner":
        corner_model = None
        if corner_model_path:
            from .corners import CornerModel

            corner_model = CornerModel(corner_model_path)
        detectors: list[Detector] = [GhostWallDetector()]
        if model_path:
            detectors.insert(0, YoloDetector(model_path))
        return cls(detectors, corner_model)

    def scan(self, path: str | Path, title: str = "") -> ScanResult:
        if not is_video(path):
            return self.scan_frame(load_frame(path), title)
        with closing(replay_frames(path)) as frames:
            for frame in frames:  # it may start before the replay does: look further in
                try:
                    return self.scan_frame(frame, title)
                except GridNotFound:
                    continue
        raise GridNotFound(f"The whole base never came into view in the first {LOOK_S:.0f} seconds of the recording. "
                           "Start recording once the replay is open, zoomed all the way out.")

    def scan_paths(self, paths: list[str | Path], title: str = "") -> ScanResult:
        """Several screenshots (or recordings) of one base, read together (see ``scan_frames``)."""
        return self.scan_frames([self._village_frame(p) for p in paths], title)

    def _village_frame(self, path: str | Path) -> np.ndarray:
        """A screenshot, or the first good frame of a recording with the village in view (its
        very first good frame if there's none)."""
        if not is_video(path):
            return load_frame(path)
        first = None
        with closing(replay_frames(path)) as frames:
            for frame in frames:
                first = frame if first is None else first
                try:
                    self.read(frame)
                    return frame
                except GridNotFound:
                    continue
        return first

    @property
    def _yolo(self) -> YoloDetector | None:
        return next((d for d in self.detectors if isinstance(d, YoloDetector)), None)

    @property
    def sure_conf(self) -> float:
        return self._yolo.conf if self._yolo else 0.0

    def read(self, frame: np.ndarray, closeup: bool = False) -> tuple[VillageGrid, list[Candidate]]:
        """One screenshot's grid and everything seen on it, before placing (``read_placed``
        also says what placed the grid)."""
        grid, candidates, _ = self.read_placed(frame, closeup)
        return grid, candidates

    def read_placed(self, frame: np.ndarray, closeup: bool = False) -> tuple[VillageGrid, list[Candidate], str]:
        """``read``, and what placed the grid on the base (see ``_find_grid``; "closeup" for a
        close-up). ``closeup``: part of the base, zoomed in, read alongside a full screenshot.
        Its grid only needs the right tile size and phase: which part of the base it shows is
        found when lining it up, so it's fitted to its own detections alone (no lawn edge or
        corners in view to place it by)."""
        yolo = self._yolo
        boxes = yolo.boxes(frame, yolo.fill_conf) if yolo else None
        sure = [(k, b, c) for k, b, c in boxes or [] if c >= yolo.conf]
        if closeup:
            sel = [(k.partition("@")[0], b, c) for k, b, c in sure]
            grid, placed_by = grid_from_boxes(sel, min_points=CLOSEUP_MIN_POINTS, both_guesses=True), "closeup"
        else:
            grid, placed_by = self._find_grid(frame, sure)
        candidates: list[Candidate] = []
        # Real walls in the picture: the model reads them, and the edit-mode outline reader would
        # only add false walls on sceneries with cyan/teal floor tiles (Blossom, Cyber).
        model_walls = sum(1 for k, _, c in boxes or [] if k.partition("@")[0] == "wall" and c >= 0.4)
        for det in self.detectors:
            if det is yolo:
                candidates += det.candidates(frame, grid, boxes)
            elif isinstance(det, GhostWallDetector) and model_walls >= GHOST_MAX_MODEL_WALLS:
                continue
            else:
                candidates += [Candidate.from_building(b) for b in det.detect(frame, grid)]
        return grid, candidates, placed_by

    def scan_frame(self, frame: np.ndarray, title: str = "") -> ScanResult:
        grid, candidates = self.read(frame)
        return self._finish(frame, grid, candidates, title)

    def scan_frames(self, frames: list[np.ndarray], title: str = "") -> ScanResult:
        """Several screenshots of one base: each is read on its own, lined up on the reference
        (the one with the most confident detections, normally the zoomed-out one) and merged
        (basebot/multiscan.py), so close-ups can add what the overview misses. A screenshot
        whose grid can't be found, or that can't be lined up, is left out (with a note)."""
        if len(frames) == 1:
            return self.scan_frame(frames[0], title)
        reads, closeups, notes, first_error = [], [], [], None
        for i, frame in enumerate(frames, 1):
            try:
                reads.append((i, frame, *self.read_placed(frame)))
                continue
            except GridNotFound as e:
                first_error = first_error or e
            try:  # a close-up: no lawn edge in view; its own detections give the tile lattice
                closeups.append((i, frame, *self.read_placed(frame, closeup=True)))
            except GridNotFound as e:
                notes.append(f"Screenshot {i} left out: couldn't find the village grid in it ({e}).")
        if not reads:  # only close-ups (or nothing readable): nothing places them on the 44x44 grid
            raise first_error
        sure_conf = self.sure_conf
        # The reference: the full screenshot that saw the most, normally the zoomed-out one.
        ref = max(reads, key=lambda r: len([c for c in r[3] if c.confidence is None or c.confidence >= sure_conf]))
        shots = [ref[3]]
        used = [ref[0]]
        placed_by_lawn = []  # (whole-tile shift onto the reference) of others whose grid the lawn placed
        for i, _, _, cands, how in sorted(reads + closeups, key=lambda r: r[0]):
            if i == ref[0]:
                continue
            a = align(ref[3], cands, sure_conf)
            if a is None:
                notes.append(f"Screenshot {i} left out: couldn't match it to screenshot {ref[0]} "
                             "(is it the same base, with enough buildings in view?).")
                continue
            shots.append(shifted(cands, a.sx, a.sy))
            used.append(i)
            if how in ("lawn", "corners"):
                placed_by_lawn.append((a.dx, a.dy))
        # Where the whole thing sits on the 44x44 grid. The reference's grid was placed from its
        # own screenshot: by the lawn's edge or corners (kept, as for one screenshot), or by
        # centring its detections in the room they leave, which goes wrong when part of the base
        # is cut off (a top half and a bottom half). Then another screenshot that saw the lawn
        # places it, or else everything the screenshots saw together is centred the same way.
        # Decided before merging: the merge drops whatever falls off the reference's grid, which
        # would cut the far edge off the part the reference didn't see.
        ox = oy = 0
        if ref[4] not in ("lawn", "corners"):
            if placed_by_lawn:
                ox, oy = -placed_by_lawn[0][0], -placed_by_lawn[0][1]
            elif len(used) > 1:
                ox, oy = centring_shift([c for s in shots for c in s], sure_conf)
        grid = ref[2]
        if ox or oy:
            shots = [shifted(s, ox, oy) for s in shots]
            grid = moved_grid(grid, ox, oy)
        candidates, added = merge(shots)
        result = self._finish(ref[1], grid, candidates, title)
        if len(used) > 1:
            on_top = {(b.type, b.x, b.y) for b in self._finish(ref[1], grid, shots[0], title).layout.buildings}
            gained = sum((b.type, b.x, b.y) not in on_top for b in result.layout.buildings)
            notes.insert(0, f"Read {len(used)} screenshots together (lined up on screenshot {ref[0]}): "
                            f"the others added {gained} {'thing' if gained == 1 else 'things'} "
                            f"screenshot {ref[0]} missed.")
        result.notes = notes + result.notes
        return result

    def _finish(self, frame: np.ndarray, grid: VillageGrid, candidates: list[Candidate], title: str) -> ScanResult:
        yolo = self._yolo
        placed = place(candidates, sure_conf=self.sure_conf)
        buildings = placed.buildings
        layout = Layout(buildings=buildings, title=title)
        notes = []
        if not buildings:
            notes.append("No buildings detected. Without a trained model only edit-mode wall outlines can be read.")
        if placed.filled:
            notes.append(f"{placed.filled} buildings placed from low-confidence detections.")
        if placed.nudged:
            notes.append(f"{placed.nudged} buildings moved one tile to avoid overlapping.")
        if placed.dropped_overlap:
            notes.append(f"{placed.dropped_overlap} detections dropped: another building was where they were seen.")
        if placed.walls_removed:
            notes.append(f"{placed.walls_removed} walls removed to make room for buildings.")
        if placed.walls_filled:
            notes.append(f"{placed.walls_filled} walls added from low-confidence detections to close gaps in wall lines.")
        missing = {k: n for k, n in placed.missing.items() if k != "wall"}
        if yolo and missing:
            listed = ", ".join(f"{n}× {k}" for k, n in sorted(missing.items()))
            notes.append(f"Not found (vs a maxed TH19): {listed}.")
        if placed.missing.get("wall"):
            notes.append(f"{placed.missing['wall']} of {WALL_MAX} walls not found.")
        return ScanResult(frame=frame, grid=grid, layout=layout, notes=notes)
