"""Image-based fields: trace a plot boundary on satellite/drone imagery,
calibrate scale from the plot's recorded area, and derive per-cell crop
health from the image's own pixels.

Scale calibration: these images carry no georeference, so metres-per-pixel
is recovered from the KNOWN plot area (e.g. the area stated on the
farmer's 7/12 land record): mpp = sqrt(area_m2 / polygon_pixel_area).
A useful property follows: tracing imprecision never changes the reported
area -- it is pinned to the record -- it only affects shape fidelity.
With a georeferenced export (or a drone survey) the measurement becomes
independent of the record instead.

Health: per-cell Excess Green index (ExG = 2G - R - B) computed from the
actual image pixels and robust-normalised (5th-95th percentile) against
THIS PLOT's own pixels, so zoning is relative to the field itself rather
than to whatever surrounds it. RGB greenness is a visible-band proxy for
crop vigour -- the honest stand-in when multispectral NDVI isn't
available; the downstream planner interface is identical either way.

Caveat worth stating out loud: relative zoning always produces a spread,
so a genuinely uniform field would still be split into "zones". Each
field therefore reports `exg_spread` and `is_uniform` -- if the plot's own
greenness barely varies, the zones are noise and a flat rate is correct.
"""
import os
from typing import List, Tuple, Dict

import numpy as np
from PIL import Image

M2_PER_ACRE = 4046.8564224
M2_PER_HECTARE = 10_000.0
GUNTHA_PER_ACRE = 40

XY = Tuple[float, float]


def shoelace_area(pts: List[XY]) -> float:
    acc = 0.0
    for i in range(len(pts)):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % len(pts)]
        acc += x1 * y2 - x2 * y1
    return abs(acc) / 2.0


def point_in_polygon(xy: XY, pts: List[XY]) -> bool:
    x, y = xy
    inside = False
    j = len(pts) - 1
    for i in range(len(pts)):
        xi, yi = pts[i]
        xj, yj = pts[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            inside = not inside
        j = i
    return inside


class ImageField:
    """A farm plot defined by a traced boundary on an image + its recorded area."""

    def __init__(self, name: str, image_path: str,
                 boundary_frac: List[XY], known_area_m2: float):
        self.name = name
        self.image_path = image_path
        img = Image.open(image_path).convert("RGB")
        self.pixels = np.asarray(img, dtype=np.float32)
        self.img_h, self.img_w = self.pixels.shape[:2]

        self._boundary_px = [(fx * self.img_w, fy * self.img_h) for fx, fy in boundary_frac]
        px_area = shoelace_area(self._boundary_px)
        self.m_per_px = (known_area_m2 / px_area) ** 0.5
        self.known_area_m2 = known_area_m2

        # Metre-space polygon with y flipped so north reads upward.
        self.boundary_xy = [
            (x * self.m_per_px, (self.img_h - y) * self.m_per_px)
            for x, y in self._boundary_px
        ]

        # Normalise ExG against THIS PLOT's own pixels, not the whole image.
        # Zoning is a relative question -- which parts of this field need more
        # input than others -- so the surrounding landscape (denser forest, a
        # river, a road) must not set the baseline. Normalising against the
        # full frame is what made a plot ringed by heavy vegetation read as
        # uniformly stressed.
        exg_full = 2 * self.pixels[:, :, 1] - self.pixels[:, :, 0] - self.pixels[:, :, 2]
        mask = self._polygon_mask()
        exg_in_field = exg_full[mask]
        self._exg_lo, self._exg_hi = np.percentile(exg_in_field, [5, 95])
        # Spread of the plot's own greenness, in raw ExG units. A genuinely
        # uniform field has a small spread; relative zoning would then be
        # manufacturing variation out of noise, so callers can check this.
        self.exg_spread = float(self._exg_hi - self._exg_lo)
        self.is_uniform = self.exg_spread < 8.0

    def _polygon_mask(self) -> np.ndarray:
        """Boolean mask of image pixels inside the traced boundary."""
        ys, xs = np.mgrid[0:self.img_h, 0:self.img_w]
        px = xs + 0.5
        py = ys + 0.5
        inside = np.zeros((self.img_h, self.img_w), dtype=bool)
        pts = self._boundary_px
        j = len(pts) - 1
        for i in range(len(pts)):
            xi, yi = pts[i]
            xj, yj = pts[j]
            straddles = (yi > py) != (yj > py)
            with np.errstate(divide="ignore", invalid="ignore"):
                x_cross = (xj - xi) * (py - yi) / (yj - yi) + xi
            inside ^= straddles & (px < x_cross)
            j = i
        return inside

    # --- same duck-typed interface as spraying.field.Field ---

    def area_m2(self) -> float:
        return shoelace_area(self.boundary_xy)

    def area_report(self) -> Dict[str, object]:
        m2 = self.area_m2()
        acres = m2 / M2_PER_ACRE
        guntha = round((acres - int(acres)) * GUNTHA_PER_ACRE)
        whole = int(acres)
        if guntha == GUNTHA_PER_ACRE:
            whole, guntha = whole + 1, 0
        return {
            "m2": round(m2, 1),
            "hectares": round(m2 / M2_PER_HECTARE, 3),
            "acres": round(acres, 3),
            "acre_guntha": f"{whole} acre {guntha} guntha",
        }

    def contains(self, xy: XY) -> bool:
        return point_in_polygon(xy, self.boundary_xy)

    def grid(self, cell_m: float = 10.0) -> List[Dict]:
        xs = [p[0] for p in self.boundary_xy]
        ys = [p[1] for p in self.boundary_xy]
        cells = []
        row = 0
        y = min(ys)
        while y < max(ys):
            col = 0
            x = min(xs)
            while x < max(xs):
                centre = (x + cell_m / 2, y + cell_m / 2)
                if self.contains(centre):
                    cells.append({
                        "row": row,
                        "col": col,
                        "center_xy": centre,
                        "center_gps": None,  # no georeference on these images
                        "cell_m": cell_m,
                    })
                x += cell_m
                col += 1
            y += cell_m
            row += 1
        return cells

    # --- real-pixel health sampling ---

    def sample_health(self, cells: List[Dict]) -> None:
        """Attach `health` in [0.05, 0.95] per cell from the image's own pixels."""
        span = self._exg_hi - self._exg_lo or 1.0
        for cell in cells:
            x_m, y_m = cell["center_xy"]
            px = x_m / self.m_per_px
            py = self.img_h - (y_m / self.m_per_px)
            half = cell["cell_m"] / self.m_per_px / 2
            x0 = max(0, int(px - half))
            x1 = min(self.img_w, int(px + half) + 1)
            y0 = max(0, int(py - half))
            y1 = min(self.img_h, int(py + half) + 1)
            patch = self.pixels[y0:y1, x0:x1]
            exg = float(np.mean(2 * patch[:, :, 1] - patch[:, :, 0] - patch[:, :, 2]))
            health = (exg - self._exg_lo) / span
            cell["health"] = float(min(0.95, max(0.05, health)))


_DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data")


def load_farmer_fields() -> List[ImageField]:
    """The two real farmer plots (3 recorded acres each) traced on imagery."""
    return [
        ImageField(
            "farmer-1-kolhapur-bhuvan",
            os.path.join(_DATA_DIR, "farm1_bhuvan.png"),
            # Traced to follow the plot boundary already measured in Bhuvan,
            # including the notch that excludes the farmstead building.
            [
                (0.494, 0.442), (0.573, 0.447), (0.572, 0.702),
                (0.541, 0.702), (0.541, 0.594), (0.492, 0.632),
            ],
            3 * M2_PER_ACRE,
        ),
        ImageField(
            "farmer-2-riverside-sugarcane",
            os.path.join(_DATA_DIR, "farm2_satellite.png"),
            [
                (0.185, 0.366), (0.642, 0.235), (0.692, 0.563), (0.233, 0.716),
            ],
            3 * M2_PER_ACRE,
        ),
    ]
