"""Field geometry: GPS boundary polygon -> area, grid decomposition, waypoints.

Area is computed with the shoelace formula over an equirectangular
projection centred on the field. At field scale (sub-kilometre) the
projection distortion is well under 0.1% -- far below GPS boundary error,
so this is the same approach commercial agri-survey tools use.

Note on land records: measuring area needs no document at all -- it's
pure geometry once you have the GPS boundary (which a drone survey, or
tracing on a georeferenced satellite image, gives you). A 7/12 extract
is the *legal record* of area/ownership you'd cross-check against, not a
measurement input. Output includes acre-guntha, the units a Maharashtra
7/12 uses, to make that comparison direct.
"""
import math
from typing import List, Tuple, Dict

GpsPoint = Tuple[float, float]  # (lat, lon)
XY = Tuple[float, float]        # metres in the field-local frame

M_PER_DEG_LAT = 111_320.0
M2_PER_ACRE = 4046.8564224
M2_PER_HECTARE = 10_000.0
GUNTHA_PER_ACRE = 40


class Field:
    def __init__(self, name: str, boundary_gps: List[GpsPoint]):
        if len(boundary_gps) < 3:
            raise ValueError("field boundary needs at least 3 GPS points")
        self.name = name
        self.boundary_gps = boundary_gps
        self._lat0 = min(p[0] for p in boundary_gps)
        self._lon0 = min(p[1] for p in boundary_gps)
        mean_lat = sum(p[0] for p in boundary_gps) / len(boundary_gps)
        self._m_per_deg_lon = M_PER_DEG_LAT * math.cos(math.radians(mean_lat))
        self.boundary_xy: List[XY] = [self._to_xy(p) for p in boundary_gps]

    def _to_xy(self, p: GpsPoint) -> XY:
        return (
            (p[1] - self._lon0) * self._m_per_deg_lon,
            (p[0] - self._lat0) * M_PER_DEG_LAT,
        )

    def to_gps(self, xy: XY) -> GpsPoint:
        return (
            xy[1] / M_PER_DEG_LAT + self._lat0,
            xy[0] / self._m_per_deg_lon + self._lon0,
        )

    def area_m2(self) -> float:
        pts = self.boundary_xy
        acc = 0.0
        for i in range(len(pts)):
            x1, y1 = pts[i]
            x2, y2 = pts[(i + 1) % len(pts)]
            acc += x1 * y2 - x2 * y1
        return abs(acc) / 2.0

    def area_report(self) -> Dict[str, object]:
        m2 = self.area_m2()
        acres = m2 / M2_PER_ACRE
        guntha = round((acres - int(acres)) * GUNTHA_PER_ACRE)
        whole_acres = int(acres)
        if guntha == GUNTHA_PER_ACRE:  # rounding carried over
            whole_acres, guntha = whole_acres + 1, 0
        return {
            "m2": round(m2, 1),
            "hectares": round(m2 / M2_PER_HECTARE, 3),
            "acres": round(acres, 3),
            "acre_guntha": f"{whole_acres} acre {guntha} guntha",
        }

    def contains(self, xy: XY) -> bool:
        """Ray-casting point-in-polygon test in the local frame."""
        x, y = xy
        pts = self.boundary_xy
        inside = False
        j = len(pts) - 1
        for i in range(len(pts)):
            xi, yi = pts[i]
            xj, yj = pts[j]
            if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
                inside = not inside
            j = i
        return inside

    def grid(self, cell_m: float = 20.0) -> List[Dict]:
        """Decompose the field into square cells whose centres lie inside it."""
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
                        "center_gps": self.to_gps(centre),
                        "cell_m": cell_m,
                    })
                x += cell_m
                col += 1
            y += cell_m
            row += 1
        return cells
