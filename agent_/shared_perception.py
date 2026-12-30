"""Training-free, CPU-only perception shared by actor and coach.

One instance represents one screenshot. Decode lazily once; cache identical
views. Policies are immutable and can be replaced at decision boundaries.
No inference, model weights, network requests, or autonomous game semantics.
"""
from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from threading import RLock
from time import perf_counter_ns
from typing import Literal

from .perception import ImageView

Box = tuple[int, int, int, int]


@dataclass(frozen=True, slots=True)
class PerceptionPolicy:
    long_edge: int = 640
    adaptive_edges: tuple[int, ...] = ()
    color: Literal["rgb", "gray", "palette16", "binary"] = "rgb"
    quality: int = 85
    roi_count: int = 0
    roi_edge: int = 256
    static_rois: tuple[Box, ...] = ()
    symbols: bool = False
    overview: bool = True

    def __post_init__(self):
        if not 1 <= self.long_edge <= 4096 or not 1 <= self.roi_edge <= 4096:
            raise ValueError("Invalid image size budget")
        if not 1 <= self.quality <= 95 or not 0 <= self.roi_count <= 4:
            raise ValueError("Invalid quality or ROI count")
        if self.color not in {"rgb", "gray", "palette16", "binary"}:
            raise ValueError("Unknown color mode")
        if (len(self.adaptive_edges) > 4
                or tuple(sorted(set(self.adaptive_edges))) != self.adaptive_edges
                or any(not 1 <= n <= self.long_edge for n in self.adaptive_edges)):
            raise ValueError("Adaptive edges must be unique, ascending and within budget")
        if len(self.static_rois) > 4 or self.roi_count + len(self.static_rois) > 4:
            raise ValueError("At most four ROIs")
        if not (self.overview or self.roi_count or self.static_rois or self.symbols):
            raise ValueError("A representation must contain evidence")


# Conservative candidates, not proven model/token budgets.
ACTOR_POLICY = PerceptionPolicy(long_edge=320)
COACH_POLICY = PerceptionPolicy(long_edge=640)


def experiment_policy(name: str) -> PerceptionPolicy:
    """Opt-in ablations; E0 passes the original encoded screenshot through."""
    choices = {
        "E0": PerceptionPolicy(long_edge=4096),
        "E1": PerceptionPolicy(long_edge=640),
        "E2": PerceptionPolicy(long_edge=320),
        "E3": PerceptionPolicy(long_edge=160),
        "E4": PerceptionPolicy(long_edge=320, roi_count=2),
        "E5": PerceptionPolicy(symbols=True, overview=False),
        "E6": PerceptionPolicy(long_edge=320, roi_count=2, symbols=True),
    }
    return choices[name.upper()]


@dataclass(frozen=True, slots=True)
class Representation:
    views: tuple[ImageView, ...]
    # Rows (column, row, mean luma, edge intensity, motion intensity or None).
    symbols: tuple[tuple[int, int, int, int, int | None], ...]
    overview: bool

    def content_items(self) -> list[dict]:
        """Describe view indices explicitly; symbols are not identified objects."""
        import json
        items = []
        for i, view in enumerate(self.views):
            label = "overview" if i == 0 and self.overview else "ROI"
            items.append({"type": "text", "text": f"View {i}: {label}, viewport crop {view.source_box}. Coordinates 0–999 relative to this view."})
            items.append(view.content_item())
        if self.symbols:
            items.append({"type": "text", "text": "8x6 grid; cells [col,row,luma,edge,motion]; values 0–255; null motion unavailable. Not semantic objects: "
                          + json.dumps(self.symbols, separators=(",", ":"))})
        return items

    def to_viewport(self, view_id: int, x: int, y: int) -> tuple[int, int]:
        if type(view_id) is not int or not 0 <= view_id < len(self.views):
            raise ValueError("Unknown view index")
        return self.views[view_id].to_viewport(x, y)


class SharedFrame:
    """Frame-local cache safe to share across two request workers.

    previous_grid is a bounded 160x90 grayscale snapshot of the previous frame
    in the same episode/attempt. Do not pass it across a scene reset.
    """
    def __init__(self, jpeg: bytes, viewport: tuple[int, int], *, previous_grid=None):
        if not jpeg.startswith(b'\xff\xd8\xff'):
            raise ValueError("Expected JPEG")
        if len(viewport) != 2 or any(type(n) is not int or n < 1 for n in viewport):
            raise ValueError("Invalid viewport")
        self.jpeg, self.viewport = jpeg, tuple(viewport)
        self._previous = None
        if previous_grid is not None:
            import numpy as np
            p = np.asarray(previous_grid, dtype=np.uint8)
            if p.shape != (90, 160):
                raise ValueError("Invalid previous grid")
            self._previous = p.copy()
        self._lock = RLock()
        self._decoded = None
        self._grid = None
        self._tiles = None
        self._views = {}
        self._representations = {}
        self.decode_count = 0
        self.decode_ms = 0.0

    def _source(self):
        from PIL import Image
        if self._decoded is None:
            start = perf_counter_ns()
            with Image.open(BytesIO(self.jpeg), formats=["JPEG"]) as image:
                if image.size != self.viewport:
                    raise ValueError("JPEG dimensions differ from viewport")
                self._decoded = image.convert("RGB")
            self.decode_count += 1
            self.decode_ms += (perf_counter_ns() - start) / 1e6
        return self._decoded

    def grayscale_grid(self):
        """Bounded read-only copy for the next frame's temporal comparison."""
        import numpy as np
        from PIL import Image
        with self._lock:
            if self._grid is None:
                self._grid = np.asarray(self._source().convert("L").resize(
                    (160, 90), Image.Resampling.BOX), dtype=np.uint8).copy()
            result = self._grid.copy()
            result.flags.writeable = False
            return result

    def _features(self):
        """8x6 fixed tiles; edge and motion scores are visual heuristics only."""
        import numpy as np
        if self._tiles is None:
            gray = self.grayscale_grid().astype(np.int16)
            edges = np.zeros_like(gray)
            edges[:, 1:] = np.abs(np.diff(gray, axis=1))
            edges[1:, :] = np.maximum(edges[1:, :], np.abs(np.diff(gray, axis=0)))
            motion = (None if self._previous is None else
                      np.abs(gray - self._previous.astype(np.int16)))
            rows = []
            for r in range(6):
                for c in range(8):
                    sl = (slice(r*15, (r+1)*15), slice(c*20, (c+1)*20))
                    rows.append((c, r, round(float(gray[sl].mean())),
                                 round(float(edges[sl].mean())),
                                 None if motion is None else round(float(motion[sl].mean()))))
            self._tiles = tuple(rows)
        return self._tiles

    def _adaptive_edge(self, policy):
        if not policy.adaptive_edges:
            return policy.long_edge
        # Conservative heuristic: higher edge density asks for more pixels.
        # Never infer importance or token count from complexity alone.
        edges = [t[3] for t in self._features()]
        score = max(edges)
        fraction = min(1.0, score / 32.0)
        index = min(len(policy.adaptive_edges)-1,
                    int(fraction * len(policy.adaptive_edges)))
        return policy.adaptive_edges[index]

    def _box(self, box):
        w, h = self.viewport
        if len(box) != 4 or any(type(v) is not int for v in box):
            raise ValueError("Crop must have four integer coordinates")
        l, t, r, b = box
        if not (0 <= l < r <= w and 0 <= t < b <= h):
            raise ValueError("Crop outside viewport")
        return tuple(box)

    def _proposals(self, count, excluded):
        if not count:
            return ()
        w, h = self.viewport
        # Motion helps moving objects; edge score also finds stationary cues.
        ranked = sorted(self._features(), key=lambda t: t[3] + 2*(t[4] or 0), reverse=True)
        selected = []
        for c, r, _luma, edge, motion in ranked:
            if edge + (motion or 0) == 0:
                break
            box = (max(0, (c-1)*w//8), max(0, (r-1)*h//6),
                   min(w, ((c+2)*w+7)//8), min(h, ((r+2)*h+5)//6))
            if box[0] >= box[2] or box[1] >= box[3]:
                continue
            def overlaps(a,b):
                inter = max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
                area = (a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter
                return inter/area > 0.3
            if any(overlaps(box, b) for b in (*excluded, *selected)):
                continue
            selected.append(box)
            if len(selected) == count:
                break
        return tuple(selected)

    def _view(self, box, edge, color, quality):
        from PIL import Image
        key = (box, edge, color, quality)
        if key not in self._views:
            full = (0, 0, *self.viewport)
            if box == full and max(self.viewport) <= edge and color == "rgb":
                self._views[key] = ImageView(self.jpeg, self.viewport, full)
            else:
                img = self._source().crop(box)
                img.thumbnail((edge, edge), Image.Resampling.BILINEAR)
                if color == "gray":
                    img = img.convert("L")
                elif color == "palette16":
                    img = img.quantize(colors=16, method=Image.Quantize.FASTOCTREE).convert("RGB")
                elif color == "binary":
                    img = img.convert("L").point(lambda p: 255 if p >= 128 else 0)
                output = BytesIO()
                img.save(output, format="JPEG", quality=quality)
                self._views[key] = ImageView(output.getvalue(), img.size, box)
        return self._views[key]

    def represent(self, policy: PerceptionPolicy, *, timings: dict | None = None) -> Representation:
        start = perf_counter_ns()
        with self._lock:
            cache_hit = policy in self._representations
            decode_before = self.decode_ms
            if not cache_hit:
                views = []
                if policy.overview:
                    views.append(self._view((0,0,*self.viewport), self._adaptive_edge(policy),
                                            policy.color, policy.quality))
                static = tuple(self._box(b) for b in policy.static_rois)
                proposals = self._proposals(policy.roi_count, static)
                for box in (*static, *proposals):
                    views.append(self._view(box, policy.roi_edge, policy.color, policy.quality))
                # Preserve usable global evidence when automatic proposals are empty.
                overview = policy.overview
                if not views and not policy.symbols:
                    views.append(self._view((0,0,*self.viewport), policy.long_edge, policy.color, policy.quality))
                    overview = True
                symbols = ()
                if policy.symbols:
                    # Bound text to eight strongest tiles; actual token count
                    # must be measured with the selected model's tokenizer.
                    symbols = tuple(sorted(self._features(), key=lambda t: t[3]+2*(t[4] or 0), reverse=True)[:8])
                self._representations[policy] = Representation(tuple(views), symbols, overview)
            result = self._representations[policy]
            if timings is not None:
                timings.update(perception_ms=(perf_counter_ns()-start)/1e6,
                               frame_decode_ms=self.decode_ms-decode_before,
                               frame_decode_count=self.decode_count,
                               perception_cache_hit=cache_hit,
                               image_count=len(result.views),
                               image_pixels=sum(v.size[0]*v.size[1] for v in result.views),
                               view_bytes=sum(len(v.jpeg) for v in result.views),
                               symbolic_cells=len(result.symbols))
            return result
