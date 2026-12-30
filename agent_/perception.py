"""Prepare a bounded vision input while keeping game coordinates recoverable."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from io import BytesIO
from time import perf_counter_ns
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from gga.protocol import Observation


def image_content(data: bytes, media_type: str, *, timings: dict | None = None) -> dict[str, object]:
    """Wrap encoded `data` of the given `media_type` for SGLang image input.

    Return an OpenAI-compatible content item. This encodes the existing bytes
    as base64 for transport without decoding or recompressing the pixels.
    """
    start = perf_counter_ns()
    encoded = base64.b64encode(data).decode('ascii')
    item = {'type': 'image_url', 'image_url': {'url': f'data:{media_type};base64,{encoded}'}}
    if timings is not None:
        timings.update(base64_ms=(perf_counter_ns() - start) / 1e6,
                       encoded_image_bytes=len(data), base64_bytes=len(encoded))
    return item


@dataclass(frozen=True, slots=True)
class ImageView:
    """JPEG shown to the model and its exclusive crop bounds in the viewport."""

    jpeg: bytes
    size: tuple[int, int]
    source_box: tuple[int, int, int, int]

    def to_viewport(self, x: int, y: int) -> tuple[int, int]:
        """Map integer 0–999 model coordinates to pixels inside `source_box`.

        Return the viewport position. Raise `ValueError` for an out-of-range
        coordinate or non-integer input.
        """
        if type(x) is not int or type(y) is not int or not (0 <= x <= 999 and 0 <= y <= 999):
            raise ValueError('Model image coordinates must be integers from 0 to 999')
        left, top, right, bottom = self.source_box
        return left + round(x * (right - left - 1) / 999), top + round(y * (bottom - top - 1) / 999)

    def content_item(self, *, timings: dict | None = None) -> dict[str, object]:
        """Return this view as an image content item for a model request."""
        return image_content(self.jpeg, 'image/jpeg', timings=timings)


def prepare_image(jpeg: bytes, viewport: tuple[int, int], *, long_edge: int = 640,
                  crop: tuple[int, int, int, int] | None = None, quality: int = 85) -> ImageView:
    """Prepare a harness JPEG for inference and return its source transform.

    `viewport` supplies the trusted width and height. `long_edge` caps the
    output dimensions without upscaling. `crop` uses viewport pixels with
    exclusive right and bottom bounds. `quality` applies only when encoding
    a processed view. A full image within budget reuses the original bytes
    without requiring Pillow. Cropping or resizing uses Pillow on the CPU.
    """
    width, height = viewport
    if not jpeg.startswith(b'\xff\xd8\xff'):
        raise ValueError('Expected a harness JPEG')
    if any(type(value) is not int or value < 1 for value in (width, height, long_edge)):
        raise ValueError('Viewport dimensions and image budget must be positive integers')
    if type(quality) is not int or not 1 <= quality <= 95:
        raise ValueError('JPEG quality must be an integer between 1 and 95')

    full = (0, 0, width, height)
    box = full if crop is None else crop
    left, top, right, bottom = box
    if any(type(value) is not int for value in box) or not (
        0 <= left < right <= width and 0 <= top < bottom <= height
    ):
        raise ValueError('Crop must be a nonempty rectangle inside the viewport')
    if box == full and max(width, height) <= long_edge:
        return ImageView(jpeg, viewport, full)

    from PIL import Image

    with Image.open(BytesIO(jpeg), formats=['JPEG']) as source:
        if source.size != viewport:
            raise ValueError(f'Frame size {source.size} does not match viewport {viewport}')
        if box == full:
            # Thumbnail can ask the JPEG decoder for a smaller representation
            # before resizing. Crop coordinates require the full source grid.
            source.thumbnail((long_edge, long_edge), Image.Resampling.BILINEAR, reducing_gap=2.0)
            view = source
        else:
            view = source.crop(box)
            view.thumbnail((long_edge, long_edge), Image.Resampling.BILINEAR, reducing_gap=2.0)
        output = BytesIO()
        view.save(output, format='JPEG', quality=quality)
        return ImageView(output.getvalue(), view.size, box)


def prepare_observation(obs: Observation, *, long_edge: int = 640,
                        crop: tuple[int, int, int, int] | None = None,
                        quality: int = 85, backend_resize: bool = False,
                        timings: dict | None = None) -> ImageView:
    """Build one model image from `obs.image` and its harness viewport.

    Return the current JPEG view and its action coordinate transform. Pass
    `long_edge`, `crop`, or `quality` to change the view. Earlier frames in
    `obs.frames` and `obs.history` are left untouched for motion and evidence.
    Raise `ValueError` if the observation has no usable viewport or JPEG.
    """
    start = perf_counter_ns()
    width, height = obs.info.get('width'), obs.info.get('height')
    if type(width) is not int or type(height) is not int or min(width, height) < 1:
        raise ValueError('Observation info must provide a positive integer width and height')
    if backend_resize and crop is not None:
        raise ValueError('Backend resize path does not support agent-side crop')
    # Full JPEG passthrough: backend must enforce the desired vision budget.
    budget = max(width, height) if backend_resize else long_edge
    view = prepare_image(obs.image, (width, height), long_edge=budget, crop=crop, quality=quality)
    if timings is not None:
        timings.update(prepare_ms=(perf_counter_ns() - start) / 1e6,
                       source_bytes=len(obs.image), view_bytes=len(view.jpeg),
                       source_size=[width, height], view_size=list(view.size),
                       passthrough=view.jpeg is obs.image, backend_resize=backend_resize)
    return view
