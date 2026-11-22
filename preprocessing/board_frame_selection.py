"""Select readable, non-duplicate board frames from the end of a teaching demo.

This is an image-quality filter, not a board-content or occlusion detector. The
multimodal model still judges what the submitted images actually show.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

try:
    from PIL import Image, ImageFilter, ImageStat, UnidentifiedImageError
except ImportError:  # Keep older installations usable with time-based selection.
    Image = ImageFilter = ImageStat = UnidentifiedImageError = None


def _quality(path: Path) -> tuple[float, bytes | None] | None:
    if Image is None:
        return 0.0, None
    try:
        with Image.open(path) as source:
            image = source.convert("L")
            image.thumbnail((320, 180))
            pixels = list(image.getdata())
            if not pixels or sum(value < 5 or value > 250 for value in pixels) / len(pixels) > 0.75:
                return None
            contrast = ImageStat.Stat(image).stddev[0]
            sharpness = ImageStat.Stat(image.filter(ImageFilter.FIND_EDGES)).stddev[0]
            if contrast < 4 or sharpness < 3:
                return None
            preview = image.resize((64, 36)).tobytes()
            return sharpness * 0.7 + contrast * 0.3, preview
    except (OSError, ValueError, UnidentifiedImageError):
        return None


def select_board_frames(
    units: list[dict[str, Any]],
    *,
    asset_root: Path | None = None,
    limit: int = 2,
) -> list[dict[str, Any]]:
    """Prefer the final teaching unit; fall back to earlier units only if unusable.

    ``units`` may have frames under ``assets.frames`` or directly under ``frames``.
    Existing frames are read only. Returned paths and timestamps preserve the
    normal Agent7 image-input format.
    """
    if limit < 1:
        return []
    ordered = sorted(
        enumerate(units),
        key=lambda pair: (float(pair[1].get("end") or 0), pair[0]),
        reverse=True,
    )
    for _, unit in ordered:
        frames = unit.get("frames", unit.get("assets", {}).get("frames", []))
        candidates: list[tuple[float, bytes | None, dict[str, Any]]] = []
        seen_paths: set[Path] = set()
        for frame in frames:
            value = frame.get("path") if isinstance(frame, dict) else frame
            if not value:
                continue
            path = Path(value)
            if not path.is_absolute() and asset_root is not None:
                path = asset_root / path
            path = path.resolve()
            if path in seen_paths or not path.is_file():
                continue
            seen_paths.add(path)
            quality = _quality(path)
            if quality is None:
                continue
            score, preview = quality
            timestamp = frame.get("timestamp") if isinstance(frame, dict) else None
            candidates.append((score, preview, {
                "path": str(path), "unit_id": unit.get("unit_id"), "timestamp": timestamp,
            }))
        if not candidates:
            continue
        candidates.sort(key=lambda row: (row[0], float(row[2]["timestamp"] or 0)), reverse=True)
        chosen: list[tuple[float, bytes | None, dict[str, Any]]] = []
        for candidate in candidates:
            # A coarse perceptual hash hides changes to a small board area; compare
            # actual low-resolution pixels instead when removing near duplicates.
            if all(
                candidate[1] is None or previous[1] is None
                or sum(abs(a - b) for a, b in zip(candidate[1], previous[1])) / len(candidate[1]) > 2.5
                for previous in chosen
            ):
                chosen.append(candidate)
            if len(chosen) >= limit:
                break
        if not chosen:
            chosen = candidates[:1]
        return [row[2] for row in sorted(chosen, key=lambda row: float(row[2]["timestamp"] or 0))]
    return []
