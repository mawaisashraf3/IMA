"""Conversion of native lane-marking geometry into sampled polylines."""

import json
from pathlib import Path

import numpy as np


def read_xy_lanes(path):
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            values = list(map(float, line.split()))
            yield list(zip(values[::2], values[1::2], strict=True))


def sample_path(vertices, types):
    """Sample each Scalabel cubic at twelve equal parameter intervals."""

    if not vertices or not types:
        return vertices
    if len(vertices) != len(types) or types[0] not in {"L", "C"}:
        raise ValueError("Invalid Scalabel vertex types")
    points = [vertices[0]]
    i = 1
    while i < len(vertices):
        if types[i] == "L":
            points.append(vertices[i])
            i += 1
            continue
        if tuple(types[i:i + 3]) not in {("C", "C", "C"), ("C", "C", "L")}:
            raise ValueError(f"Unsupported Scalabel cubic at vertex {i}")
        start, first, second, end = np.asarray([points[-1], *vertices[i:i + 3]], dtype=float)
        t = np.linspace(0, 1, 13)[1:, None]
        s = 1 - t
        points.extend((s**3 * start + 3 * s**2 * t * first + 3 * s * t**2 * second
                       + t**3 * end).tolist())
        i += 3
    return points


def bdd_frames(annotation, domain, image_prefix):
    payload = json.loads(annotation.read_text(encoding="utf-8-sig"))
    if isinstance(payload, dict):
        image_prefix = image_prefix or payload.get("image_prefix", "")
        payload = payload["frames"]
    for row in payload:
        image = row.get("image") or (Path(image_prefix) / row["name"]).as_posix()
        lanes = []
        labels = row["labels"] if "labels" in row else row["frames"][0]["objects"]
        for label in labels:
            category = label["category"].lower().replace(" ", "").replace("_", "").replace("-", "")
            if not (category in {"lane", "lanemarking"} or category.startswith("lane/")):
                continue
            attributes = label.get("attributes", {})
            direction = attributes.get("laneDirection", attributes.get("direction"))
            if direction in {"vertical", "perpendicular"} or "crosswalk" in category:
                continue
            geometries = label.get("poly2d", [])
            if geometries and isinstance(geometries[0], list):
                geometries = [{"vertices": [point[:2] for point in geometries],
                               "types": [point[2] for point in geometries]}]
            for poly in geometries:
                if not poly.get("closed", False):
                    lanes.append(sample_path(poly["vertices"], poly.get("types")))
        weather = row.get("attributes", {}).get("weather")
        observed = "clear" if weather in {"clear", "partly cloudy", "overcast"} else "adverse"
        group = row.get("group") or row.get("videoName") or row["name"]
        yield dict(image=image, group=group, lanes=lanes, domain=observed if domain == "auto" else domain)
