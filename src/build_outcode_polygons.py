#!/usr/bin/env python3
"""
build_outcode_polygons.py — V3-0 T3 (data/outcode_polygons.geojson).

Generates a non-overlapping polygon per outcode by Voronoi tessellation of
the existing outcode centroids in data/outcode_centroids.json, clipped to
the M25 convex hull (with a small buffer).

Why Voronoi and not ONS Boundary Line:
- ONS Boundary Line provides postcode-UNIT shapes (millions of polygons,
  multi-GB download). Deriving outcode polygons requires union-by-prefix
  + dissolve, which is doable but slow and brings a heavy dependency.
- Voronoi tessellation of the 334 outcode centroids gives clean
  non-overlapping coverage matched 1:1 to the centroids we already trust.
  Each polygon is "the area closer to outcode X's centroid than to any
  other outcode's centroid", which is a reasonable approximation of the
  outcode's catchment for choropleth purposes.
- Limitation: real outcode boundaries follow road/postcode-walk lines,
  not Voronoi cell edges. Polygons here are visual approximations, not
  surveyed boundaries. Good enough for a choropleth; not suitable for
  property-level address lookup.

Clipping: the Voronoi diagram extends to infinity at the convex hull.
We clip each cell to a convex-hull-buffered region of the centroids,
so no polygon extends far outside the M25.

Output: data/outcode_polygons.geojson  (FeatureCollection, EPSG:4326)
"""
import json
import time
from pathlib import Path

import numpy as np
from scipy.spatial import Voronoi
from shapely.geometry import MultiPoint, Polygon, mapping
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parent.parent
CENTROIDS = ROOT / "data" / "outcode_centroids.json"
OUT = ROOT / "data" / "outcode_polygons.geojson"

# Clip the Voronoi cells to the convex hull of the centroids, buffered by
# ~5 km. Buffer is in DEGREES (Voronoi works in WGS84 lat/lng); 0.045 deg
# ≈ 5 km at London latitude. Wide enough to give boundary outcodes a
# sensible cell, narrow enough to keep the GeoJSON compact.
CLIP_BUFFER_DEG = 0.045


def voronoi_finite_polygons(vor, clip_polygon):
    """
    Convert a scipy.spatial.Voronoi to a list of finite polygons,
    one per input point in input order. Infinite cells are bounded by
    clip_polygon (a shapely polygon in the same coordinate system).

    Adapted from the recipe in scipy's Voronoi docs.
    """
    new_regions = []
    new_vertices = vor.vertices.tolist()

    centroid = vor.points.mean(axis=0)
    radius = np.linalg.norm(vor.points - centroid, axis=1).max() * 10

    # Build a map from each input point to its surrounding ridges
    all_ridges = {}
    for (p1, p2), (v1, v2) in zip(vor.ridge_points, vor.ridge_vertices):
        all_ridges.setdefault(p1, []).append((p2, v1, v2))
        all_ridges.setdefault(p2, []).append((p1, v1, v2))

    for p1, region_idx in enumerate(vor.point_region):
        vertices = vor.regions[region_idx]
        if all(v >= 0 for v in vertices):
            # Already finite
            new_regions.append(vertices)
            continue

        # Cell is infinite — close it with the far-direction projection
        ridges = all_ridges[p1]
        new_region = [v for v in vertices if v >= 0]
        for p2, v1, v2 in ridges:
            if v2 < 0:
                v1, v2 = v2, v1
            if v1 >= 0:
                continue
            t = vor.points[p2] - vor.points[p1]
            t /= np.linalg.norm(t)
            n = np.array([-t[1], t[0]])
            midpoint = vor.points[[p1, p2]].mean(axis=0)
            direction = np.sign(np.dot(midpoint - centroid, n)) * n
            far_point = vor.vertices[v2] + direction * radius
            new_region.append(len(new_vertices))
            new_vertices.append(far_point.tolist())

        # Sort the polygon counterclockwise around its centroid
        vs = np.asarray([new_vertices[v] for v in new_region])
        c = vs.mean(axis=0)
        angles = np.arctan2(vs[:, 1] - c[1], vs[:, 0] - c[0])
        new_region = [r for _, r in sorted(zip(angles, new_region))]
        new_regions.append(new_region)

    polygons = []
    for region in new_regions:
        poly = Polygon([new_vertices[v] for v in region])
        clipped = poly.intersection(clip_polygon)
        polygons.append(clipped)
    return polygons


def main():
    t0 = time.time()
    centroids = json.loads(CENTROIDS.read_text())["outcodes"]
    print(f"Centroids: {len(centroids)} outcodes")

    outcodes = sorted(centroids.keys())
    pts = np.array([[centroids[oc]["lng"], centroids[oc]["lat"]]
                    for oc in outcodes])  # Voronoi takes (x=lng, y=lat)

    # Clip polygon: convex hull of all centroids, buffered
    hull = MultiPoint([(p[0], p[1]) for p in pts]).convex_hull
    clip = hull.buffer(CLIP_BUFFER_DEG)
    print(f"Clip polygon: hull area ≈ {hull.area:.4f} deg², "
          f"buffered to ≈ {clip.area:.4f} deg²")

    vor = Voronoi(pts)
    print(f"Voronoi: {len(vor.vertices)} vertices, {len(vor.ridge_points)} ridges")

    polygons = voronoi_finite_polygons(vor, clip)
    print(f"Polygons: {len(polygons)} clipped cells")

    # Sanity check: polygons should be non-overlapping (except at edges) and
    # collectively cover the clip region. Cheap approx check via total area.
    total_area = sum(p.area for p in polygons if not p.is_empty)
    print(f"Total polygon area: {total_area:.4f} deg² "
          f"(clip area: {clip.area:.4f}); "
          f"coverage: {100*total_area/clip.area:.1f}%")

    features = []
    skipped = 0
    for oc, poly in zip(outcodes, polygons):
        if poly.is_empty:
            skipped += 1
            continue
        # Coordinate rounding: 5 dp ≈ 1m at London latitude. Keeps payload small.
        geom = mapping(poly)
        def round_coords(coords):
            if isinstance(coords, (list, tuple)) and coords and \
                    isinstance(coords[0], (int, float)):
                return [round(c, 5) for c in coords]
            return [round_coords(c) for c in coords]
        geom["coordinates"] = round_coords(geom["coordinates"])
        features.append({
            "type": "Feature",
            "properties": {
                "outcode": oc,
                "lat": round(centroids[oc]["lat"], 5),
                "lng": round(centroids[oc]["lng"], 5),
            },
            "geometry": geom,
        })

    out_doc = {
        "type": "FeatureCollection",
        "name": "outcode_polygons",
        "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:OGC:1.3:CRS84"}},
        "features": features,
    }
    OUT.write_text(json.dumps(out_doc, separators=(",", ":")) + "\n")
    size_kb = OUT.stat().st_size / 1024
    print(f"\nWrote {OUT.relative_to(ROOT)}  "
          f"({len(features)} polygons, {skipped} skipped, "
          f"{size_kb:.0f} KB, {time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
