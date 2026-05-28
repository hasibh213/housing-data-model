"""Tests for V3-0 outcode polygon build.

Polygon coverage matters for the V3-3 choropleth: every outcode that has data
needs a renderable polygon, polygons should not overlap (Voronoi guarantee),
and the CRS should be WGS84 so MapLibre renders them correctly.
"""
import json
from pathlib import Path

import pytest
from shapely.geometry import shape

ROOT = Path(__file__).resolve().parent.parent
POLYGONS = ROOT / "data" / "outcode_polygons.geojson"
CENTROIDS = ROOT / "data" / "outcode_centroids.json"


@pytest.fixture(scope="module")
def doc():
    return json.loads(POLYGONS.read_text())


def test_geojson_shape(doc):
    """Top-level structure is a valid FeatureCollection."""
    assert doc["type"] == "FeatureCollection"
    assert "features" in doc and isinstance(doc["features"], list)


def test_crs_is_wgs84(doc):
    """MapLibre expects lng/lat in WGS84 (EPSG:4326 / CRS84)."""
    assert "crs" in doc
    name = doc["crs"]["properties"]["name"]
    assert "84" in name or "4326" in name, f"unexpected CRS: {name}"


def test_one_feature_per_centroid(doc):
    """Every outcode in centroids.json should have a matching polygon."""
    centroids = json.loads(CENTROIDS.read_text())["outcodes"]
    outcodes_in_centroids = set(centroids.keys())
    outcodes_in_polys = {f["properties"]["outcode"] for f in doc["features"]}
    missing = outcodes_in_centroids - outcodes_in_polys
    assert not missing, f"{len(missing)} centroids without polygons: {sorted(missing)[:5]}…"


def test_minimum_polygon_count(doc):
    """V3-3 choropleth needs ≥300 polygons for meaningful M25 coverage."""
    assert len(doc["features"]) >= 300, \
        f"only {len(doc['features'])} polygons; V3-3 needs ≥300 for meaningful coverage"


def test_all_polygons_valid(doc):
    """No degenerate / self-intersecting / empty polygons (Shapely validity)."""
    for f in doc["features"]:
        oc = f["properties"]["outcode"]
        geom = shape(f["geometry"])
        assert not geom.is_empty, f"{oc}: polygon is empty"
        assert geom.is_valid, f"{oc}: polygon is invalid (self-intersecting?)"
        assert geom.area > 0, f"{oc}: polygon has zero area"


def test_polygons_inside_london_box(doc):
    """All polygon vertices within the M25 lat/lng box (with small buffer)."""
    # Same box as validate.LON_BOX, slightly relaxed for Voronoi extension
    lat_min, lat_max = 51.10, 51.90
    lng_min, lng_max = -0.75, 0.55
    for f in doc["features"]:
        oc = f["properties"]["outcode"]
        geom = shape(f["geometry"])
        bounds = geom.bounds  # (minx, miny, maxx, maxy) = (lng_min, lat_min, …)
        assert lng_min <= bounds[0] and bounds[2] <= lng_max, \
            f"{oc}: lng bounds {bounds[0]:.3f}..{bounds[2]:.3f} outside box"
        assert lat_min <= bounds[1] and bounds[3] <= lat_max, \
            f"{oc}: lat bounds {bounds[1]:.3f}..{bounds[3]:.3f} outside box"


def test_polygons_largely_non_overlapping(doc):
    """
    Voronoi cells should be non-overlapping by construction. After clipping
    to the buffered hull, adjacent cells share edges but should not overlap
    in area (modulo floating-point noise at vertices).

    We check this loosely: total area of all polygons should equal the union
    area to within ~1% (overlap would inflate the sum).
    """
    geoms = [shape(f["geometry"]) for f in doc["features"]]
    sum_area = sum(g.area for g in geoms)
    from shapely.ops import unary_union
    union_area = unary_union(geoms).area
    overlap_pct = (sum_area - union_area) / union_area * 100
    assert overlap_pct < 1.0, \
        f"polygons overlap by {overlap_pct:.2f}% of union area (≥1% indicates a bug)"


def test_centroid_inside_own_polygon(doc):
    """Each outcode's centroid should fall inside or on its Voronoi polygon."""
    centroids = json.loads(CENTROIDS.read_text())["outcodes"]
    from shapely.geometry import Point
    misplaced = []
    for f in doc["features"]:
        oc = f["properties"]["outcode"]
        if oc not in centroids:
            continue
        c = centroids[oc]
        pt = Point(c["lng"], c["lat"])
        poly = shape(f["geometry"])
        # Allow tiny floating-point slack — Voronoi cells include their seed
        # by construction but the clip can move boundaries by ~1e-10 degrees
        if not poly.buffer(1e-6).contains(pt):
            misplaced.append(oc)
    assert not misplaced, f"{len(misplaced)} centroids outside their polygons: {misplaced[:3]}"
