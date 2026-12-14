# pylint: disable=missing-module-docstring,redefined-builtin
import copy
import sys
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pystac
import pystac.item
import pytest
import shapely.geometry
import xarray as xr
from dask.utils import ndeepmap
from odc.geo.geobox import GeoBox
from odc.geo.xr import ODCExtension
from odc.loader import resolve_load_cfg
from odc.loader.types import RasterBandMetadata

from odc.stac import RasterLoadParams
from odc.stac import load as stac_load
from odc.stac._stac_load import _group_items
from odc.stac.testing.stac import b_, mk_parsed_item, to_stac_item


def test_stac_load_smoketest(
    sentinel_stac_ms_with_raster_ext: pystac.item.Item,
) -> None:
    item = sentinel_stac_ms_with_raster_ext.clone()

    params = {"crs": "EPSG:3857", "resolution": 100, "align": 0, "chunks": {}}
    xx = stac_load([item], "B02", **params)  # type: ignore

    assert isinstance(xx.B02.odc, ODCExtension)
    assert xx.B02.shape[0] == 1
    assert xx.B02.odc.geobox is not None
    assert xx.B02.odc.geobox.crs == "EPSG:3857"
    assert xx.time.dtype == "datetime64[ns]"

    # Test dc.load name for bands, and alias support
    xx = stac_load([item], measurements=["red", "green"], **params)  # type: ignore

    assert "red" in xx.data_vars
    assert "green" in xx.data_vars
    assert xx.red.shape == xx.green.shape

    # Test dc.load name for bands, and alias support
    patch_url = MagicMock(return_value="https://example.com/f.tif")
    xx = stac_load(
        [item],
        measurements=["red", "green"],
        patch_url=patch_url,
        **params,  # type: ignore
    )
    assert isinstance(xx.odc, ODCExtension)

    # expect patch_url to be called 2 times, 1 for red and 1 for green band
    assert patch_url.call_count == 2

    patch_url = MagicMock(return_value="https://example.com/f.tif")
    zz = stac_load(
        [item],
        patch_url=patch_url,
        stac_cfg={"*": {"warnings": "ignore"}},
        **params,  # type: ignore
    )
    assert patch_url.call_count == len(zz.data_vars)

    yy = stac_load(
        [item], ["nir"], like=xx, chunks={}, stac_cfg={"*": {"warnings": "ignore"}}
    )
    assert yy.odc.geobox == xx.odc.geobox
    assert isinstance(xx.odc.geobox, GeoBox)

    yy = stac_load(
        [item],
        ["nir"],
        geobox=xx.odc.geobox,
        chunks={},
        stac_cfg={"*": {"warnings": "ignore"}},
    )
    assert yy.odc.geobox == xx.odc.geobox
    assert yy.odc.geobox == yy.nir.odc.geobox

    # Check automatic CRS/resolution
    yy = stac_load(
        [item],
        ["nir", "coastal"],
        chunks={},
        stac_cfg={"*": {"warnings": "ignore"}},
    )
    assert yy.odc.geobox.crs == "EPSG:32606"
    assert yy.odc.geobox.resolution.yx == (-10, 10)

    # test bbox overlaping with lon/lat
    with pytest.raises(ValueError):
        stac_load([item], ["nir"], bbox=(0, 0, 1, 1), lon=(0, 1), lat=(0, 1), chunks={})

    # test bbox overlaping with x/y
    with pytest.raises(ValueError):
        stac_load(
            [item],
            ["nir"],
            bbox=(0, 0, 1, 1),
            x=(0, 1000),
            y=(0, 1000),
            chunks={},
        )

    bbox = (0, 0, 1, 1)
    x1, y1, x2, y2 = bbox

    assert (
        stac_load(
            [item],
            ["nir"],
            crs="epsg:3857",
            resolution=10,
            chunks={},
            lon=(x1, x2),
            lat=(y1, y2),
        ).nir.odc.geobox
        == stac_load(
            [item],
            ["nir"],
            crs="epsg:3857",
            resolution=10,
            chunks={},
            bbox=bbox,
        ).nir.odc.geobox
    )

    geopolygon = shapely.geometry.box(*bbox)
    assert (
        stac_load(
            [item],
            ["nir"],
            crs="epsg:3857",
            resolution=10,
            chunks={},
            lon=(x1, x2),
            lat=(y1, y2),
        ).nir.odc.geobox
        == stac_load(
            [item],
            ["nir"],
            crs="epsg:3857",
            resolution=10,
            chunks={},
            geopolygon=geopolygon,
        ).nir.odc.geobox
    )


def test_group_items() -> None:
    def _mk(id: str, lon: float, datetime: str):
        gbox = GeoBox.from_bbox((lon - 0.1, 0, lon + 0.1, 1), shape=(100, 100))
        return mk_parsed_item([b_("b1", gbox)], datetime=datetime, id=id)

    # check no-op case first
    assert _group_items([], [], "time") == []
    assert _group_items([], [], "id") == []
    assert _group_items([], [], "solar_day") == []

    aa = _mk("a", 15 * 10, "2020-01-02T23:59Z")
    b1 = _mk("b1", 15 * 10 + 1, "2020-01-03T00:01Z")
    b2 = _mk("b2", 15 * 10 + 2, "2020-01-03T00:01Z")
    cc = _mk("c", 0, "2020-01-02T23:59Z")

    def _t(items, groupby, expect, lon=None, preserve_original_order=False) -> None:
        stac_items = [to_stac_item(item) for item in items]
        rr = ndeepmap(
            2,
            lambda idx: items[idx],
            _group_items(
                stac_items,
                items,
                groupby,
                lon=lon,
                preserve_original_order=preserve_original_order,
            ),
        )
        _expect = ndeepmap(2, lambda item: item.id, expect)
        _got = ndeepmap(2, lambda item: item.id, rr)

        assert _expect == _got

    # same order as input
    _t([aa, b1, b2], "id", [[aa], [b1], [b2]])
    _t([aa, b2, b1], "id", [[aa], [b2], [b1]])
    _t([b1, aa, b2], "id", [[b1], [aa], [b2]])
    _t([cc, aa, b1, b2], "id", [[cc], [aa], [b1], [b2]])

    _t([aa, b1, b2], "time", [[aa], [b1, b2]])
    _t([b1, aa, b2], "time", [[aa], [b1, b2]])

    # order within group is preserved
    _t([b2, aa, b1], "time", [[aa], [b2, b1]], preserve_original_order=True)
    _t([aa, cc, b1, b2], "time", [[aa, cc], [b1, b2]], preserve_original_order=True)

    _t([aa, b1, b2], "solar_day", [[aa, b1, b2]])
    _t([b1, aa, b2], "solar_day", [[aa, b1, b2]])
    _t([b2, aa, b1], "solar_day", [[aa, b1, b2]])
    _t([aa, b1, b2, cc], "solar_day", [[cc], [aa, b1, b2]])

    _t([aa, b1, b2, cc], "solar_day", [[aa, cc, b1, b2]], lon=150 + 1)

    # property based
    _t([aa, b1], "proj:epsg", [[aa, b1]])
    _t([b1, aa], "proj:epsg", [[aa, b1]])
    _t([aa, b1], "proj:transform", [[aa], [b1]])

    # custom callback
    _t(
        [aa, b1, b2, cc],
        lambda item, parsed, idx: idx % 2,
        [[aa, b2], [b1, cc]],
        preserve_original_order=True,
    )


def test_resolve_load_cfg() -> None:
    rlp = RasterLoadParams
    assert resolve_load_cfg({}) == {}

    item = mk_parsed_item(
        [
            b_("a", dtype="int8", nodata=-1),
            b_("b", dtype="float64", dims=("y", "x", "b")),
        ]
    )

    assert set(item.collection) == set([("a", 1), ("b", 1)])
    assert item.collection["a"].data_type == "int8"
    assert item.collection["b"].data_type == "float64"

    _bands = {n: b for (n, _), b in item.collection.bands.items()}
    assert isinstance(_bands["a"], RasterBandMetadata)
    assert isinstance(_bands["b"], RasterBandMetadata)

    cfg = resolve_load_cfg(_bands, resampling="average")
    assert cfg["a"] == rlp("int8", -1, resampling="average", meta=_bands["a"])
    assert cfg["b"] == rlp(
        "float64", None, resampling="average", dims=("y", "x", "b"), meta=_bands["b"]
    )

    cfg = resolve_load_cfg(
        _bands,
        resampling={"*": "mode", "b": "sum"},
        nodata=-999,
        dtype="int64",
    )
    assert cfg["a"] == rlp("int64", -999, resampling="mode", meta=_bands["a"])
    assert cfg["b"] == rlp(
        "int64", -999, resampling="sum", dims=("y", "x", "b"), meta=_bands["b"]
    )

    cfg = resolve_load_cfg(
        _bands,
        dtype={"a": "float32"},
    )
    assert cfg["a"] == rlp("float32", -1, meta=_bands["a"])
    assert cfg["b"] == rlp("float64", None, dims=_bands["b"].dims, meta=_bands["b"])


def test_stac_load_item_inputs(
    sentinel_stac_ms_with_raster_ext: pystac.item.Item,
) -> None:
    item = sentinel_stac_ms_with_raster_ext.clone()
    item_dict = item.to_dict()
    snapshot = copy.deepcopy(item_dict)

    params = {"crs": "EPSG:3857", "resolution": 100, "align": 0, "chunks": {}}
    expected = stac_load([item], ["B02"], **params)  # type: ignore

    for inp in (
        [item_dict],
        (d for d in [item_dict]),
        item,
        item_dict,
        MappingProxyType(item_dict),
        {"type": "FeatureCollection", "features": [item_dict]},
        pystac.ItemCollection([item]),
    ):
        got = stac_load(inp, ["B02"], **params)  # type: ignore
        xr.testing.assert_identical(got, expected)

    # Caller dict must not be mutated
    assert item_dict == snapshot

    # Mixed [pystac.Item, dict]
    item2_dict = copy.deepcopy(item_dict)
    item2_dict["id"] = f"{item.id}-2"
    item2_dict["properties"]["datetime"] = "2019-06-30T21:25:29.024000Z"
    item2_dict["properties"]["eo:cloud_cover"] = 12.5
    mixed = stac_load([item, item2_dict], ["B02"], **params)  # type: ignore
    assert mixed.B02.shape[0] == 2

    # groupby by property, custom callback, with_properties, and patch_url with dicts
    grouped_prop = stac_load(
        [item_dict, item2_dict],
        ["B02"],
        groupby="eo:cloud_cover",
        with_properties=["eo:cloud_cover"],
        **params,  # type: ignore
    )
    assert grouped_prop.B02.shape[0] == 2
    assert list(grouped_prop["eo_cloud_cover"].values) == pytest.approx(
        [0.314306, 12.5]
    )

    patch_url = MagicMock(return_value="https://example.com/f.tif")
    grouped_cb = stac_load(
        {"type": "FeatureCollection", "features": [item_dict, item2_dict]},
        ["B02"],
        groupby=lambda stac_item, _parsed, _idx: stac_item.properties["platform"],
        patch_url=patch_url,
        **params,  # type: ignore
    )
    assert grouped_cb.B02.shape[0] == 1
    assert patch_url.call_count == 2


@pytest.mark.parametrize(
    "bad_input,exc_type",
    [
        ("https://example.com/stac.parquet", TypeError),
        (b"parquet", TypeError),
        (Path("stac.parquet"), TypeError),
        (123, TypeError),
        ([123], TypeError),
        ({"foo": "bar"}, ValueError),
        ({"type": "FeatureCollection", "features": "bad"}, ValueError),
        ([], ValueError),
        ({"type": "FeatureCollection", "features": []}, ValueError),
    ],
)
def test_stac_load_invalid_inputs(bad_input, exc_type) -> None:
    with pytest.raises(exc_type):
        stac_load(bad_input, ["B02"], crs="EPSG:3857", resolution=100, chunks={})


def test_stac_load_geoparquet_missing_dep(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "stac_geoparquet", None)
    monkeypatch.setitem(sys.modules, "stac_geoparquet.arrow", None)

    fake_arrow = SimpleNamespace(__arrow_c_stream__=lambda requested_schema=None: None)
    for inp in (pd.DataFrame({"id": ["x"]}), pd.DataFrame(), fake_arrow):
        with pytest.raises(ImportError, match="stac-geoparquet"):
            stac_load(inp, ["B02"], crs="EPSG:3857", resolution=100, chunks={})


def test_stac_load_geoparquet_mocked(
    monkeypatch: pytest.MonkeyPatch,
    sentinel_stac_ms_with_raster_ext: pystac.item.Item,
) -> None:
    item = sentinel_stac_ms_with_raster_ext.clone()
    item_dict = item.to_dict()
    params = {"crs": "EPSG:3857", "resolution": 100, "align": 0, "chunks": {}}
    expected = stac_load([item], ["B02"], **params)  # type: ignore

    to_ic = MagicMock(return_value=pystac.ItemCollection([item]))
    stac_table_to_items = MagicMock(return_value=iter([copy.deepcopy(item_dict)]))

    fake_arrow_mod = SimpleNamespace(stac_table_to_items=stac_table_to_items)
    fake_pkg = SimpleNamespace(to_item_collection=to_ic, arrow=fake_arrow_mod)

    monkeypatch.setitem(sys.modules, "stac_geoparquet", fake_pkg)
    monkeypatch.setitem(sys.modules, "stac_geoparquet.arrow", fake_arrow_mod)

    df = pd.DataFrame({"id": [item.id]})
    got_df = stac_load(df, ["B02"], **params)  # type: ignore
    to_ic.assert_called_once_with(df)
    xr.testing.assert_identical(got_df, expected)

    # Also handle dict FeatureCollection return from to_item_collection
    to_ic.reset_mock()
    to_ic.return_value = {"type": "FeatureCollection", "features": [item_dict]}
    got_df_fc = stac_load(df, ["B02"], **params)  # type: ignore
    xr.testing.assert_identical(got_df_fc, expected)

    # Empty DataFrame short-circuits cleanly to empty sequence -> ValueError in load()
    to_ic.reset_mock()
    with pytest.raises(ValueError, match="empty"):
        stac_load(pd.DataFrame(), ["B02"], **params)  # type: ignore
    to_ic.assert_not_called()

    fake_arrow = SimpleNamespace(__arrow_c_stream__=lambda requested_schema=None: None)
    got_arrow = stac_load(fake_arrow, ["B02"], **params)  # type: ignore
    stac_table_to_items.assert_called_once_with(fake_arrow)
    xr.testing.assert_identical(got_arrow, expected)


def test_stac_load_stac_geoparquet_arrow_integration(
    sentinel_stac_ms_with_raster_ext: pystac.item.Item,
) -> None:
    pa = pytest.importorskip("pyarrow")
    sgp_arrow = pytest.importorskip("stac_geoparquet.arrow")

    item = sentinel_stac_ms_with_raster_ext.clone()
    item_dict = item.to_dict()
    params = {"crs": "EPSG:3857", "resolution": 100, "align": 0, "chunks": {}}
    expected = stac_load([item], ["B02"], **params)  # type: ignore

    reader = sgp_arrow.parse_stac_items_to_arrow([item_dict])
    got_reader = stac_load(reader, ["B02"], **params)  # type: ignore
    xr.testing.assert_identical(got_reader, expected)

    table = sgp_arrow.parse_stac_items_to_arrow([item_dict]).read_all()
    got_table = stac_load(table, ["B02"], **params)  # type: ignore
    xr.testing.assert_identical(got_table, expected)

    empty_table = pa.Table.from_pylist([], schema=table.schema)
    with pytest.raises(ValueError, match="empty"):
        stac_load(empty_table, ["B02"], **params)  # type: ignore


def test_stac_load_stac_geoparquet_geodataframe_integration(
    sentinel_stac_ms_with_raster_ext: pystac.item.Item,
) -> None:
    gpd = pytest.importorskip("geopandas")
    sgp = pytest.importorskip("stac_geoparquet")

    item = sentinel_stac_ms_with_raster_ext.clone()
    item_dict = item.to_dict()
    params = {"crs": "EPSG:3857", "resolution": 100, "align": 0, "chunks": {}}
    expected = stac_load([item], ["B02"], **params)  # type: ignore

    gdf = sgp.to_geodataframe([item_dict])
    got_gdf = stac_load(gdf, ["B02"], **params)  # type: ignore
    xr.testing.assert_identical(got_gdf, expected)

    empty_gdf = gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")
    with pytest.raises(ValueError, match="empty"):
        stac_load(empty_gdf, ["B02"], **params)  # type: ignore
