# pylint: disable=redefined-outer-name,missing-module-docstring,missing-function-docstring,missing-class-docstring
# pylint: disable=use-implicit-booleaness-not-comparison,protected-access
from __future__ import annotations

import pystac
import pystac.asset
import pystac.collection
import pystac.item
import pystac.utils
import pytest
from odc.geo import geom
from odc.geo.geobox import AnchorEnum, GeoBox, geobox_union_conservative
from odc.geo.xr import xr_zeros
from odc.loader.testing.fixtures import FakeMDPlugin
from odc.loader.types import (
    FixedCoord,
    RasterBandMetadata,
    RasterGroupMetadata,
    RasterSource,
)
from pystac.extensions.projection import ProjectionExtension

from odc.stac._mdtools import (
    MDParseConfig,
    _auto_load_params,
    _most_common_gbox,
    _normalize_geometry,
    asset_geobox,
    band_metadata,
    compute_eo3_grids,
    extract_collection_metadata,
    has_proj_ext,
    has_raster_ext,
    is_raster_data,
    output_geobox,
    parse_item,
    parse_items,
)
from odc.stac.model import ParsedItem
from odc.stac.testing.stac import b_, mk_parsed_item, to_stac_item

from .common import NO_WARN_CFG, S2_ALL_BANDS, STAC_CFG

GBOX = GeoBox.from_bbox((-20, -10, 20, 10), "epsg:3857", shape=(200, 400))


def test_mdparse_config() -> None:
    assert MDParseConfig() == MDParseConfig()
    assert MDParseConfig.from_dict({}) == MDParseConfig()
    assert MDParseConfig.from_dict({}, "cc") == MDParseConfig()
    assert MDParseConfig().extra_coords == ()
    assert MDParseConfig().extra_dims == {}

    cfg = {
        "assets": {"visual": {"data_type": "uint8", "dims": ["y", "x", "rgb"]}},
        "dims": {"rgb": 3},
        "coords": {"rgb": ["r", "g", "b"]},
    }
    assert MDParseConfig.from_dict(cfg) == MDParseConfig.from_dict({"*": cfg}, "cc")
    assert MDParseConfig.from_dict(cfg) == MDParseConfig.from_dict({"cc": cfg}, "cc")
    assert MDParseConfig() == MDParseConfig.from_dict({"cc": cfg}, "not-in-cfg")
    assert MDParseConfig.from_dict(cfg) == MDParseConfig.from_dict(cfg, "irrelevant")

    cfg = MDParseConfig.from_dict(cfg)
    assert cfg.extra_dims == {"rgb": 3}
    assert cfg.extra_coords == (FixedCoord("rgb", ["r", "g", "b"]),)


def test_is_raster_data(sentinel_stac_ms: pystac.item.Item) -> None:
    item = sentinel_stac_ms
    assert "B01" in item.assets
    assert "B02" in item.assets

    assert is_raster_data(item.assets["B01"])

    # check case when roles are missing
    item.assets["B02"].roles = None
    assert is_raster_data(item.assets["B02"])


def test_eo3_grids(sentinel_stac_ms: pystac.item.Item) -> None:
    item0 = sentinel_stac_ms

    item = item0.clone()
    assert item.collection_id == "sentinel-2-l2a"

    data_bands = {
        name: asset
        for name, asset in item.assets.items()
        if is_raster_data(asset, check_proj=True)
    }

    grids, b2g = compute_eo3_grids(data_bands)
    assert set(grids) == set("default g20 g60".split(" "))
    assert set(grids) == set(b2g.values())
    assert set(b2g) == set(data_bands)

    # test the case where there are different shapes for the same gsd
    # clashing grid names should be resolved
    ProjectionExtension.ext(item.assets["B01"]).shape = (100, 200)  # type: ignore
    grids, b2g = compute_eo3_grids(data_bands)
    assert b2g["B01"] != b2g["B02"]

    # More than 1 CRS should work
    item = item0.clone()
    ProjectionExtension.ext(item.assets["B01"]).epsg = 3857
    assert ProjectionExtension.ext(item.assets["B01"]).epsg == 3857

    data_bands = {k: item.assets[k] for k in data_bands}
    grids, b2g = compute_eo3_grids(data_bands)
    assert b2g["B01"] != b2g["B02"]
    crs = grids[b2g["B01"]].crs
    assert crs is not None
    assert crs.epsg == 3857


def test_asset_geobox(sentinel_stac: pystac.item.Item) -> None:
    item0 = sentinel_stac
    item = item0.clone()
    asset = item.assets["B01"]
    geobox = asset_geobox(asset)
    assert geobox.shape == (1830, 1830)

    # Tests non-affine transofrm ValueError
    item = item0.clone()
    asset = item.assets["B01"]
    ProjectionExtension.ext(asset).transform[-1] = 2  # type: ignore
    with pytest.raises(ValueError):
        asset_geobox(asset)

    # Tests wrong-sized transform transofrm ValueError
    item = item0.clone()
    asset = item.assets["B01"]
    ProjectionExtension.ext(asset).transform = [1, 1, 2]
    with pytest.raises(ValueError):
        asset_geobox(asset)

    # Test missing transform transofrm ValueError
    item = item0.clone()
    asset = item.assets["B01"]
    ProjectionExtension.ext(asset).transform = None
    with pytest.raises(ValueError):
        asset_geobox(asset)

    # Test no proj extension case
    item = item0.clone()
    item.stac_extensions = []
    asset = item.assets["B01"]
    with pytest.raises(ValueError):
        asset_geobox(asset)


def test_has_proj_ext(sentinel_stac_ms_no_ext: pystac.item.Item) -> None:
    assert has_proj_ext(sentinel_stac_ms_no_ext) is False


def test_band_metadata_from_raster_ext_v1(
    sentinel_stac_ms_with_raster_ext: pystac.item.Item,
) -> None:
    item = sentinel_stac_ms_with_raster_ext.clone()
    assert has_raster_ext(item) is True
    asset = item.assets["SCL"]
    bm = band_metadata(asset, RasterBandMetadata("uint16", 0, "1"))
    assert bm == [RasterBandMetadata("uint8", 0, "1")]

    # Test multiple bands per asset produce multiple outputs
    asset.extra_fields["raster:bands"].append({"nodata": -10})
    bm = band_metadata(asset, RasterBandMetadata("uint16", 0, "1"))
    assert bm == [
        RasterBandMetadata("uint8", 0, "1"),
        RasterBandMetadata(data_type="uint16", nodata=-10, units="1"),
    ]


def test_band_metadata_for_cdse_item(sentinel_stac_cdse: pystac.item.Item) -> None:
    item = sentinel_stac_cdse.clone()
    assert item.to_dict()["stac_version"] == "1.1.0"
    assert (
        "https://stac-extensions.github.io/raster/v2.0.0/schema.json"
        in item.stac_extensions
    )
    dummy_default = RasterBandMetadata("float32", None, "1")

    b04_asset = item.assets["B04_10m"]
    b04_bm = band_metadata(b04_asset, dummy_default)
    assert b04_bm == [RasterBandMetadata("uint16", 0, "1")]

    # SCL_20m has no bands attr for some reason, assume 1
    scl_asset = item.assets["SCL_20m"]
    scl_bm = band_metadata(scl_asset, dummy_default)
    assert scl_bm == [RasterBandMetadata("uint8", 0, "1")]

    # TCI
    tci_asset = item.assets["TCI_60m"]
    tci_bm = band_metadata(tci_asset, dummy_default)
    assert tci_bm == [RasterBandMetadata("uint8", 0, "1")] * 3


def test_band_metadata_from_common_metadata() -> None:
    asset_base = {
        "href": "https://example.com/asset.tif",
        "type": "image/tiff; application=geotiff; profile=cloud-optimized",
        "title": "Raster ext v2 asset",
    }
    default_bm = RasterBandMetadata("uint16", 0, "1")

    # data values directly in asset
    asset1 = {**asset_base, "nodata": 0, "data_type": "uint8", "unit": "m2/m2"}
    bm = band_metadata(pystac.Asset.from_dict(asset1), default_bm)
    assert bm == [RasterBandMetadata(data_type="uint8", nodata=0, units="m2/m2")]

    # data values only in bands
    asset2 = {
        **asset_base,
        "bands": [
            {"nodata": 1, "data_type": "int16", "unit": "u1"},
            {"nodata": 255, "data_type": "int8", "unit": "u2"},
        ],
    }
    bm = band_metadata(pystac.Asset.from_dict(asset2), default_bm)
    assert bm == [
        RasterBandMetadata(data_type="int16", nodata=1, units="u1"),
        RasterBandMetadata(data_type="int8", nodata=255, units="u2"),
    ]

    # data values in asset and bands
    asset3 = {
        **asset_base,
        "data_type": "float32",
        "unit": "u1",
        "bands": [
            {"nodata": -999, "unit": "u2"},
            {"eo:cloud_cover": 50.0},
        ],
    }
    bm = band_metadata(pystac.Asset.from_dict(asset3), default_bm)
    assert bm == [
        RasterBandMetadata(data_type="float32", nodata=-999, units="u2"),
        RasterBandMetadata(data_type="float32", nodata=0, units="u1"),
    ]

    # has bands but no data values
    asset4 = {
        **asset_base,
        "bands": [
            {"name": "band0"},
            {"name": "band1"},
        ],
    }
    bm = band_metadata(pystac.Asset.from_dict(asset4), default_bm)
    assert bm == [default_bm] * 2

    # data values in item props
    item1 = pystac.item.Item.from_dict(
        {
            "type": "Feature",
            "stac_version": "1.1.0",
            "id": "example-item-1",
            "geometry": "null",
            "properties": {"datetime": "2026-06-23T15:00:00.000Z", "nodata": 254},
            "links": [],
            "assets": {
                "asset4": {
                    **asset_base,
                    "data_type": "uint8",
                    "unit": "u",
                    "bands": [{"name": "band1"}, {"name": "band2"}],
                }
            },
        }
    )
    bm = band_metadata(item1.assets["asset4"], default_bm)
    assert bm == [RasterBandMetadata(data_type="uint8", nodata=254, units="u")] * 2

    # stac v1.1.0 with no data values and raster ext v1
    item2 = pystac.item.Item.from_dict(
        {
            "type": "Feature",
            "stac_version": "1.1.0",
            "id": "example-item-2",
            "geometry": "null",
            "properties": {"datetime": "2026-06-23T15:00:00.000Z"},
            "links": [],
            "assets": {
                "asset5": {
                    **asset_base,
                    "bands": [{"name": "B04"}, {"name": "B03"}],
                    "raster:bands": [
                        {
                            "scale": 0.0001,
                            "offset": -0.1,
                            "data_type": "int8",
                            "nodata": 125,
                            "unit": "deg",
                        }
                    ],
                }
            },
        }
    )
    bm = band_metadata(item2.assets["asset5"], default_bm)
    assert bm == [RasterBandMetadata(data_type="int8", nodata=125, units="deg")]

    # stac v1.1.0 mixed with raster ext v1
    item3 = pystac.item.Item.from_dict(
        {
            "type": "Feature",
            "stac_version": "1.1.0",
            "id": "example-item-3",
            "geometry": "null",
            "properties": {"datetime": "2026-06-23T15:00:00.000Z", "nodata": 254},
            "links": [],
            "assets": {
                "asset6": {
                    **asset_base,
                    "data_type": "uint8",
                    "unit": "u",
                    "bands": [{"name": "B04"}],
                    "raster:bands": [
                        {"scale": 0.0001, "offset": -0.1, "data_type": "int8"}
                    ],
                }
            },
        }
    )
    bm = band_metadata(item3.assets["asset6"], default_bm)
    assert bm == [RasterBandMetadata(data_type="uint8", nodata=254, units="u")]


def test_is_raster_data_more() -> None:
    def _a(href="http://example.com/", **kw):
        return pystac.asset.Asset(href, **kw)

    assert is_raster_data(_a(media_type="image/jpeg")) is True
    assert is_raster_data(_a(media_type="image/jpeg", roles=["data"])) is True
    assert is_raster_data(_a(media_type="image/jpeg", roles=["overview"])) is False
    assert is_raster_data(_a(media_type="image/jpeg", roles=["thumbnail"])) is False

    # no media type defined
    assert is_raster_data(_a(roles=["data"])) is True
    assert is_raster_data(_a(roles=["metadata"])) is False
    assert is_raster_data(_a(roles=["custom-22"])) is False

    # based on extension
    assert is_raster_data(_a(href="/foo.tif")) is True
    assert is_raster_data(_a(href="/foo.tiff")) is True
    assert is_raster_data(_a(href="/foo.TIF")) is True
    assert is_raster_data(_a(href="/foo.TIFF")) is True
    assert is_raster_data(_a(href="/foo.jpeg")) is True
    assert is_raster_data(_a(href="/foo.jpg")) is True


def test_extract_md(sentinel_stac_ms: pystac.item.Item) -> None:
    item0 = sentinel_stac_ms
    item = pystac.Item.from_dict(item0.to_dict())

    assert item.collection_id in STAC_CFG

    md = extract_collection_metadata(item, STAC_CFG)

    assert md.name == "sentinel-2-l2a"

    assert set(md.all_bands) == S2_ALL_BANDS

    # check defaults were set
    for b in ["B01", "B02", "B03"]:
        bk: tuple[str, int] = (b, 1)
        assert md.bands[bk].data_type == "uint16"
        assert md.bands[bk].nodata == 0
        assert md.bands[bk].units == "1"

    assert md.bands[("SCL", 1)].data_type == "uint8"
    assert md.bands[("visual", 1)].data_type == "uint8"

    # check aliases configuration
    assert md.aliases["rededge"] == [("B05", 1), ("B06", 1), ("B07", 1), ("B8A", 1)]
    assert md.aliases["rededge1"] == [("B05", 1)]
    assert md.aliases["rededge2"] == [("B06", 1)]
    assert md.aliases["rededge3"] == [("B07", 1)]

    # check without config
    md = extract_collection_metadata(item)

    for band in md.bands.values():
        assert band.data_type == "float32"
        assert band.nodata is None
        assert band.units == "1"

    # Test that multiple CRSs per item work
    item = pystac.Item.from_dict(item0.to_dict())
    ProjectionExtension.ext(item.assets["B01"]).epsg = 3857
    assert ProjectionExtension.ext(item.assets["B01"]).crs_string == "EPSG:3857"
    md = extract_collection_metadata(item, NO_WARN_CFG)
    assert md.band2grid["B01"] != md.band2grid["B02"]

    # Test no-collection name item
    item = pystac.Item.from_dict(item0.to_dict())
    item.collection_id = None
    md = extract_collection_metadata(item, NO_WARN_CFG)
    assert md.name == "_"


def test_parse_item_with_plugin() -> None:
    item = pystac.item.Item.from_dict(
        {
            "type": "Feature",
            "id": "some-item",
            "collection": "c",
            "properties": {"datetime": "2022-02-02T00:00:00Z"},
            "geometry": None,
            "links": [],
            "assets": {
                "AA": {
                    "href": "http://example.com/items/b1.nc",
                    "type": "application/x-netcdf",
                    "roles": ["data"],
                }
            },
            "stac_version": "1.0.0",
            "stac_extensions": [""],
        }
    )
    group_md = RasterGroupMetadata(
        bands={
            ("AA", 1): RasterBandMetadata("uint8", 0, "1", dims=("y", "x", "b")),
            ("AA", 2): RasterBandMetadata("float32"),
        },
        aliases={"b1": [("AA", 1)], "b2": [("AA", 2)]},
        extra_dims={"b": 3},
        extra_coords=[FixedCoord("b", ["r", "g", "b"])],
    )
    md_plugin = FakeMDPlugin(group_md, {"foo": "bar"})

    pit = parse_item(item, md_plugin=md_plugin)
    assert isinstance(pit, ParsedItem)
    assert pit.collection["b1"].data_type == "uint8"
    assert pit.collection["b1"].dims == ("y", "x", "b")
    assert pit.collection["b2"].data_type == "float32"
    assert pit["b1"].driver_data == {"foo": "bar"}
    assert pit["b2"].driver_data == {"foo": "bar"}
    assert pit["b1"].subdataset is None
    assert pit["b2"].subdataset is None

    md_plugin = FakeMDPlugin(group_md, {"foo": "bar"}, add_subdataset=True)
    pit = parse_item(item, md_plugin=md_plugin)
    assert isinstance(pit, ParsedItem)
    assert pit.collection["b1"].data_type == "uint8"
    assert pit["b1"].driver_data == {"foo": "bar", "subdataset": "AA"}
    assert pit["b1"].subdataset == "AA"
    assert pit["b2"].subdataset == "AA"


def test_noassets_case(no_bands_stac) -> None:
    md = extract_collection_metadata(no_bands_stac)
    assert len(md.bands) == 0


def test_partial_proj_fallback(partial_proj_stac: pystac.item.Item) -> None:
    # Regression test for https://github.com/opendatacube/odc-stac/issues/251
    # Item declares proj extension but assets don't have proj:shape/transform
    item = partial_proj_stac
    assert has_proj_ext(item) is True

    # Extract collection metadata - should fall back to has_proj=False
    md = extract_collection_metadata(item)
    assert len(md.bands) > 0, "Should have found data bands with fallback"
    assert md.has_proj is False, "Should have fallen back to has_proj=False"

    # Parse item - should successfully extract bands
    parsed = parse_item(item, md)
    assert len(parsed.bands) == len(item.assets), "All assets should be parsed as bands"
    # Verify bands are parsed correctly
    for asset_name in item.assets:
        assert (asset_name, 1) in parsed.bands, f"Asset {asset_name} should be in bands"


@pytest.mark.parametrize("new_band_first", [False, True])
def test_new_band_without_proj_data(
    partial_proj_stac: pystac.item.Item, new_band_first: bool
) -> None:
    # Items declare proj extension but have no proj:shape/transform,
    # one of them has a band that the other one lacks
    item = partial_proj_stac
    item_extra = item.clone()
    item_extra.assets["extra"] = next(iter(item.assets.values())).clone()
    items = [item_extra, item] if new_band_first else [item, item_extra]

    parsed = dict(zip([it is item_extra for it in items], parse_items(items)))

    assert ("extra", 1) in parsed[True].bands
    assert ("extra", 1) not in parsed[False].bands
    assert len(parsed[True].bands) == len(parsed[False].bands) + 1


def test_extract_md_raster_ext(
    sentinel_stac_ms_with_raster_ext: pystac.item.Item,
) -> None:
    item = sentinel_stac_ms_with_raster_ext

    md = extract_collection_metadata(item, STAC_CFG)

    assert md.aliases["red"] == [("B04", 1), ("visual", 1)]
    assert md.aliases["green"] == [("B03", 1), ("visual", 2)]
    assert md.aliases["blue"] == [("B02", 1), ("visual", 3)]


def test_parse_item(sentinel_stac_ms: pystac.item.Item) -> None:
    item0 = sentinel_stac_ms
    item = pystac.Item.from_dict(item0.to_dict())

    md = extract_collection_metadata(item, STAC_CFG)

    xx = parse_item(item, md)
    assert xx.datetime_range == (None, None)
    assert xx.datetime == item.datetime
    assert xx.nominal_datetime == item.datetime

    assert all(band in md for band in S2_ALL_BANDS)
    assert all((band, 1) in md for band in S2_ALL_BANDS)
    assert item not in xx

    assert set(n for n, _ in xx.bands) == S2_ALL_BANDS
    assert isinstance(xx["B02"], RasterSource)
    assert isinstance(xx["B01"], RasterSource)
    assert isinstance(xx["B05"], RasterSource)
    assert xx["B02"].geobox is not None
    assert xx["B02"] is xx[("B02", 1)]
    assert xx["B02"] is xx["B02.1"]
    assert xx.get("B02", None) is xx["B02.1"]

    assert xx.geoboxes() == xx.geoboxes(list(S2_ALL_BANDS))
    assert xx.geoboxes(["B02", "B03"]) == (xx["B02"].geobox,)
    assert xx.geoboxes(["B01", "B02", "B03"]) == (
        xx["B02"].geobox,
        xx["B01"].geobox,
    )
    assert xx.geoboxes() == (
        xx["B02"].geobox,  # 10m
        xx["B05"].geobox,  # 20m
        xx["B01"].geobox,  # 60m
    )

    (yy,) = list(parse_items(iter([item]), STAC_CFG))
    assert xx == yy

    # Test missing band case
    item = pystac.Item.from_dict(item0.to_dict())
    item.assets.pop("B01")
    xx = parse_item(item, md)
    assert "B01" not in xx
    assert xx.get("B01", None) is None


def test_parse_item_raster_ext(
    sentinel_stac_ms_with_raster_ext: pystac.item.Item,
) -> None:
    item = sentinel_stac_ms_with_raster_ext
    parsed = parse_item(item)
    assert isinstance(parsed[("visual", 2)], RasterSource)
    assert isinstance(parsed["visual.2"], RasterSource)
    assert isinstance(parsed[("visual", 3)], RasterSource)
    assert isinstance(parsed["visual.3"], RasterSource)
    assert parsed[("visual", 2)].band == 2
    assert parsed["visual.2"].band == 2
    assert parsed[("visual", 3)] is parsed["visual.3"]

    for (band, idx), b in parsed.bands.items():
        assert isinstance(b, RasterSource)
        assert idx == b.band
        assert band in S2_ALL_BANDS


@pytest.mark.xfail
def test_parse_no_absolute_href(relative_href_only: pystac.item.Item) -> None:
    # Currently pystac never returns `None` from attached asset
    # see: https://github.com/stac-utils/pystac/issues/754
    item = relative_href_only
    assert item.get_self_href() is None
    for asset in item.assets.values():
        assert pystac.utils.is_absolute_href(asset.href) is False
        assert asset.get_absolute_href() is None  # <<< asserts here, but shouldn't

    with pytest.raises(ValueError):
        _ = parse_item(item, extract_collection_metadata(item))


def test_parse_item_no_proj(sentinel_stac_ms: pystac.item.Item) -> None:
    item0 = sentinel_stac_ms
    item = pystac.Item.from_dict(item0.to_dict())
    item.stac_extensions.remove(ProjectionExtension.get_schema_uri())
    assert has_proj_ext(item) is False

    md = extract_collection_metadata(item, STAC_CFG)

    xx = parse_item(item, md)
    for band in xx.bands.values():
        assert isinstance(band, RasterSource)
        assert band.geobox is None

    assert xx.geoboxes() == ()

    assert _auto_load_params([xx] * 3) is None


def test_accessories_preserved(ga_landsat_stac: pystac.item.Item) -> None:
    item0 = ga_landsat_stac
    item = pystac.Item.from_dict(item0.to_dict())

    md = extract_collection_metadata(item, STAC_CFG)

    xx = parse_item(item, md)
    assert len(xx.accessories) == 3
    assert xx.accessories.get("thumbnail:nbart")
    assert xx.accessories.get("checksum:sha1")
    assert xx.accessories.get("metadata:processor")
    assert xx.strip().accessories == {}


@pytest.fixture
def parsed_item_s2(sentinel_stac_ms: pystac.item.Item):
    (item,) = parse_items([sentinel_stac_ms], STAC_CFG)
    yield item


def test_auto_load_params(parsed_item_s2: ParsedItem) -> None:
    xx = parsed_item_s2
    assert len(xx.geoboxes()) == 3
    crs = xx.geoboxes()[0].crs

    assert isinstance(xx["B01"], RasterSource)
    assert isinstance(xx["B02"], RasterSource)
    assert isinstance(xx["B05"], RasterSource)

    _gbox_10m = xx["B02"].geobox
    _gbox_20m = xx["B05"].geobox
    _gbox_60m = xx["B01"].geobox
    assert _gbox_10m is not None
    assert _gbox_20m is not None
    assert _gbox_60m is not None
    _10m = _gbox_10m.resolution
    _20m = _gbox_20m.resolution
    _60m = _gbox_60m.resolution
    _edge = AnchorEnum.EDGE

    assert _10m.xy == (10, -10)
    assert _20m.xy == (20, -20)
    assert _60m.xy == (60, -60)

    assert _auto_load_params([]) is None
    assert _auto_load_params([xx]) == (crs, _10m, _edge, _gbox_10m)
    assert _auto_load_params([xx] * 3) == (crs, _10m, _edge, _gbox_10m)

    assert _auto_load_params([xx], ["B01"]) == (crs, _60m, _edge, _gbox_60m)
    assert _auto_load_params([xx] * 3, ["B01", "B05", "B06"]) == (
        crs,
        _20m,
        _edge,
        _gbox_20m,
    )
    assert _auto_load_params([xx] * 3, ["B01", "B04"]) == (crs, _10m, _edge, _gbox_10m)


def test_norm_geom(gpd_iso3) -> None:
    g = geom.box(0, -1, 10, 1, "epsg:4326")

    assert _normalize_geometry(g) is g
    assert _normalize_geometry(g.geom) == g
    assert _normalize_geometry(g.json) == g

    assert _normalize_geometry(g.geojson()) == g
    assert (
        _normalize_geometry(dict(type="FeatureCollection", features=[g.geojson()])) == g
    )

    g = gpd_iso3("AUS")
    assert g.crs == "epsg:4326"
    assert _normalize_geometry(g).crs == "epsg:4326"

    g = gpd_iso3("AUS", "epsg:3577")
    assert g.crs == "epsg:3577"
    assert _normalize_geometry(g).crs == "epsg:3577"

    with pytest.raises(ValueError):
        _ = _normalize_geometry({})  # not a valid geojson

    with pytest.raises(ValueError):
        _ = _normalize_geometry(object())  # Can't interpret value as geometry


def test_output_geobox(gpd_iso3, parsed_item_s2: ParsedItem) -> None:
    au = gpd_iso3("AUS", "epsg:3577")

    gbox = output_geobox([], geopolygon=au, resolution=100, crs="epsg:3857")
    assert gbox is not None
    assert gbox.crs == "epsg:3857"
    assert gbox.resolution.xy == (100, -100)

    # default CRS to that of the polygon
    gbox = output_geobox([], geopolygon=au, resolution=100)
    assert gbox is not None
    assert gbox.crs == "epsg:3577"
    assert gbox.resolution.xy == (100, -100)

    gbox = output_geobox([parsed_item_s2], geopolygon=au, resolution=100)
    assert gbox is not None
    assert gbox.crs == parsed_item_s2.crs()
    assert gbox.resolution.xy == (100, -100)

    gbox = output_geobox([parsed_item_s2])
    assert gbox is not None
    assert gbox.crs == parsed_item_s2.crs()
    assert gbox.resolution.xy == (10, -10)

    # like/gbox
    assert output_geobox([], geobox=gbox) == gbox
    assert output_geobox([], like=gbox) == gbox
    assert output_geobox([], like=xr_zeros(gbox[:10, :20])) == gbox[:10, :20]

    # no resolution/crs
    assert output_geobox([], bbox=(0, 1, 2, 3)) is None
    assert output_geobox([], bbox=(0, 1, 2, 3), resolution=10) is None
    assert output_geobox([], bbox=(0, 1, 2, 3), crs="epsg:4326") is None

    # lon-lat/x-y/bbox
    gbox = GeoBox.from_bbox((0, -10, 100, 25), resolution=1)
    assert gbox.boundingbox == (0, -10, 100, 25)
    bbox = gbox.boundingbox

    assert gbox == output_geobox(
        [],
        x=bbox.range_x,
        y=bbox.range_y,
        resolution=gbox.resolution,
        crs=gbox.crs,
    )

    assert gbox == output_geobox(
        [],
        lon=bbox.range_x,
        lat=bbox.range_y,
        resolution=gbox.resolution,
        crs=gbox.crs,
    )

    assert gbox == output_geobox(
        [],
        bbox=bbox.bbox,
        resolution=gbox.resolution,
        crs=gbox.crs,
    )

    assert gbox == output_geobox(
        [],
        bbox=bbox.bbox,
        resolution=gbox.resolution,
        crs=gbox.crs,
        align=0,
    )


def test_output_geobox_from_items() -> None:
    cc = 0

    def mk_item(gbox: GeoBox, time="2020-01-10"):
        nonlocal cc
        cc = cc + 1
        return mk_parsed_item(
            [b_("b1", geobox=gbox), b_("b2", geobox=gbox)], time, id=f"item-{cc}"
        )

    gboxes = [GBOX, GBOX.left, GBOX.right.pad(3)]

    gbox = output_geobox([mk_item(gbox) for gbox in gboxes])
    assert gbox is not None
    assert gbox.crs == GBOX.crs
    assert geobox_union_conservative(gboxes) == gbox


@pytest.mark.parametrize(
    "kw",
    [
        # not enough args
        {"x": (0, 10)},
        {"y": (0, 10)},
        {"lon": (0, 1)},
        {"lat": (0, 1)},
        {"x": (0, 1), "y": (1, 2)},
        # too many args
        {"lat": (0, 1), "lon": (1, 2), "x": (3, 4), "y": (5, 6)},
        {"lat": (0, 1), "lon": (1, 2), "bbox": (0, 1, 2, 3)},
        {"lat": (0, 1), "lon": (1, 2), "geopolygon": geom.box(0, 0, 1, 1, "epsg:4326")},
        {"bbox": (0, 0, 1, 1), "geopolygon": geom.box(0, 0, 1, 1, "epsg:4326")},
        # bad args
        {"like": object()},
    ],
)
def test_output_gbox_bads(kw) -> None:
    with pytest.raises(ValueError):
        _ = output_geobox([], **kw)


def test_mk_parsed_item() -> None:
    fmt = "%Y-%m-%d"
    item = mk_parsed_item(
        [b_("b1"), b_("b2")],
        "2020-01-10",
        start_datetime="2020-01-01",
        end_datetime="2020-01-31",
    )

    assert item.datetime is not None
    assert item.datetime.strftime(fmt) == "2020-01-10"
    assert item.datetime_range[0] is not None
    assert item.datetime_range[0].strftime(fmt) == "2020-01-01"
    assert item.datetime_range[1] is not None
    assert item.datetime_range[1].strftime(fmt) == "2020-01-31"
    assert item.geometry is None
    assert item.crs() is None
    assert item.collection.has_proj is False

    assert set(item.bands) == set([("b1", 1), ("b2", 1)])
    assert item["b1"].uri.endswith("b1.tif")

    item = mk_parsed_item(
        [b_("b1"), b_("b2")],
        datetime=None,
        start_datetime="2020-01-01",
        end_datetime="2020-01-31",
    )

    assert item.datetime is None
    assert item.datetime_range[0] is not None
    assert item.datetime_range[0].strftime(fmt) == "2020-01-01"
    assert item.datetime_range[1] is not None
    assert item.datetime_range[1].strftime(fmt) == "2020-01-31"

    item = mk_parsed_item(
        [b_("b1"), b_("b2")],
        "2020-01-10",
        start_datetime="2020-01-01",
        end_datetime=None,
    )
    assert item.datetime is not None
    assert item.datetime.strftime(fmt) == "2020-01-10"
    assert item.datetime_range[0] is not None
    assert item.datetime_range[0].strftime(fmt) == "2020-01-01"
    assert item.datetime_range[1] is None

    gbox = GeoBox.from_bbox((-20, -10, 20, 10), "epsg:3857", shape=(200, 400))
    item = mk_parsed_item(
        [b_("b1", geobox=gbox), b_("b2", geobox=gbox)],
        "2020-01-10",
    )
    assert item.geometry is not None
    assert item.geometry.crs == "epsg:4326"
    assert item.crs() == "epsg:3857"
    assert item.geoboxes() == (gbox,)
    assert item.collection.has_proj is True


@pytest.mark.parametrize(
    "parsed_item",
    [
        mk_parsed_item(
            [b_("band")],
            None,
            start_datetime="2020-01-01",
            end_datetime="2021-12-31T23:59:59.9999999Z",
        ),
        mk_parsed_item([b_("b1"), b_("b2", nodata=10)], "2020-01-01"),
        mk_parsed_item(
            [
                b_("b1", dtype="float32", geobox=GBOX),
                b_("b2", nodata=10, geobox=GBOX),
            ],
            "2020-01-01",
        ),
        mk_parsed_item(
            [
                b_("b1", dtype="float32", geobox=GBOX),
                b_("b2", dtype="int32", nodata=-99, geobox=GBOX.zoom_out(2)),
            ],
            "2020-01-01",
            start_datetime="2020-01-01",
            end_datetime="2021-12-31T23:59:59.9999999Z",
            href="file:///date/item/1.json",
        ),
    ],
)
def test_round_trip(parsed_item: ParsedItem) -> None:
    item = to_stac_item(parsed_item)
    md = extract_collection_metadata(item)

    assert parsed_item.collection == md
    assert parsed_item == parse_item(item, md)


def test_usgs_v1_1_1_aliases(usgs_landsat_stac_v1_1_1: pystac.Item) -> None:
    parsed_item = next(parse_items([usgs_landsat_stac_v1_1_1]))
    collection = parsed_item.collection
    assert collection.aliases == {
        "B1": [("blue", 1)],
        "B2": [("green", 1)],
        "B3": [("red", 1)],
        "B4": [("nir08", 1)],
        "B5": [("swir16", 1)],
        "B7": [("swir22", 1)],
    }


def test_most_common_gbox() -> None:
    gbox = GeoBox.from_bbox((0, 0, 100, 200), resolution=10, crs=3857)
    assert _most_common_gbox(
        [gbox, gbox.center_pixel, gbox[:1, :1], gbox.zoom_out(1.3)]
    ) == (
        gbox.crs,
        gbox.resolution,
        AnchorEnum.EDGE,
        None,
    )
    # not enough consensus for anchor
    # fallback to EDGE aligned
    assert _most_common_gbox(
        [
            gbox.translate_pix(-0.3, -0.2),
            gbox.center_pixel.translate_pix(-0.1, -0.4),
            gbox.zoom_out(1.3),
            gbox.to_crs(4326),
        ],
        1 / 4 + 0.1,
    ) == (
        gbox.crs,
        gbox.resolution,
        AnchorEnum.EDGE,
        None,
    )

    # CENTER
    gbox = GeoBox.from_bbox(
        (0, 0, 100, 200), resolution=10, crs=3857, anchor=AnchorEnum.CENTER
    )
    assert _most_common_gbox(
        [gbox, gbox.center_pixel, gbox[:1, :1], gbox.zoom_out(1.3)]
    ) == (
        gbox.crs,
        gbox.resolution,
        AnchorEnum.CENTER,
        None,
    )
