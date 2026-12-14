.. highlight:: python

Loading from STAC GeoParquet
############################

``odc-stac`` focuses on turning STAC metadata into :py:class:`xarray.Dataset`
cubes, leaving catalog querying to dedicated STAC GeoParquet tools such as
``rustac``, DuckDB, PyArrow, or GeoPandas.

Installation
************

Passing STAC item dictionaries or GeoJSON ``FeatureCollection``\s works out of
the box with no additional dependencies.

To pass a ``pandas.DataFrame``, ``geopandas.GeoDataFrame``, or Apache Arrow
table/stream (``__arrow_c_stream__``), install the ``geoparquet`` extra:

.. code-block:: bash

   pip install 'odc-stac[geoparquet]'


Recipes
*******

1. ``rustac.DuckdbClient`` (item dicts)
=======================================

``rustac.DuckdbClient`` pushes spatial, temporal, and CQL2 attribute filters
down to Parquet row groups and returns STAC item dictionaries that can be passed
directly to :py:func:`odc.stac.load` (no ``stac-geoparquet`` extra required):

.. code-block:: python

   import rustac
   import odc.stac

   url = "https://data.source.coop/ausantarctic/ghrsst-mur-v2/ghrsst-mur-v2.parquet"

   items = rustac.DuckdbClient().search(
       url,
       datetime="2025-01-01/2025-01-31",
       bbox=[140, -45, 155, -35],
   )

   ds = odc.stac.load(
       items,
       bands=["analysed_sst"],
       chunks={"longitude": 4000, "latitude": 4000, "time": 1},
   )


2. DuckDB SQL to Arrow stream (zero-copy)
=========================================

Any object implementing the Arrow PyCapsule stream protocol
(``__arrow_c_stream__``)—including DuckDB relations, ``pyarrow.Table``,
``pyarrow.RecordBatchReader``, and Polars DataFrames—can be passed directly
to :py:func:`odc.stac.load` when ``stac-geoparquet`` is installed:

.. code-block:: python

   import duckdb
   import odc.stac

   rel = duckdb.sql(
       """
       SELECT *
       FROM read_parquet('catalog.parquet')
       WHERE "eo:cloud_cover" < 20
         AND datetime BETWEEN '2024-06-01' AND '2024-06-30'
       """
   )

   ds = odc.stac.load(
       rel,
       bands=["red", "green", "blue"],
       chunks={"x": 2048, "y": 2048},
   )


3. GeoPandas ``GeoDataFrame``
=============================

When working with a local or filtered :class:`geopandas.GeoDataFrame`, pass the
filtered DataFrame directly to :py:func:`odc.stac.load`:

.. code-block:: python

   import geopandas as gpd
   import odc.stac

   gdf = gpd.read_parquet("catalog.parquet")
   subset = gdf[gdf["eo:cloud_cover"] < 10]

   ds = odc.stac.load(
       subset,
       bands=["red", "green", "blue"],
       chunks={"x": 2048, "y": 2048},
   )


Metadata helpers
****************

:py:func:`odc.stac.parse_items`, :py:func:`odc.stac.parse_item`, and
:py:func:`odc.stac.extract_collection_metadata` also accept STAC item
dictionaries, and :py:func:`odc.stac.parse_items` accepts ``GeoDataFrame`` and
Arrow stream inputs as well.
