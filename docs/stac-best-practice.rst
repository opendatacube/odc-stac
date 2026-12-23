Best Practices
##############

:mod:`odc.stac` can operate on STAC items with only minimal information present,
however user experience is best when following information is included:
``data_type`` and ``nodata`` from `Raster Extension`_, ``proj:{shape,transform,code}``
from `Projection Extension`_.

For a full list of understood extension elements see table below.

Use ``proj:code`` for new items following Projection Extension 1.2 or later;
``proj:epsg`` is deprecated in that version and removed in Extension 2.0.
``proj:epsg`` remains the field used by items following older Projection Extension
versions. ``odc-stac`` delegates CRS parsing to PySTAC and supports PySTAC
versions from 1.0.0; PySTAC added support for ``proj:code`` in 1.12.0. Upgrade
PySTAC to 1.12 or newer to load items that use ``proj:code``.

.. list-table::

   * - `Raster Extension`_
     -
   * - ``data_type``
     - used to determine output pixel type
   * - ``nodata``
     - used when combining multiple items into one raster plane
   * - ``unit``
     - passed on as an attribute
       (can be useful for further processing)
   * - *[planned]* ``scale``, ``offset``
     - currently ignored, but will be supported in the future

   * - `Projection Extension`_
     -
   * - ``proj:shape``
     - contains image size per asset
   * - ``proj:transform``
     - contains geo-registration per asset
   * - ``proj:code``
     - contains the native CRS as an authority and code string (for example, ``EPSG:32632``)
   * - ``proj:wkt2``, ``proj:projjson``
     - can be used instead of ``proj:code`` when no authority code is available
   * - `Electro Optical Extension`_
     -
   * - ``eo:bands.common_name``
     - used to assign an alias for a band
       (use ``red`` instead of ``B04``).


Assumptions
===========

Items from the same collection are assumed to have the same number and names of
bands, and bands are assumed to use the same ``data_type`` across the
collection.

It is assumed that Assets within a single Item share common native projection.

.. _`Raster Extension`: https://github.com/stac-extensions/raster
.. _`Projection Extension`: https://github.com/stac-extensions/projection
.. _`Electro Optical Extension`: https://github.com/stac-extensions/eo
