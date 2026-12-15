# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Helper functions for constructing pixel grid parameters for Xee.

These helpers produce the three required keyword arguments passed to
``xarray.open_dataset(..., engine='ee', **grid_params)``:

* ``crs`` – The target Coordinate Reference System.
* ``crs_transform`` – A 6-tuple affine transform (origin + scale) in CRS units.
* ``shape_2d`` – The (width, height) pixel shape of the output grid.

Two primary workflows:

1. :func:`extract_grid_params` – Match the *native* grid of an Earth Engine
  Image or ImageCollection.
2. :func:`fit_geometry` – Derive a grid that fits a user geometry using either
  an explicit pixel scale (``grid_scale``) or an explicit pixel shape
  (``grid_shape``).

All scale values must be expressed in the units of ``grid_crs``. For
geographic CRSs (e.g. ``EPSG:4326``) this is degrees. For projected CRSs (e.g.
UTM) this is meters.
"""

import math
from typing import Any, TypedDict, Union, cast

import affine
from pyproj import CRS
from pyproj import exceptions as pyproj_exceptions
from pyproj import Transformer
import shapely
from shapely.ops import transform
from xee import retries

import ee

TransformType = tuple[float, float, float, float, float, float]
ShapeType = tuple[int, int]
ScalingType = tuple[float, float]

GETINFO_KWARGS: dict[str, int] = dict(retries.DEFAULT_GETINFO_KWARGS)


class PixelGridParams(TypedDict):
  """TypedDict describing pixel grid parameters.

  - ``crs``: EPSG code or WKT for output grid CRS.
  - ``crs_transform``: 6-tuple affine transform ``(a, b, c, d, e, f)``:
      a = pixel width (x scale)
      b = row rotation (usually 0)
      c = x origin (upper-left x)
      d = column rotation (usually 0)
      e = pixel height (y scale, negative for north-up)
      f = y origin (upper-left y)
  - ``shape_2d``: ``(width, height)`` pixel counts.
  """

  crs: str
  crs_transform: TransformType
  shape_2d: ShapeType


def set_scale(
    crs_transform: TransformType,
    scaling: ScalingType,
) -> list:
  """Return a new CRS transform with updated scale components.

  Useful for adjusting an existing transform's pixel size while retaining its
  origin. A negative y scale preserves north-up orientation.

  Args:
    crs_transform: Existing 6-value transform tuple.
    scaling: ``(x_scale, y_scale)`` pair. ``y_scale`` may be negative for
      north-up images.

  Returns:
    A list of the 6 affine transform values with updated scale components.

  Raises:
    TypeError: If ``scaling`` is not a length-2 tuple.
  """
  crs_transform = list(crs_transform)  # pyrefly: ignore[bad-assignment]
  if isinstance(scaling, tuple) and len(scaling) == 2:
    x_scale, y_scale = scaling
    crs_transform[0] = x_scale  # pyrefly: ignore[unsupported-operation]
    crs_transform[4] = y_scale  # pyrefly: ignore[unsupported-operation]
  else:
    raise TypeError(f'Expected a tuple of length 2 for scaling, got {scaling}')
  affine_transform = affine.Affine(*crs_transform)
  return list(affine_transform)[:6]


def _check_geojson_crs(geojson: dict[str, Any], geometry_crs: str) -> None:
  """Raise ValueError if a GeoJSON CRS disagrees with geometry_crs."""
  crs_info = geojson.get('crs')
  if not isinstance(crs_info, dict):
    return
  props = crs_info.get('properties')
  if not isinstance(props, dict):
    return
  crs_name = props.get('name')
  if not isinstance(crs_name, str) or not crs_name.strip():
    return
  try:
    mismatch = CRS.from_user_input(crs_name) != CRS.from_user_input(
        geometry_crs
    )
  except pyproj_exceptions.CRSError:
    mismatch = crs_name.strip().casefold() != geometry_crs.strip().casefold()
  if mismatch:
    raise ValueError(
        f'ee.Geometry CRS {crs_name!r} does not match geometry_crs '
        f'{geometry_crs!r}. Pass geometry_crs={crs_name!r} or call '
        f'geometry.transform({geometry_crs!r}).'
    )


def _coerce_to_shapely_geometry(
    geometry: Union[shapely.geometry.base.BaseGeometry, ee.Geometry],
    *,
    geometry_crs: str = 'EPSG:4326',
    getinfo_kwargs: dict[str, int] | None = None,
) -> shapely.geometry.base.BaseGeometry:
  """Normalize a supported geometry input to a shapely geometry.

  Shapely geometries are returned unchanged. ``ee.Geometry`` inputs are fetched
  via ``getInfo()`` with retries and converted to shapely. Any other input
  raises a ``TypeError`` naming the expected types and guidance.

  Args:
    geometry: A shapely geometry or an ``ee.Geometry`` instance.
    geometry_crs: Expected CRS for ``geometry`` (used to catch mismatches when
      an ``ee.Geometry`` GeoJSON payload declares a ``crs``).
    getinfo_kwargs: Optional retry overrides forwarded to
      ``retries.robust_call`` when fetching ``ee.Geometry.getInfo()``.

  Returns:
    An equivalent shapely geometry.

  Raises:
    TypeError: If ``geometry`` is neither a shapely geometry nor an
      ``ee.Geometry``, or if the returned GeoJSON cannot be converted.
    ValueError: If the ``ee.Geometry`` is empty or its CRS does not match
      ``geometry_crs``.
  """
  if isinstance(geometry, shapely.geometry.base.BaseGeometry):
    return geometry

  if isinstance(geometry, ee.Geometry):
    resolved_getinfo_kwargs = {**GETINFO_KWARGS, **(getinfo_kwargs or {})}
    # NOTE: ``getInfo`` runs outside the try block so that genuine EE
    #       runtime errors propagate unchanged.
    geojson = retries.robust_call(
        geometry.getInfo,
        catch=ee.ee_exception.EEException,
        **resolved_getinfo_kwargs,
    )
    if not isinstance(geojson, dict):
      raise TypeError(
          'Expected ee.Geometry.getInfo() to return a GeoJSON dict, got '
          f'{type(geojson).__name__!r}.'
      )
    _check_geojson_crs(geojson, geometry_crs)

    try:
      shapely_geom = shapely.geometry.shape(geojson)
    except (
        AttributeError,
        KeyError,
        TypeError,
        ValueError,
        shapely.errors.GeometryTypeError,
    ) as e:
      raise TypeError(
          'Could not convert ee.Geometry GeoJSON '
          f"(type={geojson.get('type')!r}) to a shapely geometry: {e}"
      ) from e

    if shapely_geom.is_empty:
      raise ValueError('ee.Geometry is empty and cannot be used to fit a grid.')
    return shapely_geom

  raise TypeError(
      'fit_geometry expected a shapely geometry or ee.Geometry, but got '
      f'{type(geometry).__name__!r}. If using an ee.Feature, pass '
      'ee_feature.geometry(); otherwise convert to shapely explicitly.'
  )


def fit_geometry(
    geometry: Union[shapely.geometry.base.BaseGeometry, ee.Geometry],
    # All following parameters are keyword-only.
    *,
    geometry_crs: str = 'EPSG:4326',
    buffer: float = 0,
    grid_crs: str = 'EPSG:4326',
    grid_scale: ScalingType | None = None,
    grid_scale_digits: int | None = None,
    grid_shape: ShapeType | None = None,
    getinfo_kwargs: dict[str, int] | None = None,
) -> PixelGridParams:
  """Derive grid parameters that *cover* a geometry.

  You must specify exactly one of ``grid_scale`` (pixel size) or
  ``grid_shape`` (pixel count). When a scale is provided the output pixel
  shape is computed to fully cover the buffered geometry. When a shape is
  provided the scale is inferred uniformly over the geometry's bounding box.

  Args:
    geometry: Shapely geometry or ``ee.Geometry`` defining the area of interest
      (in ``geometry_crs`` units). An ``ee.Geometry`` is fetched via
      ``getInfo()`` and converted automatically; edges are treated as planar in
      ``geometry_crs``.
    geometry_crs: CRS of the input geometry (default ``'EPSG:4326'``). If an
      ``ee.Geometry`` declares a different CRS, pass matching ``geometry_crs``
      or call ``geometry.transform(...)`` first.
    buffer: Optional positive distance in CRS units to expand the geometry.
    grid_crs: Target CRS for the output grid.
    grid_scale: Optional ``(x_scale, y_scale)`` in ``grid_crs`` units. ``y`` may
      be negative for north-up orientation.
    grid_scale_digits: If provided with ``grid_shape`` workflow, round inferred
      scales to this number of decimal places.
    grid_shape: Optional ``(width, height)`` pixel count.
    getinfo_kwargs: Exponential backoff kwargs used for Earth Engine
      ``getInfo()`` retries when ``geometry`` is an ``ee.Geometry``. Supported
      keys are ``max_retries`` and ``initial_delay`` (milliseconds).

  Returns:
    ``PixelGridParams`` dictionary usable with ``xarray.open_dataset``.

  Raises:
    ValueError: If both or neither of ``grid_scale`` / ``grid_shape`` provided,
      or if an ``ee.Geometry`` is empty or mismatches ``geometry_crs``.
    TypeError: If ``grid_scale`` is malformed or ``geometry`` is unsupported.
  """

  if (grid_scale is None) == (grid_shape is None):
    raise ValueError(
        "Exactly one of 'grid_scale' or 'grid_shape' must be specified."
    )

  geometry = _coerce_to_shapely_geometry(
      geometry,
      geometry_crs=geometry_crs,
      getinfo_kwargs=getinfo_kwargs,
  )

  transformer = Transformer.from_crs(
      crs_from=geometry_crs, crs_to=grid_crs, always_xy=True
  )
  reprojected_geometry = transform(transformer.transform, geometry)
  if buffer and buffer > 0:
    buffered_geom = reprojected_geometry.buffer(buffer)
  else:
    buffered_geom = reprojected_geometry
  x_min, y_min, x_max, y_max = buffered_geom.bounds

  if grid_scale:
    if isinstance(grid_scale, tuple) and len(grid_scale) == 2:
      x_scale, y_scale = grid_scale
    else:
      raise TypeError(
          f'Expected a tuple of length 2 for grid_scale, got {grid_scale}'
      )

    # REVERTED to the more direct and robust shape calculation.
    x_shape = int(math.ceil(x_max / x_scale) - math.floor(x_min / x_scale))
    y_shape = int(
        math.ceil(y_max / abs(y_scale)) - math.floor(y_min / abs(y_scale))
    )
  else:  # grid_shape is not None
    x_shape, y_shape = grid_shape  # pyrefly: ignore[not-iterable]
    x_scale = (x_max - x_min) / x_shape
    y_scale = -(y_max - y_min) / y_shape

    if grid_scale_digits:
      x_scale = round(x_scale, grid_scale_digits)
      y_scale = round(y_scale, grid_scale_digits)

  grid_x_min = math.floor(x_min / x_scale) * x_scale
  grid_y_max = math.ceil(y_max / abs(y_scale)) * abs(y_scale)

  affine_transform = affine.Affine.translation(
      grid_x_min, grid_y_max
  ) * affine.Affine.scale(x_scale, y_scale)

  crs_transform = cast(TransformType, tuple(affine_transform[:6]))

  return dict(
      crs=grid_crs, crs_transform=crs_transform, shape_2d=(x_shape, y_shape)
  )


def extract_grid_params(
    ee_obj: Union[ee.Image, ee.ImageCollection],
    getinfo_kwargs: dict[str, int] | None = None,
) -> PixelGridParams:
  """Return native pixel grid parameters for an EE Image or ImageCollection.

  For an ImageCollection, the first image's first band's grid definition is
  used. This matches Earth Engine's internal representation and lets you
  "match source grid" without having to inspect projection metadata manually.

  Args:
    ee_obj: ``ee.Image`` or ``ee.ImageCollection`` instance.
    getinfo_kwargs: Exponential backoff kwargs used for Earth Engine
      ``getInfo()`` retries. Supported keys are ``max_retries`` and
      ``initial_delay`` (milliseconds).

  Returns:
    ``PixelGridParams`` mapping the native CRS, transform, and dimensions.

  Raises:
    TypeError: If ``ee_obj`` is not a supported EE type.
  """

  if isinstance(ee_obj, ee.Image):
    img_obj = ee_obj
  elif isinstance(ee_obj, ee.ImageCollection):
    img_obj = ee_obj.first()
  else:
    raise TypeError(
        f'Expected ee.Image or ee.ImageCollection, got {type(ee_obj)}'
    )

  resolved_getinfo_kwargs = {**GETINFO_KWARGS, **(getinfo_kwargs or {})}
  info = retries.robust_call(
      lambda: img_obj.select(0).getInfo(),
      catch=ee.ee_exception.EEException,
      **resolved_getinfo_kwargs,
  )
  first_band_info = info['bands'][0]

  return dict(
      crs=first_band_info['crs'],
      crs_transform=tuple(first_band_info['crs_transform']),
      shape_2d=tuple(first_band_info['dimensions']),
  )
