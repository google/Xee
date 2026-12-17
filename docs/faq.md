---
title: FAQ
---

# FAQ

## Why is the y-scale negative?
North-up raster conventions define the origin at the top-left so rows increase downward; a negative y-scale encodes that orientation. Some EE projections use positive y-scale (bottom-left origin). Matching source grid preserves orientation.

## How do I pick between `grid_shape` and `grid_scale`?
Use `grid_shape` when a fixed pixel width/height is required (e.g., ML model inputs). Use `grid_scale` when the physical resolution matters (e.g., aligning with 30 m Landsat data).

## I get 429 quota errors. What do I do?
Reduce parallelism (fewer Dask workers), narrow the AOI or time range, combine server-side operations before opening, or switch to the standard endpoint for computed collections.

Xee also exposes retry controls for both pixel fetches and metadata `getInfo()`
calls. For example:

```python
import xarray as xr

ds = xr.open_dataset(
    'ee://ECMWF/ERA5_LAND/MONTHLY_AGGR',
    engine='ee',
    crs='EPSG:4326',
    crs_transform=(0.25, 0, -180, 0, -0.25, 90),
    shape_2d=(1440, 720),
    getitem_kwargs={
        'max_retries': 8,
        'initial_delay': 500,
    },
    getinfo_kwargs={
        'max_retries': 8,
        'initial_delay': 1000,
    },
)
```

Defaults are:

- `getitem_kwargs`: `max_retries=6`, `initial_delay=500` ms
- `getinfo_kwargs`: `max_retries=6`, `initial_delay=1000` ms

`helpers.extract_grid_params(...)` and `helpers.fit_geometry(...)` (when
passing an `ee.Geometry`) also support `getinfo_kwargs` if metadata calls
need tuning under quota pressure.

## Can I open a computed `ee.ImageCollection`?
Yes. Build the collection with filtering / mapping functions, then pass the resulting collection object directly to `xr.open_dataset(..., engine='ee')` with grid parameters.

## How do I reproduce the same grid later?
Store `crs`, `crs_transform`, and `shape_2d` in metadata or write a helper that re-derives them from the same AOI using `fit_geometry`. Manual override is fine for archival reproducibility.

## How can I export to Zarr?
Use Xarray's `.to_zarr()` on a materialized dataset or see the examples in `examples/` (e.g., Earth Engine to Zarr pipeline). For very large pipelines consider Xarray-Beam.

## Why did dimension ordering change?
To align with CF conventions (`[time, y, x]`) and reduce the need for transposes in plotting / interoperability.

## I'm seeing empty arrays / NaNs.
Your AOI may fall outside the dataset extent or the CRS mismatch caused an unexpected reprojection. Try matching source grid first to confirm availability.

## Do I need shapely geometries?
`fit_geometry` accepts **shapely geometries** or **ee.Geometry** only. Shapely
is convenient for client-side reprojection and area reasoning. If you have an
`ee.Geometry`, it is auto-converted via `getInfo()` (with `geometry_crs`
defaulting to `'EPSG:4326'`).

If you have an `ee.Feature`, `ee.FeatureCollection`, `ee.Image`, or
`ee.ImageCollection`, call `.geometry()` first:
```python
# Correct
fit_geometry(geometry=ee_feature.geometry(), ...)

# Incorrect
fit_geometry(geometry=ee_feature, ...)
```

## `ds.to_netcdf()` fails with `ValueError: could not safely cast array from int64 to int32`
Xee time coordinates are stored as `int64` (nanoseconds since epoch). The `scipy` netCDF writer only supports netCDF3, which is limited to `int32`, so the write fails when `scipy` is the only available backend.

Xarray selects backends in order: `netcdf4 → h5netcdf → scipy`. If neither `netcdf4` nor `h5netcdf` is installed, `scipy` is used and the error occurs.

**Fix:** Install `netcdf4` or `h5netcdf`. Xarray will then prefer them automatically:

```bash
pip install netCDF4
# or
pip install h5netcdf
```

If both are installed and you want to be explicit about which one is used:

```python
ds.to_netcdf("out.nc", engine="netcdf4")
# or
ds.to_netcdf("out.nc", engine="h5netcdf")
```

Alternatively, use `.to_zarr()` instead — Zarr supports `int64` natively and requires no additional packages.
