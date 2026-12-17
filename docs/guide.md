# User Guide

This guide collects practical workflows. For underlying theory see [Core Concepts](concepts.md). For a minimal setup see the [Quickstart](quickstart.md).

```{admonition} Where do these parameters come from?
:class: tip

All examples in this guide ultimately call `xr.open_dataset(..., engine='ee')`.
Use [Open Dataset Reference](open_dataset.md) for the complete parameter list,
defaults, and runtime behavior.
```

## Match Source Grid

Use `helpers.extract_grid_params` to mirror the dataset's native projection & resolution.

```python
import ee, xarray as xr
from xee import helpers

ic = ee.ImageCollection('ECMWF/ERA5_LAND/MONTHLY_AGGR')
grid_params = helpers.extract_grid_params(ic)
ds = xr.open_dataset(ic, engine='ee', **grid_params)
```

## Fit Area of Interest (AOI) to a Shape

Derive a grid that covers an AOI with a fixed pixel count (resolution floats).

```python
import shapely
from xee import helpers

aoi = shapely.geometry.box(113.33, -43.63, 153.56, -10.66) # Australia
grid_params = helpers.fit_geometry(
    geometry=aoi,
    grid_crs='EPSG:4326',
    grid_shape=(256, 256)
)

ds = xr.open_dataset('ee://ECMWF/ERA5_LAND/MONTHLY_AGGR', engine='ee', **grid_params)
```

## Fit Area of Interest (AOI) to a Scale (Resolution)

Fix physical pixel size; grid dimensions derived from AOI extent.

```python
aoi = shapely.geometry.box(113.33, -43.63, 153.56, -10.66) # Australia
grid_params = helpers.fit_geometry(
    geometry=aoi,
    geometry_crs='EPSG:4326',       # CRS of the input geometry
    grid_crs='EPSG:32662',          # Target CRS in meters (Plate Carrée)
    grid_scale=(10000, -10000)      # Define a 10km pixel size
)

ds = xr.open_dataset('ee://ECMWF/ERA5_LAND/MONTHLY_AGGR', engine='ee', **grid_params)
```

## Using an Earth Engine Geometry as the AOI

`fit_geometry` accepts `ee.Geometry` directly and auto-converts it to shapely
via `getInfo()` (with retries configurable via `getinfo_kwargs`). Coordinates
are treated as planar edges in `geometry_crs`, which defaults to `'EPSG:4326'`;
if an `ee.Geometry` uses another CRS, pass matching `geometry_crs` or call
`.transform(..., maxError=1)` first.

```python
import ee
import xarray as xr
from xee import helpers

aoi_ee = ee.Geometry.Rectangle([113.33, -43.63, 153.56, -10.66])
grid_params = helpers.fit_geometry(
    geometry=aoi_ee,
    grid_crs='EPSG:4326',
    grid_shape=(256, 256),
)

ds = xr.open_dataset(
    'ee://ECMWF/ERA5_LAND/MONTHLY_AGGR', engine='ee', **grid_params
)
```

**Important:** If you have an `ee.Feature`, `ee.FeatureCollection`, `ee.Image`,
or `ee.ImageCollection`, extract the geometry first (calling `.geometry()` on a
large or multi-projection collection can be slow or require `maxError`):

```python
aoi_feature = ee.Feature(...)
# Correct - Extracting the geometry
grid_params = helpers.fit_geometry(
    geometry=aoi_feature.geometry(),
    grid_crs='EPSG:4326',
    grid_shape=(256, 256),
)

# Incorrect - Passing the feature directly
grid_params = helpers.fit_geometry(geometry=aoi_feature, ...)
```

If you prefer to convert to shapely explicitly or need the shapely geometry
elsewhere:

```python
import shapely

aoi_shapely = shapely.geometry.shape(aoi_ee.getInfo())
grid_params = helpers.fit_geometry(
    geometry=aoi_shapely,
    grid_crs='EPSG:4326',
    grid_shape=(256, 256),
)
```

Unsupported inputs (or geometries whose GeoJSON cannot be converted) raise a
`TypeError`. Empty geometries or CRS mismatches with `geometry_crs` raise a
`ValueError`.

## Custom Region at Source Resolution

Fit an AOI but keep original pixel size.

```python
# 1. Get the original grid parameters from the target ImageCollection
ic = ee.ImageCollection('ECMWF/ERA5_LAND/MONTHLY_AGGR')
source_params = helpers.extract_grid_params(ic)

# 2. Extract the source CRS and scale
source_crs = source_params['crs']
source_transform = source_params['crs_transform']
source_scale = (source_transform[0], source_transform[4]) # (x_scale, y_scale)

# 3. Use the source parameters to fit the grid to a specific geometry
aoi = shapely.geometry.box(113.33, -43.63, 153.56, -10.66) # Australia
final_grid_params = helpers.fit_geometry(
    geometry=aoi,
    geometry_crs='EPSG:4326',
    grid_crs=source_crs,
    grid_scale=source_scale
)

# 4. Open the dataset with the final, combined parameters
ds = xr.open_dataset(ic, engine='ee', **final_grid_params)
```

## Manual Override

Direct specification for reproducibility / alignment with external rasters.

```python
# Manually define a 512x512 pixel grid with 1-degree pixels in EPSG:4326
manual_crs = 'EPSG:4326'
manual_transform = (0.1, 0, -180.05, 0, -0.1, 90.05) # Values are in degrees
manual_shape = (512, 512)

ds = xr.open_dataset('ee://ECMWF/ERA5_LAND/MONTHLY_AGGR', engine='ee', crs=manual_crs, crs_transform=manual_transform, shape_2d=manual_shape)
```

## Pre-Processed ImageCollection

Apply server-side operations before opening for efficiency.

```python
# Define an AOI as a shapely object for the helper function
sf_aoi_shapely = shapely.geometry.Point(-122.4, 37.7).buffer(0.2)
# Create an ee.Geometry from the shapely object for server-side filtering
coords = list(sf_aoi_shapely.exterior.coords)
sf_aoi_ee = ee.Geometry.Polygon(coords)

# Define a function to calculate NDVI and add it as a band
def add_ndvi(image):
    # Landsat 9 SR bands: NIR = B5, Red = B4
    ndvi = image.normalizedDifference(['SR_B5', 'SR_B4']).rename('NDVI')
    return image.addBands(ndvi)

# Build the pre-processed collection
processed_collection = (ee.ImageCollection('LANDSAT/LC09/C02/T1_L2')
    .filterDate('2024-06-01', '2024-09-01')
    .filterBounds(sf_aoi_ee)
    .map(add_ndvi)
    .select(['NDVI']))

# Define the output grid using a helper
grid_params = helpers.fit_geometry(
    geometry=sf_aoi_shapely,
    grid_crs='EPSG:32610',     # Target CRS in meters (UTM Zone 10N)
    grid_scale=(30, -30)       # Use Landsat's 30m resolution
)

# Open the fully processed collection
ds = xr.open_dataset(processed_collection, engine='ee', **grid_params)
```

## Single Image

```python
img = ee.Image('ECMWF/ERA5_LAND/MONTHLY_AGGR/202501')
grid_params = helpers.extract_grid_params(img)
ds = xr.open_dataset(img, engine='ee', **grid_params)
```

## Visualize a Time Slice

Requires `matplotlib` (`pip install matplotlib`).

```python

# First, open a dataset using one of the methods above
aoi = shapely.geometry.box(113.33, -43.63, 153.56, -10.66) # Australia
grid_params = helpers.fit_geometry(
    geometry=aoi,
    grid_crs='EPSG:4326',
    grid_shape=(256, 256)
)
ds = xr.open_dataset('ECMWF/ERA5_LAND/MONTHLY_AGGR', engine='ee', **grid_params)

# Select the 2m air temperature for the first time step
temp_slice = ds['temperature_2m'].isel(time=0)

# Plot the data
temp_slice.plot()
```

## Configure Retries

Xee supports configurable retries for two paths:

- Pixel reads via `getitem_kwargs`
- Metadata `getInfo()` calls via `getinfo_kwargs`

```python
import ee
import xarray as xr
from xee import helpers

ic = ee.ImageCollection('ECMWF/ERA5_LAND/MONTHLY_AGGR')

# Optional: tune helper metadata fetch retries.
grid_params = helpers.extract_grid_params(
    ic,
    getinfo_kwargs={'max_retries': 8, 'initial_delay': 1000},
)

ds = xr.open_dataset(
    ic,
    engine='ee',
    **grid_params,
    getitem_kwargs={'max_retries': 8, 'initial_delay': 500},
    getinfo_kwargs={'max_retries': 8, 'initial_delay': 1000},
)
```

Defaults:

- `getitem_kwargs`: `max_retries=6`, `initial_delay=500` ms
- `getinfo_kwargs`: `max_retries=6`, `initial_delay=1000` ms

## Using Xee with Dask

Pass `chunks` to `xr.open_dataset(..., engine='ee')` to load Earth Engine data
as Dask-backed arrays for parallel, lazy computation. Both plain asset IDs and
`ee://...` URIs are accepted.

When using Dask's default threaded scheduler (without `dask.distributed`), tasks
run in your current Python process where Earth Engine is already initialized:

```python
import ee
import shapely
import xarray as xr
from xee import helpers

# Use the high-volume endpoint for stored collections.
# Omit opt_url (standard endpoint) for computed collections.
ee.Initialize(
    project='YOUR-PROJECT-ID',
    opt_url='https://earthengine-highvolume.googleapis.com',
)

aoi = shapely.geometry.box(113.33, -43.63, 153.56, -10.66)
grid_params = helpers.fit_geometry(
    geometry=aoi,
    grid_crs='EPSG:4326',
    grid_shape=(256, 256),
)

ds = xr.open_dataset(
    'ee://ECMWF/ERA5_LAND/MONTHLY_AGGR',
    engine='ee',
    **grid_params,
    chunks={'time': 12},
)
```

For a `dask.distributed` cluster, each worker process runs independently and
must initialize Earth Engine with valid credentials. You can either enable
Xee's built-in worker initialization or register a `WorkerPlugin`.

### Built-in worker initialization

Set `ee_init_if_necessary=True` and pass `ee_init_kwargs` so workers initialize
Earth Engine automatically when needed. Workers must already have credentials
available (Application Default Credentials, service-account credentials, or
local `earthengine authenticate`). For lazy, picklable credentials, pass a
zero-argument `credentials_function` inside `ee_init_kwargs` (it cannot be
combined with `credentials`):

```python
from dask.distributed import Client
import ee
import xarray as xr
from xee import helpers

if __name__ == '__main__':
  client = Client(n_workers=4)

  ee.Initialize(
      project='YOUR-PROJECT-ID',
      opt_url='https://earthengine-highvolume.googleapis.com',
  )
  ic = ee.ImageCollection('ECMWF/ERA5_LAND/MONTHLY_AGGR')
  grid_params = helpers.extract_grid_params(ic)

  ds = xr.open_dataset(
      ic,
      engine='ee',
      **grid_params,
      chunks={'time': 12},
      ee_init_if_necessary=True,
      ee_init_kwargs={
          'project': 'YOUR-PROJECT-ID',
          'opt_url': 'https://earthengine-highvolume.googleapis.com',
      },
  )
```

Note that built-in worker initialization currently emits an Application Default
Credentials warning even when `credentials_function` or `credentials` is passed,
and runs without a thread lock inside the per-task `ThreadPoolExecutor` on the
first chunk. Use a `WorkerPlugin` below if you want eager, single-threaded
initialization when each worker starts.

### WorkerPlugin initialization

If you need custom credential handling or want to initialize Earth Engine once
when each worker starts, register a `dask.distributed.WorkerPlugin`:

```python
from dask.distributed import Client, WorkerPlugin
import ee
import shapely
import xarray as xr
from xee import helpers


class EEPlugin(WorkerPlugin):
  """Initialize Earth Engine once on each Dask worker."""

  def __init__(self, **ee_init_kwargs):
    self.ee_init_kwargs = ee_init_kwargs

  def setup(self, worker):
    del worker  # Unused.
    if not ee.data.is_initialized():
      ee.Initialize(**self.ee_init_kwargs)


if __name__ == '__main__':
  client = Client(n_workers=4)
  client.register_plugin(
      EEPlugin(
          project='YOUR-PROJECT-ID',
          opt_url='https://earthengine-highvolume.googleapis.com',
      )
  )

  ee.Initialize(
      project='YOUR-PROJECT-ID',
      opt_url='https://earthengine-highvolume.googleapis.com',
  )

  aoi = shapely.geometry.box(113.33, -43.63, 153.56, -10.66)
  grid_params = helpers.fit_geometry(
      geometry=aoi,
      grid_crs='EPSG:4326',
      grid_scale=(0.25, -0.25),
  )

  ds = xr.open_dataset(
      'ECMWF/ERA5_LAND/MONTHLY_AGGR',
      engine='ee',
      **grid_params,
      chunks={'time': 12},
  )
```

Avoid calling `ee.Authenticate()` inside `setup()`, since interactive browser or
token prompts are not available in worker processes. Configure Application
Default Credentials, service-account credentials, or local
`earthengine authenticate` on the workers beforehand.

For worker concurrency, `ThreadPoolExecutor` scaling, and quota tuning, see
[Performance & Limits](performance.md). For full parameter details, see
[Open Dataset Reference](open_dataset.md).

## Further Resources

- [Core Concepts](concepts.md)
- [Performance & Limits](performance.md)
- [FAQ](faq.md)
- Repository examples (legacy pre-v0.1.0, update in progress):
    <https://github.com/google/Xee/tree/main/examples>
