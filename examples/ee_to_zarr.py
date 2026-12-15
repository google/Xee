# Copyright 2023 Google LLC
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
r"""Exports EE ImageCollections to Zarr using Xarray-Beam."""

import logging

from absl import app
from absl import flags
import apache_beam as beam
import xarray as xr
import xarray_beam as xbeam
from xee import helpers
import shapely

import ee


logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


_INPUT = flags.DEFINE_string(
    'input', '', help='The input Earth Engine ImageCollection.'
)
_CRS = flags.DEFINE_string(
    'crs',
    'EPSG:4326',
    help='Coordinate Reference System for output Zarr.',
)
_SCALE = flags.DEFINE_float(
    'scale', 0.25, help='Scale factor in degrees for output Zarr.'
)
_TARGET_CHUNKS = flags.DEFINE_string(
    'target_chunks',
    '',
    help=(
        'Output chunk sizes as comma-separated dimension=size pairs, e.g. '
        '--target_chunks=time=6. Omitted dimensions retain their input chunk '
        'sizes. Use -1 for a single chunk along a dimension.'
    ),
)
_OUTPUT = flags.DEFINE_string('output', '', help='The output zarr path.')
_RUNNER = flags.DEFINE_string('runner', None, help='beam.runners.Runner')


# Borrowed from the xbeam examples:
# https://github.com/google/xarray-beam/blob/4f4fcb965a65b5d577601af311d0e0142ee38076/examples/xbeam_rechunk.py#L41
def _parse_chunks_str(chunks_str: str) -> dict[str, int]:
  if not chunks_str:
    return {}
  chunks = {}
  parts = chunks_str.split(',')
  for part in parts:
    k, v = part.split('=')
    chunks[k] = int(v)
  return chunks


def main(argv: list[str]) -> None:
  assert _INPUT.value, 'Must specify --input'
  assert _OUTPUT.value, 'Must specify --output'

  source_chunks = {'time': 24}
  target_chunks = dict(source_chunks, **_parse_chunks_str(_TARGET_CHUNKS.value))

  ee_init_kwargs = {'opt_url': 'https://earthengine-highvolume.googleapis.com'}
  ee.Initialize(**ee_init_kwargs)

  # Define grid parameters
  # Create a global geometry (-180 to 180 longitude, -90 to 90 latitude)
  global_geom = shapely.geometry.box(-180, -90, 180, 90)

  # Use grid_scale to define pixel size - fit_geometry will calculate the shape
  grid_params = helpers.fit_geometry(
      geometry=global_geom,
      grid_crs=_CRS.value,
      grid_scale=(
          _SCALE.value,
          -_SCALE.value,
      ),  # negative y-scale for north-up orientation
  )

  ds = xr.open_dataset(
      _INPUT.value,
      engine='ee',
      ee_init_if_necessary=True,
      ee_init_kwargs=ee_init_kwargs,
      **grid_params,
  )
  with beam.Pipeline(runner=_RUNNER.value, argv=argv) as pipeline:
    (
        xbeam.Dataset.from_xarray(ds, source_chunks, pipeline=pipeline)
        .rechunk(target_chunks)
        .to_zarr(_OUTPUT.value)
    )


if __name__ == '__main__':
  app.run(main)
