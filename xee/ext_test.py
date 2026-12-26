"""Xee Unit Tests."""

import time
from unittest import mock
from absl.testing import absltest
from absl.testing import parameterized
import affine
import numpy as np
import shapely
import xarray
from xarray.core import indexing
import xee
from xee import ext
from xee import helpers
from xee import retries


class EEStoreStandardDatatypesTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name='int8',
          dtype=np.dtype('int8'),
          expected_chunks={'index': 48, 'width': 1024, 'height': 512},
      ),
      dict(
          testcase_name='int32',
          dtype=np.dtype('int32'),
          expected_chunks={'index': 48, 'width': 512, 'height': 256},
      ),
      dict(
          testcase_name='int64',
          dtype=np.dtype('int64'),
          expected_chunks={'index': 48, 'width': 256, 'height': 256},
      ),
      dict(
          testcase_name='float32',
          dtype=np.dtype('float32'),
          expected_chunks={'index': 48, 'width': 512, 'height': 256},
      ),
      dict(
          testcase_name='float64',
          dtype=np.dtype('float64'),
          expected_chunks={'index': 48, 'width': 256, 'height': 256},
      ),
      dict(
          testcase_name='complex64',
          dtype=np.dtype('complex64'),
          expected_chunks={'index': 48, 'width': 256, 'height': 256},
      ),
  )
  def test_auto_chunks__handles_standard_dtypes(self, dtype, expected_chunks):
    self.assertEqual(
        xee.EarthEngineStore._auto_chunks(dtype.itemsize),
        expected_chunks,
        '%r fails.' % dtype,
    )


class EEStoreTest(parameterized.TestCase):

  def test_auto_chunks__handles_range_of_dtype_sizes(self):
    dt = 0
    try:
      for dt in range(1, 1024):
        _ = xee.EarthEngineStore._auto_chunks(dt)
    except ValueError:
      self.fail(f'Could not handle data type size {dt}.')

  def test_auto_chunks__matches_observed_values(self):
    observed_results = {
        1: 50331648,
        2: 37748736,
        4: 31457280,
        8: 28311552,
        16: 26738688,
        32: 25952256,
        64: 25559040,
        128: 25362432,
        256: 25264128,
        512: 25214976,
    }

    for dtype_bytes, expected_bytes in observed_results.items():
      chunks = xee.EarthEngineStore._auto_chunks(dtype_bytes)
      actual_bytes = np.prod(list(chunks.values())) * (
          dtype_bytes + 1
      )  # added +1 to account for the mask byte
      self.assertEqual(
          expected_bytes,
          actual_bytes,
          f'dtype_bytes: {dtype_bytes}, Expected: {expected_bytes}, '
          f'Actual: {actual_bytes}, Chunks: {chunks}',
      )

  def test_exceeding_byte_limit__raises_error(self):
    dtype_size = 8
    # does not fail
    chunks = {'index': 48, 'width': 256, 'height': 256}
    ext._check_request_limit(chunks, dtype_size, xee.REQUEST_BYTE_LIMIT)

    # fails
    chunks = {'index': 1024, 'width': 1024, 'height': 1024}
    with self.assertRaises(ValueError):
      ext._check_request_limit(chunks, dtype_size, xee.REQUEST_BYTE_LIMIT)

  @mock.patch.object(
      ext.EarthEngineStore,
      'get_info',
      new_callable=mock.PropertyMock,
  )
  def test_init_with_affine_transform(self, mock_get_info):
    """Test that an affine.Affine object can be passed for crs_transform."""
    mock_get_info.return_value = {
        'size': 1,
        'props': {},
        'first': {
            'bands': [
                {
                    'id': 'b1',
                    'data_type': {'type': 'PixelType', 'precision': 'float'},
                }
            ]
        },
    }
    transform_tuple = (1.0, 0.0, -180.0, 0.0, -1.0, 90.0)
    transform_affine = affine.Affine(*transform_tuple)

    store = xee.EarthEngineStore(
        image_collection=mock.MagicMock(),
        crs='EPSG:4326',
        crs_transform=transform_affine,
        shape_2d=(360, 180),
    )

    self.assertIsInstance(store.crs_transform, tuple)
    self.assertEqual(store.crs_transform, transform_tuple)
    self.assertEqual(store.scale_x, 1.0)
    self.assertEqual(store.scale_y, -1.0)
    self.assertEqual(store.scale, 1.0)

  @mock.patch.object(
      ext.EarthEngineStore,
      'get_info',
      new_callable=mock.PropertyMock,
  )
  def test_project(self, mock_get_info):
    """Test that the project method correctly calculates the grid."""
    mock_get_info.return_value = {
        'size': 1,
        'props': {},
        'first': {
            'bands': [
                {
                    'id': 'b1',
                    'data_type': {'type': 'PixelType', 'precision': 'float'},
                }
            ]
        },
    }
    transform_tuple = (0.25, 0.0, -180.0, 0.0, -0.5, 90.0)
    store = xee.EarthEngineStore(
        image_collection=mock.MagicMock(),
        crs='EPSG:4326',
        crs_transform=transform_tuple,
        shape_2d=(1440, 720),
    )

    bbox = (10, 20, 30, 40)  # x_start, y_start, x_end, y_end
    grid = store.project(bbox)

    self.assertEqual(grid['dimensions']['width'], 20)
    self.assertEqual(grid['dimensions']['height'], 20)
    self.assertEqual(grid['crsCode'], 'EPSG:4326')
    # Check that the translation is correct: c + (x_start * a), f + (y_start * e)
    self.assertAlmostEqual(
        grid['affineTransform']['translateX'], -180.0 + (10 * 0.25)
    )
    self.assertAlmostEqual(
        grid['affineTransform']['translateY'], 90.0 + (20 * -0.5)
    )

  @mock.patch.object(
      ext.EarthEngineStore,
      'get_info',
      new_callable=mock.PropertyMock,
  )
  def test_init_with_tuple_transform(self, mock_get_info):
    """Test that a tuple object can be passed for crs_transform."""
    # Setup the mock_get_info.return_value just like in the other test
    mock_get_info.return_value = {
        'size': 1,
        'props': {},
        'first': {
            'bands': [
                {
                    'id': 'b1',
                    'data_type': {'type': 'PixelType', 'precision': 'float'},
                }
            ]
        },
    }
    transform_tuple = (1.0, 0.0, -180.0, 0.0, -1.0, 90.0)

    # Pass the tuple directly
    store = xee.EarthEngineStore(
        image_collection=mock.MagicMock(),
        crs='EPSG:4326',
        crs_transform=transform_tuple,
        shape_2d=(360, 180),
    )

    # Assert that the tuple was stored correctly
    self.assertEqual(store.crs_transform, transform_tuple)

  def test_init_with_invalid_transform_type(self):
    """Test that a TypeError is raised for invalid crs_transform types."""
    with self.assertRaises(TypeError):
      # Pass a list, which is an invalid type
      invalid_transform = [1.0, 0.0, -180.0, 0.0, -1.0, 90.0]
      xee.EarthEngineStore(
          image_collection=mock.MagicMock(),
          crs='EPSG:4326',
          crs_transform=invalid_transform,
          shape_2d=(360, 180),
      )

  @mock.patch.object(
      ext.EarthEngineStore,
      'get_info',
      new_callable=mock.PropertyMock,
  )
  def test_getinfo_kwargs_defaults_and_overrides(self, mock_get_info):
    mock_get_info.return_value = {
        'size': 1,
        'props': {},
        'first': {
            'bands': [{
                'id': 'b1',
                'data_type': {'type': 'PixelType', 'precision': 'float'},
            }]
        },
    }

    default_store = xee.EarthEngineStore(
        image_collection=mock.MagicMock(),
        crs='EPSG:4326',
        crs_transform=(1.0, 0.0, -180.0, 0.0, -1.0, 90.0),
        shape_2d=(360, 180),
    )
    self.assertEqual(default_store.getinfo_kwargs['initial_delay'], 1000)
    self.assertEqual(default_store.getinfo_kwargs['max_retries'], 6)

    configured_store = xee.EarthEngineStore(
        image_collection=mock.MagicMock(),
        crs='EPSG:4326',
        crs_transform=(1.0, 0.0, -180.0, 0.0, -1.0, 90.0),
        shape_2d=(360, 180),
        getinfo_kwargs={'max_retries': 9},
    )
    self.assertEqual(configured_store.getinfo_kwargs['initial_delay'], 1000)
    self.assertEqual(configured_store.getinfo_kwargs['max_retries'], 9)

  @mock.patch.object(retries, 'robust_call', autospec=True)
  @mock.patch.object(ext.ee, 'List')
  @mock.patch.object(ext.ee, 'Reducer')
  def test_get_info_uses_retry_settings(
      self, mock_reducer, mock_ee_list, mock_robust_call
  ):
    store = object.__new__(xee.EarthEngineStore)
    store.image_collection = mock.MagicMock()
    store.primary_dim_property = 'system:time_start'
    store.getinfo_kwargs = {'max_retries': 9, 'initial_delay': 1200}
    mock_reducer.toList.return_value.repeat.return_value = mock.MagicMock()

    mock_ee_list.return_value.getInfo.return_value = [
        1,
        {},
        {
            'bands': [{
                'id': 'b1',
                'data_type': {'type': 'PixelType', 'precision': 'float'},
            }]
        },
        (['id-1'], [123456]),
    ]
    mock_robust_call.side_effect = lambda fn, **kwargs: fn()

    info = store.get_info

    kwargs = mock_robust_call.call_args.kwargs
    self.assertEqual(kwargs['catch'], ext.ee.ee_exception.EEException)
    self.assertEqual(kwargs['max_retries'], 9)
    self.assertEqual(kwargs['initial_delay'], 1200)
    self.assertEqual(info['size'], 1)
    mock_ee_list.return_value.getInfo.assert_called_once_with()

  def test_entrypoint_open_dataset_forwards_getinfo_kwargs(self):
    class FakeImageCollection:
      pass

    fake_ic = FakeImageCollection()
    with (
        mock.patch.object(ext.ee, 'ImageCollection', FakeImageCollection),
        mock.patch.object(
            ext.ee.data, 'getUserAgent', return_value=f'Xee/{ext.__version__}'
        ),
        mock.patch.object(
            ext.EarthEngineStore, 'open', autospec=True
        ) as mock_store_open,
        mock.patch.object(
            ext.backends_store, 'StoreBackendEntrypoint', autospec=True
        ),
    ):
      ext.EarthEngineBackendEntrypoint().open_dataset(
          fake_ic,
          crs='EPSG:4326',
          crs_transform=(1.0, 0.0, -180.0, 0.0, -1.0, 90.0),
          shape_2d=(360, 180),
          getinfo_kwargs={'max_retries': 8, 'initial_delay': 1500},
      )

    self.assertEqual(
        mock_store_open.call_args.kwargs['getinfo_kwargs'],
        {'max_retries': 8, 'initial_delay': 1500},
    )


class ParseEEInitKwargsTest(absltest.TestCase):

  def test_parse_ee_init_kwargs__empty(self):
    self.assertDictEqual(ext._parse_ee_init_kwargs(None), {})

  def test_parse_ee_init_kwargs__credentials(self):
    self.assertDictEqual(
        ext._parse_ee_init_kwargs(
            {
                'credentials': 'foo',
                'other': 'bar',
            }
        ),
        {
            'credentials': 'foo',
            'other': 'bar',
        },
    )

  def test_parse_ee_init_kwargs__credentials_function(self):
    self.assertDictEqual(
        ext._parse_ee_init_kwargs(
            {
                'credentials_function': lambda: 'foo',
                'other': 'bar',
            }
        ),
        {
            'credentials': 'foo',
            'other': 'bar',
        },
    )

  def test_parse_ee_init_kwargs__credentials_and_credentials_function(self):
    with self.assertRaises(ValueError):
      ext._parse_ee_init_kwargs(
          {
              'credentials': 'foo',
              'credentials_function': lambda: 'foo',
              'other': 'bar',
          }
      )


class GridHelpersTest(absltest.TestCase):
  """Test grid helper functions that do not require GEE access."""

  def test_set_scale(self):
    """Test that the scale values of the CRS transform can be updated."""
    crs_transform = [1, 0, 100, 0, 5, 200]
    scaling = (123, 456)
    crs_transform_new = helpers.set_scale(crs_transform, scaling)
    np.testing.assert_allclose(crs_transform_new, [123, 0, 100, 0, 456, 200])

  def test_fit_geometry_specify_scale(self):
    """Test generating grid parameters to match a geometry, specifying the scale."""
    grid_dict = helpers.fit_geometry(
        geometry=shapely.Polygon([(10.1, 10.1), (10.1, 10.9), (11.9, 10.1)]),
        grid_crs='EPSG:4326',
        grid_scale=(0.5, -0.5),
    )
    self.assertEqual(
        grid_dict['crs_transform'],
        (0.5, 0.0, 10.0, 0.0, -0.5, 11.0),
    )
    self.assertEqual(grid_dict['shape_2d'], (4, 2))

  def test_fit_geometry_specify_scale_scalar_fails(self):
    """Test that a scalar grid_scale raises a TypeError."""
    with self.assertRaises(TypeError):
      helpers.fit_geometry(
          geometry=shapely.Polygon([(10.1, 10.1), (10.1, 10.9), (11.9, 10.1)]),
          grid_crs='EPSG:4326',
          grid_scale=0.5,  # A scalar should fail
      )

  def test_fit_geometry_specify_scale_positive_y(self):
    """Test fit_geometry with an explicit positive y-scale."""
    grid_dict = helpers.fit_geometry(
        geometry=shapely.Polygon([(10.1, 10.1), (10.1, 10.9), (11.9, 10.1)]),
        grid_crs='EPSG:4326',
        grid_scale=(0.5, 0.5),  # Note the positive y-scale
    )
    # The transform should now reflect the positive y-scale.
    self.assertEqual(
        grid_dict['crs_transform'], (0.5, 0.0, 10.0, 0.0, 0.5, 11.0)
    )
    self.assertEqual(grid_dict['shape_2d'], (4, 2))

  def test_fit_geometry_specify_scale_utm(self):
    """Test generating grid parameters to match a UTM geometry, specifying the scale."""
    grid_dict = helpers.fit_geometry(
        geometry=shapely.geometry.box(
            551000, 4179000, 552000, 4180000
        ),  # over San Francisco
        geometry_crs='EPSG:32610',
        grid_crs='EPSG:4326',
        grid_scale=(0.01, -0.01),
    )
    self.assertEqual(
        grid_dict['crs_transform'], (0.01, 0.0, -122.43, 0.0, -0.01, 37.77)
    )
    self.assertEqual(grid_dict['shape_2d'], (3, 2))

  def test_fit_geometry_specify_shape(self):
    """Test generating grid parameters to match a geometry, specifying the shape."""
    grid_dict = helpers.fit_geometry(
        geometry=shapely.Polygon([(10.0, 2.0), (10.0, 3.0), (12.0, 2.0)]),
        grid_crs='EPSG:4326',
        grid_shape=(4, 2),
    )
    np.testing.assert_allclose(
        grid_dict['crs_transform'],
        (0.5, 0, 10, 0, -0.5, 3),
        rtol=1e-4,
    )

  def test_fit_geometry_value_error(self):
    """Test that a ValueError is raised for invalid scale/shape combinations."""
    geom = shapely.geometry.box(0, 0, 1, 1)  # Use a valid polygon
    # Test when both grid_scale and grid_shape are provided
    with self.assertRaisesRegex(
        ValueError, "Exactly one of 'grid_scale' or 'grid_shape' must be"
    ):
      helpers.fit_geometry(
          geometry=geom, grid_scale=(0.1, -0.1), grid_shape=(10, 10)
      )

    # Test when neither grid_scale nor grid_shape are provided
    with self.assertRaisesRegex(
        ValueError, "Exactly one of 'grid_scale' or 'grid_shape' must be"
    ):
      helpers.fit_geometry(geometry=geom)

  def test_fit_geometry_with_buffer(self):
    """Test that the buffer parameter correctly expands the grid."""
    grid_dict = helpers.fit_geometry(
        geometry=shapely.Point(10.5, 10.5),
        buffer=0.5,  # Creates a 1x1 degree box around the point
        grid_crs='EPSG:4326',
        grid_shape=(10, 10),
    )
    # The origin should be at (10.0, 11.0) for a 1x1 box centered at 10.5, 10.5
    self.assertAlmostEqual(grid_dict['crs_transform'][2], 10.0)
    self.assertAlmostEqual(grid_dict['crs_transform'][5], 11.0)
    self.assertEqual(grid_dict['shape_2d'], (10, 10))

  def test_fit_geometry_with_rounding(self):
    """Test that grid_scale_digits correctly rounds the scale."""
    grid_dict = helpers.fit_geometry(
        geometry=shapely.Polygon(
            [(0, 0), (0, 1.001), (1.001, 1.001), (1.001, 0)]
        ),
        grid_crs='EPSG:4326',
        grid_shape=(10, 10),
        grid_scale_digits=2,  # Round scale to 2 decimal places
    )
    # x_scale = 1.001 / 10 = 0.1001, rounded to 0.1
    # y_scale = -1.001 / 10 = -0.1001, rounded to -0.1
    self.assertAlmostEqual(grid_dict['crs_transform'][0], 0.1)
    self.assertAlmostEqual(grid_dict['crs_transform'][4], -0.1)

  @mock.patch.object(retries, 'robust_call', autospec=True)
  def test_fit_geometry_accepts_ee_geometry(self, mock_robust_call):
    """Test that an ee.Geometry is auto-converted via getInfo() with retries."""
    mock_robust_call.side_effect = lambda fn, **kwargs: fn()
    ee_geometry = mock.MagicMock(spec=helpers.ee.Geometry)
    ee_geometry.getInfo.return_value = {
        'type': 'Polygon',
        'coordinates': [[[10.1, 10.1], [10.1, 10.9], [11.9, 10.1]]],
    }

    grid_dict = helpers.fit_geometry(
        geometry=ee_geometry,
        grid_crs='EPSG:4326',
        grid_scale=(0.5, -0.5),
        getinfo_kwargs={'max_retries': 4, 'initial_delay': 200},
    )

    kwargs = mock_robust_call.call_args.kwargs
    self.assertEqual(kwargs['catch'], helpers.ee.ee_exception.EEException)
    self.assertEqual(kwargs['max_retries'], 4)
    self.assertEqual(kwargs['initial_delay'], 200)
    self.assertEqual(
        grid_dict['crs_transform'], (0.5, 0.0, 10.0, 0.0, -0.5, 11.0)
    )
    self.assertEqual(grid_dict['shape_2d'], (4, 2))
    ee_geometry.getInfo.assert_called_once_with()

  @mock.patch.object(retries, 'robust_call', autospec=True)
  def test_fit_geometry_ee_geometry_default_and_partial_getinfo_kwargs(
      self, mock_robust_call
  ):
    """Test default and partial getinfo_kwargs forwarding to robust_call."""
    mock_robust_call.side_effect = lambda fn, **kwargs: fn()
    ee_geometry = mock.MagicMock(spec=helpers.ee.Geometry)
    ee_geometry.getInfo.return_value = {
        'type': 'Polygon',
        'coordinates': [[[10.1, 10.1], [10.1, 10.9], [11.9, 10.1]]],
    }

    helpers.fit_geometry(
        geometry=ee_geometry,
        grid_crs='EPSG:4326',
        grid_scale=(0.5, -0.5),
    )
    default_kwargs = mock_robust_call.call_args.kwargs
    self.assertEqual(default_kwargs['max_retries'], 6)
    self.assertEqual(default_kwargs['initial_delay'], 1000)

    helpers.fit_geometry(
        geometry=ee_geometry,
        grid_crs='EPSG:4326',
        grid_scale=(0.5, -0.5),
        getinfo_kwargs={'max_retries': 9},
    )
    partial_kwargs = mock_robust_call.call_args.kwargs
    self.assertEqual(partial_kwargs['max_retries'], 9)
    self.assertEqual(partial_kwargs['initial_delay'], 1000)

  def test_fit_geometry_ee_geometry_propagates_ee_exception(self):
    """Test that EEException from getInfo() propagates unchanged."""
    ee_geometry = mock.MagicMock(spec=helpers.ee.Geometry)
    ee_geometry.getInfo.side_effect = helpers.ee.ee_exception.EEException(
        'backend failure'
    )

    with self.assertRaisesRegex(
        helpers.ee.ee_exception.EEException, r'backend failure'
    ):
      helpers.fit_geometry(
          geometry=ee_geometry,
          grid_crs='EPSG:4326',
          grid_scale=(0.5, -0.5),
          getinfo_kwargs={'max_retries': 0, 'initial_delay': 0},
      )

  def test_fit_geometry_ee_geometry_matching_default_crs(self):
    """Test that EPSG:4326 GeoJSON CRS works with default geometry_crs."""
    ee_geometry = mock.MagicMock(spec=helpers.ee.Geometry)
    ee_geometry.getInfo.return_value = {
        'type': 'Polygon',
        'coordinates': [[[10.1, 10.1], [10.1, 10.9], [11.9, 10.1]]],
        'crs': {'type': 'name', 'properties': {'name': 'EPSG:4326'}},
    }

    grid_dict = helpers.fit_geometry(
        geometry=ee_geometry,
        grid_crs='EPSG:4326',
        grid_scale=(0.5, -0.5),
    )

    self.assertEqual(grid_dict['shape_2d'], (4, 2))

  def test_fit_geometry_ee_geometry_equivalent_axis_order_crs_succeeds(self):
    """Test axis-order-equivalent CRSs like OGC:CRS84 match EPSG:4326."""
    for crs_decl in (
        None,
        {'type': 'name', 'properties': {'name': 'EPSG:4326'}},
    ):
      with self.subTest(crs_decl=crs_decl):
        ee_geometry = mock.MagicMock(spec=helpers.ee.Geometry)
        payload = {
            'type': 'Polygon',
            'coordinates': [[[10.1, 10.1], [10.1, 10.9], [11.9, 10.1]]],
        }
        if crs_decl is not None:
          payload['crs'] = crs_decl
        ee_geometry.getInfo.return_value = payload

        grid_dict = helpers.fit_geometry(
            geometry=ee_geometry,
            geometry_crs='OGC:CRS84',
            grid_crs='EPSG:4326',
            grid_scale=(0.5, -0.5),
        )
        self.assertEqual(grid_dict['shape_2d'], (4, 2))

  def test_fit_geometry_ee_geometry_omitted_crs_mismatch_raises(self):
    """Test that omitted GeoJSON CRS (implicitly EPSG:4326) is validated."""
    ee_geometry = mock.MagicMock(spec=helpers.ee.Geometry)
    ee_geometry.getInfo.return_value = {
        'type': 'Polygon',
        'coordinates': [[[10.1, 10.1], [10.1, 10.9], [11.9, 10.1]]],
    }

    with self.assertRaisesRegex(
        ValueError, r'EPSG:4326.*geometry_crs.*maxError=1'
    ):
      helpers.fit_geometry(
          geometry=ee_geometry,
          geometry_crs='EPSG:32610',
          grid_crs='EPSG:32610',
          grid_scale=(30.0, -30.0),
      )

  def test_fit_geometry_ee_geometry_malformed_crs_raises(self):
    """Test that malformed or non-name GeoJSON CRS declarations raise."""
    malformed_cases = (
        {'type': 'link', 'properties': {'href': 'https://example.com/crs'}},
        {'type': 'name', 'properties': {'name': '   '}},
        {'type': 'name', 'properties': {}},
        'EPSG:4326',
    )
    for bad_crs in malformed_cases:
      with self.subTest(bad_crs=bad_crs):
        ee_geometry = mock.MagicMock(spec=helpers.ee.Geometry)
        ee_geometry.getInfo.return_value = {
            'type': 'Polygon',
            'coordinates': [[[10.1, 10.1], [10.1, 10.9], [11.9, 10.1]]],
            'crs': bad_crs,
        }
        with self.assertRaisesRegex(ValueError, r'malformed GeoJSON CRS'):
          helpers.fit_geometry(
              geometry=ee_geometry,
              grid_crs='EPSG:4326',
              grid_scale=(0.5, -0.5),
          )

  def test_fit_geometry_ee_geometry_crs_mismatch_raises(self):
    """Test that mismatched ee.Geometry CRS raises ValueError with guidance."""
    ee_geometry = mock.MagicMock(spec=helpers.ee.Geometry)
    ee_geometry.getInfo.return_value = {
        'type': 'Polygon',
        'coordinates': [
            [[551000, 4179000], [551000, 4180000], [552000, 4179000]]
        ],
        'crs': {'type': 'name', 'properties': {'name': 'EPSG:32610'}},
    }

    with self.assertRaisesRegex(
        ValueError, r'EPSG:32610.*geometry_crs.*maxError=1'
    ):
      helpers.fit_geometry(
          geometry=ee_geometry,
          grid_crs='EPSG:4326',
          grid_scale=(0.01, -0.01),
      )

  def test_fit_geometry_ee_geometry_matching_non_default_crs(self):
    """Test that matching non-default geometry_crs succeeds."""
    ee_geometry = mock.MagicMock(spec=helpers.ee.Geometry)
    ee_geometry.getInfo.return_value = {
        'type': 'Polygon',
        'coordinates': [
            [[551000, 4179000], [551000, 4180000], [552000, 4179000]]
        ],
        'crs': {'type': 'name', 'properties': {'name': 'EPSG:32610'}},
    }

    grid_dict = helpers.fit_geometry(
        geometry=ee_geometry,
        geometry_crs='EPSG:32610',
        grid_crs='EPSG:4326',
        grid_scale=(0.01, -0.01),
    )

    self.assertEqual(grid_dict['shape_2d'], (3, 2))

  def test_fit_geometry_ee_geometry_unparseable_crs_mismatch_raises(self):
    """Test that unparseable GeoJSON CRS differing from geometry_crs raises."""
    ee_geometry = mock.MagicMock(spec=helpers.ee.Geometry)
    ee_geometry.getInfo.return_value = {
        'type': 'Polygon',
        'coordinates': [
            [[551000, 4179000], [551000, 4180000], [552000, 4179000]]
        ],
        'crs': {'type': 'name', 'properties': {'name': 'SR-ORG:6974'}},
    }

    with self.assertRaisesRegex(
        ValueError, r'SR-ORG:6974.*geometry_crs.*maxError=1'
    ) as cm:
      helpers.fit_geometry(
          geometry=ee_geometry,
          grid_crs='EPSG:4326',
          grid_scale=(0.01, -0.01),
      )
    self.assertNotIn("Pass geometry_crs='SR-ORG:6974'", str(cm.exception))

  def test_check_geojson_crs_unparseable_matching_crs_succeeds(self):
    """Test normalized matching unparseable CRS passes _check_geojson_crs."""
    geojson = {
        'type': 'Polygon',
        'coordinates': [
            [[551000, 4179000], [551000, 4180000], [552000, 4179000]]
        ],
        'crs': {'type': 'name', 'properties': {'name': ' sr-org:6974 '}},
    }

    helpers._check_geojson_crs(geojson, 'SR-ORG:6974')

  def test_fit_geometry_ee_geometry_crs84_mismatch_guidance(self):
    """Test OGC:CRS84 mismatch suggests EPSG:4326 for geometry.transform()."""
    ee_geometry = mock.MagicMock(spec=helpers.ee.Geometry)
    ee_geometry.getInfo.return_value = {
        'type': 'Polygon',
        'coordinates': [
            [[551000, 4179000], [551000, 4180000], [552000, 4179000]]
        ],
        'crs': {'type': 'name', 'properties': {'name': 'EPSG:32610'}},
    }

    with self.assertRaisesRegex(
        ValueError, r"geometry\.transform\('EPSG:4326', maxError=1\)"
    ) as cm:
      helpers.fit_geometry(
          geometry=ee_geometry,
          geometry_crs='OGC:CRS84',
          grid_crs='EPSG:4326',
          grid_scale=(0.01, -0.01),
      )
    self.assertNotIn("geometry.transform('OGC:CRS84'", str(cm.exception))

  def test_fit_geometry_validates_local_args_before_getinfo(self):
    """Test invalid scale, shape, or CRS fails fast without calling getInfo."""
    ee_geometry = mock.MagicMock(spec=helpers.ee.Geometry)

    with self.assertRaises(helpers.pyproj_exceptions.CRSError):
      helpers.fit_geometry(
          geometry=ee_geometry,
          geometry_crs='SR-ORG:6974',
          grid_crs='EPSG:4326',
          grid_scale=(0.01, -0.01),
      )
    ee_geometry.getInfo.assert_not_called()

    for bad_scale in (
        0.5,
        (),
        ('0.5', -0.5),
        (True, -0.5),
        (np.bool_(True), -0.5),
    ):
      with self.subTest(bad_scale=bad_scale):
        with self.assertRaises(TypeError):
          helpers.fit_geometry(
              geometry=ee_geometry,
              grid_crs='EPSG:4326',
              grid_scale=bad_scale,
          )
        ee_geometry.getInfo.assert_not_called()

    for bad_scale in (
        (0, -0.5),
        (float('nan'), -0.5),
        (float('inf'), -0.5),
        (float('-inf'), -0.5),
    ):
      with self.subTest(bad_scale=bad_scale):
        with self.assertRaises(ValueError):
          helpers.fit_geometry(
              geometry=ee_geometry,
              grid_crs='EPSG:4326',
              grid_scale=bad_scale,
          )
        ee_geometry.getInfo.assert_not_called()

    for bad_shape in (256, (), (10.5, 10), (True, 10)):
      with self.subTest(bad_shape=bad_shape):
        with self.assertRaises(TypeError):
          helpers.fit_geometry(
              geometry=ee_geometry,
              grid_crs='EPSG:4326',
              grid_shape=bad_shape,
          )
        ee_geometry.getInfo.assert_not_called()

    for bad_shape in ((0, 256), (-1, 256)):
      with self.subTest(bad_shape=bad_shape):
        with self.assertRaises(ValueError):
          helpers.fit_geometry(
              geometry=ee_geometry,
              grid_crs='EPSG:4326',
              grid_shape=bad_shape,
          )
        ee_geometry.getInfo.assert_not_called()

  def test_fit_geometry_ee_geometry_feature_payload_raises(self):
    """Test that a GeoJSON Feature payload is rejected rather than unwrapped."""
    ee_geometry = mock.MagicMock(spec=helpers.ee.Geometry)
    ee_geometry.getInfo.return_value = {
        'type': 'Feature',
        'geometry': {
            'type': 'Polygon',
            'coordinates': [
                [[551000, 4179000], [551000, 4180000], [552000, 4179000]]
            ],
            'crs': {'type': 'name', 'properties': {'name': 'EPSG:32610'}},
        },
        'properties': {},
    }

    with self.assertRaisesRegex(
        TypeError, r"'Feature'.*ee_feature\.geometry\(\)"
    ):
      helpers.fit_geometry(
          geometry=ee_geometry,
          grid_crs='EPSG:4326',
          grid_scale=(0.01, -0.01),
      )

  def test_fit_geometry_ee_geometry_collection_and_linearring_succeed(self):
    """Test GeometryCollection and LinearRing GeoJSON payloads succeed."""
    payloads = (
        {
            'type': 'GeometryCollection',
            'geometries': [{
                'type': 'Polygon',
                'coordinates': [[[10.1, 10.1], [10.1, 10.9], [11.9, 10.1]]],
            }],
        },
        {
            'type': 'LinearRing',
            'coordinates': [
                [10.1, 10.1],
                [10.1, 10.9],
                [11.9, 10.1],
                [10.1, 10.1],
            ],
        },
    )
    for payload in payloads:
      with self.subTest(geom_type=payload['type']):
        ee_geometry = mock.MagicMock(spec=helpers.ee.Geometry)
        ee_geometry.getInfo.return_value = payload
        grid_dict = helpers.fit_geometry(
            geometry=ee_geometry,
            grid_crs='EPSG:4326',
            grid_scale=(0.5, -0.5),
        )
        self.assertEqual(grid_dict['shape_2d'], (4, 2))

  def test_fit_geometry_ee_geometry_invalid_payload_raises(self):
    """Test that an ee.Geometry with an invalid payload raises TypeError."""
    ee_geometry = mock.MagicMock(spec=helpers.ee.Geometry)
    ee_geometry.getInfo.return_value = {'type': 'not a geojson geometry'}

    with self.assertRaisesRegex(
        TypeError, r'Could not convert ee\.Geometry GeoJSON'
    ):
      helpers.fit_geometry(
          geometry=ee_geometry,
          grid_crs='EPSG:4326',
          grid_scale=(0.5, -0.5),
      )

  def test_fit_geometry_ee_geometry_shapely_conversion_errors_raise(self):
    """Test GEOSException, EmptyPartError, and IndexError wrap in TypeError."""
    bad_payloads = (
        {'type': 'LineString', 'coordinates': [[10.0, 10.0]]},
        {'type': 'MultiPoint', 'coordinates': [[10.0, 10.0], []]},
        {
            'type': 'MultiPolygon',
            'coordinates': [
                [[[0, 0], [1, 0], [1, 1], [0, 0]]],
                [],
            ],
        },
    )
    for payload in bad_payloads:
      with self.subTest(geom_type=payload['type']):
        ee_geometry = mock.MagicMock(spec=helpers.ee.Geometry)
        ee_geometry.getInfo.return_value = payload
        with self.assertRaisesRegex(
            TypeError, r'Could not convert ee\.Geometry GeoJSON'
        ):
          helpers.fit_geometry(
              geometry=ee_geometry,
              grid_crs='EPSG:4326',
              grid_scale=(0.5, -0.5),
          )

  def test_fit_geometry_ee_geometry_none_payload_raises(self):
    """Test that a None getInfo() payload raises TypeError."""
    ee_geometry = mock.MagicMock(spec=helpers.ee.Geometry)
    ee_geometry.getInfo.return_value = None

    with self.assertRaisesRegex(TypeError, r'GeoJSON dict'):
      helpers.fit_geometry(
          geometry=ee_geometry,
          grid_crs='EPSG:4326',
          grid_scale=(0.5, -0.5),
      )

  def test_fit_geometry_ee_geometry_empty_raises(self):
    """Test that an empty ee.Geometry raises ValueError."""
    ee_geometry = mock.MagicMock(spec=helpers.ee.Geometry)
    ee_geometry.getInfo.return_value = {'type': 'Polygon', 'coordinates': []}

    with self.assertRaisesRegex(ValueError, r'empty'):
      helpers.fit_geometry(
          geometry=ee_geometry,
          grid_crs='EPSG:4326',
          grid_scale=(0.5, -0.5),
      )

  def test_fit_geometry_empty_shapely_geometry_raises(self):
    """Test that an empty shapely geometry raises ValueError."""
    with self.assertRaisesRegex(ValueError, r'empty'):
      helpers.fit_geometry(
          geometry=shapely.Polygon(),
          grid_crs='EPSG:4326',
          grid_scale=(0.5, -0.5),
      )

  def test_fit_geometry_unsupported_type_raises(self):
    """Test that unrelated inputs and ee.Feature raise TypeError."""
    ee_feature = mock.MagicMock(spec=helpers.ee.Feature)
    for unsupported in (42, ee_feature):
      with self.subTest(unsupported=type(unsupported).__name__):
        with self.assertRaisesRegex(
            TypeError,
            r'shapely geometry or ee\.Geometry.*ee_feature\.geometry\(\)',
        ):
          helpers.fit_geometry(
              geometry=unsupported,
              grid_crs='EPSG:4326',
              grid_scale=(0.5, -0.5),
          )
    ee_feature.getInfo.assert_not_called()

  @mock.patch.object(retries, 'robust_call', autospec=True)
  def test_geometry_to_bounds_uses_retry_settings(self, mock_robust_call):
    mock_robust_call.side_effect = lambda fn, **kwargs: fn()
    geom = mock.MagicMock()
    geom.bounds.return_value.getInfo.return_value = {
        'coordinates': [[[1.0, 2.0], [3.0, 2.0], [3.0, 5.0], [1.0, 5.0]]]
    }

    bounds = ext.geometry_to_bounds(
        geom,
        getinfo_kwargs={'max_retries': 8, 'initial_delay': 1400},
    )

    kwargs = mock_robust_call.call_args.kwargs
    self.assertEqual(kwargs['catch'], ext.ee.ee_exception.EEException)
    self.assertEqual(kwargs['max_retries'], 8)
    self.assertEqual(kwargs['initial_delay'], 1400)
    self.assertEqual(bounds, (1.0, 2.0, 3.0, 5.0))
    geom.bounds.return_value.getInfo.assert_called_once_with()

  @mock.patch.object(retries, 'robust_call', autospec=True)
  def test_extract_grid_params_uses_retry_settings(self, mock_robust_call):
    class FakeImage:
      pass

    class FakeImageCollection:
      pass

    image = FakeImage()
    image.select = mock.MagicMock()
    image.select.return_value.getInfo.return_value = {
        'bands': [{
            'crs': 'EPSG:4326',
            'crs_transform': [1.0, 0.0, 2.0, 0.0, -1.0, 3.0],
            'dimensions': [4, 5],
        }]
    }
    mock_robust_call.side_effect = lambda fn, **kwargs: fn()

    with (
        mock.patch.object(helpers.ee, 'Image', FakeImage),
        mock.patch.object(helpers.ee, 'ImageCollection', FakeImageCollection),
    ):
      params = helpers.extract_grid_params(
          image,
          getinfo_kwargs={'max_retries': 7, 'initial_delay': 1300},
      )

    kwargs = mock_robust_call.call_args.kwargs
    self.assertEqual(kwargs['catch'], helpers.ee.ee_exception.EEException)
    self.assertEqual(kwargs['max_retries'], 7)
    self.assertEqual(kwargs['initial_delay'], 1300)
    self.assertEqual(params['crs'], 'EPSG:4326')
    self.assertEqual(params['shape_2d'], (4, 5))
    image.select.assert_called_once_with(0)
    image.select.return_value.getInfo.assert_called_once_with()


class RobustCallTest(absltest.TestCase):

  def test_returns_on_first_success(self):
    self.assertEqual(retries.robust_call(lambda: 'ok'), 'ok')

  @mock.patch.object(time, 'sleep', autospec=True)
  def test_retries_until_success(self, mock_sleep):
    attempts = {'count': 0}

    def flaky():
      attempts['count'] += 1
      if attempts['count'] < 3:
        raise ValueError('transient')
      return 'done'

    result = retries.robust_call(
        flaky, catch=ValueError, max_retries=3, initial_delay=100
    )
    self.assertEqual(result, 'done')
    self.assertEqual(attempts['count'], 3)
    self.assertEqual(mock_sleep.call_count, 2)

  @mock.patch.object(time, 'sleep', autospec=True)
  def test_raises_after_exhausting_retries(self, mock_sleep):
    def always_fails():
      raise ValueError('persistent')

    with self.assertRaisesRegex(ValueError, 'persistent'):
      retries.robust_call(
          always_fails, catch=ValueError, max_retries=2, initial_delay=100
      )
    self.assertEqual(mock_sleep.call_count, 2)

  def test_negative_retry_params_raise_value_error(self):
    with self.assertRaises(ValueError):
      retries.robust_call(lambda: None, max_retries=-1)
    with self.assertRaises(ValueError):
      retries.robust_call(lambda: None, initial_delay=-1)


class EEBackendArrayIndexingTest(parameterized.TestCase):

  @parameterized.parameters((-1,), ({'index': 3, 'width': 3, 'height': 4},))
  def test_slice_steps(self, chunks):
    full = np.arange(4 * 6 * 8, dtype=np.float32).reshape(4, 6, 8)
    store = mock.MagicMock(
        n_images=4, shape_2d=(8, 6), chunks=chunks, executor_kwargs={}
    )
    store.PREFERRED_CHUNKS = ext.EarthEngineStore.PREFERRED_CHUNKS
    store.project.side_effect = lambda bbox: bbox
    store.image_to_array.side_effect = lambda images, grid, dtype: full[
        images, grid[1] : grid[3], grid[0] : grid[2]
    ]
    dims = ('time', 'y', 'x')
    key = dict(time=slice(0, None, 2), y=slice(None, None, -2), x=slice(1, 8, 3))

    with mock.patch.object(
        ext.EarthEngineBackendArray,
        '_slice_collection',
        lambda self, image_slice: image_slice,
    ):
      array = ext.EarthEngineBackendArray('band', store)
      lazy = xarray.Variable(dims, indexing.LazilyIndexedArray(array))
      actual = lazy.isel(key).values

    np.testing.assert_array_equal(
        actual, xarray.Variable(dims, full).isel(key).values
    )


if __name__ == '__main__':
  absltest.main()
