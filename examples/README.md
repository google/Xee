# Xee Examples

Xee integrations & use cases.

## Export Earth Engine ImageCollections to Zarr with [Xarray-Beam](https://github.com/google/xarray-beam)

Install the example dependencies with `pip install -r ee_to_zarr_reqs.txt`
from this directory. Authenticate Earth Engine and configure a project before
running the export. For Dataflow, the worker service account also needs access
to Earth Engine and the output bucket.

[ee_to_zarr.py](ee_to_zarr.py) opens a stored collection with Earth Engine's
high-volume endpoint and reads 24 time steps per chunk. It uses
[`xbeam.Dataset`](https://xarray-beam.readthedocs.io/en/latest/high-level.html)
to rechunk the data before writing Zarr. Omit `--target_chunks` to keep the
input chunk sizes.

The following Dataflow job exports the entire IMERG collection in chunks of
six time steps. This is a large export and incurs cloud costs. Both plain asset
IDs and `ee://` URLs are accepted.

```shell
python3 ee_to_zarr.py \
  --input NASA/GPM_L3/IMERG_V07 \
  --output $BUCKET/imerg_007.zarr \
  --target_chunks "time=6" \
  --runner DataflowRunner \
  -- \
  --project $PROJECT \
  --region $REGION \
  --temp_location $BUCKET/tmp/ \
  --no_use_public_ips  \
  --network $NETWORK \
  --subnetwork regions/$REGION/subnetworks/$SUBNET \
  --requirements_file ee_to_zarr_reqs.txt \
  --job_name imerg-to-zarr
```
