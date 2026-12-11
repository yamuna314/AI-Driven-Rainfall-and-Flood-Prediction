"""Data-source adapters.

Every real feed implements `Provider.load(timestamp) -> dict` returning the same
keys the synthetic generator produces, regridded to the common model grid
(see config.domain). Implement the stubs below to go from demo to production.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime


class Provider(ABC):
    """Returns arrays of shape (history+forecast, H, W) on the model grid."""

    @abstractmethod
    def load(self, when: datetime) -> dict: ...


class SatelliteProvider(Provider):
    """Satellite precipitation, e.g. NASA GPM IMERG (half-hourly, 0.1 deg) or INSAT-3D/3DR HEM/IMR.
    Fetch (earthaccess / IMD-MOSDAC), then regrid with xarray `interp` onto the model grid."""

    def load(self, when):  # pragma: no cover
        raise NotImplementedError("Implement IMERG/INSAT retrieval and regridding")


class RadarProvider(Provider):
    """Doppler Weather Radar reflectivity (dBZ), e.g. IMD DWR Chennai. Read volume files with
    wradlib/pyart, clutter-filter, composite lowest sweeps and grid to the model grid."""

    def load(self, when):  # pragma: no cover
        raise NotImplementedError("Implement DWR reading, QC and gridding")


class GaugeProvider(Provider):
    """Automatic weather station / rain-gauge network (IMD AWS/ARG, state networks).
    Must return `gauge_idx` (N,2 grid row/col) and `gauge_obs` (T,N) in mm/h."""

    def load(self, when):  # pragma: no cover
        raise NotImplementedError("Implement AWS/ARG ingestion and station-to-grid mapping")


class NWPProvider(Provider):
    """NWP guidance (NCUM, GFS, WRF, ECMWF open data): precip rate + relative humidity for
    the next forecast_steps. Decode GRIB2 with cfgrib/xarray and regrid."""

    def load(self, when):  # pragma: no cover
        raise NotImplementedError("Implement GRIB decoding and regridding")
