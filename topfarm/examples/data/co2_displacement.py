"""Example hourly datasets for time-series CO2 displacement calculations.

Trimmed copies of real, openly-shared example data from two HyDesign-based projects:

- ``dk2_2019_wind_and_genmix.csv`` - 2019, hourly, wind speed/direction at 100 m and
  generation [MWh] from Fossil Gas, Fossil Hard coal and Fossil Oil, for the DK2 (East
  Denmark) bidding zone. From the ``hydesign-lily`` fork of HyDesign
  (``hydesign/examples/Europe/GWA2/input_ts_DK2.csv``). Used for the reverse-merit-order
  displacement method.
- ``hkn_nl_2023_wind.csv`` - 2023, hourly, wind speed/direction at 100 m for the Hollandse
  Kust Noord site, Netherlands. From the main HyDesign repository
  (``hydesign/examples/Europe/GWA2/input_ts_HKN.csv``).
- ``dutch_wind_mdf_2023.csv`` - 2023, hourly, Dutch wind Marginal Displacement Factor
  [kg CO2eq / MWh]. From the main HyDesign repository
  (``hydesign/examples/Europe/df_mdf_wind_nl_*.csv``), per Kainz et al. (2025), "An initial
  study on the environmental value of wind farm control", J. Phys.: Conf. Ser. 3131 012044,
  doi:10.1088/1742-6596/3131/1/012044. Paired with the HKN wind data above (same year), as in
  HyDesign's own coupled example notebook. Used for the linear marginal-displacement-factor
  method.
"""
import os

import pandas as pd

_DATA_DIR = os.path.join(os.path.dirname(__file__), 'co2_displacement_data')


def load_dk2_wind_and_genmix():
    """2019, hourly, 8760 steps: DK2 wind speed/direction and fossil generation.

    Returns
    -------
    ws : ndarray[8760]
        Wind speed at 100 m [m/s]
    wd : ndarray[8760]
        Wind direction at 100 m [deg]
    genmix : dict of str : ndarray[8760]
        Hourly generation [MWh] for keys ``Fossil Gas``, ``Fossil Hard coal``, ``Fossil Oil``
    """
    df = pd.read_csv(os.path.join(_DATA_DIR, 'dk2_2019_wind_and_genmix.csv'))
    genmix = {
        'Fossil Gas': df['fossil_gas_mwh'].values,
        'Fossil Hard coal': df['fossil_hard_coal_mwh'].values,
        'Fossil Oil': df['fossil_oil_mwh'].values,
    }
    return df['ws_100m'].values, df['wd_100m'].values, genmix


def load_hkn_wind():
    """2023, hourly, 8760 steps: wind speed/direction at Hollandse Kust Noord, Netherlands.

    Returns
    -------
    ws : ndarray[8760]
        Wind speed at 100 m [m/s]
    wd : ndarray[8760]
        Wind direction at 100 m [deg]
    """
    df = pd.read_csv(os.path.join(_DATA_DIR, 'hkn_nl_2023_wind.csv'))
    return df['ws_100m'].values, df['wd_100m'].values


def load_dutch_wind_mdf():
    """2023, hourly, 8760 steps: Dutch wind Marginal Displacement Factor.

    Returns
    -------
    ndarray[8760]
        Marginal displacement factor [kg CO2eq / MWh]
    """
    df = pd.read_csv(os.path.join(_DATA_DIR, 'dutch_wind_mdf_2023.csv'))
    return df['mdf_kg_per_mwh'].values
