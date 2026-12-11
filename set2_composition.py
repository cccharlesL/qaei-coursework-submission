from pathlib import Path

import numpy as np
import xarray as xr

import config as cfg
from set1_emissions import BOS, LHR, cruise_waypoints


ROUTE = "ATLANTIC"
SECONDS_PER_YEAR = 365.25 * 24 * 3600
O3_MOLAR_MASS_KG = 48.0e-3
DU_MOL_M2 = 4.4615e-4

def calc_waypoints(start, end, n):
    return cruise_waypoints(start, end, np.linspace(0, 1, n))


def calc_area(lat_deg, lon_deg):
    dlat = np.radians(abs(lat_deg[1] - lat_deg[0]))
    dlon = np.radians(abs(lon_deg[1] - lon_deg[0]))
    lat = np.radians(lat_deg)
    band = cfg.R_EARTH_M ** 2 * dlon * (np.sin(lat + dlat / 2) - np.sin(lat - dlat / 2))
    return np.outer(band, np.ones(len(lon_deg)))


def grid_mission(nox_year_kg, n_waypoints=5000):
    lat, lon = calc_waypoints(np.round(LHR, 4), np.round(BOS, 4), n_waypoints)
    nox_per_waypoint = np.full(n_waypoints, nox_year_kg / n_waypoints)
    grid, _, _ = np.histogram2d(lat, lon, bins=(np.arange(-90, 91), np.arange(-180, 181)),
                                weights=nox_per_waypoint)
    return grid


def calc_total_emission(emissions_file):
    with xr.open_dataset(emissions_file) as ds:
        # One time step, several levels. The file gives NOx in kg/m2/s.
        nox_2d = np.sum(ds["nox"].values[0, ...], axis=0)
        area = calc_area(ds["lat"].values, ds["lon"].values)
    nox_map_kg = nox_2d * area * SECONDS_PER_YEAR
    return nox_map_kg, np.sum(nox_map_kg)


def run_ctm(data_dir, nox_year_kg):
    gc_dir = Path(data_dir) / "GC_Output"
    scale = nox_year_kg / cfg.NOX_SIMULATED_KG
    case_path = gc_dir / f"{ROUTE.lower()}_data_v2.npz"
    with np.load(case_path) as case, np.load(gc_dir / "base_data_v2.npz") as base:
        ozone_kg = case["mean_global_O3"] - base["mean_global_O3"]
        return {
            "scale": scale,
            "mean_sfc_O3": scale * (case["mean_sfc_O3"] - base["mean_sfc_O3"]),
            "mean_sfc_PM": scale * (case["mean_sfc_PM"] - base["mean_sfc_PM"]),
            "mean_global_O3": scale * ozone_kg,
            "unscaled_global_O3_kg": np.sum(ozone_kg),
            "cs_area": base["cs_area"],
        }


def calc_burden(o3_mass_kg):
    return np.sum(o3_mass_kg) / 1e9


def calc_column(o3_mass_kg, area_m2):
    o3_mol = o3_mass_kg / O3_MOLAR_MASS_KG
    o3_mol_per_m2 = np.sum(o3_mol, axis=0) / area_m2
    return o3_mol_per_m2 / DU_MOL_M2


def calc_exposure(concentration, population):
    return np.sum(population * concentration) / np.sum(population)


def process_atmos(response, population):
    column_du = calc_column(response["mean_global_O3"], response["cs_area"])
    o3_pptv = response["mean_sfc_O3"] * 1e12
    pm_ng_m3 = response["mean_sfc_PM"] * 1e3
    return {
        "dO3_burden_Tg": calc_burden(response["mean_global_O3"]),
        "dO3_column_mean_DU": np.sum(column_du * response["cs_area"]) / np.sum(response["cs_area"]),
        "dO3_sfc_exposure_pptv": calc_exposure(o3_pptv, population),
        "dPM_sfc_exposure_ng_m3": calc_exposure(pm_ng_m3, population),
        "dO3_sfc_pptv": o3_pptv,
        "dPM_sfc_ng_m3": pm_ng_m3,
        "dO3_column_DU": column_du,
    }


def _save_surface_maps(gc_dir, results, out_dir):
    import matplotlib.pyplot as plt
    import plotting

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with xr.open_dataset(gc_dir / "c48_grid.nc4") as grid:
        for field, label, name in [
            ("dO3_sfc_pptv", "Change in surface ozone (pptv)", "Ozone.png"),
            ("dPM_sfc_ng_m3", "Change in surface PM$_{2.5}$ (ng m$^{-3}$)", "PM.png"),
        ]:
            fig, ax, _, _ = plotting.plot_sfc_cs(grid, results[field], label)
            ax.set_global()
            fig.savefig(out_dir / name, dpi=200, bbox_inches="tight")
            plt.close(fig)


def atmospheric_response(data_dir, nox_year_kg, out_dir=None):
    data_dir = Path(data_dir)
    gc_dir = data_dir / "GC_Output"

    response = run_ctm(data_dir, nox_year_kg)
    with xr.open_dataset(gc_dir / "Population_2015_c48.nc") as ds:
        population = ds["pop"].values[0]
    results = process_atmos(response, population)
    results["scale"] = response["scale"]
    results["O3_per_NOx"] = response["unscaled_global_O3_kg"] / cfg.NOX_SIMULATED_KG
    results["rows"] = [
        ("Scaling factor (our NOx / 28.1 Gg)", response["scale"], "1"),
        ("Total change in global ozone", results["dO3_burden_Tg"], "Tg O3"),
        ("Global mean ozone column change", results["dO3_column_mean_DU"], "DU"),
        ("Population-weighted surface O3 change", results["dO3_sfc_exposure_pptv"], "pptv"),
        ("Population-weighted surface PM2.5 change", results["dPM_sfc_exposure_ng_m3"], "ng m-3"),
    ]

    # The raw CTM inventory is used only to cross-check its magnitude and route.
    inventory_path = data_dir / "Emissions" / (ROUTE + ".nc")
    if inventory_path.is_file():
        file_map_kg, file_total_kg = calc_total_emission(inventory_path)
        route_weights = grid_mission(1.0)
        results["file_NOx_kg"] = file_total_kg
        results["own_NOx_on_file_route"] = np.sum(route_weights[file_map_kg > 0]) / np.sum(route_weights)

    if out_dir is not None:
        _save_surface_maps(gc_dir, results, out_dir)
    return results


if __name__ == "__main__":
    import set1_emissions

    nox_kg = set1_emissions.annual_emissions()["NOx_kg"]
    out = atmospheric_response(Path(".."), nox_kg)
    if "file_NOx_kg" in out:
        print(f"NOx in {ROUTE}.nc: {out['file_NOx_kg'] / 1e6:.2f} Gg/yr (spec uses 28.1)")
        print(f"Share of our gridded NOx in the file's route cells: {100 * out['own_NOx_on_file_route']:.1f}%")
    print(f"Ozone burden per NOx emitted (unscaled run): {out['O3_per_NOx']:.2f} kg O3 per kg NOx/yr")
    for label, value, unit in out["rows"]:
        print(f"{label:<45s}{value:>12.4e}  {unit}")
