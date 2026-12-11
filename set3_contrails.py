from pathlib import Path

import numpy as np

import config as cfg
from set1_emissions import TEMPERATURE_K, PRESSURE_PA


ROUTE = "ATLANTIC"
CP_AIR = 1004.0              # J/(kg K)
EPSILON = 0.622              # water-to-air molar mass ratio
ERF_OVER_RF = 0.42           # contrail cirrus efficacy, Teoh et al. (2020)
AGWP100_CO2 = 8.8e-14        # W m^-2 yr per kg CO2
EARTH_AREA_M2 = 5.1e14
SECONDS_PER_YEAR = 365.25 * 24 * 3600  # Julian year for the AGWP unit conversion


def p_sat_liquid(T):
    return 611.2 * np.exp((17.62 * T - 4812.9) / (T - 30.03))


def p_sat_ice(T):
    return 611.2 * np.exp((22.46 * T - 6134.9) / (T - 0.53))


def mixing_line(p, eta):
    return cfg.EI_H2O * CP_AIR * p / (EPSILON * cfg.LHV_J_KG * (1 - eta))


def estimate_critical_temperature(G, p_h2o):
    log_g = np.log(G - 0.053)
    T_LM = 226.69 + 9.43 * log_g + 0.720 * log_g ** 2
    return T_LM - (p_sat_liquid(T_LM) - p_h2o) / G


def load_contrail_data(data_dir):
    folder = Path(data_dir) / "QAEI_Contrails"
    ef, month, distances = [], [], []
    for m in range(1, 13):
        with np.load(folder / f"{ROUTE}_{m:02d}.npz") as data:
            daily_ef = data["ef"]
            distances.append(float(data["distance_in_km"]))
        ef.append(daily_ef)
        month.append(np.full(daily_ef.size, m))
    if not np.allclose(distances, distances[0], rtol=1e-10, atol=0):
        raise ValueError("Monthly contrail files must cover the same route distance.")
    return np.concatenate(ef), np.concatenate(month), distances[0]


def contrail_energy_forcing(ef_J, file_distance_km, distance_m, n_flights):
    ef_per_km = np.mean(ef_J) / file_distance_km
    return ef_per_km, ef_per_km * distance_m / 1000 * n_flights


def contrail_co2eq(ef_year_J):
    return ef_year_J * ERF_OVER_RF / (AGWP100_CO2 * EARTH_AREA_M2 * SECONDS_PER_YEAR)


def _save_monthly_forcing(monthly_ef_per_km, out_dir):
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    monthly_GJ_km = monthly_ef_per_km / 1e9
    colours = np.where(monthly_GJ_km > 0, "#e34948", "#2a78d6")
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.bar(np.arange(1, 13), monthly_GJ_km, color=colours, width=0.6)
    ax.axhline(0, color="0.4", linewidth=0.8)
    ax.set_xticks(np.arange(1, 13))
    ax.set_xlabel("Month (2019 meteorology)")
    ax.set_ylabel("Mean contrail EF (GJ per km)")
    ax.set_title("LHR-BOS: red = net warming, blue = net cooling", fontsize=10)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    fig.savefig(out_dir / "Contrails_monthly.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def contrail_impact(data_dir, distance_m, n_flights=730, overall_efficiency=0.30, out_dir=None):
    ef_J, month, file_distance_km = load_contrail_data(data_dir)

    # Check the formation threshold at cruise.
    G = mixing_line(PRESSURE_PA, overall_efficiency)
    T_LC_K = estimate_critical_temperature(G, p_sat_ice(TEMPERATURE_K))   # ice saturation

    ef_per_km, ef_year_J = contrail_energy_forcing(ef_J, file_distance_km, distance_m, n_flights)
    co2e_kg = contrail_co2eq(ef_year_J)
    monthly_ef_per_km = np.array([np.mean(ef_J[month == m]) for m in range(1, 13)]) / file_distance_km

    results = {
        "ef_J": ef_J,
        "file_distance_km": file_distance_km,
        "EF_per_km_J": ef_per_km,
        "EF_year_J": ef_year_J,
        "CO2e_kg": co2e_kg,
        "warming_percent": 100 * np.mean(ef_J > 0),
        "cooling_percent": 100 * np.mean(ef_J < 0),
        "no_contrail_percent": 100 * np.mean(ef_J == 0),
        "mixing_line_Pa_K": G,
        "T_LC_K": T_LC_K,
        "dT_SAC_K": TEMPERATURE_K - T_LC_K,
        "monthly_EF_per_km_J": monthly_ef_per_km,
    }
    results["rows"] = [
        ("Mean contrail energy forcing per km", ef_per_km, "J/km"),
        ("Annual contrail energy forcing", ef_year_J, "J"),
        ("Flights with a net warming contrail", results["warming_percent"], "%"),
        ("Flights with a net cooling contrail", results["cooling_percent"], "%"),
        ("Flights with no contrail forcing", results["no_contrail_percent"], "%"),
        ("SAC threshold T_LC at cruise (RHi 100 %)", T_LC_K, "K"),
    ]

    if out_dir is not None:
        _save_monthly_forcing(monthly_ef_per_km, out_dir)
    return results


if __name__ == "__main__":
    import set1_emissions

    flight = set1_emissions.annual_emissions()
    out = contrail_impact(Path(".."), flight["distance_m"], flight["n_flights"])
    print(f"Flights in data: {len(out['ef_J'])}, file distance {out['file_distance_km']:.1f} km")
    print(f"Mixing line G = {out['mixing_line_Pa_K']:.3f} Pa/K, T - T_LC = {out['dT_SAC_K']:.2f} K")
    print(f"Climate impact of contrails (GWP100): {out['CO2e_kg'] / 1000:.1f} t CO2-eq")
    for label, value, unit in out["rows"]:
        print(f"{label:<45s}{value:>12.4e}  {unit}")
