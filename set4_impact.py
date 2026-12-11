from pathlib import Path

import numpy as np
import xarray as xr

import config as cfg


ADULT_FRACTION = 0.65             
PM_BETA = np.log(1.01)            
PM_BASE_RATE = 0.007              
O3_BETA = np.log(1.14) / 10       
O3_BASE_RATE = 490e-6             
SCC_USD_PER_T = 226.0             
SEATS = 206                       


def _excess_deaths(delta_concentration, population, baseline_rate, beta):
    adults = population * ADULT_FRACTION
    change_in_risk = np.expm1(beta * delta_concentration)
    return np.sum(adults * baseline_rate * change_in_risk)


def pm25_to_morts(delta_pm_ug_m3, population):
    return _excess_deaths(delta_pm_ug_m3, population, PM_BASE_RATE, PM_BETA)


def o3_to_morts(delta_o3_ppbv, population):
    return _excess_deaths(delta_o3_ppbv, population, O3_BASE_RATE, O3_BETA)


def health_impact(data_dir, composition):
    pop_file = Path(data_dir) / "GC_Output" / "Population_2015_c48.nc"
    with xr.open_dataset(pop_file) as ds:
        population = ds["pop"].values[0]
    o3_deaths = o3_to_morts(composition["dO3_sfc_pptv"] / 1000, population)
    pm_deaths = pm25_to_morts(composition["dPM_sfc_ng_m3"] / 1000, population)
    return {
        "population": np.sum(population),
        "O3_deaths": o3_deaths,
        "PM_deaths": pm_deaths,
        "total_deaths": o3_deaths + pm_deaths,
    }


def aggregate_co2e(co2_kg, nox_kg, contrail_co2e_kg):
    nox_co2e_kg = nox_kg * cfg.GWP100_NOX
    return {
        "CO2_kg": co2_kg,
        "NOx_kg": nox_co2e_kg,
        "contrail_kg": contrail_co2e_kg,
        "total_kg": co2_kg + nox_co2e_kg + contrail_co2e_kg,
    }


def calc_us_vsl(year=2024):
    if year != 2024:
        raise ValueError("Error")
    vsl_2006 = 7.4e6           
    income_elasticity = 0.7
    gdp_ratio = 1.86           
    deflator_ratio = 1.49     
    return vsl_2006 * gdp_ratio ** income_elasticity * deflator_ratio


def deaths_to_usd(deaths, year=2024):
    return deaths * calc_us_vsl(year)


def co2e_to_usd(co2e_kg):
    return co2e_kg / 1000 * SCC_USD_PER_T


def monetize_impacts(health, co2e, distance_m, n_flights, year=2024):
    """Annual costs by impact in 2024 US dollars."""
    cost = {
        "VSL_usd": calc_us_vsl(year),
        "O3_usd": deaths_to_usd(health["O3_deaths"], year),
        "PM_usd": deaths_to_usd(health["PM_deaths"], year),
        "CO2_usd": co2e_to_usd(co2e["CO2_kg"]),
        "NOx_usd": co2e_to_usd(co2e["NOx_kg"]),
        "contrail_usd": co2e_to_usd(co2e["contrail_kg"]),
    }
    cost["air_quality_usd"] = cost["O3_usd"] + cost["PM_usd"]
    cost["climate_usd"] = cost["CO2_usd"] + cost["NOx_usd"] + cost["contrail_usd"]
    cost["total_usd"] = cost["air_quality_usd"] + cost["climate_usd"]
    cost["climate_percent"] = 100 * cost["climate_usd"] / cost["total_usd"]
    seat_km = SEATS * distance_m / 1000 * n_flights
    cost["usd_per_ASK"] = cost["total_usd"] / seat_km
    return cost


def impact_assessment(data_dir, emissions, composition, contrails):
    health = health_impact(data_dir, composition)
    co2e = aggregate_co2e(emissions["CO2_kg"], emissions["NOx_kg"], contrails["CO2e_kg"])
    cost = monetize_impacts(health, co2e, emissions["distance_m"], emissions["n_flights"])
    rows = [
        ("Ozone mortalities worldwide", health["O3_deaths"], "deaths per year"),
        ("PM2.5 mortalities worldwide", health["PM_deaths"], "deaths per year"),
        ("Total air quality mortalities", health["total_deaths"], "deaths per year"),
        ("Climate impact of CO2", co2e["CO2_kg"] / 1000, "t CO2-eq (GWP100)"),
        ("Climate impact of NOx", co2e["NOx_kg"] / 1000, "t CO2-eq (GWP100)"),
        ("Climate impact of CO2 and NOx", (co2e["CO2_kg"] + co2e["NOx_kg"]) / 1000, "t CO2-eq (GWP100)"),
        ("Climate impact of contrails", co2e["contrail_kg"] / 1000, "t CO2-eq (GWP100)"),
        ("Total climate impact", co2e["total_kg"] / 1000, "t CO2-eq (GWP100)"),
        ("Value of a statistical life (US)", cost["VSL_usd"], "USD2024"),
        ("Social cost of carbon", SCC_USD_PER_T, "USD2024 per t CO2"),
        ("Cost of CO2 (climate)", cost["CO2_usd"], "USD2024"),
        ("Cost of NOx (climate)", cost["NOx_usd"], "USD2024"),
        ("Cost of contrails (climate)", cost["contrail_usd"], "USD2024"),
        ("Total climate cost", cost["climate_usd"], "USD2024"),
        ("Cost of ozone (air quality)", cost["O3_usd"], "USD2024"),
        ("Cost of PM2.5 (air quality)", cost["PM_usd"], "USD2024"),
        ("Total air quality cost", cost["air_quality_usd"], "USD2024"),
        ("Total environmental cost", cost["total_usd"], "USD2024"),
        ("Climate share of total cost", cost["climate_percent"], "%"),
        ("Environmental cost per available seat-km", cost["usd_per_ASK"], "USD2024 per seat-km"),
    ]
    return {"health": health, "co2e": co2e, "cost": cost, "rows": rows}


if __name__ == "__main__":
    import set1_emissions
    import set2_composition
    import set3_contrails

    data_dir = Path("..")
    emissions = set1_emissions.annual_emissions()
    composition = set2_composition.atmospheric_response(data_dir, emissions["NOx_kg"])
    contrails = set3_contrails.contrail_impact(data_dir, emissions["distance_m"], emissions["n_flights"])
    out = impact_assessment(data_dir, emissions, composition, contrails)
    print(f"Population in file: {out['health']['population']:.4g}")
    for label, value, unit in out["rows"]:
        print(f"{label:<45s}{value:>12.4e}  {unit}")
