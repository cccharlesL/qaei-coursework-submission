from pathlib import Path

import numpy as np

import config as cfg


LHR = (51.4775, -0.4613888888888889)
BOS = (42.363055555555555, -71.00638888888889)
CRUISE_ALT_M = 11000.0
if CRUISE_ALT_M <= 11000.0:
    TEMPERATURE_K = 288.15 - 0.0065 * CRUISE_ALT_M
    PRESSURE_PA = 101325 * (TEMPERATURE_K / 288.15) ** 5.2559
else:
    TEMPERATURE_K = 216.65
    pressure_11km_Pa = 101325 * (TEMPERATURE_K / 288.15) ** 5.2559
    PRESSURE_PA = pressure_11km_Pa * np.exp(
        -9.80665 * (CRUISE_ALT_M - 11000.0) / (cfg.R_AIR * TEMPERATURE_K)
    )


def _central_angle(lat1, lon1, lat2, lon2):
    return np.arccos(np.sin(lat1) * np.sin(lat2)
                     + np.cos(lat1) * np.cos(lat2) * np.cos(lon2 - lon1))


def cruise_waypoints(origin, destination, fraction):
    lat1, lon1 = np.radians(origin)
    lat2, lon2 = np.radians(destination)
    angle = _central_angle(lat1, lon1, lat2, lon2)
    a = np.sin((1 - fraction) * angle) / np.sin(angle)
    b = np.sin(fraction * angle) / np.sin(angle)
    x = a * np.cos(lat1) * np.cos(lon1) + b * np.cos(lat2) * np.cos(lon2)
    y = a * np.cos(lat1) * np.sin(lon1) + b * np.cos(lat2) * np.sin(lon2)
    z = a * np.sin(lat1) + b * np.sin(lat2)
    return np.degrees(np.arctan2(z, np.sqrt(x**2 + y**2))), np.degrees(np.arctan2(y, x))


def cruise_mission(origin, destination, mach):
    lat1, lon1 = np.radians(origin)
    lat2, lon2 = np.radians(destination)
    distance_m = cfg.R_EARTH_M * _central_angle(lat1, lon1, lat2, lon2)
    speed_m_s = mach * np.sqrt(cfg.GAMMA * cfg.R_AIR * TEMPERATURE_K)
    return distance_m, distance_m / speed_m_s


def cruise_fuel(lift_to_drag, distance_m, landing_mass_kg):
    overall_efficiency = 0.30
    factor_per_m = cfg.G / (lift_to_drag * cfg.LHV_J_KG * overall_efficiency)
    return landing_mass_kg * (np.exp(factor_per_m * distance_m) - 1)


def NOx_EI(icao_nox_g_kg, log_icao_flow, log_reference_flow, theta, delta):
    log_nox = np.interp(log_reference_flow, log_icao_flow, np.log(icao_nox_g_kg))
    specific_humidity = 0.0
    humidity_correction = -19.0 * (specific_humidity - 0.0063)
    return np.exp(log_nox) * np.sqrt(delta ** 1.02 / theta ** 3.3) * np.exp(humidity_correction)


def nvPM_EI(icao_mass_mg_kg, icao_number_per_kg, log_icao_flow, log_reference_flow):
    log_mass = np.interp(log_reference_flow, log_icao_flow, np.log(icao_mass_mg_kg))
    log_number = np.interp(log_reference_flow, log_icao_flow, np.log(icao_number_per_kg))
    return np.exp(log_mass), np.exp(log_number)


def cruise_emissions(fuel_kg, fuel_flow_engine_kg_s, mach):
    installation_factors = np.array([1.100, 1.020, 1.013, 1.010])
    icao_flow_kg_s = np.array([0.099, 0.279, 0.839, 1.023]) * installation_factors
    icao_nox_g_kg = np.array([5.74, 10.79, 22.01, 28.88])
    icao_mass_mg_kg = np.array([2.7, 0.4, 31.4, 37.7])
    icao_number_per_kg = np.array([3.25e14, 4.07e13, 4.01e14, 3.12e14])

    theta = TEMPERATURE_K / 288.15
    delta = PRESSURE_PA / 101325
    reference_flow = fuel_flow_engine_kg_s * theta ** 3.8 / delta * np.exp(0.2 * mach ** 2)
    log_icao_flow = np.log(icao_flow_kg_s)
    log_reference_flow = np.log(reference_flow)
    nox = NOx_EI(icao_nox_g_kg, log_icao_flow, log_reference_flow, theta, delta)
    mass, number = nvPM_EI(icao_mass_mg_kg, icao_number_per_kg, log_icao_flow, log_reference_flow)

    return {
        "CO2_kg": np.sum(fuel_kg) * cfg.EI_CO2,
        "H2O_kg": np.sum(fuel_kg) * cfg.EI_H2O,
        "NOx_kg": np.sum(fuel_kg * nox) / 1000,
        "nvPM_mass_kg": np.sum(fuel_kg * mass) / 1e6,
        "nvPM_number": np.sum(fuel_kg * number),
    }


def _fuel_grid(fuel_year_kg, n_flights, segment_fuel_kg):
    if segment_fuel_kg is None:
        fraction = np.linspace(0, 1, 5000)
        fuel_per_point = np.full(fraction.size, fuel_year_kg / fraction.size)
    else:
        count = len(segment_fuel_kg)
        fraction = (np.arange(count) + 0.5) / count
        fuel_per_point = n_flights / 2 * (segment_fuel_kg + segment_fuel_kg[::-1])

    lat, lon = cruise_waypoints(LHR, BOS, fraction)
    lat_edges = np.arange(-90, 91)
    lon_edges = np.arange(-180, 181)
    layer_bottom_m = 100 * int(CRUISE_ALT_M // 100)
    altitude_edges = np.array([layer_bottom_m, layer_bottom_m + 100])
    grid_kg, _ = np.histogramdd(
        (np.full(fraction.size, CRUISE_ALT_M), lat, lon),
        bins=(altitude_edges, lat_edges, lon_edges), weights=fuel_per_point,
    )
    radius_km = cfg.R_EARTH_M / 1000
    area_km2 = radius_km**2 * np.radians(1.0) * np.diff(np.sin(np.radians(lat_edges)))
    return grid_kg, grid_kg.sum(axis=0) / area_km2[:, None], altitude_edges


def _advanced_flight(time_s, landing_mass_kg, mach, n_engines):
    from set1_advanced import meem_nvpm, p3t3_nox, poll_schumann_cruise

    performance = poll_schumann_cruise(
        time_s, landing_mass_kg, TEMPERATURE_K, PRESSURE_PA, altitude_m=CRUISE_ALT_M, mach=mach
    )
    fuel_flight_kg = performance["fuel_flight_kg"]
    segment_fuel_kg = performance["segment_fuel_kg"]
    segment_flow_engine_kg_s = performance["fuel_flow_kg_s"] / n_engines
    bffm2_flight = cruise_emissions(segment_fuel_kg, segment_flow_engine_kg_s, mach)

    combustor = p3t3_nox(segment_flow_engine_kg_s, CRUISE_ALT_M, mach)
    mass, number = meem_nvpm(segment_flow_engine_kg_s, TEMPERATURE_K, PRESSURE_PA, mach)
    flight = dict(bffm2_flight)
    flight["NOx_kg"] = np.sum(segment_fuel_kg * combustor["nox_g_kg"]) / 1000
    flight["nvPM_mass_kg"] = np.sum(segment_fuel_kg * mass) / 1e6
    flight["nvPM_number"] = np.sum(segment_fuel_kg * number)

    diagnostics = {
        "cruise_start_mass_kg": performance["start_mass_kg"],
        "mean_engine_efficiency": np.mean(performance["engine_efficiency"]),
        "mean_lift_to_drag": np.mean(performance["lift_to_drag"]),
        "mean_T3_K": np.average(combustor["T3_K"], weights=segment_fuel_kg),
        "mean_P3_Pa": np.average(combustor["P3_Pa"], weights=segment_fuel_kg),
        "EI_NOx_BFFM2_g_kg": bffm2_flight["NOx_kg"] * 1000 / fuel_flight_kg,
        "EI_nvPM_mass_BFFM2_mg_kg": bffm2_flight["nvPM_mass_kg"] * 1e6 / fuel_flight_kg,
        "EI_nvPM_num_BFFM2_per_kg": bffm2_flight["nvPM_number"] / fuel_flight_kg,
    }
    return fuel_flight_kg, flight, segment_fuel_kg, diagnostics


def annual_emissions(out_dir=None, method="basic"):
    if method not in ("basic", "advanced"):
        raise ValueError("method must be 'basic' or 'advanced'.")

    mach = 0.78
    n_engines = 2
    seats = 206
    passenger_mass_kg = 100.0
    max_takeoff_mass_kg = 97000.0
    fuel_capacity_kg = 26300.0
    load_factor = 0.80
    lift_to_drag = 20.0
    n_flights = 2 * 365

    distance_m, time_s = cruise_mission(LHR, BOS, mach)
    max_payload_kg = seats * passenger_mass_kg
    empty_mass_kg = max_takeoff_mass_kg - max_payload_kg - fuel_capacity_kg
    landing_mass_kg = empty_mass_kg + load_factor * max_payload_kg

    if method == "basic":
        segment_fuel_kg = None
        fuel_flight_kg = cruise_fuel(lift_to_drag, distance_m, landing_mass_kg)
        mean_flow_engine_kg_s = fuel_flight_kg / time_s / n_engines
        flight = cruise_emissions(fuel_flight_kg, mean_flow_engine_kg_s, mach)
    else:
        fuel_flight_kg, flight, segment_fuel_kg, diagnostics = _advanced_flight(
            time_s, landing_mass_kg, mach, n_engines
        )

    nox_g_kg = flight["NOx_kg"] * 1000 / fuel_flight_kg
    nvpm_mass_mg_kg = flight["nvPM_mass_kg"] * 1e6 / fuel_flight_kg
    nvpm_number_per_kg = flight["nvPM_number"] / fuel_flight_kg
    fuel_year_kg = fuel_flight_kg * n_flights
    co2_year_kg = flight["CO2_kg"] * n_flights
    h2o_year_kg = flight["H2O_kg"] * n_flights
    nox_year_kg = flight["NOx_kg"] * n_flights
    nvpm_year_kg = flight["nvPM_mass_kg"] * n_flights
    nvpm_year_number = flight["nvPM_number"] * n_flights

    fuel_grid_3d_kg, fuel_grid_kg_km2, altitude_edges_m = _fuel_grid(
        fuel_year_kg, n_flights, segment_fuel_kg
    )

    results = {
        "distance_m": distance_m,
        "time_s": time_s,
        "fuel_flight_kg": fuel_flight_kg,
        "fuel_flow_engine_kg_s": fuel_flight_kg / time_s / n_engines,
        "EI_NOx_g_kg": nox_g_kg,
        "EI_nvPM_mass_mg_kg": nvpm_mass_mg_kg,
        "EI_nvPM_num_per_kg": nvpm_number_per_kg,
        "n_flights": n_flights,
        "fuel_kg": fuel_year_kg,
        "CO2_kg": co2_year_kg,
        "H2O_kg": h2o_year_kg,
        "NOx_kg": nox_year_kg,
        "nvPM_mass_kg": nvpm_year_kg,
        "nvPM_number": nvpm_year_number,
        "fuel_grid_kg_km2": fuel_grid_kg_km2,
        "fuel_grid_3d_kg": fuel_grid_3d_kg,
        "altitude_edges_m": altitude_edges_m,
    }
    results["rows"] = [
        ("Total fuel burn", fuel_year_kg, "kg"),
        ("Total CO2 emissions", co2_year_kg, "kg CO2"),
        ("Total NOx emissions", nox_year_kg, "kg NOx (as NO2)"),
        ("Total nvPM number emissions", nvpm_year_number, "particles"),
        ("Total nvPM mass emissions", nvpm_year_kg, "kg"),
    ]
    if method == "advanced":
        results.update(diagnostics)
        results["rows"].extend([
            ("Cruise fuel per flight", fuel_flight_kg, "kg"),
            ("Cruise start mass", results["cruise_start_mass_kg"], "kg"),
            ("Mean overall engine efficiency", results["mean_engine_efficiency"], "1"),
            ("Mean lift to drag ratio", results["mean_lift_to_drag"], "1"),
            ("Fuel-weighted compressor exit T3", results["mean_T3_K"], "K"),
            ("Fuel-weighted compressor exit P3", results["mean_P3_Pa"], "Pa"),
            ("EI NOx (P3-T3)", nox_g_kg, "g/kg"),
            ("EI NOx (BFFM2, for comparison)", results["EI_NOx_BFFM2_g_kg"], "g/kg"),
            ("EI nvPM number (MEEM2)", nvpm_number_per_kg, "1/kg"),
            ("EI nvPM number (BFFM2, for comparison)", results["EI_nvPM_num_BFFM2_per_kg"], "1/kg"),
            ("EI nvPM mass (MEEM2)", nvpm_mass_mg_kg, "mg/kg"),
            ("EI nvPM mass (BFFM2, for comparison)", results["EI_nvPM_mass_BFFM2_mg_kg"], "mg/kg"),
        ])

    if out_dir is not None:
        import plotting

        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        plotting.plot_fuelburn(fuel_grid_kg_km2, out_dir / "Fuelburn.png")

    return results


if __name__ == "__main__":
    results = annual_emissions(out_dir="Results_Basic")
    for name, value in results.items():
        if np.isscalar(value):
            print(f"{name:<24s}{value:.5g}")
    print("Fuel map:", Path("Results_Basic/Fuelburn.png").resolve())
