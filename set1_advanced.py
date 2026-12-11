from pathlib import Path

import numpy as np

import config as cfg


# ICAO EDB v32, UID 01P22PW165, idle / approach / climb-out / takeoff.
MODE_FRACTION = np.array([0.07, 0.30, 0.85, 1.00])
LTO_NOX_G_KG = np.array([5.73951983430743, 10.786516725514957, 22.006597969375434, 28.883138417833834])
LTO_FLOW_KG_S = np.array([0.099, 0.278, 0.839, 1.023])
LTO_MASS_MG_KG = np.array([6.024876850994758, 0.8665462596773637, 38.71285931083003, 44.89306945130397])
LTO_NUMBER_PER_KG = np.array([4506700091158592, 430199457200704, 1380406414758400, 871554160368128])


def poll_schumann_cruise(time_s, landing_mass_kg, temperature_K, pressure_Pa, *, altitude_m=11000.0, mach=0.78):
    if min(time_s, landing_mass_kg, temperature_K, pressure_Pa) <= 0:
        raise ValueError("Flight inputs must be positive.")
    altitude_ft = altitude_m / 0.3048
    fuel_capacity_kg = 26300.0
    n_segments = 5000
    efficiency_scale = 1.0  # Central value for the ±5% sensitivity.

    #coefficients
    wing_area_m2 = 122.4
    aspect_ratio = 10.16317729
    cos_sweep = 0.906307767
    fuselage_drag_factor = 0.025084952
    geometry_drag_factor = 8.080988052
    wave_onset = 0.873049689
    wave_reference = 0.973612104
    wing_constant = 0.776932809
    wave_drag_factor = 0.077052255
    design_mach = 0.7527
    design_thrust_coefficient = 0.032774858
    efficiency_coefficient = 0.379556514
    efficiency_exponent = 0.38526913
    deterioration_factor = 0.025

    max_mach = 0.82
    if pressure_Pa > 37618.41516:
        max_mach = np.sqrt(2) * np.sqrt(np.sqrt(1 + 2 / cfg.GAMMA * 20882.78822 / pressure_Pa) - 1)
    if not 0.4 <= mach <= max_mach or not 0 <= altitude_ft <= 39101.04987:
        raise ValueError("Flight conditions are outside this A21N cruise implementation's limits.")

    speed_m_s = mach * np.sqrt(cfg.GAMMA * cfg.R_AIR * temperature_K)
    dynamic_pressure_Pa = 0.5 * cfg.GAMMA * pressure_Pa * mach ** 2
    viscosity = 1.458e-6 * temperature_K ** 1.5 / (110.4 + temperature_K)
    reynolds_number = np.sqrt(wing_area_m2) * mach * pressure_Pa / viscosity * np.sqrt( cfg.GAMMA / (cfg.R_AIR * temperature_K) )
    skin_friction = 0.0269 / reynolds_number ** 0.14
    zero_lift_drag = skin_friction * geometry_drag_factor
    lift_drag_factor = 0.8 * (1 - 0.53 * cos_sweep) * zero_lift_drag
    oswald_efficiency = 1.075 / ( 1.03 + fuselage_drag_factor + lift_drag_factor * np.pi * aspect_ratio)
    best_thrust_coefficient = design_thrust_coefficient * ( (1 + 0.55 * mach) / (1 + 0.55 * design_mach) / (mach / design_mach) ** 2 )
    max_efficiency = efficiency_coefficient / (1 + deterioration_factor) * mach ** efficiency_exponent

    #
    segment_time_s = time_s / n_segments
    mass_midpoint_kg = np.full(n_segments, landing_mass_kg)
    for iteration in range(40):
        lift_coefficient = mass_midpoint_kg * cfg.G / (dynamic_pressure_Pa * wing_area_m2)
        critical_mach = wing_constant - 0.10 * lift_coefficient / cos_sweep ** 2
        wave_parameter = mach * cos_sweep / critical_mach
        wave_drag = cos_sweep ** 3 * wave_drag_factor * np.maximum(wave_parameter - wave_onset, 0) ** 2
        wave_drag = wave_drag + 70.0 * np.maximum(wave_parameter - wave_reference, 0) ** 4
        induced_drag = lift_coefficient ** 2 / (np.pi * aspect_ratio * oswald_efficiency)
        drag_coefficient = zero_lift_drag + induced_drag + wave_drag
        thrust_N = dynamic_pressure_Pa * wing_area_m2 * drag_coefficient

        # Level cruise gives CT = CD.
        thrust_ratio = drag_coefficient / best_thrust_coefficient
        low_thrust_efficiency = thrust_ratio * ( 10 * (1 - 0.8 * 0.43) + thrust_ratio * (33.3333 * (-1 + 0.97 * 0.43) + thrust_ratio * 37.037 * (1 - 0.43)))
        high_thrust_efficiency = 0.57 + 0.86 * thrust_ratio - 0.43 * thrust_ratio ** 2
        relative_efficiency = np.where(thrust_ratio < 0.3, low_thrust_efficiency, high_thrust_efficiency)
        engine_efficiency = np.maximum(relative_efficiency, 0.5) * max_efficiency * efficiency_scale
        fuel_flow_kg_s = thrust_N * speed_m_s / (engine_efficiency * cfg.LHV_J_KG)
        segment_fuel_kg = fuel_flow_kg_s * segment_time_s

        fuel_to_landing_kg = np.cumsum(segment_fuel_kg[::-1])[::-1]
        updated_mass_kg = landing_mass_kg + fuel_to_landing_kg - 0.5 * segment_fuel_kg
        if np.max(np.abs(updated_mass_kg - mass_midpoint_kg)) < 1e-7:
            break
        mass_midpoint_kg = updated_mass_kg
    else:
        raise RuntimeError("The PS cruise mass calculation did not converge.")

    fuel_flight_kg = np.sum(segment_fuel_kg)
    start_mass_kg = landing_mass_kg + fuel_flight_kg
    turbine_temperature_K = 0.92 * 2000 * (1 - np.exp(62.8 - 0.0325 * 2016))
    throttle_limit = turbine_temperature_K / temperature_K / (
        6.202228431 * (1 - 0.53 * (mach - 0.787080092) ** 2) * (1 + 0.2 * mach ** 2)
    ) * 1.2
    max_thrust_coefficient = (1 + 2.5 * (throttle_limit - 1)) * best_thrust_coefficient
    altitude_ratio = altitude_ft / 10000
    min_fuel_flow_kg_s = 0.179714609 * (1 - 0.178 * altitude_ratio + 0.0085 * altitude_ratio ** 2)
    flow_conversion = (temperature_K / 288.15) ** 3.8 / (pressure_Pa / 101325) * np.exp(0.2 * mach ** 2)
    max_fuel_flow_kg_s = 1.771291826 / max(flow_conversion, 1.0)
    if start_mass_kg > 93500:
        raise ValueError("Cruise start mass exceeds the aircraft/model mass limit.")
    if fuel_flight_kg > fuel_capacity_kg:
        raise ValueError("Cruise fuel exceeds the aircraft fuel capacity.")
    if np.any(drag_coefficient > max_thrust_coefficient):
        raise ValueError("Required cruise thrust exceeds the PS available-thrust limit.")
    if np.any(fuel_flow_kg_s < min_fuel_flow_kg_s) or np.any(fuel_flow_kg_s > max_fuel_flow_kg_s):
        raise ValueError("Calculated cruise fuel flow is outside the PS operating limits.")

    return {
        "fuel_flight_kg": fuel_flight_kg,
        "segment_fuel_kg": segment_fuel_kg,
        "fuel_flow_kg_s": fuel_flow_kg_s,
        "mass_midpoint_kg": mass_midpoint_kg,
        "engine_efficiency": engine_efficiency,
        "lift_to_drag": lift_coefficient / drag_coefficient,
        "thrust_N": thrust_N,
        "start_mass_kg": start_mass_kg,
        "iterations": iteration + 1,
    }


def _interpolate(points, axis, values, quantity):
    """Interpolate only inside a strictly increasing pyCycle or certification axis."""
    if len(axis) < 2 or not np.all(np.diff(axis) > 0):
        raise ValueError(f"Missing or unordered {quantity} axis.")
    if not np.all((points >= axis[0]) & (points <= axis[-1])):
        raise ValueError(f"{quantity} is outside the tabulated range.")
    return np.interp(points, axis, values)


def p3t3_nox(fuel_flow_engine_kg_s, altitude_m, mach):
    """Match ground certification modes by thrust and cruise states by PS fuel flow."""
    table = np.genfromtxt(Path(__file__).with_name("engine_cycle_table.csv"), delimiter=",", names=True)
    ground = table[(table["altitude_m"] == 0) & (table["mach"] == 0)]
    cruise = table[np.isclose(table["altitude_m"], altitude_m) & np.isclose(table["mach"], mach)]
    t3 = _interpolate(fuel_flow_engine_kg_s, cruise["fuel_flow_kg_s"], cruise["T3_K"], "cruise fuel flow")
    p3 = _interpolate(fuel_flow_engine_kg_s, cruise["fuel_flow_kg_s"], cruise["P3_Pa"], "cruise fuel flow")

    # The ground sweep was solved at percentages of the model's rated 147.3 kN.
    mode_t3 = _interpolate(MODE_FRACTION * 147300.0, ground["thrust_N"], ground["T3_K"], "ground thrust")
    ground_ei = np.exp(_interpolate(t3, mode_t3, np.log(LTO_NOX_G_KG), "certification T3"))
    ground_p3 = _interpolate(t3, ground["T3_K"], ground["P3_Pa"], "ground T3")
    # The coursework central case assumes dry air and an RQL pressure exponent of 0.4.
    cruise_ei = ground_ei * (p3 / ground_p3)**0.4 * np.exp(19 * 0.0063)
    return {"nox_g_kg": cruise_ei, "T3_K": t3, "P3_Pa": p3,
            "ground_P3_Pa": ground_p3, "ground_nox_g_kg": ground_ei}


def meem_nvpm(fuel_flow_engine_kg_s, temperature_K, pressure_Pa, mach):
    theta = temperature_K / 288.15
    delta = pressure_Pa / 101325.0
    sea_level_flow = fuel_flow_engine_kg_s * theta**3.8 / delta * np.exp(0.2 * mach**2)
    sea_level_flow = np.clip(sea_level_flow, LTO_FLOW_KG_S[0], LTO_FLOW_KG_S[-1])
    installed_flow = LTO_FLOW_KG_S * np.array([1.100, 1.020, 1.013, 1.010])
    cruise_factor = delta**1.377 / theta**4.455 * 1.1**2.5
    mass_mg_kg = np.interp(sea_level_flow, installed_flow, LTO_MASS_MG_KG) * cruise_factor
    number_per_kg = np.interp(sea_level_flow, installed_flow, LTO_NUMBER_PER_KG) * cruise_factor
    return mass_mg_kg, number_per_kg


if __name__ == "__main__":
    from set1_emissions import annual_emissions

    results = annual_emissions(out_dir="Results_Advanced", method="advanced")
    for name, value in results.items():
        if np.isscalar(value):
            print(f"{name:<30s}{value:.5g}")
    print("Fuel map:", Path("Results_Advanced/Fuelburn.png").resolve())
