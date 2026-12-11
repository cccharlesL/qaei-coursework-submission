from pathlib import Path

import numpy as np
import openmdao.api as om
import pycycle.api as pyc

# Sea-level
RATED_THRUST_N = 147300.0
BYPASS_RATIO = 11.6
OVERALL_PRESSURE_RATIO = 38.1

# Assumed
FAN_PRESSURE_RATIO = 1.45
LPC_PRESSURE_RATIO = 2.0
TURBINE_INLET_TEMPERATURE_K = 1810.0
EFFICIENCY = {"fan": 0.926, "lpc": 0.896, "hpc": 0.876, "hpt": 0.896, "lpt": 0.916}

MAP_DESIGN_POINT = {"fan": (0.92, 1.8), "lpc": (0.92, 2.2)}

# Losses, cooling flows and design Mach numbers from the pyCycle example.
CYCLE_PARAMETERS = [
    ("inlet.ram_recovery", 0.9990), ("duct4.dPqP", 0.0048), ("duct6.dPqP", 0.0101),
    ("burner.dPqP", 0.0540), ("duct11.dPqP", 0.0051), ("duct13.dPqP", 0.0107),
    ("duct15.dPqP", 0.0149), ("core_nozz.Cv", 0.9933), ("byp_nozz.Cv", 0.9939),
    ("hpc.cool1:frac_W", 0.050708), ("hpc.cool1:frac_P", 0.5), ("hpc.cool1:frac_work", 0.5),
    ("hpc.cool2:frac_W", 0.020274), ("hpc.cool2:frac_P", 0.55), ("hpc.cool2:frac_work", 0.5),
    ("bld3.cool3:frac_W", 0.067214), ("bld3.cool4:frac_W", 0.101256),
    ("hpt.cool3:frac_P", 1.0), ("hpt.cool4:frac_P", 0.0),
    ("lpt.cool1:frac_P", 1.0), ("lpt.cool2:frac_P", 0.0),
]
DESIGN_MACH = [
    ("inlet.MN", 0.60), ("fan.MN", 0.45), ("splitter.MN1", 0.31), ("splitter.MN2", 0.45),
    ("duct4.MN", 0.31), ("lpc.MN", 0.31), ("duct6.MN", 0.36), ("hpc.MN", 0.24),
    ("bld3.MN", 0.30), ("burner.MN", 0.10), ("hpt.MN", 0.37), ("duct11.MN", 0.31),
    ("lpt.MN", 0.41), ("duct13.MN", 0.45), ("duct15.MN", 0.46),
]


class Turbofan(pyc.Cycle):

    def setup(self):
        design = self.options["design"]
        self.options["thermo_method"] = "TABULAR"
        self.options["thermo_data"] = pyc.AIR_JETA_TAB_SPEC

        # The scaled maps let the fan and LPC share a shaft without modelling gearbox speed.
        low = [("Nmech", "LP_Nmech")]
        high = [("Nmech", "HP_Nmech")]
        self.add_subsystem("fc", pyc.FlightConditions())
        self.add_subsystem("inlet", pyc.Inlet())
        self.add_subsystem("fan", pyc.Compressor(map_data=pyc.FanMap, map_extrap=True), promotes_inputs=low)
        self.add_subsystem("splitter", pyc.Splitter())
        self.add_subsystem("duct4", pyc.Duct())
        self.add_subsystem("lpc", pyc.Compressor(map_data=pyc.LPCMap, map_extrap=True), promotes_inputs=low)
        self.add_subsystem("duct6", pyc.Duct())
        self.add_subsystem("hpc", pyc.Compressor(map_data=pyc.HPCMap, bleed_names=["cool1", "cool2"],
                                                 map_extrap=True), promotes_inputs=high)
        self.add_subsystem("bld3", pyc.BleedOut(bleed_names=["cool3", "cool4"]))
        self.add_subsystem("burner", pyc.Combustor(fuel_type="FAR"))
        self.add_subsystem("hpt", pyc.Turbine(map_data=pyc.HPTMap, bleed_names=["cool3", "cool4"],
                                              map_extrap=True), promotes_inputs=high)
        self.add_subsystem("duct11", pyc.Duct())
        self.add_subsystem("lpt", pyc.Turbine(map_data=pyc.LPTMap, bleed_names=["cool1", "cool2"],
                                              map_extrap=True), promotes_inputs=low)
        self.add_subsystem("duct13", pyc.Duct())
        self.add_subsystem("core_nozz", pyc.Nozzle(nozzType="CV", lossCoef="Cv"))
        self.add_subsystem("duct15", pyc.Duct())
        self.add_subsystem("byp_nozz", pyc.Nozzle(nozzType="CV", lossCoef="Cv"))
        self.add_subsystem("lp_shaft", pyc.Shaft(num_ports=3), promotes_inputs=low)
        self.add_subsystem("hp_shaft", pyc.Shaft(num_ports=2), promotes_inputs=high)
        self.add_subsystem("perf", pyc.Performance(num_nozzles=2, num_burners=1))

        self.connect("inlet.Fl_O:tot:P", "perf.Pt2")
        self.connect("hpc.Fl_O:tot:P", "perf.Pt3")
        self.connect("burner.Wfuel", "perf.Wfuel_0")
        self.connect("inlet.F_ram", "perf.ram_drag")
        self.connect("core_nozz.Fg", "perf.Fg_0")
        self.connect("byp_nozz.Fg", "perf.Fg_1")
        self.connect("fan.trq", "lp_shaft.trq_0")
        self.connect("lpc.trq", "lp_shaft.trq_1")
        self.connect("lpt.trq", "lp_shaft.trq_2")
        self.connect("hpc.trq", "hp_shaft.trq_0")
        self.connect("hpt.trq", "hp_shaft.trq_1")
        self.connect("fc.Fl_O:stat:P", "core_nozz.Ps_exhaust")
        self.connect("fc.Fl_O:stat:P", "byp_nozz.Ps_exhaust")

        balance = self.add_subsystem("balance", om.BalanceComp())
        if design:
            # At design, match rated thrust and turbine inlet temperature and balance both shafts.
            balance.add_balance("W", units="lbm/s", eq_units="lbf", val=1200.0)
            self.connect("balance.W", "fc.W")
            self.connect("perf.Fn", "balance.lhs:W")
            self.promotes("balance", inputs=[("rhs:W", "Fn_DES")])
            balance.add_balance("FAR", eq_units="degR", lower=1e-4, val=0.028)
            self.connect("balance.FAR", "burner.Fl_I:FAR")
            self.connect("burner.Fl_O:tot:T", "balance.lhs:FAR")
            self.promotes("balance", inputs=[("rhs:FAR", "T4_MAX")])
            for turbine, shaft in [("lpt", "lp_shaft"), ("hpt", "hp_shaft")]:
                balance.add_balance(turbine + "_PR", val=5.0, lower=1.001, upper=20.0,
                                    eq_units="hp", use_mult=True, mult_val=-1)
                self.connect("balance." + turbine + "_PR", turbine + ".PR")
                self.connect(shaft + ".pwr_in_real", "balance.lhs:" + turbine + "_PR")
                self.connect(shaft + ".pwr_out_real", "balance.rhs:" + turbine + "_PR")
        else:
            # Off design, keep the nozzle areas fixed and solve for the requested thrust.
            balance.add_balance("FAR", val=0.025, lower=1e-4, eq_units="lbf")
            self.connect("balance.FAR", "burner.Fl_I:FAR")
            self.connect("perf.Fn", "balance.lhs:FAR")
            self.promotes("balance", inputs=[("rhs:FAR", "Fn_target")])
            balance.add_balance("W", units="lbm/s", lower=10.0, upper=5000.0, eq_units="inch**2")
            self.connect("balance.W", "fc.W")
            self.connect("core_nozz.Throat:stat:area", "balance.lhs:W")
            balance.add_balance("BPR", lower=2.0, upper=30.0, eq_units="inch**2")
            self.connect("balance.BPR", "splitter.BPR")
            self.connect("byp_nozz.Throat:stat:area", "balance.lhs:BPR")
            for name, shaft, speed in [("lp_Nmech", "lp_shaft", "LP_Nmech"), ("hp_Nmech", "hp_shaft", "HP_Nmech")]:
                balance.add_balance(name, val=5000.0, units="rpm", lower=200.0,
                                    eq_units="hp", use_mult=True, mult_val=-1)
                self.connect("balance." + name, speed)
                self.connect(shaft + ".pwr_in_real", "balance.lhs:" + name)
                self.connect(shaft + ".pwr_out_real", "balance.rhs:" + name)

        path = ["fc", "inlet", "fan", "splitter"]
        core = ["duct4", "lpc", "duct6", "hpc", "bld3", "burner", "hpt", "duct11", "lpt", "duct13", "core_nozz"]
        for upstream, downstream in zip(path[:-1], path[1:]):
            self.pyc_connect_flow(upstream + ".Fl_O", downstream + ".Fl_I")
        self.pyc_connect_flow("splitter.Fl_O1", "duct4.Fl_I")
        for upstream, downstream in zip(core[:-1], core[1:]):
            self.pyc_connect_flow(upstream + ".Fl_O", downstream + ".Fl_I")
        self.pyc_connect_flow("splitter.Fl_O2", "duct15.Fl_I")
        self.pyc_connect_flow("duct15.Fl_O", "byp_nozz.Fl_I")
        self.pyc_connect_flow("hpc.cool1", "lpt.cool1", connect_stat=False)
        self.pyc_connect_flow("hpc.cool2", "lpt.cool2", connect_stat=False)
        self.pyc_connect_flow("bld3.cool3", "hpt.cool3", connect_stat=False)
        self.pyc_connect_flow("bld3.cool4", "hpt.cool4", connect_stat=False)

        newton = self.nonlinear_solver = om.NewtonSolver()
        newton.options["atol"] = 1e-6
        # Allow retries inside components but require the full cycle to converge.
        newton.options["err_on_non_converge"] = True
        newton.options["rtol"] = 1e-99
        newton.options["iprint"] = -1
        newton.options["maxiter"] = 60
        newton.options["solve_subsystems"] = True
        newton.options["max_sub_solves"] = 1000
        newton.options["reraise_child_analysiserror"] = False
        newton.linesearch = om.ArmijoGoldsteinLS()
        newton.linesearch.options["maxiter"] = 3
        newton.linesearch.options["rho"] = 0.75
        self.linear_solver = om.DirectSolver()
        super().setup()


class EngineModel(pyc.MPCycle):
    def initialize(self):
        self.options.declare("off_design", default=True)
        super().initialize()

    def setup(self):
        self.pyc_add_pnt("DESIGN", Turbofan(thermo_method="TABULAR"))
        for name, value in DESIGN_MACH:
            self.set_input_defaults("DESIGN." + name, value)
        self.set_input_defaults("DESIGN.LP_Nmech", 3800.0, units="rpm")
        self.set_input_defaults("DESIGN.HP_Nmech", 22000.0, units="rpm")
        for name, value in CYCLE_PARAMETERS:
            self.pyc_add_cycle_param(name, value)
        self.pyc_add_cycle_param("hp_shaft.HPX", 0.0, units="hp")
        if self.options["off_design"]:
            self.pyc_add_pnt("OD", Turbofan(design=False, thermo_method="TABULAR"))
            self.pyc_use_default_des_od_conns()
            self.pyc_connect_des_od("core_nozz.Throat:stat:area", "balance.rhs:W")
            self.pyc_connect_des_od("byp_nozz.Throat:stat:area", "balance.rhs:BPR")
        super().setup()


def build_engine(off_design=True, guess=None):
    problem = om.Problem(reports=False)
    problem.model = EngineModel(off_design=off_design)
    problem.setup()
    problem.set_solver_print(level=-1)

    # Include the duct losses when splitting the overall pressure ratio.
    hpc_pressure_ratio = OVERALL_PRESSURE_RATIO / (
        FAN_PRESSURE_RATIO * LPC_PRESSURE_RATIO * (1 - 0.0048) * (1 - 0.0101)
    )
    problem.set_val("DESIGN.fan.PR", FAN_PRESSURE_RATIO)
    problem.set_val("DESIGN.lpc.PR", LPC_PRESSURE_RATIO)
    problem.set_val("DESIGN.hpc.PR", hpc_pressure_ratio)
    for component, efficiency in EFFICIENCY.items():
        problem.set_val("DESIGN." + component + ".eff", efficiency)
    for component, (speed, r_line) in MAP_DESIGN_POINT.items():
        problem.set_val("DESIGN." + component + ".map.NcMap", speed)
        problem.set_val("DESIGN." + component + ".map.RlineMap", r_line)
    problem.set_val("DESIGN.splitter.BPR", BYPASS_RATIO)
    problem.set_val("DESIGN.fc.alt", 0.0, units="m")
    problem.set_val("DESIGN.fc.MN", 0.001)
    problem.set_val("DESIGN.T4_MAX", TURBINE_INLET_TEMPERATURE_K, units="K")
    problem.set_val("DESIGN.Fn_DES", RATED_THRUST_N, units="N")

    # Initial guesses for Newton's method.
    problem["DESIGN.balance.FAR"] = 0.028
    problem["DESIGN.balance.W"] = 1200.0
    problem["DESIGN.balance.lpt_PR"] = 6.0
    problem["DESIGN.balance.hpt_PR"] = 4.0
    problem["DESIGN.fc.balance.Pt"] = 14.7
    problem["DESIGN.fc.balance.Tt"] = 518.67
    if guess is not None:
        for name in ["FAR", "W", "lpt_PR", "hpt_PR"]:
            problem["DESIGN.balance." + name] = guess["balance." + name]
        problem.set_val("OD.fc.alt", 0.0, units="m")
        problem.set_val("OD.fc.MN", 0.001)
        problem.set_val("OD.Fn_target", RATED_THRUST_N, units="N")
        problem["OD.balance.FAR"] = guess["balance.FAR"]
        problem["OD.balance.W"] = guess["balance.W"]
        problem["OD.balance.BPR"] = BYPASS_RATIO
        problem["OD.balance.lp_Nmech"] = 3800.0
        problem["OD.balance.hp_Nmech"] = 22000.0
        problem["OD.hpt.PR"] = guess["balance.hpt_PR"]
        problem["OD.lpt.PR"] = guess["balance.lpt_PR"]
        for compressor in ["fan", "lpc", "hpc"]:
            problem["OD." + compressor + ".map.RlineMap"] = guess[compressor + ".map.RlineMap"]
    return problem


def check_final_residual(cycle):
    """Check the residual after the solver accepts a point."""
    cycle.run_apply_nonlinear()
    _, _, residuals = cycle.get_nonlinear_vectors()
    # Use the Newton solver's scaling and tolerance here too.
    with cycle._scaled_context_all():
        residual_norm = residuals.get_norm()
    if not np.isfinite(residual_norm) or residual_norm > cycle.nonlinear_solver.options["atol"]:
        raise RuntimeError(f"{cycle.pathname}: final scaled residual is {residual_norm:.6g}.")


def run_point(problem, altitude_m, mach, thrust_N):
    """Solve one off-design point for the lookup table."""
    problem.set_val("OD.fc.alt", altitude_m, units="m")
    problem.set_val("OD.fc.MN", max(mach, 0.001))
    problem.set_val("OD.Fn_target", thrust_N, units="N")
    problem.run_model()
    check_final_residual(problem.model.OD)
    solved_thrust_N = problem.get_val("OD.perf.Fn", units="N")[0]
    if not abs(solved_thrust_N / thrust_N - 1) < 1e-4:
        raise RuntimeError(f"Engine model did not converge at {altitude_m} m, Mach {mach}, {thrust_N} N.")
    flow = problem.get_val("OD.burner.Wfuel", units="kg/s")[0]
    T3 = problem.get_val("OD.hpc.Fl_O:tot:T", units="K")[0]
    P3 = problem.get_val("OD.hpc.Fl_O:tot:P", units="Pa")[0]
    T4 = problem.get_val("OD.burner.Fl_O:tot:T", units="K")[0]
    far = problem["OD.balance.FAR"][0]
    state = np.array([flow, T3, P3, T4, far])
    if not np.all(np.isfinite(state)) or np.any(state <= 0) or T4 <= T3:
        raise RuntimeError(f"Invalid burner state at {altitude_m} m, Mach {mach}, {thrust_N} N.")
    return [altitude_m, mach, thrust_N, flow, T3, P3, T4, far]


if __name__ == "__main__":
    # Use the converged design point to start the off-design runs.
    design = build_engine(off_design=False)
    design.run_model()
    check_final_residual(design.model.DESIGN)
    names = ["balance.FAR", "balance.W", "balance.lpt_PR", "balance.hpt_PR",
             "fan.map.RlineMap", "lpc.map.RlineMap", "hpc.map.RlineMap"]
    guess = {name: design["DESIGN." + name][0] for name in names}
    print("Design fuel flow (kg/s):", design.get_val("DESIGN.burner.Wfuel", units="kg/s")[0])

    # Sea-level sweep from take-off down to idle (7%).
    ground = build_engine(guess=guess)
    thrust_fractions = np.append(np.arange(1.00, 0.09, -0.05), 0.07)
    rows = [run_point(ground, 0.0, 0.0, fraction * RATED_THRUST_N) for fraction in thrust_fractions]
    rows = rows[::-1]
    print("Ground line done")

    # Step up to cruise gradually to keep the solver close to its previous solution.
    cruise = build_engine(guess=guess)
    waypoints = np.array([(0, 0.0, 147.3e3), (0, 0.2, 80e3), (2000, 0.4, 50e3), (4000, 0.5, 38e3),
                          (6000, 0.6, 29e3), (8000, 0.7, 22e3), (10000, 0.75, 18e3), (11000, 0.78, 12e3)])
    run_point(cruise, *waypoints[0])
    for start, end in zip(waypoints[:-1], waypoints[1:]):
        run_point(cruise, *(start + end) / 2)
        run_point(cruise, *end)
    print("Reached cruise")

    # Cruise, then the altitude and Mach sensitivity cases.
    # Alternate directions to start each sweep at the previous endpoint.
    cruise_thrust_N = np.arange(12e3, 26.5e3, 1e3)
    cases = [(11000.0, 0.78), (10363.2, 0.78), (11582.4, 0.78), (11000.0, 0.76), (11000.0, 0.80)]
    for index, (altitude_m, mach) in enumerate(cases):
        sweep = cruise_thrust_N if index % 2 == 0 else cruise_thrust_N[::-1]
        block = [run_point(cruise, altitude_m, mach, thrust_N) for thrust_N in sweep]
        rows.extend(sorted(block, key=lambda row: row[2]))
        print("Cruise case done:", altitude_m, "m, Mach", mach)

    header = "altitude_m,mach,thrust_N,fuel_flow_kg_s,T3_K,P3_Pa,T4_K,fuel_air_ratio"
    table_path = Path(__file__).with_name("engine_cycle_table.csv")
    np.savetxt(table_path, np.array(rows), delimiter=",", header=header, comments="", fmt="%.6g")
    print("Saved", table_path.resolve())
