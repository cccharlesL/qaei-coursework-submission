import argparse
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import set1_emissions


def write_numerical(path, rows):
    output = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    temporary_path = Path(output.name)
    try:
        with output:
            for label, value, unit in rows:
                output.write(f"{label:<45s}{value:>14.5e}  {unit}\n")
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def run_all(data_dir, out_dir, method):
    import set2_composition
    import set3_contrails
    import set4_impact

    emissions = set1_emissions.annual_emissions(out_dir, method=method)
    composition = set2_composition.atmospheric_response(data_dir, emissions["NOx_kg"], out_dir)
    contrails = set3_contrails.contrail_impact(
        data_dir, emissions["distance_m"], emissions["n_flights"],
        emissions.get("mean_engine_efficiency", 0.30), out_dir)
    impact = set4_impact.impact_assessment(data_dir, emissions, composition, contrails)
    rows = emissions["rows"] + composition["rows"] + contrails["rows"] + impact["rows"]
    write_numerical(out_dir / "numerical.dat", rows)
    print("Saved", method, "results to", out_dir.resolve())
    return emissions, composition, impact


def print_comparison(basic, advanced):
    emissions, composition, impact = basic
    advanced_emissions, advanced_composition, advanced_impact = advanced

    def print_change(label, old, new):
        change_percent = 100 * (new / old - 1)
        print(f"Advanced {label} change relative to basic: {change_percent:+.2f}%")

    for name, label in [("fuel_kg", "fuel burn"), ("NOx_kg", "NOx"), ("nvPM_number", "nvPM number")]:
        print_change(label, emissions[name], advanced_emissions[name])
    print_change("global ozone", composition["dO3_burden_Tg"], advanced_composition["dO3_burden_Tg"])
    print_change("air quality mortalities", impact["health"]["total_deaths"], advanced_impact["health"]["total_deaths"])
    print_change("total environmental cost", impact["cost"]["total_usd"], advanced_impact["cost"]["total_usd"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data_dir", type=Path, nargs="?", default=Path(".."))
    data_dir = parser.parse_args().data_dir

    basic_dir = Path("Results_Basic")
    advanced_dir = Path("Results_Advanced")
    basic = run_all(data_dir, basic_dir, "basic")
    advanced = run_all(data_dir, advanced_dir, "advanced")
    print_comparison(basic, advanced)

    if sys.stdin is not None and sys.stdin.isatty():
        from plotting import show_results

        show_results(basic_dir, advanced_dir)


if __name__ == "__main__":
    main()
