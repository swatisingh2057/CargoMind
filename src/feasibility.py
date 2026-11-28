
import pandas as pd


def evaluate_vessels(vessels, cargo_tonnes, port_row):

    required_vessel_columns = [
        "vessel_name", "vessel_type",
        "dwt", "draft", "loa", "beam"
    ]

    required_port_columns = [
        "max_draft", "max_loa", "max_beam"
    ]

    missing_vessel = [
        col for col in required_vessel_columns
        if col not in vessels.columns
    ]

    missing_port = [
        col for col in required_port_columns
        if col not in port_row.index
    ]

    if missing_vessel:
        raise ValueError(
            f"Missing vessel columns: {missing_vessel}"
        )

    if missing_port:
        raise ValueError(
            f"Missing port constraints: {missing_port}"
        )

    if cargo_tonnes <= 0:
        raise ValueError("Cargo quantity must be positive.")

    results = vessels.copy()

    results["cargo_ok"] = results["dwt"] >= cargo_tonnes
    results["draft_ok"] = (
        results["draft"] <= float(port_row["max_draft"])
    )
    results["loa_ok"] = (
        results["loa"] <= float(port_row["max_loa"])
    )
    results["beam_ok"] = (
        results["beam"] <= float(port_row["max_beam"])
    )

    checks = [
        "cargo_ok", "draft_ok",
        "loa_ok", "beam_ok"
    ]

    results["feasible"] = results[checks].all(axis=1)

    def explain_result(row):
        if row["feasible"]:
            return "Passes all configured checks"

        failed = []

        if not row["cargo_ok"]:
            failed.append("Cargo capacity")

        if not row["draft_ok"]:
            failed.append("Draft")

        if not row["loa_ok"]:
            failed.append("LOA")

        if not row["beam_ok"]:
            failed.append("Beam")

        return "Exceeds: " + ", ".join(failed)

    results["reason"] = results.apply(
        explain_result,
        axis=1
    )

    return results
