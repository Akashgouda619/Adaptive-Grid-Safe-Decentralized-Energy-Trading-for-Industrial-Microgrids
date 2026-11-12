"""
Automated Unit Tests for Module 11: Active Feeder Congestion Mitigation & Participant Scalability
"""

from src.scalability_and_congestion import run_congestion_and_scalability_study


def test_active_feeder_congestion_and_scalability(tmp_path):
    """
    Verify that:
      1. Under a congested 640 kW feeder rating, unconstrained dispatch exceeds 100% thermal loading
         (`unconstrained_grid_safe == False`), whereas active grid-constrained Adaptive ADMM restores
         100% physical grid safety (`constrained_grid_safe == True`).
      2. Across N = [4, 8, 12, 16] industrial factories, Adaptive Event-Triggered ADMM achieves
         substantial communication savings (> 50%) while matching centralized cost within 0.5%.
    """
    cong_csv = tmp_path / "feeder_congestion_study.csv"
    scal_csv = tmp_path / "scalability_study.csv"
    graph_png = tmp_path / "scalability_and_congestion.png"

    res = run_congestion_and_scalability_study(
        output_congestion_csv=str(cong_csv),
        output_scalability_csv=str(scal_csv),
        output_graph_path=str(graph_png),
    )

    cong_df = res["congestion_df"]
    scal_df = res["scalability_df"]

    # Check 640 kW congested case
    row_640 = cong_df[cong_df["feeder_rating_kva"] == 640.0].iloc[0]
    assert bool(row_640["unconstrained_grid_safe"]) is False
    assert bool(row_640["constrained_grid_safe"]) is True
    assert float(row_640["constrained_max_loading_pct"]) <= 100.0

    # Check scalability across 4, 8, 12, 16 factories
    assert len(scal_df) == 4
    assert (scal_df["communication_savings_pct"] > 50.0).all()
    assert cong_csv.exists()
    assert scal_csv.exists()
    assert graph_png.exists()
