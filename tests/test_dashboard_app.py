from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_dashboard_smoke_loads_mode_launcher_and_all_research_sections():
    root = Path(__file__).resolve().parents[1]
    app = AppTest.from_file(str(root / "dashboard" / "app.py"), default_timeout=90).run()
    assert not app.exception
    labels = {item.label for item in app.selectbox}
    assert "Simulation mode" in labels
    assert "Scheduler detail" in labels
    assert "Decision trace SNR (dB)" in labels
    headings = {item.value for item in app.subheader}
    assert {
        "System Overview", "SISO and OFDM", "Policy Comparisons", "AI Reliability",
        "RAN Controller", "Mobility and channel prediction", "MIMO and Beamforming",
        "Multi-user OFDMA scheduling", "Experiment Results", "Research Reports",
    } <= headings
    launch_count = next(item for item in app.number_input if item.label == "Packets / slots / channels")
    launch_count.set_value(1)
    next(button for button in app.button if button.label == "Run selected mode").click().run()
    assert not app.exception
    assert any("simulation completed" in item.value.lower() for item in app.success)
