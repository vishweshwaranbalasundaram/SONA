from pathlib import Path
import sys
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))

def advanced_report_directory(stage, fallback):
    manifest_path = ROOT / "outputs" / "sona" / "advanced_suite" / "advanced_wireless_suite_manifest.json"
    if manifest_path.is_file():
        try:
            report_path = json.loads(manifest_path.read_text(encoding="utf-8"))["reports"].get(stage)
            if report_path:
                report_path = Path(report_path)
                if not report_path.is_absolute():
                    report_path = ROOT / report_path
                if report_path.is_file():
                    return report_path.parent
        except (KeyError, OSError, json.JSONDecodeError):
            pass
    return fallback

from sona.config import SimulationConfig
from sona.system import WirelessIntelligenceSystem,DEFAULT_ARTIFACT
from sona.model_loader import ModelLoader
from sona.orchestration import SONARunConfig, run_sona
from sona.ofdm.policy_sensitivity import (
    load_ofdm_policy_results,
    load_independent_validation_results,
    load_ofdm_model_diagnostics,
    load_controller_v2_results,
    load_mobility_results,
    load_mimo_results,
    load_beamforming_results,
    load_multiuser_results,
)

st.set_page_config(page_title="NVIDIA_SONA — AI-Native Wireless Intelligence Lab",layout="wide")

st.markdown("<style>.main{background:#0b1220}.metric-card{background:#111b2e;border:1px solid #1f3657;border-radius:8px;padding:12px}</style>",unsafe_allow_html=True)
st.title("NVIDIA_SONA — AI-Native Wireless Intelligence Lab")

@st.cache_resource
def load_bundle():
    return ModelLoader(DEFAULT_ARTIFACT).load()

@st.cache_data(show_spinner=False,max_entries=8)
def run_siso_dashboard_batch(snr_db,channel_seed,payload_bits,num_packets,modulation,
                             target_ber,best_effort_fallback,allow_out_of_domain,
                             artifact_signature,_bundle):
    config=SimulationConfig(snr_db=float(snr_db),channel_seed=int(channel_seed),
                            payload_bits=int(payload_bits),num_packets=int(num_packets),
                            modulation=modulation,target_ber=float(target_ber),
                            best_effort_fallback=bool(best_effort_fallback),
                            allow_out_of_domain=bool(allow_out_of_domain))
    system=WirelessIntelligenceSystem(config,model_bundle=_bundle)
    return system.run_batch()

try:
    bundle=load_bundle()
    model_status="Loaded"
except Exception as exc:
    bundle=None
    model_status=f"Unavailable: {exc}"
    st.warning(f"Experiment 25 model unavailable; SISO AI panels are disabled. Other PHY reports remain available. {exc}")

with st.sidebar:
    st.header("Simulation configuration")
    snr_db=st.slider("Es/N0 (dB)",-2.0,26.0,12.0,0.5)
    allow_out=st.checkbox("Allow out-of-domain AI analysis",value=False)
    if allow_out:
        snr_db=st.slider("Es/N0 (dB, unrestricted)",-10.0,40.0,snr_db,0.5)
    channel_seed=st.number_input("Channel seed",1,1_000_000,2026,1)
    num_packets=st.slider("Number of packets",1,500,20,10)
    payload_bits=st.select_slider("Payload size (bits)",options=[512,1024,2048,4096,8192],value=2048)
    policy=st.selectbox("Transmission policy",["AI adaptive","Fixed BPSK","Fixed QPSK","Fixed 16QAM"])
    fallback=st.checkbox("Optional best-effort fallback",value=False)
    mode_map={"AI adaptive":"AI_ADAPTIVE","Fixed BPSK":"BPSK","Fixed QPSK":"QPSK","Fixed 16QAM":"16QAM"}
    with st.form("sona_mode_launcher"):
        st.subheader("Run a simulation")
        launch_mode_label=st.selectbox("Simulation mode",[
            "SISO baseline", "OFDM AI control", "Mobility validation",
            "MIMO and SVD beamforming", "Multi-user OFDMA",
        ])
        launch_seed=st.number_input("Run seed",min_value=0,max_value=2_000_000_000,value=2026,step=1)
        launch_snr=st.slider("Run SNR (dB)",-2.0,26.0,12.0,1.0,key="launch_snr")
        launch_count=st.number_input("Packets / slots / channels",min_value=1,max_value=100,value=4,step=1)
        launch_users=st.number_input("Multi-user count",min_value=2,max_value=16,value=4,step=1)
        launch_payload_bits=st.select_slider("SISO payload bits",options=[512,1024,2048,4096,8192],value=2048)
        launch_modulation=st.selectbox("SISO modulation policy",["AI_ADAPTIVE","BPSK","QPSK","16QAM"])
        launch_target_ber=st.slider("SISO target BER",0.001,0.10,0.01,0.001,format="%.3f")
        launch_target_per=st.slider("OFDM target PER",0.01,0.50,0.10,0.01)
        launch_controller=st.selectbox("OFDM controller policy",[
            "existing_sona","reliability_first","throughput_aware","risk_aware",
        ])
        launch_csi=st.selectbox("OFDM CSI mode",["LS","Perfect CSI"])
        launch_steps=st.number_input("Mobility steps",min_value=2,max_value=40,value=4,step=1)
        launch_doppler=st.selectbox("Mobility normalized Doppler",[0.01,0.05,0.10],index=1)
        launch_data_symbols=st.number_input("MIMO/OFDMA data symbols",min_value=1,max_value=12,value=2,step=1)
        launch_button=st.form_submit_button("Run selected mode")

if launch_button:
    launch_mode={
        "SISO baseline":"siso", "OFDM AI control":"ofdm",
        "Mobility validation":"mobility", "MIMO and SVD beamforming":"mimo_beamforming",
        "Multi-user OFDMA":"multiuser_ofdma",
    }[launch_mode_label]
    launch_values={
        "mode":launch_mode, "seed":int(launch_seed), "snr_db":float(launch_snr),
        "num_packets":int(launch_count), "payload_bits":int(launch_payload_bits),
        "modulation":launch_modulation, "target_ber":float(launch_target_ber),
        "channels":int(launch_count), "steps":int(launch_steps),
        "normalized_dopplers":sorted({0.0,float(launch_doppler)}),
        "slots":int(launch_count), "users":int(launch_users),
        "n_data_symbols":int(launch_data_symbols),
        "target_per":float(launch_target_per), "controller_policy":launch_controller,
        "csi_mode":launch_csi,
        "snrs":[float(launch_snr)] if launch_mode in ("mobility","mimo_beamforming","multiuser_ofdma") else None,
        "bootstrap_replicates":50,
    }
    if launch_mode in ("siso","ofdm"):
        launch_values.pop("snrs")
    try:
        launch_result=run_sona(SONARunConfig.from_mapping(launch_values))
        st.session_state["sona_last_run"]={
            "manifest":launch_result["output_locations"]["run_manifest"],
            "mode":launch_result["mode"], "outcomes":launch_result["outcomes"],
        }
        st.success(f"{launch_result['mode']} simulation completed.")
        st.code(launch_result["output_locations"]["run_manifest"])
        st.json(launch_result["outcomes"])
    except Exception as exc:
        st.error(f"Simulation failed: {type(exc).__name__}: {exc}")

st.subheader("System Overview")
c1,c2,c3,c4=st.columns(4)
c1.metric("Model loading",model_status)
c2.metric("Model version","Experiment 25")
c3.metric("Channel model","SISO flat Rayleigh/AWGN")
c4.metric("Policy",policy)

config=SimulationConfig(snr_db=float(snr_db),channel_seed=int(channel_seed),payload_bits=int(payload_bits),
                        num_packets=int(num_packets),modulation=mode_map[policy],
                        best_effort_fallback=fallback,allow_out_of_domain=allow_out)

summary=None
packet_results=None
try:
    config.validate()
except ValueError as exc:
    st.warning(str(exc))
    config=None

st.subheader("SISO and OFDM")
if config is not None and bundle is not None:
    try:
        artifact_stat=DEFAULT_ARTIFACT.stat()
        artifact_signature=f"{DEFAULT_ARTIFACT.resolve()}:{artifact_stat.st_mtime_ns}:{artifact_stat.st_size}"
    except OSError:
        artifact_signature=str(DEFAULT_ARTIFACT.resolve())
    summary,packet_results=run_siso_dashboard_batch(
        config.snr_db,config.channel_seed,config.payload_bits,config.num_packets,
        config.modulation,config.target_ber,config.best_effort_fallback,
        config.allow_out_of_domain,artifact_signature,bundle,
    )
    single_result=packet_results[0]
    ai_output=single_result["ai_output"]
    decision=single_result["decision"]

    st.markdown("#### SISO AI decision")
    a,b,c,d=st.columns(4)
    a.metric("Recommended",decision.get("selected_modulation") or "OUTAGE")
    b.metric("SNR band",decision.get("snr_region","-"))
    c.metric("Reliability target",f"{decision['target_ber']:.3g}")
    d.metric("Outage", "Yes" if decision["outage"] else "No")
    st.write(decision["reason"])

    pred_rows=[]
    for mod,values in ai_output["predictions"].items():
        pred_rows.append({"Modulation":mod,"Predicted BER":values["predicted_ber"],
                          "Calibrated upper BER":values["upper_predicted_ber"]})
    if pred_rows:
        st.dataframe(pd.DataFrame(pred_rows),width="stretch")
    if snr_db<-2 or snr_db>26:
        st.warning("Out-of-distribution: the Experiment 25 model was trained approximately from -2 to 26 dB Es/N0.")
elif config is not None:
    st.info("SISO simulation is unavailable until the Experiment 25 model artifact is present and valid.")

st.subheader("Policy Comparisons")
try:
    ofdm = load_ofdm_policy_results(ROOT / "outputs" / "sona")

    strategy_summary = ofdm["policy_summary"].copy()
    strategy_summary = strategy_summary[
        [
            "strategy",
            "transmission_rate",
            "outage_rate",
            "packet_error_rate",
            "delivered_bits_per_opportunity",
            "goodput_bits_per_channel_use",
            "mean_harq_attempts",
        ]
    ]
    st.dataframe(strategy_summary, width="stretch")

    threshold_summary = ofdm["threshold_summary"].copy()
    threshold_summary["policy_threshold"] = threshold_summary[
        "policy_threshold"
    ].map(lambda value: f"{value:.2f}")

    threshold_display = threshold_summary[
        [
            "policy_threshold",
            "transmission_rate",
            "outage_rate",
            "packet_error_rate",
            "delivered_bits_per_opportunity",
            "goodput_bits_per_channel_use",
        ]
    ]
    st.caption("Offline threshold replay from saved fixed-modulation outcomes")
    st.dataframe(threshold_display, width="stretch")

    by_snr = ofdm["policy_by_snr"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(by_snr["snr_ebn0_db"], by_snr["outage_rate"], marker="o")
    axes[0].set(
        title="Adaptive outage rate",
        xlabel="Eb/N0 (dB)",
        ylabel="Outage rate",
    )
    axes[0].grid(alpha=0.2)

    axes[1].plot(
        by_snr["snr_ebn0_db"],
        by_snr["adaptive_delivered_bits_per_opportunity"],
        marker="o",
    )
    axes[1].set(
        title="Adaptive delivered bits per opportunity",
        xlabel="Eb/N0 (dB)",
        ylabel="Delivered bits",
    )
    axes[1].grid(alpha=0.2)
    st.pyplot(fig)
    plt.close(fig)
except FileNotFoundError as exc:
    st.warning(f"OFDM policy outputs are not available: {exc}")

st.subheader("Independent multi-seed OFDM validation")
try:
    independent = load_independent_validation_results(ROOT / "outputs" / "sona")
    adaptive = independent["adaptive_summary"]
    st.dataframe(
        adaptive[
            [
                "random_seed",
                "policy_threshold",
                "transmissions",
                "transmission_rate",
                "packet_error_rate",
                "per_ci_low",
                "per_ci_high",
                "delivered_bits_per_opportunity",
                "goodput_bits_per_channel_use",
            ]
        ],
        width="stretch",
    )

    by_snr = independent["adaptive_by_snr"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for threshold, group in by_snr.groupby("policy_threshold"):
        axes[0].plot(
            group["snr_ebn0_db"],
            group["outage_rate"],
            marker="o",
            label=f"{threshold:.2f}",
        )
        axes[1].plot(
            group["snr_ebn0_db"],
            group["delivered_bits_per_opportunity"],
            marker="o",
            label=f"{threshold:.2f}",
        )
    axes[0].set(title="Independent adaptive outage rate", xlabel="Eb/N0 (dB)", ylabel="Outage")
    axes[1].set(title="Independent adaptive delivered bits", xlabel="Eb/N0 (dB)", ylabel="Bits/opportunity")
    for axis in axes:
        axis.grid(alpha=0.2)
        axis.legend(fontsize=7)
    st.pyplot(fig)
    plt.close(fig)

    st.caption("Aggregate results by PER threshold")
    st.dataframe(
        independent["adaptive_by_threshold"][
            ["policy_threshold", "opportunities", "transmission_rate", "outage_rate",
             "packet_error_rate", "per_ci_low", "per_ci_high", "packet_success_rate",
             "success_ci_low", "success_ci_high", "outage_ci_low", "outage_ci_high", "delivered_bits",
             "goodput_bits_per_channel_use", "mean_harq_attempts"]
        ], width="stretch",
    )
    st.caption("Paired fixed-modulation baselines by seed and SNR")
    st.dataframe(
        independent["fixed_baselines"][
            ["random_seed", "snr_ebn0_db", "strategy", "transmission_rate", "outage_rate",
             "packet_error_rate", "per_ci_low", "per_ci_high", "delivered_bits",
             "goodput_bits_per_channel_use", "mean_harq_attempts"]
        ], width="stretch",
    )
    st.caption("Aggregate fixed-modulation baselines by SNR")
    st.dataframe(
        independent["fixed_by_snr"][
            ["snr_ebn0_db", "strategy", "transmission_rate", "packet_error_rate",
             "per_ci_low", "per_ci_high", "packet_success_rate", "success_ci_low",
             "success_ci_high", "outage_ci_low", "outage_ci_high", "delivered_bits", "goodput_bits_per_channel_use",
             "mean_harq_attempts"]
        ], width="stretch",
    )
except FileNotFoundError as exc:
    st.info(f"Independent validation reports are not generated yet: {exc}")

st.subheader("AI Reliability")
try:
    diagnostics = load_ofdm_model_diagnostics(ROOT / "outputs" / "sona")
    report = diagnostics["report"]
    st.caption(
        f"Experiment 35 PER probabilities evaluated on {report['evaluation_rows']:,} distinct "+
        f"seed/channel/SNR/modulation records; {report['unique_channel_clusters']} channel clusters. "+
        "Adaptive threshold repetitions are excluded."
    )
    st.dataframe(
        diagnostics["metrics"][[
            "modulation", "method", "n_packets", "error_rate", "roc_auc",
            "pr_auc_average_precision", "brier_score", "log_loss", "precision",
            "recall", "f1", "ece_10_uniform_bins", "calibration_intercept",
            "calibration_slope", "ci_low_roc_auc", "ci_high_roc_auc",
        ]], width="stretch",
    )

    mod = st.selectbox("Diagnostic modulation", ["BPSK", "QPSK", "16QAM"], key="diag_modulation")
    predictions = diagnostics["oof_predictions"]
    mod_predictions = predictions[predictions.modulation == mod]
    pred_by_snr = mod_predictions.groupby("snr_ebn0_db", as_index=False).agg(
        predicted_per=("predicted_per", "mean"), observed_per=("actual_packet_error", "mean")
    )
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    axes[0, 0].plot(pred_by_snr.snr_ebn0_db, pred_by_snr.predicted_per, marker="o", label="Predicted PER")
    axes[0, 0].plot(pred_by_snr.snr_ebn0_db, pred_by_snr.observed_per, marker="s", label="Observed PER")
    axes[0, 0].set(title=f"{mod}: predicted vs actual PER", xlabel="Eb/N0 (dB)", ylabel="PER")
    reliability = diagnostics["reliability_data"]
    reliability = reliability[reliability.modulation == mod]
    for method, group in reliability.groupby("method"):
        axes[0, 1].plot(group.mean_predicted_per, group.observed_per, marker="o", label=method)
    axes[0, 1].plot([0, 1], [0, 1], "k--", alpha=.5)
    axes[0, 1].set(title="Reliability diagram", xlabel="Mean predicted PER", ylabel="Observed PER")
    curves = diagnostics["curves"]
    for method, group in curves[(curves.modulation == mod) & (curves.curve == "ROC")].groupby("method"):
        axes[1, 0].plot(group.x, group.y, label=method)
    axes[1, 0].plot([0, 1], [0, 1], "k--", alpha=.5)
    axes[1, 0].set(title="ROC curves", xlabel="False positive rate", ylabel="True positive rate")
    for method, group in curves[(curves.modulation == mod) & (curves.curve == "PR")].groupby("method"):
        axes[1, 1].plot(group.x, group.y, label=method)
    axes[1, 1].set(title="Precision-recall curves", xlabel="Recall", ylabel="Precision")
    for axis in axes.flat:
        axis.grid(alpha=.2)
        axis.legend(fontsize=7)
    st.pyplot(fig)
    plt.close(fig)

    st.caption("Per-SNR performance (raw Random Forest and seed-held-out calibration)")
    st.dataframe(
        diagnostics["metrics_by_snr"][diagnostics["metrics_by_snr"].modulation == mod][[
            "snr_ebn0_db", "method", "n_packets", "error_rate", "roc_auc",
            "pr_auc_average_precision", "brier_score", "log_loss", "ece_10_uniform_bins",
        ]], width="stretch",
    )
    st.caption("Calibration comparison uses rotating seed-held-out predictions")
    st.dataframe(
        diagnostics["calibration_comparison"][diagnostics["calibration_comparison"].modulation == mod][[
            "method", "brier_score", "log_loss", "ece_10_uniform_bins",
            "relative_brier_improvement_vs_rf", "brier_improvement_ci_low",
            "brier_improvement_ci_high", "calibration_improved_brier_vs_rf",
        ]], width="stretch",
    )
    st.caption("Confusion matrices at selected PER probability thresholds")
    st.dataframe(
        diagnostics["confusion_matrices"][diagnostics["confusion_matrices"].modulation == mod],
        width="stretch",
    )
    st.write("Retained calibration methods:", report["retained_calibration_methods"] or "None met the predeclared improvement rule.")
except FileNotFoundError as exc:
    st.info(f"AI reliability diagnostics are not generated yet: {exc}")

st.subheader("RAN Controller")
controller_output = st.session_state.get(
    "controller_v2_output_dir", str(ROOT / "outputs" / "sona" / "controller_v2")
)
with st.form("controller_v2_benchmark_form"):
    control_a, control_b, control_c = st.columns(3)
    controller_target = control_a.slider("Controller PER target", 0.01, 0.50, 0.10, 0.01, key="controller_v2_target")
    selected_controller = control_b.selectbox(
        "Policy for decision explanation",
        ["existing_sona", "reliability_first", "throughput_aware", "risk_aware"],
    )
    controller_channels = control_c.slider("Channels per random seed", 2, 40, 10, 2)
    controller_snrs = st.multiselect(
        "Benchmark Eb/N0 points (dB)", [0., 4., 8., 12., 16., 20.], default=[0., 4., 8., 12., 16., 20.],
    )
    controller_seed = st.number_input("Controller benchmark base seed", 1, 2_000_000_000, 6601, 1)
    run_controller = st.form_submit_button("Run fresh paired controller benchmark")

if run_controller:
    if not controller_snrs:
        st.error("Select at least one SNR point before running the benchmark.")
    else:
        from sona.ofdm.controller_benchmark import run_controller_benchmark

        run_directory = ROOT / "outputs" / "sona" / "controller_v2" / f"target_{controller_target:.2f}_seed_{int(controller_seed)}"
        with st.spinner("Simulating fresh paired OFDM channel, payload, and packet outcomes..."):
            run_controller_benchmark(
                seeds=[int(controller_seed), int(controller_seed) + 1, int(controller_seed) + 2],
                channels=int(controller_channels), snrs=controller_snrs,
                target_per=float(controller_target), output_dir=run_directory,
            )
        st.session_state["controller_v2_output_dir"] = str(run_directory)
        controller_output = str(run_directory)

try:
    controller_results = load_controller_v2_results(controller_output)
    controller_report = controller_results["report"]
    if abs(float(controller_report["target_per"]) - float(controller_target)) > 1e-9:
        st.info(
            f"Saved paired benchmark target is {controller_report['target_per']:.2f}. "
            "Submit the form to generate fresh results for the selected target."
        )
    st.caption(
        f"Target PER {controller_report['target_per']:.2f}; seeds {controller_report['seeds']}; "
        f"{controller_report['channels_per_seed']} channels per seed. "
        "PER already includes up to three HARQ attempts; attempt counts are measured outcomes."
    )
    overall_controller = controller_results["overall"]
    st.dataframe(
        overall_controller[[
            "policy", "transmission_availability", "outage_rate", "packet_error_rate",
            "packet_error_rate_ci_low", "packet_error_rate_ci_high", "packet_success_rate",
            "delivered_bits_per_opportunity", "goodput_bits_per_channel_use",
            "mean_harq_attempts", "mean_extra_harq_rounds",
        ]], width="stretch",
    )
    controller_policy_rows = controller_results["decisions"]
    chosen_decisions = controller_policy_rows[controller_policy_rows.policy == selected_controller]
    actual_reliability = chosen_decisions[chosen_decisions.transmitted == 1].groupby("snr_ebn0_db", as_index=False).agg(
        predicted_per=("selected_predicted_per", "mean"), actual_per=("actual_packet_error", "mean")
    )
    by_snr_controller = controller_results["by_snr"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    axes[0, 0].plot(actual_reliability.snr_ebn0_db, actual_reliability.predicted_per, marker="o", label="Mean predicted PER")
    axes[0, 0].plot(actual_reliability.snr_ebn0_db, actual_reliability.actual_per, marker="s", label="Measured PER")
    axes[0, 0].set(title=f"{selected_controller}: predicted vs measured PER", xlabel="Eb/N0 (dB)", ylabel="PER")
    adaptive_snr = by_snr_controller[~by_snr_controller.policy.str.startswith("fixed_")]
    fixed_snr = by_snr_controller[by_snr_controller.policy.str.startswith("fixed_")]
    for policy_name, group in adaptive_snr.groupby("policy"):
        axes[0, 1].plot(group.snr_ebn0_db, group.goodput_bits_per_channel_use, marker="o", label=policy_name)
    for policy_name, group in fixed_snr.groupby("policy"):
        axes[0, 1].plot(group.snr_ebn0_db, group.goodput_bits_per_channel_use, marker="x", linestyle="--", label=policy_name)
    axes[0, 1].set(title="Measured goodput per channel use", xlabel="Eb/N0 (dB)", ylabel="bits / complex channel use")
    for policy_name, group in by_snr_controller.groupby("policy"):
        axes[1, 0].plot(group.snr_ebn0_db, group.outage_rate, marker="o", label=policy_name)
        axes[1, 1].plot(group.snr_ebn0_db, group.mean_harq_attempts, marker="o", label=policy_name)
    axes[1, 0].set(title="Outage rate", xlabel="Eb/N0 (dB)", ylabel="Outage")
    axes[1, 1].set(title="Measured HARQ attempts", xlabel="Eb/N0 (dB)", ylabel="Mean attempts / transmitted packet")
    for axis in axes.flat:
        axis.grid(alpha=.2)
        axis.legend(fontsize=6)
    st.pyplot(fig)
    plt.close(fig)

    st.caption("Selected modulation distribution")
    mod_counts = controller_policy_rows.groupby(["policy", "selected_modulation"]).size().rename("opportunities").reset_index()
    st.dataframe(mod_counts.pivot(index="policy", columns="selected_modulation", values="opportunities").fillna(0), width="stretch")

    st.caption("Explain one saved controller decision")
    decision_keys = chosen_decisions[["random_seed", "channel_id", "snr_ebn0_db"]].drop_duplicates().reset_index(drop=True)
    if not decision_keys.empty:
        selected_key = st.selectbox(
            "Decision record", decision_keys.to_dict(orient="records"),
            format_func=lambda row: f"seed={row['random_seed']}, channel={row['channel_id']}, SNR={row['snr_ebn0_db']} dB",
        )
        selected_row = chosen_decisions[
            (chosen_decisions.random_seed == selected_key["random_seed"])
            & (chosen_decisions.channel_id == selected_key["channel_id"])
            & (chosen_decisions.snr_ebn0_db == selected_key["snr_ebn0_db"])
        ].iloc[0]
        st.write({
            "policy": selected_row.policy,
            "selected_modulation": selected_row.selected_modulation,
            "target_per": selected_row.target_per,
            "selected_predicted_per": selected_row.selected_predicted_per,
            "decision_reason": selected_row.decision_reason,
            "outage_reason": selected_row.outage_reason,
            "actual_packet_error": int(selected_row.actual_packet_error) if selected_row.transmitted else None,
            "actual_success": int(selected_row.actual_success) if selected_row.transmitted else None,
            "harq_attempts": int(selected_row.harq_attempts),
            "features": {name: selected_row[name] for name in (
                "pilot_mean_gain_db", "pilot_std_gain_db", "pilot_min_gain_db",
                "pilot_max_gain_db", "pilot_phase_coherence", "pilot_frequency_correlation",
            )},
            "predicted_per_by_modulation": {mod: selected_row[f"predicted_per_{mod}"] for mod in ("BPSK", "QPSK", "16QAM")},
        })
except FileNotFoundError as exc:
    st.info(f"Controller 2.0 reports are not generated yet: {exc}")

st.subheader("Mobility and channel prediction")
try:
    mobility = load_mobility_results(advanced_report_directory(
        "mobility", ROOT / "outputs" / "sona" / "mobility"))
    mobility_report = mobility["report"]
    mobility_on = st.checkbox("Mobility on", value=True, key="mobility_on")
    predictor_on = st.checkbox("Use channel prediction comparisons", value=True, key="mobility_prediction_on")
    doppler_values = sorted(float(x) for x in mobility["summary"].normalized_doppler.unique())
    selectable_dopplers = [x for x in doppler_values if x > 0] if mobility_on else [x for x in doppler_values if x == 0]
    selected_doppler = st.selectbox(
        "Normalized Doppler fD × packet interval",
        selectable_dopplers or doppler_values,
        format_func=lambda value: f"{value:.3f}" + (" (static)" if value == 0 else ""),
    )
    selected_snr_mobility = st.selectbox(
        "Mobility comparison SNR (dB)", sorted(float(x) for x in mobility["by_snr"].snr_ebn0_db.unique()),
    )
    prediction_metrics = mobility["prediction_metrics"]
    prediction_metrics = prediction_metrics[
        (prediction_metrics.snr_ebn0_db == selected_snr_mobility)
    ]
    if mobility_on:
        prediction_metrics = prediction_metrics[prediction_metrics.normalized_doppler > 0]
    else:
        prediction_metrics = prediction_metrics[prediction_metrics.normalized_doppler == 0]
    if not predictor_on:
        prediction_metrics = prediction_metrics[prediction_metrics.prediction_mode == "current_csi"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for method, group in prediction_metrics.groupby("prediction_mode"):
        axes[0].plot(group.normalized_doppler, group.channel_nmse, marker="o", label=method)
    axes[0].set(title="Channel prediction NMSE", xlabel="Normalized Doppler", ylabel="NMSE")
    corr = mobility["channel_statistics"].groupby("normalized_doppler", as_index=False).agg(
        observed=("observed_temporal_correlation", "mean"),
        theoretical=("theoretical_one_step_correlation", "mean"),
    )
    axes[1].plot(corr.normalized_doppler, corr.observed, marker="o", label="Observed")
    axes[1].plot(corr.normalized_doppler, corr.theoretical, linestyle="--", label="J0 one-step target")
    axes[1].set(title="Temporal channel correlation", xlabel="Normalized Doppler", ylabel="Correlation")
    for axis in axes:
        axis.grid(alpha=.2)
        axis.legend(fontsize=7)
    st.pyplot(fig)
    plt.close(fig)
    st.dataframe(prediction_metrics[[
        "prediction_mode", "normalized_doppler", "samples", "channel_mse",
        "channel_mse_ci_low", "channel_mse_ci_high", "channel_nmse",
        "channel_nmse_ci_low", "channel_nmse_ci_high",
    ]], width="stretch")

    mobility_rows = mobility["by_snr"]
    mobility_rows = mobility_rows[
        (mobility_rows.normalized_doppler == selected_doppler)
        & (mobility_rows.snr_ebn0_db == selected_snr_mobility)
    ]
    if not predictor_on:
        mobility_rows = mobility_rows[mobility_rows.mobility_mode == "current_csi"]
    st.dataframe(mobility_rows[[
        "mobility_mode", "opportunities", "transmission_availability", "packet_error_rate",
        "packet_error_rate_ci_low", "packet_error_rate_ci_high", "outage_rate",
        "delivered_bits_per_opportunity", "goodput_bits_per_channel_use", "mean_harq_attempts",
    ]], width="stretch")
    mobility_all_snr = mobility["by_snr"]
    mobility_all_snr = mobility_all_snr[mobility_all_snr.normalized_doppler == selected_doppler]
    if not predictor_on:
        mobility_all_snr = mobility_all_snr[mobility_all_snr.mobility_mode == "current_csi"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for method, group in mobility_all_snr.groupby("mobility_mode"):
        axes[0].plot(group.snr_ebn0_db, group.packet_error_rate, marker="o", label=method)
        axes[1].plot(group.snr_ebn0_db, group.goodput_bits_per_channel_use, marker="o", label=method)
    axes[0].set(title="Measured PER vs SNR", xlabel="Eb/N0 (dB)", ylabel="PER")
    axes[1].set(title="Measured goodput vs SNR", xlabel="Eb/N0 (dB)", ylabel="bits / channel use")
    for axis in axes:
        axis.grid(alpha=.2)
        axis.legend(fontsize=6)
    st.pyplot(fig)
    plt.close(fig)
    st.caption(mobility_report["prediction_availability"] + " Oracle rows are non-deployable.")
except FileNotFoundError as exc:
    st.info(f"Mobility validation reports are not generated yet: {exc}")

st.subheader("MIMO and Beamforming")
try:
    mimo = load_mimo_results(advanced_report_directory(
        "mimo", ROOT / "outputs" / "sona" / "mimo_2x2"))
    st.caption(mimo["report"]["matrix_model"] + " Detectors use Sionna 2.2.1.")
    st.caption("Uncoded QPSK: BER, packet errors, channel NMSE and goodput are measured. HARQ and coded-link metrics are unavailable for this MIMO backend.")
    st.dataframe(mimo["summary"][[
        "method", "packets", "ber", "packet_error_rate", "packet_success_rate",
        "channel_nmse", "goodput_bits_per_channel_use", "runtime_seconds_per_packet",
    ]], width="stretch")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for method, group in mimo["by_snr"].groupby("method"):
        axes[0].plot(group.snr_db_esn0, group.ber, marker="o", label=method)
        axes[1].plot(group.snr_db_esn0, group.goodput_bits_per_channel_use, marker="o", label=method)
        axes[2].plot(group.snr_db_esn0, group.channel_nmse, marker="o", label=method)
    axes[0].set(title="BER", xlabel="Es/N0 (dB)", ylabel="BER")
    axes[1].set(title="Goodput", xlabel="Es/N0 (dB)", ylabel="bits / channel use")
    axes[2].set(title="Pilot channel NMSE", xlabel="Es/N0 (dB)", ylabel="NMSE")
    for axis in axes:
        axis.grid(alpha=.2)
        axis.legend(fontsize=7)
    st.pyplot(fig)
    plt.close(fig)
except FileNotFoundError as exc:
    st.info(f"MIMO reports are not generated yet: {exc}")

st.markdown("#### Pilot-estimated SVD beamforming")
try:
    beamforming = load_beamforming_results(advanced_report_directory(
        "beamforming", ROOT / "outputs" / "sona" / "beamforming"))
    st.caption(beamforming["report"]["beamforming"])
    st.caption("Rank-one uncoded beamforming reports PER, BER and pilot/data resource goodput; HARQ is not implemented in this backend.")
    st.dataframe(beamforming["summary"][[
        "method", "packets", "ber", "packet_error_rate", "packet_success_rate",
        "goodput_bits_per_channel_use", "mean_channel_uses",
    ]], width="stretch")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for method, group in beamforming["by_snr"].groupby("method"):
        axes[0].plot(group.snr_db_esn0, group.ber, marker="o", label=method)
        axes[1].plot(group.snr_db_esn0, group.packet_error_rate, marker="o", label=method)
        axes[2].plot(group.snr_db_esn0, group.goodput_bits_per_channel_use, marker="o", label=method)
    axes[0].set(title="BER", xlabel="Es/N0 (dB)", ylabel="BER")
    axes[1].set(title="Packet error rate", xlabel="Es/N0 (dB)", ylabel="PER")
    axes[2].set(title="Goodput", xlabel="Es/N0 (dB)", ylabel="bits / channel use")
    for axis in axes:
        axis.grid(alpha=.2)
        axis.legend(fontsize=7)
    st.pyplot(fig)
    plt.close(fig)
    st.caption("These are uncoded packet simulations with pilot overhead. SVD beamforming uses one stream; the 2×2 multiplexing modes use two.")
except FileNotFoundError as exc:
    st.info(f"Beamforming reports are not generated yet: {exc}")

st.subheader("Multi-user OFDMA scheduling")
try:
    multiuser = load_multiuser_results(advanced_report_directory(
        "multiuser", ROOT / "outputs" / "sona" / "multiuser_ofdm"))
    st.caption("This OFDMA backend reports scheduler allocation, PER, outage, delivered bits, cell goodput and user fairness. HARQ is not implemented.")
    selected_scheduler = st.selectbox(
        "Scheduler detail", ["ROUND_ROBIN", "MAX_RATE", "PROPORTIONAL_FAIR"], index=2,
    )
    st.caption(multiuser["report"]["policies"][selected_scheduler])
    st.dataframe(multiuser["summary"][[
        "policy", "user_packet_opportunities", "packet_error_rate", "availability_rate",
        "outage_rate", "goodput_bits_per_channel_use", "jain_fairness_index",
    ]], width="stretch")
    selected_user_results = multiuser["by_user"].query("policy == @selected_scheduler")
    st.dataframe(selected_user_results, width="stretch")
    trace_columns = st.columns(3)
    available_mu_snrs = sorted(multiuser["decisions"].snr_db_esn0.unique().tolist())
    available_mu_seeds = sorted(multiuser["decisions"].random_seed.unique().tolist())
    trace_snr = trace_columns[0].selectbox("Decision trace SNR (dB)", available_mu_snrs, key="mu_trace_snr")
    trace_seed = trace_columns[1].selectbox("Decision trace seed", available_mu_seeds, key="mu_trace_seed")
    trace_slot_values = sorted(multiuser["decisions"].loc[
        (multiuser["decisions"].snr_db_esn0 == trace_snr)
        & (multiuser["decisions"].random_seed == trace_seed), "slot_index"
    ].unique().tolist())
    trace_slot = trace_columns[2].selectbox("Decision trace slot", trace_slot_values, key="mu_trace_slot")
    st.caption("Per-subcarrier CSI and scheduler utility for the selected seed, SNR and slot.")
    trace = multiuser["decisions"].loc[
        (multiuser["decisions"].policy == selected_scheduler)
        & (multiuser["decisions"].snr_db_esn0 == trace_snr)
        & (multiuser["decisions"].random_seed == trace_seed)
        & (multiuser["decisions"].slot_index == trace_slot),
        ["subcarrier", "selected_user", "candidate_estimated_snr_json",
         "candidate_predicted_goodput_json", "candidate_utility_json",
         "selected_estimated_snr", "selected_utility", "actual_bit_errors"],
    ]
    st.dataframe(trace, width="stretch")
    packet_trace = multiuser["packets"].loc[
        (multiuser["packets"].policy == selected_scheduler)
        & (multiuser["packets"].snr_db_esn0 == trace_snr)
        & (multiuser["packets"].random_seed == trace_seed)
        & (multiuser["packets"].slot_index == trace_slot),
        ["user_id", "allocated_subcarriers", "transmission_available", "outage",
         "payload_bits", "bit_errors", "packet_error", "packet_success", "delivered_bits"],
    ]
    st.caption("Measured packet outcomes on those allocations.")
    st.dataframe(packet_trace, width="stretch")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for scheduler, group in multiuser["by_snr"].groupby("policy"):
        axes[0].plot(group.snr_db_esn0, group.packet_error_rate, marker="o", label=scheduler)
        axes[1].plot(group.snr_db_esn0, group.goodput_bits_per_channel_use, marker="o", label=scheduler)
        axes[2].plot(group.snr_db_esn0, group.jain_fairness_index, marker="o", label=scheduler)
    axes[0].set(title="Transmitted packet PER", xlabel="Es/N0 (dB)", ylabel="PER")
    axes[1].set(title="Cell goodput", xlabel="Es/N0 (dB)", ylabel="bits / channel use")
    axes[2].set(title="User-throughput fairness", xlabel="Es/N0 (dB)", ylabel="Jain index")
    for axis in axes:
        axis.grid(alpha=.2)
        axis.legend(fontsize=7)
    st.pyplot(fig)
    plt.close(fig)
    st.caption("Each plotted point comes from fresh, paired per-user channel, pilot, payload and noise realizations. Resource decisions and actual packet outcomes are available in the saved reports.")
except FileNotFoundError as exc:
    st.info(f"Multi-user OFDMA reports are not generated yet: {exc}")

st.subheader("Experiment Results")
if summary is not None and packet_results is not None:
    metrics=[("Scheduled",summary["scheduled_packet_opportunities"]),("Transmitted",summary["transmitted_packets"]),
             ("Outages",summary["outage_decisions"]),("Successful packets",summary["successfully_received_packets"]),
             ("Failed transmissions",summary["failed_transmitted_packets"]),("Measured BER",summary["measured_ber"]),
             ("Measured PER",summary["measured_per"]),("Outage rate",summary["outage_rate"]),
             ("Total failure rate",summary["total_packet_failure_rate"]),("Goodput fraction",summary["goodput_payload_fraction"])]
    cols=st.columns(5)
    for i,(label,value) in enumerate(metrics):
        if isinstance(value,float):
            text="N/A" if value is None else f"{value:.6g}"
        else:
            text=str(value)
        cols[i%5].metric(label,text)

    st.subheader("SISO experiment plots")
    run_sweep=st.button("Run SNR sweep")
    if run_sweep:
        rows=[]
        for sweep_snr in np.arange(-2.0,26.1,2.0):
            for sweep_mode in ("AI_ADAPTIVE","BPSK","QPSK","16QAM"):
                sweep_config=SimulationConfig(snr_db=float(sweep_snr),channel_seed=int(channel_seed),payload_bits=int(payload_bits),
                                              num_packets=min(num_packets,50),modulation=sweep_mode,
                                              best_effort_fallback=fallback,allow_out_of_domain=True)
                sweep_summary,_=WirelessIntelligenceSystem(sweep_config,model_bundle=bundle).run_batch()
                sweep_ber=sweep_summary["measured_ber"]
                rows.append({"snr_db_esn0":sweep_snr,"policy":"AI adaptive" if sweep_mode=="AI_ADAPTIVE" else sweep_mode,
                             "measured_ber":np.nan if sweep_ber is None else sweep_ber,
                             "outage_rate":sweep_summary["outage_rate"],
                             "goodput_fraction":sweep_summary["goodput_payload_fraction"]})
        sweep=pd.DataFrame(rows)

        fig,axes=plt.subplots(1,3,figsize=(15,4))
        for policy_name,group in sweep.groupby("policy"):
            axes[0].plot(group.snr_db_esn0,group.measured_ber,label=policy_name)
            axes[1].plot(group.snr_db_esn0,group.outage_rate,label=policy_name)
            axes[2].plot(group.snr_db_esn0,group.goodput_fraction,label=policy_name)
        axes[0].set(title="Measured BER vs Es/N0",xlabel="Es/N0 (dB)",ylabel="BER")
        axes[1].set(title="Outage rate",xlabel="Es/N0 (dB)",ylabel="Outage rate")
        axes[2].set(title="Goodput fraction",xlabel="Es/N0 (dB)",ylabel="Delivered / scheduled payload")
        for ax in axes:
            ax.legend(fontsize=7)
            ax.grid(alpha=.2)
        st.pyplot(fig)
        plt.close(fig)

        csv=sweep.to_csv(index=False).encode("utf-8")
        st.download_button("Export sweep results CSV",csv,"sona_sweep_results.csv","text/csv")

    csv_packets=pd.DataFrame(packet_results)
    st.download_button("Export current packet results CSV",csv_packets.to_csv(index=False).encode("utf-8"),
                       "sona_packet_results.csv","text/csv")
else:
    st.info("SISO experiment results are unavailable because the SISO model/configuration is not ready.")

st.subheader("Research Reports")
for report_title, report_path in (
    ("Advanced wireless research report", ROOT / "docs" / "ADVANCED_WIRELESS_RESEARCH_REPORT.md"),
    ("System architecture", ROOT / "docs" / "ARCHITECTURE.md"),
    ("Experiment methodology", ROOT / "docs" / "EXPERIMENT_METHODOLOGY.md"),
    ("Results and limitations", ROOT / "docs" / "RESULTS_AND_LIMITATIONS.md"),
):
    if report_path.is_file():
        with st.expander(report_title):
            st.markdown(report_path.read_text(encoding="utf-8"))
    else:
        st.info(f"Research document is unavailable: {report_path}")
st.caption("Generated CSV, JSON and plots are stored under outputs/sona/. Each run manifest records its configuration and exact artifact locations.")
