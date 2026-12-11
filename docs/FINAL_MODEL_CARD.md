# Experiment 25 Final Model Card

## Model

- Artifact: `outputs/experiment25_reliability_controller.joblib`
- Type: three independent scikit-learn Random Forest regressors.
- Target: `log10(actual/Jeffreys-smoothed BER)`.
- Models: BPSK, QPSK, 16-QAM.
- Training settings: 350 trees, max depth 18, minimum leaf 3, max features 0.9, parallel workers.

## Data

- Source: `outputs/ai_ber_training_dataset.csv`.
- 15,000 rows from 5,000 independent channel groups.
- Three modulations per channel.
- Synthetic flat-Rayleigh/AWGN channels.
- SNR approximately -2 dB to 26 dB Es/N0.
- Pilot, posterior, phase, variance, and effective-SNR features.

## Calibration

- Quantile: 95th percentile of held-out calibration residuals.
- Target: 0.01 BER.
- Separate offsets for each modulation and Low/Medium/High SNR bands.
- Calibration is empirical and not a formal confidence guarantee.

## Test Metrics

- BPSK MAE 0.293332, RMSE 0.512068, R2 0.830636.
- QPSK MAE 0.265058, RMSE 0.444098, R2 0.888882.
- 16-QAM MAE 0.215024, RMSE 0.334704, R2 0.924377.

## Usage

The application validates and loads this artifact once. It does not retrain at startup and does not use GPU acceleration. Predictions are separate from physical-layer measurements.

## Limitations

The model is synthetic and domain-specific. It does not establish OFDM, MIMO, multipath, Doppler, mobility, hardware, or 3GPP validity. It should not be described as a formal 6G reliability guarantee.
