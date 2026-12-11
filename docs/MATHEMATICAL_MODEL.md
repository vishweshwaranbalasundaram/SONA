# Mathematical Model

## Channel

For SISO block-Rayleigh fading:

$$h \sim \mathcal{CN}(0,1), \qquad y_p=h+n_p$$

The unit pilot is `x_p=1`. The linear Es/N0 ratio and noise variance are:

$$\gamma=10^{SNR_{dB}/10}, \qquad N_0=1/\gamma$$

## Bayesian Posterior

Using prior `h ~ CN(0,1)`:

$$\hat h=\frac{\gamma}{\gamma+1}y_p, \qquad \sigma_h^2=\frac{1}{\gamma+1}$$

## Nine-Feature Contract

$$G_p=20\log_{10}(\max(|y_p|,10^{-12}))$$

$$G_{post}=20\log_{10}(\max(|\hat h|,10^{-12}))$$

$$\gamma_{eff}=\frac{|\hat h|^2}{\sigma_h^2+N_0}, \qquad SNR_{eff}=10\log_{10}(\max(\gamma_{eff},10^{-12}))$$

The phase features are `sin(angle(y_p))`, `cos(angle(y_p))`, `sin(angle(h_hat))`, and `cos(angle(h_hat))`.

## Equalization

For flat-fading data symbols:

$$r=hx+n$$

The implementation uses MMSE-style equalization:

$$z=\frac{r\hat h^*}{|\hat h|^2+\sigma_h^2+N_0}$$

## BER Prediction and Calibration

For each candidate modulation:

$$BER=clip(10^{\widehat{\log_{10}(BER)}+\Delta},0,1)$$

where `Delta` is the modulation-specific empirical offset for the predicted SNR band.

## Controller

The strict controller checks 16-QAM, then QPSK, then BPSK, and selects the first candidate whose calibrated upper BER is at or below 0.01. If none qualifies, it declares outage.

## Metrics

$$BER=E/T$$

where `E` is bit errors and `T` is transmitted data bits.

$$PER=N_{failed transmitted}/N_{transmitted}$$

$$P_{out}=N_{outage}/N_{scheduled}$$

$$GoodputFraction=D/(N_{scheduled}P_{payload})$$

where `D` is successfully received payload bits and `P_payload` is scheduled payload bits per packet.

## Mobility block-fading process

The OFDM mobility extension stores a complex tap vector with normalized tap
powers `p_l`, so each tap is circular Gaussian and the expected total channel
power is `sum(p_l)=1`. Maximum Doppler and normalized Doppler are

$$f_D=\frac{v f_c}{c}, \qquad \nu=f_D\Delta t$$

The one-step correlation coefficient is taken from the Clarke/Jakes
autocorrelation at one packet interval:

$$\rho=J_0(2\pi f_D\Delta t)$$

The implemented first-order process evolves as

$$h_{t+1}=\rho h_t+\sqrt{1-|\rho|^2}\,w_t, \qquad w_t\sim\mathcal{CN}(0,\operatorname{diag}(p_l))$$

It is stationary with the configured per-tap powers. It matches Jakes at one
lag; its multi-lag autocorrelation is `rho^k`, so this is not a full Jakes
sum-of-sinusoids process or a standardized channel profile. Packets and all
HARQ rounds remain block-static. The existing forecast is the conditional
mean `rho*h_t` when the current tap state is known; the independent benchmark
applies that factor to the previous noisy pilot-LS tap estimate as a plug-in
predictor, not an exact noisy-observation MMSE filter.

## MIMO-OFDM link

For each subcarrier, the 2x2 link uses

$$\mathbf y[k]=\mathbf H[k]\mathbf x[k]+\mathbf n[k], \quad \mathbf H[k]\in\mathbb C^{N_r\times N_t}$$

Orthogonal pilot OFDM symbols activate one transmit antenna at a time, yielding
the LS estimate `H_hat[k,r,t] = Y[k,r]/pilot`. For ZF, Sionna computes

$$\hat{\mathbf x}_{ZF}=(\hat H^H\hat H)^{-1}\hat H^H\mathbf y$$

For MMSE, Sionna forms `G = H_hat^H (H_hat H_hat^H + N0 I)^-1` and returns
`diag(G H_hat)^-1 G y`. This per-stream normalization preserves hard QPSK
decisions and provides effective-noise variances.

The total data power is held constant by scaling each spatial stream by
`1/sqrt(Nt)`. The initial subsystem uses uncoded QPSK, packet failure on any
bit error, no HARQ, and goodput over pilot plus data OFDM time samples including
cyclic prefix.

## Rank-one SVD beamforming

For each subcarrier, let `H_hat[k] = U[k] S[k] V[k]^H` be the singular value
decomposition of the noisy LS pilot estimate. The transmitter sends one
unit-power QPSK stream with `w[k] = V[k][:,0]`; the receiver combines with
`u[k] = U[k][:,0]`. Thus the estimated effective scalar channel is
`g_hat[k] = u[k]^H H_hat[k] w[k]`, while the simulated receive signal uses the
true channel `H[k]` and explicit AWGN. The detector divides by `g_hat[k]` and
hard-demodulates. Two pilot symbols and their cyclic-prefix time are included
in goodput. This is rank-one spatial diversity, not multi-stream beamforming.

## Multi-user OFDMA and scheduling

For user `u` on subcarrier `k`, `H_u[k]` is the FFT of its frequency-selective
Rayleigh tap vector. A full-band pilot yields noisy `H_hat_u[k]`; data is
`Y_u[k,m] = H_u[k] X_u[k,m] + N_u[k,m]` and the receiver applies the
one-tap estimate `Y_u/H_hat_u`. At most one user owns each subcarrier in an
OFDM slot. Each user carries QPSK on its allocated subcarriers for the data
symbols, and a packet fails if any bit is decoded incorrectly.

The scheduler's predicted uncoded Gray-QPSK bit error probability is

$$P_b=\frac{1}{2}\operatorname{erfc}\left(\sqrt{\frac{\widehat{E_s/N_0}}{2}}\right)$$

and its predicted service rate is `r_hat_u,k = 2(1-P_b)` correct bits per
resource element. Max-rate selects the user maximizing `r_hat` on each
subcarrier. Proportional fair selects the user maximizing `r_hat_u,k / T_u`,
where `T_u` is an EWMA of pilot-CSI predicted service over the full system
resource grid. Round-robin rotates subcarrier ownership across users. These
values are scheduler utilities, not measured throughput. Actual packet error,
outage, delivered bits and cell goodput are computed from generated payloads
and AWGN outcomes; pilot and cyclic-prefix resource time is included once in
the cell goodput denominator.
