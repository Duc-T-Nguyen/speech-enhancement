import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.signal import istft, stft
from scipy.special import exp1

from core.progress import check_cancelled, report_chunk

from .base import EnhancementStrategy


class WienerStrategy(EnhancementStrategy):
    """Speech enhancement using IMCRA noise PSD estimation, Ephraim-Malah
    Decision-Directed a priori SNR estimation, MMSE-LSA gain rule, and a
    3-bin frequency median + moving-average gain smoother.

    References:
    - I. Cohen, "Noise Spectrum Estimation in Adverse Environments: Improved
      Minima Controlled Recursive Averaging," IEEE Trans. SAP, 2003.
    - Y. Ephraim and D. Malah, "Speech Enhancement Using a Minimum Mean-Square
      Error Log-Spectral Amplitude Estimator," IEEE Trans. ASSP, 1985.
    """

    preferred_sample_rate = 16000

    def __init__(
        self,
        noise_duration_sec: float = 0.5,
        dd_smoothing: float = 0.98,
        noise_smoothing: float = 0.85,
        gain_floor: float = 0.04,
        min_window_sec: float = 0.8,
    ):
        self.noise_duration_sec = noise_duration_sec
        self.dd_smoothing = float(np.clip(dd_smoothing, 0.0, 0.999))
        self.noise_smoothing = float(np.clip(noise_smoothing, 0.0, 0.999))
        self.gain_floor = float(np.clip(gain_floor, 1e-4, 1.0))
        self.min_window_sec = max(float(min_window_sec), 0.2)

    @staticmethod
    def _freq_smooth_3tap(spectrum: np.ndarray) -> np.ndarray:
        """Apply 3-tap [0.25, 0.5, 0.25] frequency smoothing to a 1D spectrum."""
        padded = np.pad(spectrum, (1, 1), mode="edge")
        return 0.25 * padded[:-2] + 0.5 * padded[1:-1] + 0.25 * padded[2:]

    @staticmethod
    def _conditional_freq_smooth_3tap(
        spectrum: np.ndarray, indicator: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """3-tap frequency smoothing using only bins marked as speech-absent (indicator == 1)."""
        weights = np.array([0.25, 0.5, 0.25], dtype=np.float64)
        spec_pad = np.pad(spectrum, (1, 1), mode="edge")
        ind_pad = np.pad(indicator.astype(np.float64), (1, 1), mode="edge")

        w0 = weights[0] * ind_pad[:-2]
        w1 = weights[1] * ind_pad[1:-1]
        w2 = weights[2] * ind_pad[2:]
        w_sum = w0 + w1 + w2

        valid = w_sum > 0.0
        numer = w0 * spec_pad[:-2] + w1 * spec_pad[1:-1] + w2 * spec_pad[2:]
        out = np.zeros_like(spectrum)
        out[valid] = numer[valid] / w_sum[valid]
        return out, valid

    @staticmethod
    def _smooth_gain_frequency(gain_frame: np.ndarray) -> np.ndarray:
        """Apply 3-bin frequency median followed by 3-bin moving-average smoothing.

        Operating strictly across frequency (not time) suppresses isolated
        narrowband musical-noise spikes while preserving sharp consonant onsets.
        """
        med = median_filter(gain_frame, size=3, mode="nearest")
        return uniform_filter1d(med, size=3, mode="nearest")

    def process(self, audio_signal: np.ndarray, sample_rate: int) -> np.ndarray:
        if audio_signal.size == 0:
            return audio_signal.astype(np.float32)

        eps = 1e-12
        orig_len = len(audio_signal)

        # Scale STFT frame size with sample rate (~32 ms window, 75% overlap)
        target_win = max(int(round(0.032 * sample_rate)), 64)
        nperseg = 1 << int(np.round(np.log2(target_win)))
        noverlap = (3 * nperseg) // 4
        hop_size = nperseg - noverlap

        _, _, Zxx = stft(
            audio_signal,
            fs=sample_rate,
            window="hann",
            nperseg=nperseg,
            noverlap=noverlap,
        )

        psd = (np.abs(Zxx) ** 2).astype(np.float64)
        num_bins, num_frames = psd.shape

        # Initial noise PSD estimate from low-energy percentile of early frames so
        # immediate speech at t=0 cannot corrupt the baseline noise profile.
        init_frames = max(int((self.noise_duration_sec * sample_rate) / hop_size), 1)
        init_frames = min(init_frames, num_frames)
        if init_frames >= 4:
            frame_energies = np.mean(psd[:, :init_frames], axis=0)
            quiet_cutoff = np.percentile(frame_energies, 40.0)
            quiet_mask = frame_energies <= quiet_cutoff
            noise_psd = np.mean(psd[:, :init_frames][:, quiet_mask], axis=1)
        else:
            noise_psd = np.mean(psd[:, :init_frames], axis=1)
        noise_psd = np.maximum(noise_psd, eps)

        # IMCRA parameters (Cohen 2003)
        alpha_s = 0.80          # Recursive time smoothing for power envelopes
        alpha_d = self.noise_smoothing  # Base noise update smoothing during pauses
        b_min = 1.66            # Minimum-tracking bias compensation factor
        gamma_0 = 4.6           # First-stage rough speech-absence threshold
        zeta_0 = 1.67           # Smoothed-to-minimum ratio threshold
        gamma_1 = 3.0           # Second-stage soft speech-absence upper threshold

        # Sub-window minimum tracking buffers (U sub-windows of V frames ~ min_window_sec)
        total_min_frames = max(int(round((self.min_window_sec * sample_rate) / hop_size)), 8)
        num_subwins = 8
        subwin_len = max(total_min_frames // num_subwins, 2)

        S = self._freq_smooth_3tap(noise_psd.copy())
        S_tilde = S.copy()

        s_subwins = np.tile(S[:, None], (1, num_subwins))
        s_tilde_subwins = np.tile(S_tilde[:, None], (1, num_subwins))
        cur_s_min = S.copy()
        cur_s_tilde_min = S_tilde.copy()
        subwin_ptr = 0
        subwin_count = 0

        # Decision-Directed & MMSE-LSA state
        beta_dd = self.dd_smoothing
        xi_min = 10.0 ** (-25.0 / 10.0)  # -25 dB minimum a priori SNR floor
        gamma_max = 1000.0               # +30 dB cap for numerical stability
        prev_clean_psd = np.zeros(num_bins, dtype=np.float64)

        gain_matrix = np.empty_like(psd)
        report_step = max(num_frames // 20, 1)

        for frame_idx in range(num_frames):
            if frame_idx % report_step == 0:
                check_cancelled()
                report_chunk(frame_idx, num_frames)
            y_psd = psd[:, frame_idx]

            # --- Stage 1: IMCRA rough speech-absence detection ---
            sf_1 = self._freq_smooth_3tap(y_psd)
            if frame_idx == 0:
                S = sf_1.copy()
            else:
                S = alpha_s * S + (1.0 - alpha_s) * sf_1

            cur_s_min = np.minimum(cur_s_min, S)
            S_min = np.minimum(np.min(s_subwins, axis=1), cur_s_min)

            denom_1 = b_min * S_min + eps
            gamma_min_1 = y_psd / denom_1
            zeta_1 = S / denom_1

            # Indicator I(k, l) == 1 only for pauses or low-energy noise bins
            speech_absent_ind = (gamma_min_1 < gamma_0) & (zeta_1 < zeta_0)

            # --- Stage 2: Conditional smoothing & refined minimum tracking ---
            sf_2, valid_bins = self._conditional_freq_smooth_3tap(y_psd, speech_absent_ind)
            S_tilde = np.where(
                valid_bins,
                alpha_s * S_tilde + (1.0 - alpha_s) * sf_2,
                S_tilde,
            )

            cur_s_tilde_min = np.minimum(cur_s_tilde_min, S_tilde)
            S_tilde_min = np.minimum(np.min(s_tilde_subwins, axis=1), cur_s_tilde_min)

            subwin_count += 1
            if subwin_count >= subwin_len:
                s_subwins[:, subwin_ptr] = cur_s_min
                s_tilde_subwins[:, subwin_ptr] = cur_s_tilde_min
                subwin_ptr = (subwin_ptr + 1) % num_subwins
                cur_s_min = S.copy()
                cur_s_tilde_min = S_tilde.copy()
                subwin_count = 0

            # --- Stage 3: Speech-presence probability p(k, l) & IMCRA noise update ---
            denom_2 = b_min * S_tilde_min + eps
            gamma_min_2 = y_psd / denom_2
            zeta_2 = S / denom_2

            # A priori speech-absence probability q(k, l)
            q = np.zeros(num_bins, dtype=np.float64)
            definitely_noise = (gamma_min_2 <= 1.0) & (zeta_2 < zeta_0)
            transition_zone = (gamma_min_2 > 1.0) & (gamma_min_2 < gamma_1) & (zeta_2 < zeta_0)
            q[definitely_noise] = 1.0
            q[transition_zone] = (gamma_1 - gamma_min_2[transition_zone]) / (gamma_1 - 1.0)
            q = np.clip(q, 0.0, 1.0)

            # Preliminary a posteriori and DD a priori SNR using prior noise PSD
            gamma_pre = np.minimum(y_psd / (noise_psd + eps), gamma_max)
            if frame_idx == 0:
                xi_pre = np.maximum(gamma_pre - 1.0, xi_min)
            else:
                xi_pre = np.maximum(
                    beta_dd * (prev_clean_psd / (noise_psd + eps))
                    + (1.0 - beta_dd) * np.maximum(gamma_pre - 1.0, 0.0),
                    xi_min,
                )
            v_pre = np.minimum((xi_pre / (1.0 + xi_pre)) * gamma_pre, 500.0)

            # Speech-presence probability via Bayes' rule: p = 1 / (1 + (q/(1-q))*(1+xi)*exp(-v))
            p_speech = np.ones(num_bins, dtype=np.float64)
            p_speech[q >= 0.999] = 0.0
            uncertain = (q > 0.0) & (q < 0.999)
            if np.any(uncertain):
                q_ratio = q[uncertain] / (1.0 - q[uncertain])
                likelihood = q_ratio * (1.0 + xi_pre[uncertain]) * np.exp(-v_pre[uncertain])
                p_speech[uncertain] = 1.0 / (1.0 + likelihood)

            # Freeze noise PSD when speech is present (p -> 1 => alpha_tilde -> 1);
            # update smoothly during speech pauses or low-energy bins (p -> 0 => alpha_tilde -> alpha_d)
            alpha_tilde = alpha_d + (1.0 - alpha_d) * p_speech
            noise_psd = np.maximum(
                alpha_tilde * noise_psd + (1.0 - alpha_tilde) * y_psd,
                eps,
            )

            # --- Stage 4: Ephraim-Malah Decision-Directed SNR & MMSE-LSA Gain ---
            gamma = np.minimum(y_psd / (noise_psd + eps), gamma_max)
            if frame_idx == 0:
                xi = np.maximum(gamma - 1.0, xi_min)
            else:
                xi = np.maximum(
                    beta_dd * (prev_clean_psd / (noise_psd + eps))
                    + (1.0 - beta_dd) * np.maximum(gamma - 1.0, 0.0),
                    xi_min,
                )

            v = np.clip((xi / (1.0 + xi)) * gamma, 1e-8, 500.0)
            # MMSE-LSA gain: G_LSA = (xi / (1 + xi)) * exp(0.5 * E1(v))
            exp_term = np.exp(0.5 * np.minimum(exp1(v), 40.0))
            raw_gain = np.clip((xi / (1.0 + xi)) * exp_term, self.gain_floor, 1.0)

            # 3-bin frequency median + moving-average gain smoother
            smoothed_gain = self._smooth_gain_frequency(raw_gain)
            smoothed_gain = np.clip(smoothed_gain, self.gain_floor, 1.0)

            gain_matrix[:, frame_idx] = smoothed_gain
            prev_clean_psd = (smoothed_gain ** 2) * y_psd

        Zxx_clean = Zxx * gain_matrix

        _, enhanced_signal = istft(
            Zxx_clean,
            fs=sample_rate,
            window="hann",
            nperseg=nperseg,
            noverlap=noverlap,
        )

        if len(enhanced_signal) > orig_len:
            enhanced_signal = enhanced_signal[:orig_len]
        elif len(enhanced_signal) < orig_len:
            enhanced_signal = np.pad(
                enhanced_signal, (0, orig_len - len(enhanced_signal)), mode="constant"
            )

        return enhanced_signal.astype(np.float32)
