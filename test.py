import os
import unittest
from unittest.mock import patch

import httpx
import librosa
import numpy as np
from pesq import pesq
from pystoi import stoi

from api.main import STRATEGIES, app, registry
from core.pipeline import AudioEnhancementPipeline
from core.strategies.base import EnhancementStrategy
from core.strategies.clearvoice_models import (
    FRCRNStrategy,
    SpeechSeparationStrategy,
    SuperResolutionStrategy,
)
from core.strategies.composite import AutoRouterStrategy, ChainedStrategy
from core.strategies.deepfilternet import DeepFilterNetStrategy
from core.strategies.demucs_vocals import DemucsVocalStrategy
from core.strategies.device_utils import (
    process_in_chunks,
    resolve_torch_device,
    rms_normalize,
)
from core.strategies.generative import GenerativeRestorationStrategy
from core.strategies.metricgan import MetricGanStrategy
from core.strategies.mossformer2 import MossFormer2Strategy
from core.strategies.wiener import WienerStrategy


class TestDeviceAndChunkUtils(unittest.TestCase):
    def test_unity_hann_crossfade_chunking(self):
        sr = 16000
        # 12.37s non-multiple length to exercise leading, interior, and short tail chunks
        t = np.linspace(0, 12.37, int(12.37 * sr), endpoint=False, dtype=np.float32)
        sig = (
            0.4 * np.sin(2 * np.pi * 220 * t) + 0.2 * np.cos(2 * np.pi * 880 * t)
        ).astype(np.float32)

        calls = []

        def identity_fn(chunk: np.ndarray) -> np.ndarray:
            calls.append(len(chunk))
            return chunk.copy()

        reconstructed = process_in_chunks(
            sig, sr, identity_fn, chunk_duration_sec=5.0, overlap_duration_sec=0.5
        )
        self.assertEqual(len(reconstructed), len(sig))
        self.assertGreaterEqual(len(calls), 3)
        np.testing.assert_allclose(reconstructed, sig, atol=1e-6)

    def test_rms_normalize_and_restore(self):
        rng = np.random.default_rng(42)
        quiet_sig = (rng.standard_normal(16000) * 0.002).astype(np.float32)
        norm_sig, gain = rms_normalize(quiet_sig, target_dbfs=-25.0)

        norm_rms_db = 20.0 * np.log10(
            np.sqrt(np.mean(norm_sig.astype(np.float64) ** 2))
        )
        self.assertAlmostEqual(norm_rms_db, -25.0, places=3)

        restored = (norm_sig / gain).astype(np.float32)
        np.testing.assert_allclose(restored, quiet_sig, rtol=1e-5, atol=1e-7)

    def test_cross_platform_device_resolution(self):
        # 1. Non-Apple-Silicon CPU-only device
        with patch("torch.cuda.is_available", return_value=False), patch(
            "core.strategies.device_utils._is_xpu_available", return_value=False
        ), patch("core.strategies.device_utils._is_mps_available", return_value=False):
            self.assertEqual(resolve_torch_device(None), "cpu")
            # Requesting 'mps' on a Linux/Windows non-Apple host falls back safely to 'cpu'
            self.assertEqual(resolve_torch_device("mps"), "cpu")
            self.assertEqual(resolve_torch_device("cuda"), "cpu")

        # 2. Apple Silicon macOS with MPS available
        with patch("torch.cuda.is_available", return_value=False), patch(
            "core.strategies.device_utils._is_xpu_available", return_value=False
        ), patch("core.strategies.device_utils._is_mps_available", return_value=True):
            self.assertEqual(resolve_torch_device(None), "mps")
            self.assertEqual(resolve_torch_device(None, allow_mps=False), "cpu")
            self.assertEqual(resolve_torch_device("cpu"), "cpu")

        # 3. NVIDIA CUDA Linux/Windows host takes priority
        with patch("torch.cuda.is_available", return_value=True), patch(
            "core.strategies.device_utils._is_mps_available", return_value=False
        ):
            self.assertEqual(resolve_torch_device(None), "cuda")
            self.assertEqual(resolve_torch_device("cuda:0"), "cuda:0")


class TestWienerImcraMmseLsa(unittest.TestCase):
    def test_wiener_improves_sample_metrics(self):
        clean_path = "data/clean_sample.wav"
        noisy_path = "data/noisy_sample.wav"
        if not (os.path.exists(clean_path) and os.path.exists(noisy_path)):
            self.skipTest("Sample data files not found")

        clean, sr = librosa.load(clean_path, sr=16000, mono=True)
        noisy, _ = librosa.load(noisy_path, sr=16000, mono=True)
        min_len = min(len(clean), len(noisy))
        clean, noisy = clean[:min_len], noisy[:min_len]

        wiener = WienerStrategy(noise_duration_sec=0.5)
        enhanced = wiener.process(noisy, sr)

        self.assertEqual(len(enhanced), len(noisy))
        self.assertTrue(np.all(np.isfinite(enhanced)))

        snr_in = 10 * np.log10(
            np.sum(clean**2) / (np.sum((clean - noisy) ** 2) + 1e-8)
        )
        snr_out = 10 * np.log10(
            np.sum(clean**2) / (np.sum((clean - enhanced) ** 2) + 1e-8)
        )
        pesq_in = pesq(16000, clean, noisy, "wb")
        pesq_out = pesq(16000, clean, enhanced, "wb")
        estoi_in = stoi(clean, noisy, 16000, extended=True)
        estoi_out = stoi(clean, enhanced, 16000, extended=True)

        print(
            f"\n[Wiener IMCRA+MMSE-LSA] SNR: {snr_in:.2f} -> {snr_out:.2f} dB | "
            f"PESQ: {pesq_in:.2f} -> {pesq_out:.2f} | ESTOI: {estoi_in:.3f} -> {estoi_out:.3f}"
        )
        self.assertGreater(snr_out, snr_in)
        self.assertGreater(pesq_out, pesq_in)


class TestMetricGanUpgrades(unittest.TestCase):
    def test_metricgan_rms_invariance_and_long_chunking(self):
        noisy_path = "data/noisy_sample.wav"
        if not os.path.exists(noisy_path):
            self.skipTest("Sample noisy_sample.wav not found")

        noisy, sr = librosa.load(noisy_path, sr=16000, mono=True)
        strategy = MetricGanStrategy(chunk_duration_sec=5.0, overlap_duration_sec=0.5)

        # 1. Verify -25 dBFS RMS normalization makes quiet (0.05x) and hot (2.0x) inputs
        # receive identical BiLSTM masks and restore exact 40x relative scale afterward.
        short_clip = noisy[: 2 * sr]
        quiet_clip = (short_clip * 0.05).astype(np.float32)
        hot_clip = (short_clip * 2.0).astype(np.float32)

        enh_quiet = strategy.process(quiet_clip, sr)
        enh_hot = strategy.process(hot_clip, sr)
        np.testing.assert_allclose(enh_hot, enh_quiet * 40.0, rtol=1e-4, atol=1e-5)

        # 2. Verify >11.5s recording processes smoothly across 5s overlapping Hann chunks
        long_noisy = np.tile(noisy, int(np.ceil((11.5 * sr) / len(noisy))))[
            : int(11.5 * sr)
        ].astype(np.float32)
        enh_long = strategy.process(long_noisy, sr)
        self.assertEqual(len(enh_long), len(long_noisy))
        self.assertTrue(np.all(np.isfinite(enh_long)))


class TestNeuralStrategiesEndToEnd(unittest.TestCase):
    def test_deepfilternet_mossformer2_and_generative_strategies(self):
        noisy_path = "data/noisy_sample.wav"
        clean_path = "data/clean_sample.wav"
        if not os.path.exists(noisy_path):
            self.skipTest("Sample noisy_sample.wav not found")

        clean_16k, _ = librosa.load(clean_path, sr=16000, mono=True)
        noisy_16k, _ = librosa.load(noisy_path, sr=16000, mono=True)
        clip_len = min(len(clean_16k), len(noisy_16k), 16000 * 3)
        clean_16k = clean_16k[:clip_len]
        noisy_16k = noisy_16k[:clip_len]

        pipeline = AudioEnhancementPipeline(strategy=STRATEGIES["wiener"])

        for name in ("deepfilternet", "mossformer2", "generative"):
            strat = STRATEGIES[name]
            out_16k = strat.process(noisy_16k, 16000)
            self.assertEqual(len(out_16k), len(noisy_16k), msg=f"{name} length mismatch")
            self.assertTrue(np.all(np.isfinite(out_16k)), msg=f"{name} produced NaN/Inf")
            self.assertGreater(
                float(np.sqrt(np.mean(out_16k**2))), 1e-4, msg=f"{name} output silent"
            )

            # Also verify native sample-rate pipeline execution (48kHz / 44.1kHz)
            pipe_audio, pipe_sr = pipeline.enhance_file(noisy_path, strategy=strat)
            self.assertEqual(pipe_sr, strat.preferred_sample_rate)
            self.assertTrue(np.all(np.isfinite(pipe_audio)))

            pesq_score = pesq(16000, clean_16k, out_16k, "wb")
            estoi_score = stoi(clean_16k, out_16k, 16000, extended=True)
            print(
                f"\n[{name}] Native SR: {pipe_sr} Hz | WB-PESQ: {pesq_score:.2f} | ESTOI: {estoi_score:.3f}"
            )


class _DummyResampleStage(EnhancementStrategy):
    def __init__(self, preferred_sr: int, scale: float):
        self.preferred_sample_rate = preferred_sr
        self.scale = scale
        self.seen_srs = []

    def process(self, audio_signal: np.ndarray, sample_rate: int) -> np.ndarray:
        self.seen_srs.append(sample_rate)
        return (audio_signal * self.scale).astype(np.float32)


class TestRegistryCompositeAndAutoRouter(unittest.TestCase):
    def test_registry_contains_all_models_and_presets(self):
        expected = {
            "auto",
            "deepfilternet",
            "mossformer2",
            "frcrn",
            "mossformergan",
            "metricgan",
            "wiener",
            "generative",
            "super_resolution",
            "speech_separation",
            "music_removal",
            "phone_restoration",
            "crowd_cleanup",
            "music_and_noise",
        }
        self.assertTrue(expected.issubset(set(registry.list_ids())))
        self.assertIsInstance(registry.get("frcrn"), FRCRNStrategy)
        self.assertIsInstance(registry.get("super_resolution"), SuperResolutionStrategy)
        self.assertIsInstance(registry.get("speech_separation"), SpeechSeparationStrategy)
        self.assertIsInstance(registry.get("music_removal"), DemucsVocalStrategy)
        self.assertIsInstance(registry.get("phone_restoration"), ChainedStrategy)
        self.assertIsInstance(registry.get("auto"), AutoRouterStrategy)

    def test_chained_strategy_multi_rate_resampling(self):
        stage_16k = _DummyResampleStage(16000, 0.5)
        stage_48k = _DummyResampleStage(48000, 2.0)
        chain = ChainedStrategy([stage_16k, stage_48k])
        self.assertEqual(chain.preferred_sample_rate, 48000)

        t = np.linspace(0, 0.5, 24000, endpoint=False, dtype=np.float32)
        sig = (0.4 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
        out = chain.process(sig, 48000)

        self.assertEqual(stage_16k.seen_srs, [16000])
        self.assertEqual(stage_48k.seen_srs, [48000])
        self.assertEqual(len(out), len(sig))
        self.assertTrue(np.all(np.isfinite(out)))

    def test_auto_router_triage_decisions(self):
        dummy_targets = {
            "generative": _DummyResampleStage(44100, 1.0),
            "phone_restoration": _DummyResampleStage(48000, 1.0),
            "mossformer2": _DummyResampleStage(48000, 1.0),
            "deepfilternet": _DummyResampleStage(48000, 1.0),
        }
        router = AutoRouterStrategy(dummy_targets)
        sr = 16000
        t = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)

        # 1. Hard-clipped signal (any duration) -> routes to 'generative' for best declipping/clarity
        clipped = np.clip(1.6 * np.sin(2 * np.pi * 300 * t), -1.0, 1.0).astype(np.float32)
        chosen, _ = router.select_strategy_id(clipped, sr)
        self.assertEqual(chosen, "generative")

        # 2. Narrowband/muffled signal (< 0.004 upper-band energy) -> routes to 'phone_restoration'
        narrowband = (
            0.3 * np.sin(2 * np.pi * 500 * t) + 0.2 * np.sin(2 * np.pi * 1200 * t)
        ).astype(np.float32)
        chosen, _ = router.select_strategy_id(narrowband, sr)
        self.assertEqual(chosen, "phone_restoration")

        # 3. Fullband broadband noisy signal -> routes to 'deepfilternet'
        rng = np.random.default_rng(7)
        broadband = (0.2 * np.sin(2 * np.pi * 600 * t) + 0.08 * rng.standard_normal(sr)).astype(
            np.float32
        )
        chosen, _ = router.select_strategy_id(broadband, sr)
        self.assertEqual(chosen, "deepfilternet")

        # 4. Verify phone_restoration Stage 1 is MossFormer2 and SR retains 12s hybrid chunks
        phone_chain = registry.get("phone_restoration")
        self.assertIsInstance(phone_chain.stages[0], MossFormer2Strategy)
        self.assertIsInstance(phone_chain.stages[1], SuperResolutionStrategy)
        self.assertGreaterEqual(phone_chain.stages[1].chunk_duration_sec, 10.0)

    def test_speech_separation_foreground_speaker_selection(self):
        sr = 16000
        t = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
        quiet_bg = (0.04 * np.sin(2 * np.pi * 300 * t)).astype(np.float32)
        loud_fg = (0.35 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
        tracks = np.stack([quiet_bg, loud_fg], axis=0)
        selected = SpeechSeparationStrategy._select_foreground_speaker(tracks, None)
        np.testing.assert_allclose(selected, loud_fg)


class TestGenerativeDeclipAndApiRegistry(unittest.IsolatedAsyncioTestCase):
    def test_cubic_spline_declipper_reduces_flat_tops(self):
        sr = 44100
        t = np.linspace(0, 0.2, int(0.2 * sr), endpoint=False)
        clean_sine = (0.95 * np.sin(2 * np.pi * 300 * t)).astype(np.float32)
        clipped = np.clip(clean_sine * 1.45, -1.0, 1.0).astype(np.float32)

        repaired = GenerativeRestorationStrategy.declip_waveform(
            clipped, threshold_ratio=0.97
        )
        self.assertEqual(len(repaired), len(clipped))

        norm_true = clean_sine / np.max(np.abs(clean_sine))
        norm_clip = clipped / np.max(np.abs(clipped))
        norm_rep = repaired / np.max(np.abs(repaired))
        err_clipped = np.mean((norm_true - norm_clip) ** 2)
        err_repaired = np.mean((norm_true - norm_rep) ** 2)
        self.assertLess(err_repaired, err_clipped)

    async def test_api_registry_and_endpoints(self):
        self.assertTrue(
            {"auto", "wiener", "metricgan", "deepfilternet", "mossformer2", "generative"}.issubset(
                set(STRATEGIES.keys())
            )
        )
        self.assertIsInstance(STRATEGIES["deepfilternet"], DeepFilterNetStrategy)
        self.assertIsInstance(STRATEGIES["mossformer2"], MossFormer2Strategy)
        self.assertIsInstance(STRATEGIES["generative"], GenerativeRestorationStrategy)

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as client:
            ui_resp = await client.get("/")
            self.assertEqual(ui_resp.status_code, 200)
            self.assertIn("text/html", ui_resp.headers.get("content-type", ""))
            self.assertIn("Speech Enhancement Studio", ui_resp.text)
            self.assertIn("2-Stage Presets", ui_resp.text)
            self.assertIn("cancelBtn", ui_resp.text)
            self.assertIn("/api/jobs", ui_resp.text)

            status_resp = await client.get("/api/status")
            self.assertEqual(status_resp.status_code, 200)
            status_json = status_resp.json()
            self.assertEqual(set(status_json["available_strategies"]), set(registry.list_ids()))
            for ext in (".wav", ".mp3", ".flac", ".ogg", ".m4a"):
                self.assertIn(ext, status_json["supported_formats"])

            bad_strat = await client.post(
                "/enhance?strategy=does_not_exist",
                files={"file": ("sample.wav", b"RIFF", "audio/wav")},
            )
            self.assertEqual(bad_strat.status_code, 400)

            bad_resp = await client.post(
                "/enhance?strategy=wiener",
                files={"file": ("notes.txt", b"not audio", "text/plain")},
            )
            self.assertEqual(bad_resp.status_code, 400)

            if os.path.exists("data/noisy_sample.wav"):
                import io
                import soundfile as sf

                wav_data, sr = librosa.load("data/noisy_sample.wav", sr=16000, mono=True)
                short_wav = wav_data[:sr]

                for ext, sf_fmt, mime in (
                    (".wav", "WAV", "audio/wav"),
                    (".flac", "FLAC", "audio/flac"),
                    (".ogg", "OGG", "audio/ogg"),
                ):
                    buf = io.BytesIO()
                    sf.write(buf, short_wav, sr, format=sf_fmt)
                    buf.seek(0)
                    resp = await client.post(
                        "/enhance?strategy=wiener",
                        files={"file": (f"sample{ext}", buf.read(), mime)},
                    )
                    self.assertEqual(resp.status_code, 200, msg=f"Failed for {ext}")
                    self.assertEqual(resp.headers.get("X-Strategy"), "wiener")
                    self.assertEqual(resp.headers.get("X-Sample-Rate"), "16000")
                    self.assertGreater(len(resp.content), 1000)

                # Test async job progress lifecycle: start -> poll -> result
                import asyncio

                buf = io.BytesIO()
                sf.write(buf, short_wav, sr, format="WAV")
                wav_bytes = buf.getvalue()

                start_resp = await client.post(
                    "/api/jobs?strategy=wiener",
                    files={"file": ("job_sample.wav", wav_bytes, "audio/wav")},
                )
                self.assertEqual(start_resp.status_code, 200)
                job_id = start_resp.json()["job_id"]

                job_state = None
                for _ in range(80):
                    s_resp = await client.get(f"/api/jobs/{job_id}")
                    self.assertEqual(s_resp.status_code, 200)
                    job_state = s_resp.json()
                    if job_state["status"] in ("done", "error", "cancelled"):
                        break
                    await asyncio.sleep(0.05)

                self.assertEqual(job_state["status"], "done")
                self.assertEqual(job_state["percent"], 100.0)
                res_resp = await client.get(f"/api/jobs/{job_id}/result")
                self.assertEqual(res_resp.status_code, 200)
                self.assertEqual(res_resp.headers.get("X-Strategy"), "wiener")
                self.assertGreater(len(res_resp.content), 1000)

                # Test cooperative cancellation inside process_in_chunks
                from core.progress import JobCancelledError, JobProgress, progress_context

                cancel_job = JobProgress(job_id="cancel-test", strategy="wiener")
                chunks_seen = 0

                def cancelling_fn(chunk: np.ndarray) -> np.ndarray:
                    nonlocal chunks_seen
                    chunks_seen += 1
                    cancel_job.request_cancel()
                    return chunk

                long_sig = np.zeros(16000 * 15, dtype=np.float32)
                with self.assertRaises(JobCancelledError):
                    with progress_context(cancel_job):
                        process_in_chunks(
                            long_sig, 16000, cancelling_fn, chunk_duration_sec=5.0, overlap_duration_sec=0.5
                        )
                self.assertEqual(chunks_seen, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
