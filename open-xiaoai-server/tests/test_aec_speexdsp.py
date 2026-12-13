"""Tests for OH2P hardware-reference SpeexDSP AEC (real libspeexdsp.so.1)."""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.services.audio.aec import (
    FRAME,
    RATE,
    AudioInputAECProcessor,
    SpeexEchoCanceller,
)


class SpeexDSPAECTest(unittest.TestCase):
    def test_mono_mode_passes_through_unchanged(self):
        proc = AudioInputAECProcessor(mode="mono")
        payload = np.arange(-100, 100, dtype="<i2").tobytes()
        self.assertEqual(payload, proc.process(payload))
        self.assertFalse(proc.enabled)
        proc.close()

    def test_real_speexdsp_cancels_simulated_echo_over_oh2p_2ch(self):
        """Feed synthetic delayed music echo on mic + ref and verify >10 dB ERLE."""
        rng = np.random.default_rng(42)
        total_frames = 250  # 2.5 seconds @ 16kHz -> plenty of convergence time
        total_samples = total_frames * FRAME

        # Reference signal (simulated loud AirPlay 2 music)
        ref = (rng.standard_normal(total_samples) * 9000.0).clip(
            -30000, 30000
        ).astype(np.int16)

        # Acoustic echo path: 40-sample delay + 0.5 attenuation + gentle reflection
        mic_f = np.zeros(total_samples, dtype=np.float32)
        mic_f[40:] += 0.50 * ref[:-40]
        mic_f[64:] += 0.15 * ref[:-64]
        mic = np.clip(mic_f, -32768, 32767).astype(np.int16)

        echo = SpeexEchoCanceller(
            sample_rate=RATE, frame_size=FRAME, filter_length=3200
        )
        try:
            outputs = [
                echo.process_frame(
                    mic[i : i + FRAME], ref[i : i + FRAME]
                )
                for i in range(0, total_samples, FRAME)
            ]
        finally:
            echo.close()

        out = np.concatenate(outputs).astype(np.float64)
        # Measure echo return loss enhancement (ERLE) on the second half (post-convergence)
        tail_mic = mic[total_samples // 2 :].astype(np.float64)
        tail_out = out[total_samples // 2 :]
        in_power = float(np.mean(tail_mic**2))
        out_power = max(float(np.mean(tail_out**2)), 1e-6)
        erle_db = 10.0 * np.log10(in_power / out_power)

        self.assertGreater(
            erle_db,
            10.0,
            f"Expected >10 dB echo attenuation from SpeexDSP, got {erle_db:.2f} dB",
        )

    def test_oh2p_2ch_handles_unaligned_streaming_chunks(self):
        proc = AudioInputAECProcessor(mode="oh2p_2ch", max_gain=4.0)
        self.assertTrue(proc.enabled)
        try:
            # 10 AEC frames = 1600 samples = 6400 bytes of 2ch S16_LE
            pair = np.zeros((10 * FRAME, 2), dtype="<i2")
            pair[:, 0] = 500
            raw = pair.tobytes()

            # Feed in awkward unaligned chunks (e.g., 137 bytes at a time)
            out_chunks = []
            step = 137
            for offset in range(0, len(raw), step):
                out_chunks.append(proc.process(raw[offset : offset + step]))

            combined = b"".join(out_chunks)
            # Output should be exact 10 * FRAME mono int16 samples = 3200 bytes
            self.assertEqual(len(combined), 10 * FRAME * 2)
            self.assertEqual(proc.frames_processed, 10)
        finally:
            proc.close()

    def test_oh2p_raw_4ch_s32_extraction_has_zero_clipping(self):
        proc = AudioInputAECProcessor(mode="oh2p_raw_4ch", max_gain=4.0)
        self.assertTrue(proc.enabled)
        try:
            # Build 4 frames (640 samples) of 4ch S32_LE with loud music level
            # that would clip under >>8 (30000 << 10) but stays clean under >>12.
            n = 4 * FRAME
            ch = np.zeros((n, 4), dtype="<i4")
            t = np.arange(n, dtype=np.float64) / RATE
            ch[:, 0] = (np.sin(2 * np.pi * 440 * t) * (24000 << 10)).astype("<i4")
            ch[:, 3] = (np.sin(2 * np.pi * 440 * t) * (20000 << 16)).astype("<i4")

            out = proc.process(ch.tobytes())
            self.assertEqual(len(out), n * 2)
            self.assertEqual(proc.clipped_mic_samples, 0)
            self.assertEqual(proc.frames_processed, 4)
        finally:
            proc.close()


if __name__ == "__main__":
    unittest.main()
