use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use sonora::config::{EchoCanceller, HighPassFilter, NoiseSuppression, NoiseSuppressionLevel};
use sonora::{AudioProcessing, Config, StreamConfig};

/// Pure-Rust Google WebRTC AEC3 (+ HPF + optional NS) exposed to Python via PyO3.
///
/// Designed for OH2P 16 kHz 10 ms frames (160 samples per frame) with hardware
/// playback reference (`ch3 >> 16`). Eliminates both linear room reflections and
/// nonlinear speaker distortion so real-time voice barge-in works cleanly.
#[pyclass]
pub struct WebRtcAec3 {
    apm: AudioProcessing,
    sample_rate: u32,
    frame_samples: usize,
    stream_delay_ms: i32,
    enable_ns: bool,
    enable_hpf: bool,
    ns_level: NoiseSuppressionLevel,
    render_scratch: Vec<i16>,
    capture_scratch: Vec<i16>,
}

fn parse_ns_level(level: &str) -> NoiseSuppressionLevel {
    match level.trim().to_ascii_lowercase().as_str() {
        "low" => NoiseSuppressionLevel::Low,
        "high" => NoiseSuppressionLevel::High,
        "very_high" | "veryhigh" => NoiseSuppressionLevel::VeryHigh,
        _ => NoiseSuppressionLevel::Moderate,
    }
}

fn build_apm(
    sample_rate: u32,
    enable_ns: bool,
    enable_hpf: bool,
    ns_level: NoiseSuppressionLevel,
    stream_delay_ms: i32,
) -> AudioProcessing {
    let config = Config {
        echo_canceller: Some(EchoCanceller::default()),
        high_pass_filter: if enable_hpf {
            Some(HighPassFilter::default())
        } else {
            None
        },
        noise_suppression: if enable_ns {
            Some(NoiseSuppression {
                level: ns_level,
                ..Default::default()
            })
        } else {
            None
        },
        ..Default::default()
    };

    let mut apm = AudioProcessing::builder()
        .config(config)
        .capture_config(StreamConfig::new(sample_rate, 1))
        .render_config(StreamConfig::new(sample_rate, 1))
        .build();
    let _ = apm.set_stream_delay_ms(stream_delay_ms);
    apm
}

#[pymethods]
impl WebRtcAec3 {
    #[new]
    #[pyo3(signature = (sample_rate=16000, enable_ns=true, enable_hpf=true, ns_level="moderate", stream_delay_ms=1))]
    fn new(
        sample_rate: u32,
        enable_ns: bool,
        enable_hpf: bool,
        ns_level: &str,
        stream_delay_ms: i32,
    ) -> PyResult<Self> {
        if sample_rate == 0 || sample_rate % 100 != 0 {
            return Err(PyValueError::new_err(format!(
                "sample_rate must be a positive multiple of 100, got {sample_rate}"
            )));
        }
        let frame_samples = (sample_rate / 100) as usize;
        let parsed_ns = parse_ns_level(ns_level);
        let apm = build_apm(sample_rate, enable_ns, enable_hpf, parsed_ns, stream_delay_ms);
        Ok(Self {
            apm,
            sample_rate,
            frame_samples,
            stream_delay_ms,
            enable_ns,
            enable_hpf,
            ns_level: parsed_ns,
            render_scratch: vec![0i16; frame_samples],
            capture_scratch: vec![0i16; frame_samples],
        })
    }

    /// Process one or more contiguous 10ms mono S16_LE frames (`mic_pcm`, `ref_pcm`).
    fn process_block<'py>(
        &mut self,
        py: Python<'py>,
        mic_pcm: &[u8],
        ref_pcm: &[u8],
    ) -> PyResult<Bound<'py, PyBytes>> {
        if mic_pcm.len() != ref_pcm.len() {
            return Err(PyValueError::new_err(format!(
                "mic_pcm ({}) and ref_pcm ({}) length mismatch",
                mic_pcm.len(),
                ref_pcm.len()
            )));
        }
        let frame_bytes = self.frame_samples * 2;
        if mic_pcm.len() % frame_bytes != 0 {
            return Err(PyValueError::new_err(format!(
                "PCM length {} must be a multiple of 10ms frame bytes ({})",
                mic_pcm.len(),
                frame_bytes
            )));
        }

        let num_frames = mic_pcm.len() / frame_bytes;
        let mut out_bytes = vec![0u8; mic_pcm.len()];
        let mut mic_frame = vec![0i16; self.frame_samples];
        let mut ref_frame = vec![0i16; self.frame_samples];

        for f in 0..num_frames {
            let start = f * frame_bytes;
            let end = start + frame_bytes;
            for (idx, chunk) in mic_pcm[start..end].chunks_exact(2).enumerate() {
                mic_frame[idx] = i16::from_le_bytes([chunk[0], chunk[1]]);
            }
            for (idx, chunk) in ref_pcm[start..end].chunks_exact(2).enumerate() {
                ref_frame[idx] = i16::from_le_bytes([chunk[0], chunk[1]]);
            }

            let _ = self
                .apm
                .process_render_i16(&ref_frame, &mut self.render_scratch);
            let _ = self.apm.set_stream_delay_ms(self.stream_delay_ms);
            let _ = self
                .apm
                .process_capture_i16(&mic_frame, &mut self.capture_scratch);

            for (idx, &sample) in self.capture_scratch.iter().enumerate() {
                let le = sample.to_le_bytes();
                let pos = start + idx * 2;
                out_bytes[pos] = le[0];
                out_bytes[pos + 1] = le[1];
            }
        }

        Ok(PyBytes::new(py, &out_bytes))
    }

    fn reset(&mut self) {
        self.apm = build_apm(
            self.sample_rate,
            self.enable_ns,
            self.enable_hpf,
            self.ns_level,
            self.stream_delay_ms,
        );
    }
}

pub fn init_module(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<WebRtcAec3>()?;
    Ok(())
}
