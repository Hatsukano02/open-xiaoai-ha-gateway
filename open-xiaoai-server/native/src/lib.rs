use open_xiaoai::services::audio::config::AudioConfig;
use open_xiaoai::services::connect::message::MessageManager;
use open_xiaoai::services::connect::rpc::RPC;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use serde_json::json;
use server::AppServer;
use std::env;
use std::sync::atomic::{AtomicBool, Ordering};

pub mod aec3;
pub mod macros;
pub mod python;
pub mod server;
pub mod tts;

/// Tracks whether the remote aplay process is known to be freshly started.
/// Set to false by stop_playing; checked before sending audio data.
static PLAYER_READY: AtomicBool = AtomicBool::new(false);

/// Resolve the recording AudioConfig from `AUDIO_INPUT_AEC_MODE`.
///
/// Supported modes:
/// - `oh2p_2ch`: OH2P 4ch S32_LE capture -> unclipped 2ch S16_LE `[ch0>>12, ch3>>16]`
///   at 16kHz (period=160, buffer=1600 -> exact 10ms SpeexDSP frame alignment)
/// - `oh2p_raw_4ch`: raw OH2P `Capture` 4ch S32_LE passthrough for offline DSP debugging
/// - `mono` (default): upstream-compatible 1ch S16_LE 16kHz recording
pub fn recording_config() -> AudioConfig {
    let mode = env::var("AUDIO_INPUT_AEC_MODE")
        .unwrap_or_else(|_| "mono".to_string())
        .trim()
        .to_ascii_lowercase();

    match mode.as_str() {
        "oh2p_2ch" | "2ch" | "aec_2ch" => AudioConfig {
            pcm: "oh2p_aec_2ch".into(),
            channels: 2,
            bits_per_sample: 16,
            sample_rate: 16000,
            period_size: 160,
            buffer_size: 1600,
        },
        "oh2p_raw_4ch" | "raw_4ch" | "4ch" => AudioConfig {
            pcm: "Capture".into(),
            channels: 4,
            bits_per_sample: 32,
            sample_rate: 16000,
            period_size: 160,
            buffer_size: 1600,
        },
        _ => AudioConfig {
            pcm: "noop".into(),
            channels: 1,
            bits_per_sample: 16,
            sample_rate: 16000,
            period_size: 1440 / 4,
            buffer_size: 1440,
        },
    }
}

/// Default playback AudioConfig (24kHz, 200ms buffer).
fn playback_config() -> AudioConfig {
    AudioConfig {
        pcm: "noop".into(),
        channels: 1,
        bits_per_sample: 16,
        sample_rate: 24000,
        period_size: 1200,
        buffer_size: 4800,
    }
}

/// Ensure the remote aplay is freshly started. Skips the RPC if already ready.
pub async fn ensure_player_ready() {
    if PLAYER_READY.swap(true, Ordering::SeqCst) {
        return; // already ready
    }
    let _ = RPC::instance()
        .call_remote("start_play", Some(json!(playback_config())), None)
        .await;
}

#[pyfunction]
fn on_output_data(py: Python, data: Py<PyBytes>) -> PyResult<Bound<PyAny>> {
    let bytes = data.as_bytes(py).to_vec();
    pyo3_async_runtimes::tokio::future_into_py(py, async move {
        ensure_player_ready().await;
        let _ = MessageManager::instance()
            .send_stream("play", bytes, None)
            .await;
        Ok(())
    })
}

#[pyfunction]
fn start_server(py: Python) -> PyResult<Bound<PyAny>> {
    pyo3_async_runtimes::tokio::future_into_py(py, async {
        AppServer::run().await;
        Ok(())
    })
}

#[pyfunction]
fn run_shell(py: Python, script: String, timeout_millis: f64) -> PyResult<Bound<PyAny>> {
    pyo3_async_runtimes::tokio::future_into_py(py, async move {
        let res = RPC::instance()
            .call_remote(
                "run_shell",
                Some(json!(script)),
                Some(timeout_millis as u64),
            )
            .await;
        let result = match res {
            Err(e) => format!("run_shell error: {}", e),
            Ok(res) => serde_json::to_string(&res.data.unwrap_or_else(|| json!({}))).unwrap(),
        };
        Ok(result)
    })
}

/// Invoke a structured RPC command on the connected client (e.g. `airplay_duck`,
/// `airplay_restore`, `get_capabilities`, `xiaoai_exit`) without shell execution.
#[pyfunction]
#[pyo3(signature = (command, payload_json=None, timeout_millis=5000.0))]
fn call_remote(
    py: Python,
    command: String,
    payload_json: Option<String>,
    timeout_millis: f64,
) -> PyResult<Bound<PyAny>> {
    let payload_value = match payload_json {
        Some(raw) if !raw.trim().is_empty() => Some(serde_json::from_str::<serde_json::Value>(&raw).map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!("invalid payload_json: {e}"))
        })?),
        _ => None,
    };

    pyo3_async_runtimes::tokio::future_into_py(py, async move {
        let res = RPC::instance()
            .call_remote(&command, payload_value, Some(timeout_millis.max(100.0) as u64))
            .await
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("call_remote({command}) failed: {e}")))?;
        let data = res.data.unwrap_or_else(|| json!({"ok": true}));
        let serialized = serde_json::to_string(&data).unwrap_or_else(|_| "{}".to_string());
        Ok(serialized)
    })
}

/// Stop the remote aplay process (interrupts PCM audio playback immediately).
#[pyfunction]
fn stop_playing(py: Python) -> PyResult<Bound<PyAny>> {
    PLAYER_READY.store(false, Ordering::SeqCst);
    pyo3_async_runtimes::tokio::future_into_py(py, async {
        let _ = RPC::instance()
            .call_remote("stop_play", None, None)
            .await;
        Ok(())
    })
}

/// Restart the remote aplay process for audio playback.
#[pyfunction]
fn start_playing(py: Python) -> PyResult<Bound<PyAny>> {
    PLAYER_READY.store(false, Ordering::SeqCst);
    pyo3_async_runtimes::tokio::future_into_py(py, async {
        ensure_player_ready().await;
        Ok(())
    })
}

/// Stop the remote arecord process (mutes the microphone).
#[pyfunction]
fn stop_recording(py: Python) -> PyResult<Bound<PyAny>> {
    pyo3_async_runtimes::tokio::future_into_py(py, async {
        let _ = RPC::instance()
            .call_remote("stop_recording", None, None)
            .await;
        Ok(())
    })
}

/// Restart the remote arecord process (unmutes the microphone) using the active AEC mode.
#[pyfunction]
fn start_recording(py: Python) -> PyResult<Bound<PyAny>> {
    pyo3_async_runtimes::tokio::future_into_py(py, async {
        let _ = RPC::instance()
            .call_remote("start_recording", Some(json!(recording_config())), None)
            .await;
        Ok(())
    })
}

#[pymodule]
fn open_xiaoai_server(_py: Python, m: Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(start_server, &m)?)?;
    m.add_function(wrap_pyfunction!(on_output_data, &m)?)?;
    m.add_function(wrap_pyfunction!(run_shell, &m)?)?;
    m.add_function(wrap_pyfunction!(call_remote, &m)?)?;
    m.add_function(wrap_pyfunction!(stop_playing, &m)?)?;
    m.add_function(wrap_pyfunction!(start_playing, &m)?)?;
    m.add_function(wrap_pyfunction!(stop_recording, &m)?)?;
    m.add_function(wrap_pyfunction!(start_recording, &m)?)?;
    crate::aec3::init_module(&m)?;
    crate::python::init_module(&m)?;
    crate::tts::init_module(&m)?;
    Ok(())
}
