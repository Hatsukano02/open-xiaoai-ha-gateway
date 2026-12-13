use reqwest::Client;
use serde_json::{json, Value};
use std::sync::OnceLock;
use std::time::Duration;
use tokio::io::AsyncBufReadExt;
use tokio::sync::mpsc;
use tokio::sync::oneshot;
use tokio_stream::StreamExt;

const DEFAULT_URL: &str = "https://openspeech.bytedance.com/api/v3/tts/unidirectional";
const TTS3_URL_PREFIX: &str = "https://voice.cn-beijing.volces.com/api/v3/text-to-speech";
const REQUEST_TIMEOUT: Duration = Duration::from_secs(60);

/// Process-wide HTTP/2 + TCP keep-alive client pool so consecutive Doubao TTS
/// requests skip repeated DNS + TCP + TLS handshakes (~70-150ms saved per call).
fn shared_http_client() -> Result<&'static Client, String> {
    static CLIENT: OnceLock<Result<Client, String>> = OnceLock::new();
    CLIENT
        .get_or_init(|| {
            Client::builder()
                .timeout(REQUEST_TIMEOUT)
                .pool_idle_timeout(Duration::from_secs(90))
                .pool_max_idle_per_host(4)
                .tcp_keepalive(Duration::from_secs(30))
                .build()
                .map_err(|e| format!("Client build error: {}", e))
        })
        .as_ref()
        .map_err(|e| e.clone())
}

/// Doubao TTS client (supports TTS 3.0, TTS 2.0, and TTS 1.0)
pub struct DoubaoStreamClient {
    api_key: String,
    resource_id: String,
    speaker: String,
    api_url: String,
    is_v3: bool,
}

impl DoubaoStreamClient {
    fn detect_is_v3(resource_id: &str, speaker: &str) -> bool {
        resource_id == "seed-tts-3.0"
            || resource_id == "doubao-seed-tts-3.0"
            || speaker.contains("_v3_")
    }

    pub fn new(api_key: String, resource_id: String, speaker: String) -> Self {
        let is_v3 = Self::detect_is_v3(&resource_id, &speaker);
        let api_url = if is_v3 {
            format!("{}/{}/streaming", TTS3_URL_PREFIX, speaker)
        } else {
            DEFAULT_URL.to_string()
        };
        Self {
            api_key,
            resource_id,
            speaker,
            api_url,
            is_v3,
        }
    }

    /// Build the authentication header (new-console API key auth).
    fn auth_headers(&self) -> Vec<(&'static str, String)> {
        vec![("X-Api-Key", self.api_key.clone())]
    }

    fn build_payload(
        &self,
        text: &str,
        format: &str,
        sample_rate: u32,
        speed: f32,
        context_texts: Option<Vec<String>>,
        emotion: Option<String>,
    ) -> Value {
        if self.is_v3 {
            let mut output_format = json!({
                "format": format,
                "sample_rate": sample_rate,
            });
            if format != "pcm" {
                output_format["bit_rate"] = json!(64000);
            }

            let mut voice_settings = json!({
                "speed": speed,
                "volume": 1.0,
                "pitch": 0,
                "fidelity_boost": false,
            });

            let mut instructions: Vec<String> = context_texts
                .unwrap_or_default()
                .into_iter()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            if let Some(ref emo) = emotion {
                let trimmed = emo.trim();
                if !trimmed.is_empty() {
                    instructions.push(trimmed.to_string());
                }
            }
            if !instructions.is_empty() {
                voice_settings["instructions"] = json!(instructions);
            }

            return json!({
                "text": text,
                "model_id": "doubao-seed-tts-3.0",
                "output_format": output_format,
                "voice_settings": voice_settings,
                "enable_inline_tag": true,
                "text_normalization": true,
            });
        }

        let additions = json!({
            "explicit_language": "zh",
            "disable_markdown_filter": true,
        });

        let mut audio_params = json!({
            "format": format,
            "sample_rate": sample_rate,
            "enable_timestamp": false,
            "speed": speed,
        });

        if let Some(ref emo) = emotion {
            audio_params["emotion"] = json!(emo);
        }

        let mut req_params = json!({
            "text": text,
            "speaker": self.speaker,
            "audio_params": audio_params,
            "additions": additions.to_string(),
        });

        if self.resource_id == "seed-tts-2.0" {
            if let Some(ref ctx) = context_texts {
                if !ctx.is_empty() {
                    req_params["context_texts"] = json!(ctx);
                }
            }
        }

        if self.resource_id == "seed-tts-1.0" {
            req_params["model"] = json!("seed-tts-1.1");
        }

        json!({
            "user": { "uid": "open-xiaoai-bridge" },
            "req_params": req_params,
        })
    }

    /// Parse one JSON line from the API response (supports both TTS 3.0 and TTS 1.0/2.0).
    /// Returns Some(audio_bytes) for data, None for final marker.
    fn parse_line(&self, line: &str) -> Result<Option<Vec<u8>>, String> {
        let data: Value =
            serde_json::from_str(line).map_err(|e| format!("JSON parse error: {}", e))?;

        if self.is_v3 || data.get("event").is_some() {
            let event = data.get("event").and_then(|v| v.as_str()).unwrap_or("");
            match event {
                "audio" => {
                    if let Some(b64_data) = data
                        .get("audio")
                        .or_else(|| data.get("data"))
                        .and_then(|v| v.as_str())
                    {
                        if !b64_data.is_empty() {
                            let audio_bytes = base64::Engine::decode(
                                &base64::engine::general_purpose::STANDARD,
                                b64_data,
                            )
                            .map_err(|e| format!("Base64 decode error: {}", e))?;
                            return Ok(Some(audio_bytes));
                        }
                    }
                    return Ok(Some(Vec::new()));
                }
                "final" => return Ok(None),
                "ready" | "alignment" => return Ok(Some(Vec::new())),
                "error" => {
                    let msg = data
                        .get("error")
                        .and_then(|e| e.get("message"))
                        .and_then(|v| v.as_str())
                        .or_else(|| data.get("message").and_then(|v| v.as_str()))
                        .unwrap_or("unknown tts3 error");
                    return Err(format!("TTS 3.0 error: {}", msg));
                }
                _ => {
                    if data.get("is_final").and_then(|v| v.as_bool()) == Some(true) {
                        return Ok(None);
                    }
                    return Ok(Some(Vec::new()));
                }
            }
        }

        let code = data.get("code").and_then(|v| v.as_i64()).unwrap_or(0);

        if code == 0 {
            if let Some(b64_data) = data.get("data").and_then(|v| v.as_str()) {
                if !b64_data.is_empty() {
                    let audio_bytes = base64::Engine::decode(
                        &base64::engine::general_purpose::STANDARD,
                        b64_data,
                    )
                    .map_err(|e| format!("Base64 decode error: {}", e))?;
                    return Ok(Some(audio_bytes));
                }
            }
            Ok(Some(Vec::new()))
        } else if code == 20000000 {
            Ok(None)
        } else {
            let msg = data
                .get("message")
                .and_then(|v| v.as_str())
                .unwrap_or("unknown");
            Err(format!("API error code {}: {}", code, msg))
        }
    }

    /// Stream audio chunks via channel (for streaming playback).
    pub async fn stream_audio(
        &self,
        text: &str,
        format: &str,
        sample_rate: u32,
        speed: f32,
        context_texts: Option<Vec<String>>,
        emotion: Option<String>,
        tx: mpsc::Sender<Vec<u8>>,
    ) -> Result<(), String> {
        self.stream_audio_with_ready(
            text,
            format,
            sample_rate,
            speed,
            context_texts,
            emotion,
            tx,
            None,
        )
        .await
    }

    /// Stream audio chunks via channel and notify when the request is accepted.
    pub async fn stream_audio_with_ready(
        &self,
        text: &str,
        format: &str,
        sample_rate: u32,
        speed: f32,
        context_texts: Option<Vec<String>>,
        emotion: Option<String>,
        tx: mpsc::Sender<Vec<u8>>,
        ready_tx: Option<oneshot::Sender<Result<(), String>>>,
    ) -> Result<(), String> {
        crate::pylog!(
            "[TTS] Sending stream request to Doubao: format={}, resource_id={}, speaker={}, text_len={}",
            format,
            self.resource_id,
            self.speaker,
            text.chars().count()
        );

        let client = shared_http_client()?;

        let payload = self.build_payload(text, format, sample_rate, speed, context_texts, emotion);

        let mut request = client.post(&self.api_url);
        for (name, value) in self.auth_headers() {
            request = request.header(name, value);
        }
        if !self.is_v3 {
            request = request.header("X-Api-Resource-Id", &self.resource_id);
        }
        let response = request
            .header("Content-Type", "application/json")
            .header("Connection", "keep-alive")
            .json(&payload)
            .send()
            .await
            .map_err(|e| format!("HTTP request failed: {}", e))?;

        if !response.status().is_success() {
            let status = response.status();
            let body = response.text().await.unwrap_or_default();
            if let Some(ready_tx) = ready_tx {
                let _ = ready_tx.send(Err(format!("API returned status {}: {}", status, body)));
            }
            return Err(format!("API returned status {}: {}", status, body));
        }

        let byte_stream = response.bytes_stream();
        let stream_reader = tokio_util::io::StreamReader::new(
            byte_stream.map(|r| r.map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))),
        );
        let mut lines = tokio::io::BufReader::new(stream_reader).lines();
        let mut ready_tx = ready_tx;

        while let Some(line) = lines
            .next_line()
            .await
            .map_err(|e| format!("Read line error: {}", e))?
        {
            if line.is_empty() {
                continue;
            }
            let parsed_line = match self.parse_line(&line) {
                Ok(parsed_line) => parsed_line,
                Err(err) => {
                    if let Some(tx_ready) = ready_tx.take() {
                        let _ = tx_ready.send(Err(err.clone()));
                    }
                    return Err(err);
                }
            };

            match parsed_line {
                Some(bytes) if !bytes.is_empty() => {
                    if let Some(tx_ready) = ready_tx.take() {
                        let _ = tx_ready.send(Ok(()));
                    }
                    if tx.send(bytes).await.is_err() {
                        return Ok(());
                    }
                }
                Some(_) => {
                    if let Some(tx_ready) = ready_tx.take() {
                        let _ = tx_ready.send(Ok(()));
                    }
                    continue;
                }
                None => {
                    if let Some(tx_ready) = ready_tx.take() {
                        let _ = tx_ready.send(Ok(()));
                    }
                    break;
                }
            }
        }

        if let Some(tx_ready) = ready_tx.take() {
            let _ = tx_ready.send(Err("TTS synthesis returned empty stream".to_string()));
        }

        Ok(())
    }

    /// Fetch all audio data at once (for non-streaming playback).
    pub async fn fetch_audio(
        &self,
        text: &str,
        format: &str,
        sample_rate: u32,
        speed: f32,
        context_texts: Option<Vec<String>>,
        emotion: Option<String>,
    ) -> Result<Vec<u8>, String> {
        crate::pylog!(
            "[TTS] Sending non-stream request to Doubao: format={}, resource_id={}, speaker={}, text_len={}",
            format,
            self.resource_id,
            self.speaker,
            text.chars().count()
        );

        let client = shared_http_client()?;

        let payload = self.build_payload(text, format, sample_rate, speed, context_texts, emotion);

        let mut request = client.post(&self.api_url);
        for (name, value) in self.auth_headers() {
            request = request.header(name, value);
        }
        if !self.is_v3 {
            request = request.header("X-Api-Resource-Id", &self.resource_id);
        }
        let response = request
            .header("Content-Type", "application/json")
            .header("Connection", "keep-alive")
            .json(&payload)
            .send()
            .await
            .map_err(|e| format!("HTTP request failed: {}", e))?;

        if !response.status().is_success() {
            let status = response.status();
            let body = response.text().await.unwrap_or_default();
            return Err(format!("API returned status {}: {}", status, body));
        }

        let byte_stream = response.bytes_stream();
        let stream_reader = tokio_util::io::StreamReader::new(
            byte_stream.map(|r| r.map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))),
        );
        let mut lines = tokio::io::BufReader::new(stream_reader).lines();
        let mut all_data = Vec::new();

        while let Some(line) = lines
            .next_line()
            .await
            .map_err(|e| format!("Read line error: {}", e))?
        {
            if line.is_empty() {
                continue;
            }
            match self.parse_line(&line)? {
                Some(bytes) if !bytes.is_empty() => {
                    all_data.extend_from_slice(&bytes);
                }
                Some(_) => continue,
                None => break,
            }
        }

        if all_data.is_empty() {
            return Err("TTS synthesis returned empty audio".to_string());
        }

        Ok(all_data)
    }
}
