1. Audio Upload (Hardware/Frontend to Node.js Backend)
Endpoint: POST /api/audio

Format: multipart/form-data

Payload: A file field named audio containing a .wav file.

Expected Response: 200 OK with {"status": "processing", "audio_id": "12345"}

2. Deepfake Analysis (Node.js Backend to Python FastAPI AI Engine)
Endpoint: POST /analyze

Format: Send the raw file or a file path to the Python server.

Expected Response from Python:

JSON
{
  "score": 0.95,
  "label": "fake"
}

### 3. Real-Time Dashboard Update (Node.js Backend to Frontend)
* **Protocol:** WebSocket (`ws://localhost:5000`)
* **Event Name:** `audio_analyzed`
* **Data Transmitted:**
  ```json
  {
    "audio_id": "12345",
    "score": 0.95,
    "label": "fake",
    "timestamp": "2026-06-06T22:19:00Z"
  }
