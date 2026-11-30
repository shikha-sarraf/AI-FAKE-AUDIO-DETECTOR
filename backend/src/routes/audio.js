'use strict';

const express = require('express');
const multer  = require('multer');
const fetch   = require('node-fetch');
const FormData = require('form-data');
const { v4: uuidv4 } = require('uuid');
const ws = require('../websocket');

const router = express.Router();

// Store uploads in memory so we can stream them directly to FastAPI.
// For large files, swap storage to multer.diskStorage().
const upload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: 50 * 1024 * 1024 }, // 50 MB hard cap
  fileFilter: (_req, file, cb) => {
    // Accept wav / mp3 / ogg / flac / webm
    if (file.mimetype.startsWith('audio/') || file.originalname.match(/\.(wav|mp3|ogg|flac|webm)$/i)) {
      cb(null, true);
    } else {
      cb(new Error('Only audio files are accepted'), false);
    }
  },
});

const AI_ENGINE_URL = process.env.AI_ENGINE_URL || 'http://localhost:8000';

/**
 * POST /api/audio
 *
 * Accepts:  multipart/form-data  { audio: <file> }
 * Returns:  { status, audio_id, result }   once AI engine responds
 *
 * Per API_CONTRACT.md the immediate 200 carries { status: 'processing', audio_id }.
 * Because our flow is synchronous (we wait for the AI response before replying),
 * we return the full result in the same response so callers don't need polling.
 * The WebSocket broadcast still fires once analysis is done.
 */
router.post('/', upload.single('audio'), async (req, res) => {
  if (!req.file) {
    return res.status(400).json({ error: 'No audio file provided. Send a file in the "audio" field.' });
  }

  const audio_id = uuidv4();
  const filename  = req.file.originalname || 'upload.wav';

  console.log(`[/api/audio] Received "${filename}" (${req.file.size} bytes) — audio_id=${audio_id}`);

  // ── Forward to FastAPI /analyze ──────────────────────────────────────────
  let aiResult;
  try {
    const form = new FormData();
    form.append('file', req.file.buffer, {
      filename,
      contentType: req.file.mimetype || 'audio/wav',
    });

    const aiResponse = await fetch(`${AI_ENGINE_URL}/analyze`, {
      method: 'POST',
      body: form,
      headers: form.getHeaders(),
    });

    if (!aiResponse.ok) {
      const text = await aiResponse.text();
      console.error(`[AI engine] Non-2xx response (${aiResponse.status}):`, text);
      return res.status(502).json({
        error: 'AI engine returned an error',
        details: text,
        audio_id,
      });
    }

    aiResult = await aiResponse.json();
  } catch (err) {
    console.error('[AI engine] Request failed:', err.message);
    return res.status(503).json({
      error: 'Could not reach the AI engine. Is it running?',
      hint: `Expected at ${AI_ENGINE_URL}`,
      audio_id,
    });
  }

  // ── Build response ───────────────────────────────────────────────────────
  const timestamp = new Date().toISOString();
  const payload = {
    audio_id,
    filename,
    verdict:    aiResult.verdict    ?? aiResult.label,
    confidence: aiResult.confidence ?? null,
    message:    aiResult.message    ?? null,
    model:      aiResult.model      ?? null,
    timestamp,
  };

  // ── Broadcast to WebSocket clients (API_CONTRACT §3) ────────────────────
  ws.broadcast('audio_analyzed', payload);
  console.log(`[/api/audio] Done — verdict=${payload.verdict}  confidence=${payload.confidence}`);

  // ── HTTP response ────────────────────────────────────────────────────────
  return res.status(200).json({
    status: 'done',
    audio_id,
    result: payload,
  });
});

module.exports = router;
