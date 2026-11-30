'use strict';

require('dotenv').config();

const http    = require('http');
const express = require('express');
const cors    = require('cors');
const ws      = require('./websocket');
const audioRouter = require('./routes/audio');

const PORT = parseInt(process.env.PORT || '5000', 10);
const AI_ENGINE_URL = process.env.AI_ENGINE_URL || 'http://localhost:8000';

const app = express();

// ── Middleware ─────────────────────────────────────────────────────────────
// Allow all origins so the static frontend page can reach the backend.
// Tighten this to a specific origin in production.
app.use(cors());
app.use(express.json());

// Basic request logger
app.use((req, _res, next) => {
  console.log(`[${new Date().toISOString()}] ${req.method} ${req.url}`);
  next();
});

// ── Routes ─────────────────────────────────────────────────────────────────

// Health check
app.get('/health', (_req, res) => {
  res.json({
    status: 'ok',
    service: 'ai-fake-audio-detector-backend',
    aiEngine: AI_ENGINE_URL,
    timestamp: new Date().toISOString(),
  });
});

// Audio upload + AI forwarding  (API_CONTRACT §1 & §2)
app.use('/api/audio', audioRouter);

// 404 fallback
app.use((_req, res) => {
  res.status(404).json({ error: 'Route not found' });
});

// Global error handler
app.use((err, _req, res, _next) => {
  console.error('[error]', err.message);
  res.status(err.status || 500).json({ error: err.message });
});

// ── Start ──────────────────────────────────────────────────────────────────
const server = http.createServer(app);

// Attach WebSocket server to same HTTP port  (API_CONTRACT §3)
ws.init(server);

server.listen(PORT, () => {
  console.log(`\n🎙️  AI Fake Audio Detector — Backend`);
  console.log(`   HTTP  → http://localhost:${PORT}`);
  console.log(`   WS    → ws://localhost:${PORT}`);
  console.log(`   AI    → ${AI_ENGINE_URL}\n`);
});
