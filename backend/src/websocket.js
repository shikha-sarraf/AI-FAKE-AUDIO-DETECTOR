'use strict';

const { WebSocketServer } = require('ws');

// Tracks all active WebSocket clients
const clients = new Set();

/**
 * Attach a WebSocketServer to an existing HTTP server.
 * @param {http.Server} httpServer
 * @returns {WebSocketServer}
 */
function init(httpServer) {
  const wss = new WebSocketServer({ server: httpServer });

  wss.on('connection', (ws) => {
    clients.add(ws);
    console.log(`[WS] Client connected  (total: ${clients.size})`);

    ws.on('close', () => {
      clients.delete(ws);
      console.log(`[WS] Client disconnected (total: ${clients.size})`);
    });

    ws.on('error', (err) => {
      console.error('[WS] Client error:', err.message);
      clients.delete(ws);
    });
  });

  return wss;
}

/**
 * Broadcast a JSON payload to every connected WebSocket client.
 * @param {string} event   - event name (e.g. 'audio_analyzed')
 * @param {object} payload - data to send
 */
function broadcast(event, payload) {
  const message = JSON.stringify({ event, ...payload });
  for (const ws of clients) {
    if (ws.readyState === ws.OPEN) {
      ws.send(message);
    }
  }
}

module.exports = { init, broadcast };
