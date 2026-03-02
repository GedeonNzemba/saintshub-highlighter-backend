import express from 'express';
import cors from 'cors';
import morgan from 'morgan';
import helmet from 'helmet';
import compression from 'compression';
import fs from 'fs/promises';
import path from 'path';
import { fileURLToPath } from 'url';
import { errorHandler, notFoundHandler } from './api/middleware/error.js';
import syncRoutes from './api/routes/sync.routes.js';
import audioRoutes from './api/routes/audio.routes.js';
import sermonRoutes from './api/routes/sermon.routes.js';
import config from './config/index.js';

// Ensure all required data directories exist (important for Railway deployments
// where the filesystem is fresh on each deploy)
const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

async function ensureDataDirectories() {
  const dirs = [
    path.join(__dirname, '../data/uploads'),
    path.join(__dirname, '../data/audio'),
    path.join(__dirname, '../data/text'),
    path.join(__dirname, '../data/syncs'),
  ];
  for (const dir of dirs) {
    await fs.mkdir(dir, { recursive: true });
  }
  console.log('Data directories ready.');
}

await ensureDataDirectories();

const app = express();

// Middleware
app.use(helmet());
app.use(cors());
app.use(compression());
app.use(morgan('dev'));
app.use(express.json({ limit: '100mb' }));
app.use(express.urlencoded({ extended: true, limit: '100mb' }));

// Health check
app.get('/health', (req, res) => {
  res.json({
    success: true,
    message: 'Audio-Text Synchronization Server',
    version: '1.0.0',
    timestamp: new Date().toISOString(),
  });
});

// API Routes
app.use('/api/sync', syncRoutes);
app.use('/api/audio', audioRoutes);
app.use('/api/sermon', sermonRoutes);

// Error handlers
app.use(notFoundHandler);
app.use(errorHandler);

// Start server
const PORT = config.port;

app.listen(PORT, () => {
  console.log('='.repeat(60));
  console.log('🎵 Audio-Text Synchronization Server');
  console.log('='.repeat(60));
  console.log(`Server running on port ${PORT}`);
  console.log(`Environment: ${config.nodeEnv}`);
  console.log(`Whisper model: ${config.whisper.model}`);
  console.log(`Health check: http://localhost:${PORT}/health`);
  console.log('='.repeat(60));
});

// Graceful shutdown
process.on('SIGTERM', () => {
  console.log('SIGTERM received, shutting down gracefully...');
  process.exit(0);
});

process.on('SIGINT', () => {
  console.log('SIGINT received, shutting down gracefully...');
  process.exit(0);
});

export default app;
