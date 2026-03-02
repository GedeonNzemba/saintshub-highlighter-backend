import express from 'express';
import { asyncHandler } from '../middleware/error.js';
import storageService from '../../services/storage.service.js';
import path from 'path';
import config from '../../config/index.js';

const router = express.Router();

/**
 * GET /api/audio/:sermonId
 * Stream audio file
 */
router.get(
  '/:sermonId',
  asyncHandler(async (req, res) => {
    const { sermonId } = req.params;
    const sermon = await storageService.getSermon(sermonId);

    if (!sermon || !sermon.audio_path) {
      return res.status(404).json({
        success: false,
        error: 'Audio file not found',
      });
    }

    const audioPath = sermon.audio_path;
    const stat = await import('fs/promises').then(fs => fs.stat(audioPath));
    const fileSize = stat.size;
    const range = req.headers.range;

    if (range) {
      // Handle range request for streaming
      const parts = range.replace(/bytes=/, '').split('-');
      const start = parseInt(parts[0], 10);
      const end = parts[1] ? parseInt(parts[1], 10) : fileSize - 1;
      const chunksize = end - start + 1;

      const { createReadStream } = await import('fs');
      const file = createReadStream(audioPath, { start, end });

      const head = {
        'Content-Range': `bytes ${start}-${end}/${fileSize}`,
        'Accept-Ranges': 'bytes',
        'Content-Length': chunksize,
        'Content-Type': 'audio/wav',
      };

      res.writeHead(206, head);
      file.pipe(res);
    } else {
      // Send full file
      const head = {
        'Content-Length': fileSize,
        'Content-Type': 'audio/wav',
      };

      res.writeHead(200, head);
      const { createReadStream } = await import('fs');
      createReadStream(audioPath).pipe(res);
    }
  })
);

export default router;
