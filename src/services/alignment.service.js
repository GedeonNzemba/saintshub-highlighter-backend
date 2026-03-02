import { normalizeText, tokenize, splitIntoParagraphs } from '../utils/text.utils.js';
import {
  findMatchingSequence,
  calculateMatchQuality,
  calculateSimilarity,
} from '../utils/matching.utils.js';
import config from '../config/index.js';

/**
 * Text Alignment Service
 * Aligns transcribed audio with source text to generate paragraph timestamps
 */
class AlignmentService {
  /**
   * Align text with transcription
   * @param {string} sourceText - Source text to align
   * @param {Array} transcribedWords - Words from Whisper with timestamps
   * @param {object} options - Alignment options
   * @returns {Promise<object>} Alignment result with paragraph timestamps
   */
  async alignText(sourceText, transcribedWords, options = {}) {
    const {
      minConfidence = config.alignment.minConfidence,
      maxWordGap = config.alignment.maxWordGap,
    } = options;

    console.log('Starting text alignment...');
    console.log(`Source text length: ${sourceText.length} characters`);
    console.log(`Transcribed words: ${transcribedWords.length}`);

    // Split source text into paragraphs
    const paragraphs = splitIntoParagraphs(sourceText);
    console.log(`Paragraphs: ${paragraphs.length}`);

    // Normalize transcribed words
    const normalizedTranscription = transcribedWords.map(w => ({
      word: normalizeText(w.word),
      originalWord: w.word,
      start: w.start,
      end: w.end,
      probability: w.probability || 1.0,
    }));

    // Align each paragraph
    const alignedParagraphs = [];
    let lastEndIndex = 0;
    let successfulAlignments = 0;

    for (let i = 0; i < paragraphs.length; i++) {
      const paragraph = paragraphs[i];
      const paragraphWords = tokenize(paragraph.normalized);

      if (paragraphWords.length === 0) {
        console.warn(`Paragraph ${i} is empty, skipping`);
        continue;
      }

      console.log(`Aligning paragraph ${i + 1}/${paragraphs.length} (${paragraphWords.length} words)...`);

      // Try to find this paragraph starting from last known position
      let result = findMatchingSequence(
        paragraphWords,
        normalizedTranscription,
        lastEndIndex,
        minConfidence
      );

      // If not found, search from the beginning (paragraph might appear earlier due to audio editing)
      if (result.confidence < minConfidence && lastEndIndex > 0) {
        const fullSearchResult = findMatchingSequence(
          paragraphWords,
          normalizedTranscription,
          0,
          minConfidence
        );
        if (fullSearchResult.confidence > result.confidence) {
          result = fullSearchResult;
        }
      }

      // If still not found with normal confidence, try with lower threshold
      if (result.confidence < minConfidence) {
        const lowerThreshold = minConfidence * 0.6; // 60% of normal threshold
        const relaxedResult = findMatchingSequence(
          paragraphWords,
          normalizedTranscription,
          0, // Search from beginning
          lowerThreshold
        );
        if (relaxedResult.confidence >= lowerThreshold) {
          result = relaxedResult;
        }
      }

      if (result.matches.length > 0 && result.confidence >= minConfidence * 0.6) {
        const startTime = result.matches[0].start;
        const endTime = result.matches[result.matches.length - 1].end;
        const quality = calculateMatchQuality(result.matches);

        alignedParagraphs.push({
          index: i,
          text: paragraph.text,
          startTime,
          endTime,
          duration: endTime - startTime,
          confidence: result.confidence,
          wordCount: paragraphWords.length,
          matchedWords: result.matches.length,
          quality,
          matches: result.matches,
        });

        // Update position for next search
        lastEndIndex = result.endIndex + 1;
        successfulAlignments++;

        console.log(`✓ Aligned (confidence: ${result.confidence.toFixed(2)}, ${startTime.toFixed(2)}s - ${endTime.toFixed(2)}s)`);
      } else {
        console.warn(`✗ Failed to align paragraph ${i} (confidence: ${result.confidence.toFixed(2)})`);

        // Add placeholder with no timing
        alignedParagraphs.push({
          index: i,
          text: paragraph.text,
          startTime: null,
          endTime: null,
          duration: null,
          confidence: result.confidence,
          wordCount: paragraphWords.length,
          matchedWords: 0,
          quality: { avgSimilarity: 0, coverage: 0, gaps: 0 },
          error: 'Could not find matching sequence',
        });
        
        // Don't update lastEndIndex - next paragraph might still be found
      }
    }

    // Calculate overall statistics
    const stats = this._calculateStats(alignedParagraphs, paragraphs.length);

    console.log(`Alignment complete: ${successfulAlignments}/${paragraphs.length} paragraphs aligned`);
    console.log(`Success rate: ${(stats.successRate * 100).toFixed(1)}%`);

    return {
      paragraphs: alignedParagraphs,
      stats,
      metadata: {
        sourceLength: sourceText.length,
        transcribedWords: transcribedWords.length,
        totalParagraphs: paragraphs.length,
        alignedParagraphs: successfulAlignments,
      },
    };
  }

  /**
   * Attempt to recover from alignment failure
   * @private
   */
  _attemptRecovery(paragraphWords, transcription, startIndex, minConfidence) {
    // Try searching in a wider window
    const searchWindow = Math.min(transcription.length, startIndex + paragraphWords.length * 5);

    for (let i = startIndex; i < searchWindow; i += 10) {
      const result = findMatchingSequence(
        paragraphWords,
        transcription,
        i,
        minConfidence * 0.8 // Lower threshold for recovery
      );

      if (result.matches.length > 0 && result.confidence >= minConfidence * 0.8) {
        const quality = calculateMatchQuality(result.matches);
        return {
          index: null,
          text: '',
          startTime: result.matches[0].start,
          endTime: result.matches[result.matches.length - 1].end,
          duration: result.matches[result.matches.length - 1].end - result.matches[0].start,
          confidence: result.confidence,
          wordCount: paragraphWords.length,
          matchedWords: result.matches.length,
          quality,
          matches: result.matches,
          recovered: true,
          endIndex: result.endIndex,
        };
      }
    }

    return null;
  }

  /**
   * Calculate alignment statistics
   * @private
   */
  _calculateStats(alignedParagraphs, totalParagraphs) {
    const successful = alignedParagraphs.filter(p => p.startTime !== null);
    const failed = alignedParagraphs.filter(p => p.startTime === null);

    const avgConfidence = successful.length > 0
      ? successful.reduce((sum, p) => sum + p.confidence, 0) / successful.length
      : 0;

    const avgQuality = successful.length > 0
      ? successful.reduce((sum, p) => sum + (p.quality?.avgSimilarity || 0), 0) / successful.length
      : 0;

    return {
      totalParagraphs,
      alignedParagraphs: successful.length,
      failedParagraphs: failed.length,
      successRate: successful.length / totalParagraphs,
      avgConfidence,
      avgQuality,
      totalDuration: successful.length > 0
        ? Math.max(...successful.map(p => p.endTime)) - Math.min(...successful.map(p => p.startTime))
        : 0,
    };
  }

  /**
   * Refine alignment by filling gaps
   * @param {Array} alignedParagraphs - Initial alignment result
   * @returns {Array} Refined alignment
   */
  refineAlignment(alignedParagraphs) {
    const refined = [...alignedParagraphs];

    // Fill timing gaps between paragraphs
    for (let i = 0; i < refined.length - 1; i++) {
      const current = refined[i];
      const next = refined[i + 1];

      if (current.endTime && next.startTime) {
        const gap = next.startTime - current.endTime;

        // If gap is small, extend current paragraph to meet next
        if (gap > 0 && gap < 0.5) {
          current.endTime = next.startTime;
          current.duration = current.endTime - current.startTime;
        }
      }
    }

    return refined;
  }

  /**
   * Generate sync data for playback
   * @param {Array} alignedParagraphs - Aligned paragraphs
   * @returns {Array} Sync data optimized for client playback
   */
  generateSyncData(alignedParagraphs) {
    return alignedParagraphs
      .filter(p => p.startTime !== null)
      .map(p => ({
        index: p.index,
        text: p.text,
        start: p.startTime,
        end: p.endTime,
        confidence: p.confidence,
        words: p.matches ? p.matches.map(m => ({
          word: m.sourceWord || m.word || '',
          start: m.start,
          end: m.end,
        })) : [],
      }));
  }
}

export default new AlignmentService();
