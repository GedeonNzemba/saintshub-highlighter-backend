/**
 * Sermon Parsing Utilities
 * 
 * Parses sermon JSON data to extract sentence spans for synchronization
 */

import * as cheerio from 'cheerio';

/**
 * Parse sermon JSON and extract all sentence spans with their text
 * @param {Object} sermonData - The sermon JSON data
 * @returns {Object} Parsed sermon with sections and spans
 */
function parseSermonData(sermonData) {
  const result = {
    title: sermonData.Result?.Title || '',
    dateCode: sermonData.Result?.DateCode || '',
    sections: [],
    spans: [], // All st spans in order for timing alignment
  };

  const sections = sermonData.Result?.Sections || [];

  sections.forEach((section, sectionIndex) => {
    const { Paragraph, Content, IsHit } = section;
    
    // Parse the HTML content
    const $ = cheerio.load(Content, { decodeEntities: false });
    
    // Check if this is the header section
    const isHeader = Paragraph === 'header';
    
    // Extract all st spans (sentences)
    const sectionSpans = [];
    
    $('span.st').each((idx, elem) => {
      const $span = $(elem);
      const spanId = $span.attr('id') || `span-${sectionIndex}-${idx}`;
      const text = $span.text().trim();
      
      // Check if this span starts with a paragraph number
      const $pn = $span.find('span.pn');
      const paragraphNumber = $pn.length > 0 ? $pn.text().trim() : null;
      
      // Get text without paragraph number for matching
      const textForMatching = paragraphNumber 
        ? text.replace(/^\d+\s*/, '').trim()
        : text;
      
      const spanData = {
        id: spanId,
        text: text,
        textForMatching: textForMatching,
        paragraphNumber: paragraphNumber,
        sectionIndex: sectionIndex,
        globalIndex: result.spans.length + sectionSpans.length,
      };
      
      sectionSpans.push(spanData);
    });

    result.sections.push({
      paragraph: Paragraph,
      isHeader: isHeader,
      isHit: IsHit,
      content: Content,
      spans: sectionSpans,
    });

    // Add spans to global list (skip header)
    if (!isHeader) {
      result.spans.push(...sectionSpans);
    }
  });

  return result;
}

/**
 * Match WhisperX segments to sermon spans
 * Uses word-level matching since voice-over text should be very similar
 * to the original sermon text
 * @param {Array} whisperSegments - WhisperX segments with timing and words
 * @param {Array} sermonSpans - Parsed sermon spans
 * @returns {Array} Spans with timing information
 */
function matchSegmentsToSpans(whisperSegments, sermonSpans) {
  console.log('=== MATCHING WHISPER SEGMENTS TO SERMON SPANS ===');
  console.log(`Input: ${whisperSegments?.length || 0} whisper segments, ${sermonSpans?.length || 0} sermon spans`);
  
  // Show segment structure for debugging
  if (whisperSegments && whisperSegments.length > 0) {
    const firstSeg = whisperSegments[0];
    console.log(`First segment structure: text="${(firstSeg.text || '').substring(0, 50)}...", start=${firstSeg.start}, end=${firstSeg.end}, words=${firstSeg.words?.length || 0}`);
  }
  
  // First, extract ALL words with timing from all segments
  const allWords = [];
  for (const seg of whisperSegments) {
    if (seg.words && Array.isArray(seg.words)) {
      for (const word of seg.words) {
        if (word.start !== undefined && word.end !== undefined) {
          allWords.push({
            word: normalizeText(word.word || ''),
            originalWord: word.word || '',
            start: word.start,
            end: word.end,
          });
        }
      }
    }
  }
  
  console.log(`Total words with timing: ${allWords.length}`);
  
  // If no word-level timing, fall back to segment-based matching
  if (allWords.length === 0) {
    console.log('⚠️ No word-level timing available (language may not support wav2vec2 alignment)');
    console.log('📍 Falling back to segment-level matching with proportional timing');
    return matchBySegments(whisperSegments, sermonSpans);
  }
  
  // DEBUG: Show first 30 whisper words
  console.log('=== DEBUG: First 30 WhisperX words ===');
  allWords.slice(0, 30).forEach((w, i) => {
    console.log(`  [${i}] "${w.originalWord}" -> "${w.word}" (${w.start.toFixed(2)}s)`);
  });
  
  // Build combined sermon text for debugging
  const allSermonWords = [];
  for (const span of sermonSpans) {
    const spanText = normalizeText(span.textForMatching);
    const words = spanText.split(/\s+/).filter(w => w.length > 0);
    allSermonWords.push(...words);
  }
  
  console.log(`Total sermon words: ${allSermonWords.length}`);
  console.log('=== DEBUG: First 30 Sermon words ===');
  allSermonWords.slice(0, 30).forEach((w, i) => {
    console.log(`  [${i}] "${w}"`);
  });
  
  // STRICT SEQUENTIAL MATCHING
  // Since the voice-over is 100% identical to the text, we do sequential word-by-word matching
  const result = [];
  let whisperWordIndex = 0;
  
  for (let spanIdx = 0; spanIdx < sermonSpans.length; spanIdx++) {
    const span = sermonSpans[spanIdx];
    const spanText = normalizeText(span.textForMatching);
    const spanWords = spanText.split(/\s+/).filter(w => w.length > 0);
    
    if (spanWords.length === 0) {
      result.push({ ...span, start: null, end: null, synced: false });
      continue;
    }
    
    // Find where this span's words start in the whisper output
    const matchResult = findSequentialMatch(spanWords, allWords, whisperWordIndex);
    
    if (matchResult.found) {
      result.push({
        ...span,
        start: matchResult.start,
        end: matchResult.end,
        synced: true,
        confidence: matchResult.confidence,
      });
      // Move to after this span's words
      whisperWordIndex = matchResult.endWordIndex;
      
      if (spanIdx < 5) {
        console.log(`  ✓ Span ${spanIdx}: "${spanWords.slice(0,3).join(' ')}..." matched at ${matchResult.start.toFixed(2)}s-${matchResult.end.toFixed(2)}s`);
      }
    } else {
      result.push({ ...span, start: null, end: null, synced: false });
      if (spanIdx < 10) {
        console.log(`  ✗ Span ${spanIdx}: "${spanWords.slice(0,3).join(' ')}..." NO MATCH (searched from word ${whisperWordIndex})`);
      }
    }
  }
  
  const syncedCount = result.filter(r => r.synced).length;
  console.log(`Matched ${syncedCount}/${sermonSpans.length} spans`);
  
  return result;
}

/**
 * Find sequential word match - words must appear in order
 * Allows for small gaps (Whisper might split/combine words differently)
 */
function findSequentialMatch(spanWords, allWords, startIndex) {
  if (spanWords.length === 0 || allWords.length === 0) {
    return { found: false };
  }
  
  const firstSpanWord = spanWords[0];
  const maxSearchDistance = 50; // Don't search too far ahead
  
  // Look for the first word of the span
  for (let searchStart = startIndex; searchStart < Math.min(startIndex + maxSearchDistance, allWords.length); searchStart++) {
    const whisperWord = allWords[searchStart].word;
    
    // Check if this could be the start of our span
    if (wordsMatch(firstSpanWord, whisperWord)) {
      // Try to match all span words from here
      const matchAttempt = tryMatchSpanWords(spanWords, allWords, searchStart);
      
      if (matchAttempt.success) {
        return {
          found: true,
          start: allWords[searchStart].start,
          end: allWords[matchAttempt.lastWordIndex].end,
          startWordIndex: searchStart,
          endWordIndex: matchAttempt.lastWordIndex + 1,
          confidence: matchAttempt.matchedCount / spanWords.length,
        };
      }
    }
  }
  
  return { found: false };
}

/**
 * Try to match span words sequentially from a starting position
 */
function tryMatchSpanWords(spanWords, allWords, whisperStart) {
  let whisperIdx = whisperStart;
  let matchedCount = 0;
  let lastMatchedIdx = whisperStart;
  
  for (let spanIdx = 0; spanIdx < spanWords.length; spanIdx++) {
    const spanWord = spanWords[spanIdx];
    let foundMatch = false;
    
    // Look ahead a bit in case Whisper skipped a word or split it differently
    const maxLookahead = 3;
    for (let lookahead = 0; lookahead < maxLookahead && (whisperIdx + lookahead) < allWords.length; lookahead++) {
      const candidateIdx = whisperIdx + lookahead;
      const whisperWord = allWords[candidateIdx].word;
      
      if (wordsMatch(spanWord, whisperWord)) {
        matchedCount++;
        lastMatchedIdx = candidateIdx;
        whisperIdx = candidateIdx + 1;
        foundMatch = true;
        break;
      }
    }
    
    // If we didn't find this word, continue anyway (Whisper might have missed it)
    if (!foundMatch) {
      // Don't advance whisperIdx - the next span word might match
    }
  }
  
  // Require at least 60% of words to match
  const matchRatio = matchedCount / spanWords.length;
  return {
    success: matchRatio >= 0.6,
    matchedCount,
    lastWordIndex: lastMatchedIdx,
  };
}

/**
 * Check if two words match (exact or close enough)
 */
function wordsMatch(word1, word2) {
  if (word1 === word2) return true;
  
  // Handle common variations
  // One word contains the other (handles partial matches)
  if (word1.length >= 3 && word2.length >= 3) {
    if (word1.includes(word2) || word2.includes(word1)) return true;
  }
  
  // Very similar (1 char difference for words >= 4 chars)
  if (word1.length >= 4 && word2.length >= 4) {
    const diff = Math.abs(word1.length - word2.length);
    if (diff <= 1) {
      let mismatches = 0;
      const minLen = Math.min(word1.length, word2.length);
      for (let i = 0; i < minLen; i++) {
        if (word1[i] !== word2[i]) mismatches++;
        if (mismatches > 1) break;
      }
      if (mismatches <= 1) return true;
    }
  }
  
  return false;
}

/**
 * Fallback: Match by segments when no word-level timing
 * This handles languages not supported by wav2vec2 alignment (Lingala, Afrikaans, etc.)
 * 
 * Strategy:
 * 1. Build word-to-segment mapping using actual segment timestamps
 * 2. Map sermon spans to whisper segments based on cumulative word position
 * 3. Interpolate within segments for precise timing anchored to real audio timestamps
 */
function matchBySegments(whisperSegments, sermonSpans) {
  console.log('=== SEGMENT-LEVEL MATCHING (No word alignment) ===');
  console.log(`Whisper segments: ${whisperSegments.length}, Sermon spans: ${sermonSpans.length}`);
  
  if (!whisperSegments || whisperSegments.length === 0) {
    console.log('No whisper segments available');
    return sermonSpans.map(span => ({ ...span, start: null, end: null, synced: false }));
  }
  
  // Get total audio duration
  const audioStart = whisperSegments[0]?.start || 0;
  const audioEnd = whisperSegments[whisperSegments.length - 1]?.end || 0;
  const totalDuration = audioEnd - audioStart;
  
  console.log(`Audio duration: ${audioStart.toFixed(2)}s - ${audioEnd.toFixed(2)}s (${totalDuration.toFixed(2)}s total)`);
  
  // Build segment timeline with cumulative word counts
  // This anchors timing to REAL segment timestamps from audio
  const segmentTimeline = [];
  let cumulativeWhisperWords = 0;
  
  for (const seg of whisperSegments) {
    const segText = normalizeText(seg.text || '');
    const segWords = segText.split(/\s+/).filter(w => w).length;
    
    segmentTimeline.push({
      start: seg.start,
      end: seg.end,
      wordStart: cumulativeWhisperWords,
      wordEnd: cumulativeWhisperWords + segWords,
      wordCount: segWords,
      text: segText,
    });
    
    cumulativeWhisperWords += segWords;
  }
  
  const totalWhisperWords = cumulativeWhisperWords;
  
  // Calculate total sermon words
  let totalSermonWords = 0;
  for (const span of sermonSpans) {
    const spanText = normalizeText(span.textForMatching || '');
    totalSermonWords += spanText.split(/\s+/).filter(w => w).length;
  }
  
  console.log(`Words - Sermon: ${totalSermonWords}, Whisper: ${totalWhisperWords}`);
  
  // Map sermon spans to segment timeline
  const result = [];
  let cumulativeSermonWords = 0;
  
  for (let i = 0; i < sermonSpans.length; i++) {
    const span = sermonSpans[i];
    const spanText = normalizeText(span.textForMatching || '');
    const spanWordCount = spanText.split(/\s+/).filter(w => w).length;
    
    if (spanWordCount === 0) {
      result.push({ ...span, start: null, end: null, synced: false });
      continue;
    }
    
    // Map sermon word position to whisper word position (proportionally)
    const sermonWordStart = cumulativeSermonWords;
    const sermonWordEnd = cumulativeSermonWords + spanWordCount;
    
    // Scale to whisper word positions
    const whisperWordStart = (sermonWordStart / totalSermonWords) * totalWhisperWords;
    const whisperWordEnd = (sermonWordEnd / totalSermonWords) * totalWhisperWords;
    
    // Find which segments contain these word positions
    const startTime = getTimeForWordPosition(whisperWordStart, segmentTimeline);
    const endTime = getTimeForWordPosition(whisperWordEnd, segmentTimeline);
    
    result.push({
      ...span,
      start: Math.round(startTime * 100) / 100,
      end: Math.round(endTime * 100) / 100,
      synced: true,
      confidence: 0.7, // Higher confidence since anchored to real segments
      matchMethod: 'segment-interpolated',
    });
    
    cumulativeSermonWords += spanWordCount;
  }
  
  const syncedCount = result.filter(r => r.synced).length;
  const avgConfidence = result.filter(r => r.synced).reduce((sum, r) => sum + (r.confidence || 0), 0) / Math.max(syncedCount, 1);
  
  console.log(`Segment matching: ${syncedCount}/${sermonSpans.length} spans synced (avg confidence: ${(avgConfidence * 100).toFixed(1)}%)`);
  
  // Show first few matches for debugging
  result.slice(0, 5).forEach((r, i) => {
    const spanPreview = (r.textForMatching || '').substring(0, 50);
    console.log(`  [${i}] ${r.synced ? '✓' : '✗'} "${spanPreview}..." -> ${r.start?.toFixed(2)}s-${r.end?.toFixed(2)}s (${r.matchMethod || 'none'})`);
  });
  
  return result;
}

/**
 * Get interpolated time for a word position within the segment timeline
 * This anchors timing to actual segment timestamps from WhisperX
 */
function getTimeForWordPosition(wordPos, segmentTimeline) {
  if (segmentTimeline.length === 0) return 0;
  
  // Clamp to valid range
  const totalWords = segmentTimeline[segmentTimeline.length - 1].wordEnd;
  wordPos = Math.max(0, Math.min(wordPos, totalWords));
  
  // Find the segment containing this word position
  for (const seg of segmentTimeline) {
    if (wordPos >= seg.wordStart && wordPos <= seg.wordEnd) {
      // Interpolate within this segment
      const segmentProgress = seg.wordCount > 0 
        ? (wordPos - seg.wordStart) / seg.wordCount 
        : 0;
      return seg.start + (segmentProgress * (seg.end - seg.start));
    }
  }
  
  // If past all segments, return last segment's end
  return segmentTimeline[segmentTimeline.length - 1].end;
}

/**
 * Normalize text for comparison
 * - Removes editorial notes in brackets [...] (not spoken in audio)
 * - Removes content in parentheses (...) that are editorial additions
 * - Handles all languages uniformly
 */
function normalizeText(text) {
  return text
    .toLowerCase()
    // Remove content inside square brackets [...] - editorial notes not spoken
    .replace(/\[[^\]]*\]/g, '')
    // Remove content inside em-dashes with brackets like — [...] —
    .replace(/—\s*\[[^\]]*\]\s*—/g, '')
    // Normalize unicode
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '') // Remove diacritics
    .replace(/[^\w\s]/g, '') // Remove punctuation
    .replace(/\s+/g, ' ')
    .trim();
}

/**
 * Calculate similarity between two strings (0-1)
 * Using Levenshtein-based similarity
 */
function calculateSimilarity(str1, str2) {
  if (!str1 || !str2) return 0;
  if (str1 === str2) return 1;
  
  const len1 = str1.length;
  const len2 = str2.length;
  
  // Quick check for very different lengths
  if (Math.abs(len1 - len2) > Math.max(len1, len2) * 0.5) {
    return 0;
  }
  
  // Use word overlap for longer strings
  const words1 = str1.split(' ');
  const words2 = str2.split(' ');
  
  const set1 = new Set(words1);
  const set2 = new Set(words2);
  
  let intersection = 0;
  for (const word of set1) {
    if (set2.has(word)) intersection++;
  }
  
  const union = set1.size + set2.size - intersection;
  return union > 0 ? intersection / union : 0;
}

/**
 * Generate sync data from sermon and whisper segments
 */
function generateSermonSync(sermonData, whisperSegments) {
  const parsed = parseSermonData(sermonData);
  const syncedSpans = matchSegmentsToSpans(whisperSegments, parsed.spans);
  
  // Build the final sync data
  return {
    title: parsed.title,
    dateCode: parsed.dateCode,
    sections: parsed.sections.map(section => ({
      paragraph: section.paragraph,
      isHeader: section.isHeader,
      content: section.content,
      spans: section.spans.map(span => {
        const synced = syncedSpans.find(s => s.id === span.id);
        return synced || { ...span, synced: false };
      }),
    })),
    stats: {
      totalSpans: parsed.spans.length,
      syncedSpans: syncedSpans.filter(s => s.synced).length,
      syncRate: parsed.spans.length > 0 
        ? Math.round((syncedSpans.filter(s => s.synced).length / parsed.spans.length) * 100)
        : 0,
    },
  };
}

export {
  parseSermonData,
  matchSegmentsToSpans,
  generateSermonSync,
  normalizeText,
  calculateSimilarity,
};
