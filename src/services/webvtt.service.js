/**
 * WebVTT Service
 * 
 * Industry standard format for text-audio synchronization on the web.
 * Generates .vtt files from aligned text segments for use with HTML5 track elements.
 */

/**
 * Convert seconds to WebVTT timestamp format
 * @param {number} seconds - Time in seconds
 * @returns {string} WebVTT timestamp (HH:MM:SS.mmm)
 */
function formatVTTTimestamp(seconds) {
  if (seconds == null || isNaN(seconds)) return '00:00:00.000';
  
  const hours = Math.floor(seconds / 3600);
  const minutes = Math.floor((seconds % 3600) / 60);
  const secs = Math.floor(seconds % 60);
  const ms = Math.round((seconds % 1) * 1000);
  
  return `${hours.toString().padStart(2, '0')}:${minutes.toString().padStart(2, '0')}:${secs.toString().padStart(2, '0')}.${ms.toString().padStart(3, '0')}`;
}

/**
 * Parse WebVTT timestamp to seconds
 * @param {string} timestamp - WebVTT timestamp (HH:MM:SS.mmm)
 * @returns {number} Time in seconds
 */
function parseVTTTimestamp(timestamp) {
  const parts = timestamp.split(':');
  const hours = parseInt(parts[0], 10);
  const minutes = parseInt(parts[1], 10);
  const [secs, ms] = parts[2].split('.');
  
  return hours * 3600 + minutes * 60 + parseInt(secs, 10) + parseInt(ms, 10) / 1000;
}

/**
 * Generate WebVTT content from aligned segments
 * @param {Array} segments - Aligned segments with {text, start, end}
 * @returns {string} WebVTT file content
 */
export function generateWebVTT(segments) {
  let vtt = 'WEBVTT\n\n';
  
  segments.forEach((segment, index) => {
    if (segment.start === null || segment.end === null) return;
    
    const startTime = formatVTTTimestamp(segment.start);
    const endTime = formatVTTTimestamp(segment.end);
    
    // Cue identifier (optional but useful for seeking)
    vtt += `${index + 1}\n`;
    // Timestamp line
    vtt += `${startTime} --> ${endTime}\n`;
    // Text content
    vtt += `${segment.text}\n\n`;
  });
  
  return vtt;
}

/**
 * Parse WebVTT content to segments array
 * @param {string} vttContent - WebVTT file content
 * @returns {Array} Array of {id, start, end, text}
 */
export function parseWebVTT(vttContent) {
  const segments = [];
  const lines = vttContent.split('\n');
  
  let currentSegment = null;
  let textLines = [];
  
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i].trim();
    
    // Skip WEBVTT header and empty lines
    if (line === 'WEBVTT' || line === '') {
      if (currentSegment && textLines.length > 0) {
        currentSegment.text = textLines.join(' ').trim();
        segments.push(currentSegment);
        currentSegment = null;
        textLines = [];
      }
      continue;
    }
    
    // Check if this is a timestamp line
    const timestampMatch = line.match(/^(\d{2}:\d{2}:\d{2}\.\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2}\.\d{3})/);
    
    if (timestampMatch) {
      // Save previous segment if exists
      if (currentSegment && textLines.length > 0) {
        currentSegment.text = textLines.join(' ').trim();
        segments.push(currentSegment);
        textLines = [];
      }
      
      currentSegment = {
        id: segments.length,
        start: parseVTTTimestamp(timestampMatch[1]),
        end: parseVTTTimestamp(timestampMatch[2]),
        text: '',
      };
    } else if (currentSegment && !line.match(/^\d+$/)) {
      // This is text content (skip cue identifiers which are just numbers)
      textLines.push(line);
    }
  }
  
  // Don't forget the last segment
  if (currentSegment && textLines.length > 0) {
    currentSegment.text = textLines.join(' ').trim();
    segments.push(currentSegment);
  }
  
  return segments;
}

/**
 * Generate WebVTT from aligned paragraphs (original text with timestamps)
 * @param {Array} alignedParagraphs - Paragraphs aligned with audio
 * @returns {string} WebVTT content
 */
export function generateWebVTTFromAlignment(alignedParagraphs) {
  const segments = alignedParagraphs
    .filter(p => p.startTime !== null && p.endTime !== null)
    .map((p, idx) => ({
      id: idx,
      text: p.text,  // ORIGINAL TEXT
      start: p.startTime,
      end: p.endTime,
    }));
  
  return generateWebVTT(segments);
}

export default {
  generateWebVTT,
  parseWebVTT,
  generateWebVTTFromAlignment,
  formatVTTTimestamp,
  parseVTTTimestamp,
};
