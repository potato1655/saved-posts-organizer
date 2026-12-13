/**
 * Safe URL validation and link rendering helpers for untrusted fact-check source URLs.
 */
((globalScope) => {
  function safeHttpUrl(rawUrl) {
    if (!rawUrl || typeof rawUrl !== 'string') return null;
    const trimmed = rawUrl.trim();
    if (!trimmed) return null;
    try {
      const parsed = new URL(trimmed);
      if (parsed.protocol === 'http:' || parsed.protocol === 'https:') {
        return parsed.href;
      }
      return null;
    } catch (_e) {
      return null;
    }
  }

  function renderFactCheckSourceHtml(src, escapeHtml) {
    const label = escapeHtml(src?.title || src?.url || 'Unknown source');
    const safeUrl = safeHttpUrl(src?.url);
    if (safeUrl) {
      return `<a href="${escapeHtml(safeUrl)}" target="_blank" rel="noopener noreferrer">${label}</a>`;
    }
    const rawDisplay = src?.url ? `${label} (${escapeHtml(src.url)})` : label;
    return `<span class="spo-unsafe-url">${rawDisplay}</span>`;
  }

  const api = { safeHttpUrl, renderFactCheckSourceHtml };
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
  globalScope.SPOUrlUtils = api;
})(typeof window !== 'undefined' ? window : globalThis);
