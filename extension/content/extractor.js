/**
 * Post extractor: reads post metadata from Instagram's Saved tab and on Save button clicks.
 * All DOM selectors come strictly from window.INSTAGRAM_SELECTORS.
 */
window.SPOExtractor = (() => {
  const S = () => window.INSTAGRAM_SELECTORS;

  function isHttpUrl(rawUrl) {
    if (!rawUrl || typeof rawUrl !== 'string') return false;
    try {
      const parsed = new URL(rawUrl.trim());
      return parsed.protocol === 'http:' || parsed.protocol === 'https:';
    } catch (_e) {
      return false;
    }
  }

  function getUrlScheme(rawUrl) {
    if (!rawUrl || typeof rawUrl !== 'string') return 'unknown';
    const match = rawUrl.trim().match(/^([a-zA-Z][a-zA-Z0-9+.-]*):/);
    return match ? match[1].toLowerCase() : 'relative';
  }

  function normalizePostUrl(rawHref) {
    if (!rawHref) return window.location.href.split('?')[0].replace(/\/+$/, '');
    try {
      const u = new URL(rawHref, 'https://www.instagram.com');
      return `${u.origin}${u.pathname}`.replace(/\/+$/, '');
    } catch (_e) {
      return String(rawHref).split('?')[0].replace(/\/+$/, '');
    }
  }

  function extractShortcode(url) {
    const m = String(url).match(/\/(p|reel|tv)\/([^/?#]+)/i);
    return m ? m[2] : null;
  }

  function extractAuthor(root) {
    const el = root.querySelector(S().authorLink);
    if (!el) return null;
    const text = (el.textContent || '').trim();
    if (text && !text.includes(' ')) return text.replace(/^@/, '');
    const href = el.getAttribute('href') || '';
    const m = href.match(/^\/([^/?#]+)/);
    return m ? m[1] : text || null;
  }

  function extractCaptionAndHashtags(root) {
    let caption = '';
    for (const sel of S().captionContainers) {
      const nodes = root.querySelectorAll(sel);
      for (const node of nodes) {
        const txt = (node.textContent || '').trim();
        if (txt.length > caption.length && !txt.startsWith('View all')) {
          caption = txt;
        }
      }
      if (caption) break;
    }

    const hashtags = new Set();
    root.querySelectorAll(S().hashtagLink).forEach((a) => {
      const t = (a.textContent || '').trim().replace(/^#/, '');
      if (t) hashtags.add(t);
    });
    const inlineTags = caption.match(/#([A-Za-z0-9_]+)/g) || [];
    inlineTags.forEach((t) => hashtags.add(t.slice(1)));

    return { caption: caption || null, hashtags: Array.from(hashtags) };
  }

  function extractTimestamp(root) {
    const timeEl = root.querySelector(S().timestamp);
    return timeEl ? timeEl.getAttribute('datetime') || timeEl.textContent?.trim() || null : null;
  }

  function extractTopComments(root, limit = 5) {
    const comments = [];
    const items = root.querySelectorAll(S().commentItems);
    for (const item of items) {
      if (comments.length >= limit) break;
      const authorEl = item.querySelector(S().commentAuthor);
      const textEl = item.querySelector(S().commentText);
      const text = (textEl?.textContent || item.textContent || '').trim();
      const author = (authorEl?.textContent || '').trim().replace(/^@/, '');
      if (text && text !== author) {
        comments.push({ author, text: text.slice(0, 400), likes: 0 });
      }
    }
    return comments;
  }

  function extractMediaUrls(root, postUrl) {
    const media = [];
    const unsupportedMedia = [];
    const seen = new Set();
    let sawVideoElement = false;

    root.querySelectorAll(S().video).forEach((v) => {
      sawVideoElement = true;
      const src = v.getAttribute('src') || v.currentSrc;
      if (!src || seen.has(src)) return;
      seen.add(src);
      if (isHttpUrl(src)) {
        media.push({ url: src, kind: 'video', index: media.length });
      } else {
        unsupportedMedia.push({ kind: 'video', scheme: getUrlScheme(src) });
      }
    });

    root.querySelectorAll(S().image).forEach((img) => {
      const src = img.getAttribute('src') || img.currentSrc;
      if (!src || seen.has(src) || src.includes('s150x150')) return;
      seen.add(src);
      if (isHttpUrl(src)) {
        media.push({ url: src, kind: 'image', index: media.length });
      } else {
        unsupportedMedia.push({ kind: 'image', scheme: getUrlScheme(src) });
      }
    });

    let mediaType = 'unknown';
    if (String(postUrl).includes('/reel/')) {
      mediaType = 'reel';
    } else if (media.length + unsupportedMedia.length > 1) {
      mediaType = 'carousel';
    } else if (sawVideoElement || media.some((m) => m.kind === 'video')) {
      mediaType = 'video';
    } else if (media.some((m) => m.kind === 'image')) {
      mediaType = 'image';
    }

    return { mediaUrls: media, unsupportedMedia, mediaType };
  }

  function extractExistingCollectionsFromPage() {
    const collections = new Set();
    if (window.location.pathname.includes('/saved')) {
      document.querySelectorAll(S().savedCollectionsNav).forEach((a) => {
        const txt = (a.textContent || '').trim();
        if (txt && txt.length < 60 && txt.toLowerCase() !== 'saved') {
          collections.add(txt);
        }
      });
    }
    return Array.from(collections);
  }

  function extractFromArticle(articleEl, source = 'saved_tab') {
    const linkEl = articleEl.querySelector(S().postLink);
    const url = normalizePostUrl(linkEl ? linkEl.getAttribute('href') : window.location.href);
    const shortcode = extractShortcode(url);
    const author = extractAuthor(articleEl);
    const { caption, hashtags } = extractCaptionAndHashtags(articleEl);
    const posted_at = extractTimestamp(articleEl);
    const top_comments = extractTopComments(articleEl);
    const { mediaUrls, unsupportedMedia, mediaType } = extractMediaUrls(articleEl, url);
    const existing_collections = extractExistingCollectionsFromPage();

    return {
      url,
      platform: 'instagram',
      shortcode,
      author,
      caption,
      hashtags,
      posted_at,
      top_comments,
      media_urls: mediaUrls,
      unsupported_media: unsupportedMedia,
      media_type: mediaType,
      existing_collections,
      source,
      raw_captured: {
        page_url: window.location.href,
        captured_at: new Date().toISOString(),
        source,
        unsupported_media: unsupportedMedia
      }
    };
  }

  function extractFromSavedGridLink(linkEl) {
    const url = normalizePostUrl(linkEl.getAttribute('href'));
    const shortcode = extractShortcode(url);
    const img = linkEl.querySelector('img');
    const rawImgSrc = img?.src || img?.getAttribute('src') || '';
    const media_urls = rawImgSrc && isHttpUrl(rawImgSrc) ? [{ url: rawImgSrc, kind: 'image', index: 0 }] : [];
    const unsupported_media =
      rawImgSrc && !isHttpUrl(rawImgSrc) ? [{ kind: 'image', scheme: getUrlScheme(rawImgSrc) }] : [];
    const alt = img?.getAttribute('alt') || null;
    const media_type = String(url).includes('/reel/') ? 'reel' : media_urls.length ? 'image' : 'unknown';

    return {
      url,
      platform: 'instagram',
      shortcode,
      author: null,
      caption: alt,
      hashtags: [],
      posted_at: null,
      top_comments: [],
      media_urls,
      unsupported_media,
      media_type,
      existing_collections: extractExistingCollectionsFromPage(),
      source: 'saved_tab',
      raw_captured: {
        page_url: window.location.href,
        captured_at: new Date().toISOString(),
        from_grid_tile: true,
        unsupported_media
      }
    };
  }

  const api = {
    isHttpUrl,
    getUrlScheme,
    normalizePostUrl,
    extractMediaUrls,
    extractFromArticle,
    extractFromSavedGridLink
  };
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
  return api;
})();
