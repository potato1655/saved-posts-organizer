/**
 * Background service worker: communicates with the local FastAPI backend
 * and tracks extension configuration & daily move limits.
 */

const DEFAULT_SETTINGS = {
  backendUrl: 'http://127.0.0.1:8765',
  overlayEnabled: true,
  dailyMoveCap: 25,
  showFakePreviewWhenPending: true
};

function todayKey() {
  return new Date().toISOString().slice(0, 10);
}

function normalizeLocalBackendUrl(rawUrl) {
  const fallback = DEFAULT_SETTINGS.backendUrl;
  if (!rawUrl || typeof rawUrl !== 'string') return fallback;
  try {
    const parsed = new URL(rawUrl.trim());
    if (
      parsed.protocol === 'http:' &&
      (parsed.hostname === '127.0.0.1' || parsed.hostname === 'localhost')
    ) {
      return `${parsed.origin}${parsed.pathname}`.replace(/\/+$/, '');
    }
  } catch (_e) {
    // ignore malformed URL
  }
  return fallback;
}

async function getSettings() {
  const stored = await chrome.storage.local.get([
    'backendUrl',
    'overlayEnabled',
    'dailyMoveCap',
    'showFakePreviewWhenPending',
    'moveStats',
    'apiToken'
  ]);
  const moveStats = stored.moveStats || { date: todayKey(), count: 0 };
  if (moveStats.date !== todayKey()) {
    moveStats.date = todayKey();
    moveStats.count = 0;
  }
  // Never return apiToken in public settings exposed to content scripts
  return {
    backendUrl: normalizeLocalBackendUrl(stored.backendUrl || DEFAULT_SETTINGS.backendUrl),
    overlayEnabled: stored.overlayEnabled !== undefined ? stored.overlayEnabled : DEFAULT_SETTINGS.overlayEnabled,
    dailyMoveCap: Number(stored.dailyMoveCap || DEFAULT_SETTINGS.dailyMoveCap),
    showFakePreviewWhenPending:
      stored.showFakePreviewWhenPending !== undefined
        ? stored.showFakePreviewWhenPending
        : DEFAULT_SETTINGS.showFakePreviewWhenPending,
    hasApiToken: Boolean((stored.apiToken || '').trim()),
    moveStats
  };
}

async function apiFetch(path, options = {}, requireAuth = true) {
  const settings = await getSettings();
  const storedToken = await chrome.storage.local.get(['apiToken']);
  const apiToken = (storedToken.apiToken || '').trim();
  const url = `${settings.backendUrl}${path}`;
  const headers = {
    'Content-Type': 'application/json',
    ...(options.headers || {})
  };
  if (requireAuth && apiToken) {
    headers.Authorization = `Bearer ${apiToken}`;
  }
  const resp = await fetch(url, {
    ...options,
    headers
  });
  if (!resp.ok) {
    const text = await resp.text().catch(() => '');
    throw new Error(`HTTP ${resp.status}: ${text || resp.statusText}`);
  }
  return resp.json();
}

chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  (async () => {
    try {
      switch (message.type) {
        case 'GET_SETTINGS': {
          const settings = await getSettings();
          sendResponse({ ok: true, data: settings });
          break;
        }
        case 'SAVE_SETTINGS': {
          const payload = { ...(message.payload || {}) };
          if (payload.backendUrl !== undefined) {
            payload.backendUrl = normalizeLocalBackendUrl(payload.backendUrl);
          }
          // Only allow saving apiToken from extension pages (popup), never from content scripts
          if (payload.apiToken !== undefined && _sender?.tab) {
            delete payload.apiToken;
          }
          await chrome.storage.local.set(payload);
          const settings = await getSettings();
          sendResponse({ ok: true, data: settings });
          break;
        }
        case 'HEALTH_CHECK': {
          const data = await apiFetch('/health', {}, false);
          sendResponse({ ok: true, data });
          break;
        }
        case 'CAPTURE_POST': {
          const data = await apiFetch('/posts/capture', {
            method: 'POST',
            body: JSON.stringify(message.payload)
          });
          sendResponse({ ok: true, data });
          break;
        }
        case 'GET_POST_BY_URL': {
          const encoded = encodeURIComponent(message.url);
          const data = await apiFetch(`/posts/by-url?url=${encoded}`);
          sendResponse({ ok: true, data });
          break;
        }
        case 'GET_POST': {
          const data = await apiFetch(`/posts/${encodeURIComponent(message.postId)}`);
          sendResponse({ ok: true, data });
          break;
        }
        case 'UPDATE_POST': {
          const data = await apiFetch(`/posts/${encodeURIComponent(message.postId)}`, {
            method: 'PATCH',
            body: JSON.stringify(message.payload)
          });
          sendResponse({ ok: true, data });
          break;
        }
        case 'REANALYZE_POST': {
          const data = await apiFetch(`/posts/${encodeURIComponent(message.postId)}/reanalyze`, {
            method: 'POST'
          });
          sendResponse({ ok: true, data });
          break;
        }
        case 'LIST_COLLECTIONS': {
          const data = await apiFetch('/collections');
          sendResponse({ ok: true, data });
          break;
        }
        case 'CONFIRM_MOVE': {
          const settings = await getSettings();
          if (settings.moveStats.count >= settings.dailyMoveCap) {
            sendResponse({
              ok: false,
              error: `Daily move cap (${settings.dailyMoveCap}) reached. Increase cap in popup or wait until tomorrow.`
            });
            break;
          }
          const data = await apiFetch(`/posts/${encodeURIComponent(message.postId)}/confirm-move`, {
            method: 'POST',
            body: JSON.stringify(message.payload)
          });
          settings.moveStats.count += 1;
          await chrome.storage.local.set({ moveStats: settings.moveStats });
          sendResponse({ ok: true, data, moveStats: settings.moveStats });
          break;
        }
        case 'GET_STATS': {
          const data = await apiFetch('/stats');
          sendResponse({ ok: true, data });
          break;
        }
        default:
          sendResponse({ ok: false, error: `Unknown message type: ${message.type}` });
      }
    } catch (err) {
      sendResponse({ ok: false, error: err?.message || String(err) });
    }
  })();
  return true; // Keep async channel open
});
