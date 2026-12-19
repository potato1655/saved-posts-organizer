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

const HANDOFF_STORAGE_KEY = 'pendingDashboardHandoff';
let memoryHandoff = null;
let openingDashboardPromise = null;

function isExtensionUiSender(sender) {
  const base = chrome.runtime.getURL('');
  return (
    sender?.id === chrome.runtime.id &&
    typeof sender?.url === 'string' &&
    sender.url.startsWith(base)
  );
}

async function storePendingHandoff(handoff) {
  memoryHandoff = handoff;
  if (chrome.storage?.session) {
    await chrome.storage.session.set({ [HANDOFF_STORAGE_KEY]: handoff });
  }
}

async function consumePendingHandoff() {
  let handoff = memoryHandoff;
  memoryHandoff = null;
  if (chrome.storage?.session) {
    const stored = await chrome.storage.session.get([HANDOFF_STORAGE_KEY]);
    if (!handoff && stored?.[HANDOFF_STORAGE_KEY]) {
      handoff = stored[HANDOFF_STORAGE_KEY];
    }
    await chrome.storage.session.remove([HANDOFF_STORAGE_KEY]);
  }
  if (!handoff || !handoff.bootstrapToken || !handoff.exchangeUrl) {
    return null;
  }
  if (Date.now() > Number(handoff.expiresAt || 0)) {
    return null;
  }
  return handoff;
}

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
  let resp;
  try {
    resp = await fetch(url, {
      ...options,
      headers
    });
  } catch (netErr) {
    const err = new Error(`Backend unreachable at ${settings.backendUrl}: ${netErr?.message || 'connection failed'}`);
    err.code = 'BACKEND_OFFLINE';
    throw err;
  }
  if (!resp.ok) {
    const text = await resp.text().catch(() => '');
    const err = new Error(`HTTP ${resp.status}: ${text || resp.statusText}`);
    err.status = resp.status;
    throw err;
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
          // Only allow saving apiToken from extension UI pages, never from content scripts
          if (payload.apiToken !== undefined && !isExtensionUiSender(_sender)) {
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
        case 'OPEN_DASHBOARD': {
          if (!isExtensionUiSender(_sender)) {
            sendResponse({ ok: false, error: 'OPEN_DASHBOARD is restricted to extension UI pages.' });
            break;
          }
          if (!openingDashboardPromise) {
            openingDashboardPromise = (async () => {
              const settings = await getSettings();
              if (!settings.hasApiToken) {
                return {
                  ok: false,
                  code: 'MISSING_TOKEN',
                  backendUrl: settings.backendUrl,
                  error: 'Local API Token is not set. Paste your API_TOKEN above and click Save Settings.'
                };
              }
              try {
                const bootstrap = await apiFetch('/dashboard/auth/bootstrap', { method: 'POST' }, true);
                await storePendingHandoff({
                  bootstrapToken: bootstrap.bootstrap_token,
                  exchangeUrl: `${settings.backendUrl}${bootstrap.exchange_path || '/dashboard/auth/exchange'}`,
                  backendDashboardUrl: `${settings.backendUrl}/dashboard`,
                  expiresAt: Date.now() + Number(bootstrap.expires_in_seconds || 60) * 1000
                });
                await chrome.tabs.create({ url: chrome.runtime.getURL('popup/dashboard_handoff.html') });
                return { ok: true };
              } catch (err) {
                if (err?.code === 'BACKEND_OFFLINE') {
                  return {
                    ok: false,
                    code: 'BACKEND_OFFLINE',
                    backendUrl: settings.backendUrl,
                    error: `Backend offline at ${settings.backendUrl}. Start start-backend.bat and try again.`
                  };
                }
                if (err?.status === 401) {
                  return {
                    ok: false,
                    code: 'INVALID_TOKEN',
                    backendUrl: settings.backendUrl,
                    error: 'Invalid Local API Token (HTTP 401). Copy API_TOKEN from .env or backend/data/.api_token, click Save Settings, then retry.'
                  };
                }
                if (err?.status === 403) {
                  return {
                    ok: false,
                    code: 'FORBIDDEN',
                    backendUrl: settings.backendUrl,
                    error: 'Backend rejected extension origin/host (HTTP 403). Check ALLOWED_ORIGINS or use localhost/127.0.0.1.'
                  };
                }
                if (err?.status === 404) {
                  return {
                    ok: false,
                    code: 'OUTDATED_BACKEND',
                    backendUrl: settings.backendUrl,
                    error: 'Running backend does not have /dashboard/auth/bootstrap (HTTP 404). Restart start-backend.bat and retry.'
                  };
                }
                return {
                  ok: false,
                  code: 'BOOTSTRAP_ERROR',
                  backendUrl: settings.backendUrl,
                  error: `Authentication handoff failed (${err?.message || 'unexpected error'}).`
                };
              }
            })().finally(() => {
              openingDashboardPromise = null;
            });
          }
          sendResponse(await openingDashboardPromise);
          break;
        }
        case 'CONSUME_DASHBOARD_HANDOFF': {
          const expectedUrl = chrome.runtime.getURL('popup/dashboard_handoff.html');
          if (_sender?.id !== chrome.runtime.id || _sender?.url !== expectedUrl) {
            sendResponse({ ok: false, error: 'Unauthorized handoff consumer.' });
            break;
          }
          const handoff = await consumePendingHandoff();
          if (!handoff) {
            sendResponse({ ok: false, error: 'Dashboard handoff expired or already used.' });
            break;
          }
          sendResponse({ ok: true, data: handoff });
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
