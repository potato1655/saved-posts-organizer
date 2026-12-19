document.addEventListener('DOMContentLoaded', async () => {
  const backendUrlEl = document.getElementById('backendUrl');
  const apiTokenEl = document.getElementById('apiToken');
  const dailyMoveCapEl = document.getElementById('dailyMoveCap');
  const overlayEnabledEl = document.getElementById('overlayEnabled');
  const showFakePreviewEl = document.getElementById('showFakePreview');
  const statusBox = document.getElementById('statusBox');
  const saveBtn = document.getElementById('saveBtn');
  const openDashboardBtn = document.getElementById('openDashboardBtn');
  const manualDashboardLink = document.getElementById('manualDashboardLink');

  function setStatus(text, isError = false) {
    statusBox.textContent = text;
    statusBox.classList.toggle('is-error', Boolean(isError));
  }

  function showManualFallback(backendUrl) {
    if (!manualDashboardLink) return;
    try {
      const parsed = new URL((backendUrl || 'http://127.0.0.1:8765').trim());
      if (parsed.protocol === 'http:' && (parsed.hostname === '127.0.0.1' || parsed.hostname === 'localhost')) {
        manualDashboardLink.href = `${parsed.origin}/dashboard`;
        manualDashboardLink.hidden = false;
      }
    } catch (_err) {
      // ignore invalid URL
    }
  }

  async function refreshStatus() {
    const settingsResp = await chrome.runtime.sendMessage({ type: 'GET_SETTINGS' });
    if (settingsResp?.ok) {
      const s = settingsResp.data;
      backendUrlEl.value = s.backendUrl;
      dailyMoveCapEl.value = s.dailyMoveCap;
      overlayEnabledEl.checked = Boolean(s.overlayEnabled);
      showFakePreviewEl.checked = Boolean(s.showFakePreviewWhenPending);
      apiTokenEl.placeholder = s.hasApiToken ? 'Token saved (leave blank to keep)' : 'Paste API token';

      const healthResp = await chrome.runtime.sendMessage({ type: 'HEALTH_CHECK' });
      const authLabel = s.hasApiToken ? 'Token set' : 'Token missing';
      if (healthResp?.ok) {
        const h = healthResp.data;
        const mode = h.local_only_mode ? `${h.provider_mode}/local-only` : h.provider_mode;
        statusBox.classList.remove('is-error');
        statusBox.textContent = `Backend: OK (${mode}) | Auth: ${authLabel} | Queue: ${h.queue_depth} | Moves today: ${s.moveStats.count}/${s.dailyMoveCap}`;
        if (!s.hasApiToken) {
          showManualFallback(s.backendUrl);
        } else if (manualDashboardLink) {
          manualDashboardLink.hidden = true;
        }
      } else {
        setStatus(`Backend unreachable (${healthResp?.error || 'offline'}). Auth: ${authLabel} | Moves today: ${s.moveStats.count}/${s.dailyMoveCap}`, false);
      }
    }
  }

  saveBtn.addEventListener('click', async () => {
    const payload = {
      backendUrl: backendUrlEl.value.trim() || 'http://127.0.0.1:8765',
      dailyMoveCap: Number(dailyMoveCapEl.value) || 25,
      overlayEnabled: overlayEnabledEl.checked,
      showFakePreviewWhenPending: showFakePreviewEl.checked
    };
    const tokenVal = apiTokenEl.value.trim();
    if (tokenVal) {
      payload.apiToken = tokenVal;
      apiTokenEl.value = '';
    }
    await chrome.runtime.sendMessage({
      type: 'SAVE_SETTINGS',
      payload
    });
    await refreshStatus();
  });

  if (openDashboardBtn) {
    openDashboardBtn.addEventListener('click', async () => {
      openDashboardBtn.disabled = true;
      setStatus('Requesting dashboard session...', false);
      try {
        const resp = await chrome.runtime.sendMessage({ type: 'OPEN_DASHBOARD' });
        if (!resp?.ok) {
          setStatus(resp?.error || 'Open Dashboard failed: unexpected error.', true);
          showManualFallback(resp?.backendUrl || backendUrlEl.value);
        } else {
          window.close();
        }
      } catch (err) {
        setStatus(`Open Dashboard failed: ${err?.message || String(err)}`, true);
        showManualFallback(backendUrlEl.value);
      } finally {
        openDashboardBtn.disabled = false;
      }
    });
  }

  await refreshStatus();
});
