document.addEventListener('DOMContentLoaded', async () => {
  const backendUrlEl = document.getElementById('backendUrl');
  const apiTokenEl = document.getElementById('apiToken');
  const dailyMoveCapEl = document.getElementById('dailyMoveCap');
  const overlayEnabledEl = document.getElementById('overlayEnabled');
  const showFakePreviewEl = document.getElementById('showFakePreview');
  const statusBox = document.getElementById('statusBox');
  const saveBtn = document.getElementById('saveBtn');
  const openDashboardBtn = document.getElementById('openDashboardBtn');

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
        statusBox.textContent = `Backend: OK (${mode}) | Auth: ${authLabel} | Queue: ${h.queue_depth} | Moves today: ${s.moveStats.count}/${s.dailyMoveCap}`;
      } else {
        statusBox.textContent = `Backend unreachable (${healthResp?.error || 'offline'}). Auth: ${authLabel} | Moves today: ${s.moveStats.count}/${s.dailyMoveCap}`;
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
      try {
        const resp = await chrome.runtime.sendMessage({ type: 'OPEN_DASHBOARD' });
        if (!resp?.ok) {
          statusBox.textContent = `Open Dashboard failed: ${resp?.error || 'unknown error'}`;
        } else {
          window.close();
        }
      } catch (err) {
        statusBox.textContent = `Open Dashboard failed: ${err?.message || String(err)}`;
      } finally {
        openDashboardBtn.disabled = false;
      }
    });
  }

  await refreshStatus();
});
