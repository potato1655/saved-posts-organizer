document.addEventListener('DOMContentLoaded', async () => {
  const backendUrlEl = document.getElementById('backendUrl');
  const dailyMoveCapEl = document.getElementById('dailyMoveCap');
  const overlayEnabledEl = document.getElementById('overlayEnabled');
  const showFakePreviewEl = document.getElementById('showFakePreview');
  const statusBox = document.getElementById('statusBox');
  const saveBtn = document.getElementById('saveBtn');

  async function refreshStatus() {
    const settingsResp = await chrome.runtime.sendMessage({ type: 'GET_SETTINGS' });
    if (settingsResp?.ok) {
      const s = settingsResp.data;
      backendUrlEl.value = s.backendUrl;
      dailyMoveCapEl.value = s.dailyMoveCap;
      overlayEnabledEl.checked = Boolean(s.overlayEnabled);
      showFakePreviewEl.checked = Boolean(s.showFakePreviewWhenPending);

      const healthResp = await chrome.runtime.sendMessage({ type: 'HEALTH_CHECK' });
      if (healthResp?.ok) {
        const h = healthResp.data;
        statusBox.textContent = `Backend: OK (${h.provider_mode}) | Queue: ${h.queue_depth} | Moves today: ${s.moveStats.count}/${s.dailyMoveCap}`;
      } else {
        statusBox.textContent = `Backend unreachable (${healthResp?.error || 'offline'}). Moves today: ${s.moveStats.count}/${s.dailyMoveCap}`;
      }
    }
  }

  saveBtn.addEventListener('click', async () => {
    await chrome.runtime.sendMessage({
      type: 'SAVE_SETTINGS',
      payload: {
        backendUrl: backendUrlEl.value.trim() || 'http://127.0.0.1:8765',
        dailyMoveCap: Number(dailyMoveCapEl.value) || 25,
        overlayEnabled: overlayEnabledEl.checked,
        showFakePreviewWhenPending: showFakePreviewEl.checked
      }
    });
    await refreshStatus();
  });

  await refreshStatus();
});
