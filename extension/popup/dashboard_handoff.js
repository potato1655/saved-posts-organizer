document.addEventListener('DOMContentLoaded', async () => {
  const statusMsg = document.getElementById('statusMsg');
  const errorMsg = document.getElementById('errorMsg');
  const form = document.getElementById('handoffForm');
  const tokenInput = document.getElementById('bootstrapTokenInput');

  function showError(msg) {
    if (statusMsg) statusMsg.textContent = 'Automatic dashboard sign-in could not complete.';
    if (errorMsg) {
      errorMsg.hidden = false;
      errorMsg.textContent = msg;
    }
  }

  try {
    const resp = await chrome.runtime.sendMessage({ type: 'CONSUME_DASHBOARD_HANDOFF' });
    if (!resp?.ok || !resp?.data?.bootstrapToken || !resp?.data?.exchangeUrl) {
      showError(resp?.error || 'Missing or expired handoff token. Please click Open Dashboard in the extension again.');
      return;
    }
    const { bootstrapToken, exchangeUrl } = resp.data;
    const parsed = new URL(exchangeUrl);
    if (
      parsed.protocol !== 'http:' ||
      (parsed.hostname !== '127.0.0.1' && parsed.hostname !== 'localhost')
    ) {
      showError('Blocked non-local dashboard exchange destination.');
      return;
    }

    form.action = exchangeUrl;
    tokenInput.value = bootstrapToken;
    form.submit();
  } catch (err) {
    showError(err?.message || String(err));
  }
});
