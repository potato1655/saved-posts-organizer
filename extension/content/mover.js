/**
 * Semi-automatic collection mover.
 * NEVER auto-scrolls, NEVER bulk-clicks, and ONLY acts after explicit user click on "Confirm Move".
 * Uses small human-like delays and enforces daily cap via the background worker.
 */
window.SPOMover = (() => {
  function humanDelay(minMs = 450, maxMs = 950) {
    const ms = Math.floor(minMs + Math.random() * (maxMs - minMs));
    return new Promise((resolve) => setTimeout(resolve, ms));
  }

  function findFirstMatchingElement(root, selectorList) {
    const list = Array.isArray(selectorList) ? selectorList : [selectorList];
    for (const sel of list) {
      try {
        const el = root.querySelector(sel);
        if (el) return el;
      } catch (_e) {
        // Ignore unsupported CSS selectors such as :has on older contexts
      }
    }
    return null;
  }

  /**
   * Attempts to assist moving the currently visible post into `collectionName`
   * ONLY when triggered explicitly by the user's Confirm Move click.
   * Always records the confirmed move on the local backend first (subject to daily cap).
   */
  async function confirmAndMovePost({ postId, collectionName, articleEl }) {
    // Step 1: Confirm with backend & enforce daily cap
    const confirmResp = await chrome.runtime.sendMessage({
      type: 'CONFIRM_MOVE',
      postId,
      payload: {
        collection_name: collectionName,
        confirmed_by_user: true
      }
    });

    if (!confirmResp || !confirmResp.ok) {
      return {
        ok: false,
        domMoved: false,
        message: confirmResp?.error || 'Failed to confirm move with backend.'
      };
    }

    // Step 2: Try semi-automatic Instagram UI interaction on the current post only
    const S = window.INSTAGRAM_SELECTORS;
    const scope = articleEl || document;
    let domMoved = false;
    let domNote = `Confirmed "${collectionName}" in backend.`;

    try {
      await humanDelay(400, 800);
      const saveSvg = findFirstMatchingElement(scope, S.saveButton);
      const saveBtn = saveSvg ? saveSvg.closest('button, div[role="button"]') : null;
      if (saveBtn) {
        // Look for an already-open collection dialog or open save options gently
        let dialog = document.querySelector(S.postModalDialog);
        if (!dialog && saveSvg.getAttribute('aria-label') === 'Save') {
          saveBtn.click();
          await humanDelay(650, 1100);
        }

        // Check if a collection picker option matching collectionName is present
        const candidates = Array.from(document.querySelectorAll(S.collectionOptionByText));
        const match = candidates.find(
          (el) => (el.textContent || '').trim().toLowerCase() === collectionName.trim().toLowerCase()
        );
        if (match) {
          await humanDelay(350, 700);
          const clickable = match.closest('div[role="button"], button') || match;
          clickable.click();
          domMoved = true;
          domNote = `Confirmed and selected collection "${collectionName}" in Instagram UI.`;
        } else {
          domNote = `Confirmed "${collectionName}" in backend. Open Instagram's collection picker on this post to finalize UI move if not visible.`;
        }
      }
    } catch (err) {
      domNote = `Confirmed "${collectionName}" in backend (UI assist skipped: ${err.message}).`;
    }

    return {
      ok: true,
      domMoved,
      post: confirmResp.data,
      moveStats: confirmResp.moveStats,
      message: domNote
    };
  }

  return {
    confirmAndMovePost,
    humanDelay
  };
})();
