/**
 * Overlay renderer + Instagram observer.
 * Captures posts in the Saved tab and when Save is clicked while browsing,
 * displays AI analysis (or pending/preview state), lets the user edit notes/tags/collection,
 * click Re-analyze, and click Confirm Move.
 */
(() => {
  const S = () => window.INSTAGRAM_SELECTORS;
  const capturedUrls = new Set();
  const postCacheByUrl = new Map();
  let settingsCache = {
    overlayEnabled: true,
    showFakePreviewWhenPending: true
  };

  function escapeHtml(str) {
    return String(str ?? '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  function buildPreviewFallback(captured) {
    const captionSnippet = (captured.caption || 'No caption extracted yet.').slice(0, 120);
    return {
      status: 'pending_analysis',
      ai_summary: `[Pending / Preview] Captured ${captured.media_type || 'post'} by @${captured.author || 'unknown'}: ${captionSnippet}`,
      tags: captured.hashtags?.length ? captured.hashtags.slice(0, 5) : ['saved', captured.media_type || 'post'],
      why_saved: 'Pending AI analysis — queued on local backend.',
      suggested_collection: captured.existing_collections?.[0] || 'General Saved',
      fact_check_status: 'not_applicable',
      fact_check_results: [],
      signals_mismatch: false,
      signals_mismatch_reason: null
    };
  }

  function statusBadgeClass(status) {
    if (status === 'analyzed') return 'spo-badge-analyzed';
    if (status === 'needs_review') return 'spo-badge-review';
    return 'spo-badge-pending';
  }

  function renderOverlay(container, postData, articleEl) {
    if (!settingsCache.overlayEnabled) return;
    let panel = container.querySelector(':scope > .spo-overlay');
    if (!panel) {
      panel = document.createElement('div');
      panel.className = 'spo-overlay';
      if (container === document.body) {
        panel.classList.add('spo-floating');
      }
      container.appendChild(panel);
    }

    const preview = buildPreviewFallback(postData);
    const display =
      postData.ai_summary || !settingsCache.showFakePreviewWhenPending
        ? postData
        : {
            ...preview,
            ...postData,
            ai_summary: postData.ai_summary || preview.ai_summary,
            why_saved: postData.why_saved || preview.why_saved,
            suggested_collection: postData.suggested_collection || preview.suggested_collection,
            tags: postData.tags && postData.tags.length ? postData.tags : preview.tags
          };

    const tags = (display.user_tags && display.user_tags.length ? display.user_tags : display.tags) || [];
    const suggestedCol = display.final_collection || display.suggested_collection || '';
    const factStatus = display.fact_check_status || 'not_applicable';

    const factHtml = (display.fact_check_results || [])
      .map((fc) => {
        const verdictClass =
          fc.verdict === 'supported'
            ? 'spo-badge-supported'
            : fc.verdict === 'disputed'
            ? 'spo-badge-disputed'
            : 'spo-badge-unverifiable';
        const links = (fc.sources || [])
          .slice(0, 3)
          .map((src) => window.SPOUrlUtils.renderFactCheckSourceHtml(src, escapeHtml))
          .join(' · ');
        return `
          <div class="spo-fact-item">
            <span class="spo-badge ${verdictClass}">${escapeHtml(fc.verdict)}</span>
            <span>${escapeHtml(fc.claim)}</span>
            ${links ? `<div style="margin-top:4px;">Sources: ${links}</div>` : ''}
          </div>
        `;
      })
      .join('');

    panel.innerHTML = `
      <div class="spo-header">
        <span class="spo-title">Saved Posts Organizer</span>
        <div class="spo-badges">
          <span class="spo-badge ${statusBadgeClass(display.status)}">${escapeHtml(display.status || 'pending_analysis')}</span>
          <span class="spo-badge">Fact-check: ${escapeHtml(factStatus)}</span>
          ${display.unavailable_layers && display.unavailable_layers.length ? `<span class="spo-badge spo-badge-pending">Incomplete media</span>` : ''}
          ${display.signals_mismatch ? '<span class="spo-badge spo-badge-mismatch">Signals mismatch</span>' : ''}
        </div>
      </div>

      ${
        display.signals_mismatch
          ? `<div class="spo-mismatch-box"><strong>Signals mismatch:</strong> ${escapeHtml(
              display.signals_mismatch_reason || 'Caption, visuals, speech, or OCR appear to disagree.'
            )}</div>`
          : ''
      }

      <div class="spo-section">
        <div class="spo-label">AI Summary</div>
        <div>${escapeHtml(display.ai_summary || 'Pending analysis...')}</div>
      </div>

      <div class="spo-section">
        <div class="spo-label">Why you probably saved this</div>
        <div>${escapeHtml(display.why_saved || 'Pending analysis...')}</div>
      </div>

      <div class="spo-section">
        <div class="spo-label">Tags</div>
        <div class="spo-tags">
          ${tags.length ? tags.map((t) => `<span class="spo-tag">#${escapeHtml(t)}</span>`).join('') : '<span class="spo-tag">none</span>'}
        </div>
      </div>

      ${factHtml ? `<div class="spo-section"><div class="spo-label">Fact-Check Assistant (Sources — independent of your note)</div>${factHtml}</div>` : ''}

      <div class="spo-section">
        <div class="spo-label">Edit Reason</div>
        <input class="spo-input spo-field-reason" type="text" value="${escapeHtml(display.user_reason || display.why_saved || '')}" placeholder="Why did you save this?" />
      </div>

      <div class="spo-section">
        <div class="spo-label">Your Note</div>
        <textarea class="spo-textarea spo-field-note" placeholder="Add personal notes or context...">${escapeHtml(display.user_note || '')}</textarea>
      </div>

      <div class="spo-section">
        <div class="spo-label">Tags (comma-separated)</div>
        <input class="spo-input spo-field-tags" type="text" value="${escapeHtml(tags.join(', '))}" />
      </div>

      <div class="spo-section">
        <div class="spo-label">Collection (Suggested: ${escapeHtml(display.suggested_collection || 'None')})</div>
        <input class="spo-input spo-field-collection" type="text" value="${escapeHtml(suggestedCol)}" placeholder="Collection name" />
      </div>

      <div class="spo-actions">
        <button class="spo-btn spo-btn-secondary spo-btn-save" type="button">Save Edits</button>
        <button class="spo-btn spo-btn-primary spo-btn-reanalyze" type="button">Re-analyze</button>
        <button class="spo-btn spo-btn-confirm spo-btn-move" type="button" ${display.move_confirmed ? 'disabled' : ''}>
          ${display.move_confirmed ? 'Moved ✓' : 'Confirm Move'}
        </button>
      </div>
      <div class="spo-status-msg"></div>
    `;

    const statusMsg = panel.querySelector('.spo-status-msg');
    const getEdits = () => ({
      user_reason: panel.querySelector('.spo-field-reason').value.trim() || null,
      user_note: panel.querySelector('.spo-field-note').value.trim() || null,
      user_tags: panel
        .querySelector('.spo-field-tags')
        .value.split(',')
        .map((s) => s.trim().replace(/^#/, ''))
        .filter(Boolean),
      final_collection: panel.querySelector('.spo-field-collection').value.trim() || null
    });

    panel.querySelector('.spo-btn-save').addEventListener('click', async () => {
      if (!postData.id) {
        statusMsg.textContent = 'Backend offline or post not yet registered.';
        return;
      }
      statusMsg.textContent = 'Saving edits...';
      const resp = await chrome.runtime.sendMessage({
        type: 'UPDATE_POST',
        postId: postData.id,
        payload: { ...getEdits(), reanalyze: false }
      });
      if (resp?.ok) {
        postCacheByUrl.set(resp.data.url, resp.data);
        renderOverlay(container, resp.data, articleEl);
        panel.querySelector('.spo-status-msg').textContent = 'Saved edits + correction history.';
      } else {
        statusMsg.textContent = `Save failed: ${resp?.error || 'unknown error'}`;
      }
    });

    panel.querySelector('.spo-btn-reanalyze').addEventListener('click', async () => {
      if (!postData.id) {
        statusMsg.textContent = 'Backend offline or post not yet registered.';
        return;
      }
      statusMsg.textContent = 'Saving edits and queueing re-analysis...';
      const resp = await chrome.runtime.sendMessage({
        type: 'UPDATE_POST',
        postId: postData.id,
        payload: { ...getEdits(), reanalyze: true }
      });
      if (resp?.ok) {
        postCacheByUrl.set(resp.data.url, resp.data);
        renderOverlay(container, resp.data, articleEl);
        panel.querySelector('.spo-status-msg').textContent = 'Queued for re-analysis.';
        pollPostUntilAnalyzed(resp.data.id, container, articleEl);
      } else {
        statusMsg.textContent = `Re-analyze failed: ${resp?.error || 'unknown error'}`;
      }
    });

    panel.querySelector('.spo-btn-move').addEventListener('click', async () => {
      const col = panel.querySelector('.spo-field-collection').value.trim();
      if (!postData.id) {
        statusMsg.textContent = 'Backend offline or post not yet registered.';
        return;
      }
      if (!col) {
        statusMsg.textContent = 'Enter a collection name before confirming move.';
        return;
      }
      statusMsg.textContent = `Confirming move to "${col}"...`;
      const result = await window.SPOMover.confirmAndMovePost({
        postId: postData.id,
        collectionName: col,
        articleEl
      });
      if (result.ok && result.post) {
        postCacheByUrl.set(result.post.url, result.post);
        renderOverlay(container, result.post, articleEl);
        panel.querySelector('.spo-status-msg').textContent = result.message;
      } else {
        statusMsg.textContent = result.message || 'Move confirmation failed.';
      }
    });
  }

  async function pollPostUntilAnalyzed(postId, container, articleEl, attempts = 0) {
    if (attempts > 15) return;
    setTimeout(async () => {
      const resp = await chrome.runtime.sendMessage({ type: 'GET_POST', postId });
      if (!resp?.ok || !resp.data) return;
      postCacheByUrl.set(resp.data.url, resp.data);
      renderOverlay(container, resp.data, articleEl);
      if (resp.data.status === 'pending_analysis' || resp.data.status === 'analyzing') {
        pollPostUntilAnalyzed(postId, container, articleEl, attempts + 1);
      }
    }, 2500);
  }

  async function captureAndRender(captured, container, articleEl) {
    const resp = await chrome.runtime.sendMessage({ type: 'CAPTURE_POST', payload: captured });
    if (resp?.ok && resp.data) {
      postCacheByUrl.set(resp.data.url, resp.data);
      renderOverlay(container, resp.data, articleEl);
      if (resp.data.status === 'pending_analysis' || resp.data.status === 'analyzing') {
        pollPostUntilAnalyzed(resp.data.id, container, articleEl);
      }
    } else {
      // Backend offline fallback so overlay still works in Milestone 2 preview mode
      renderOverlay(container, captured, articleEl);
    }
  }

  function scanVisiblePosts() {
    const isSavedPage = window.location.pathname.includes('/saved');
    const articles = document.querySelectorAll(S().postArticle);
    articles.forEach(async (article) => {
      const captured = window.SPOExtractor.extractFromArticle(article, isSavedPage ? 'saved_tab' : 'modal_view');
      if (!captured.url) return;

      if (!isSavedPage) {
        // Outside /saved/, attach overlay if this post was already captured/saved (e.g., modal opened from /saved/)
        if (article.querySelector('.spo-overlay')) return;
        const knownResp = capturedUrls.has(captured.url)
          ? await chrome.runtime.sendMessage({ type: 'GET_POST_BY_URL', url: captured.url })
          : null;
        if (!knownResp?.ok && !capturedUrls.has(captured.url)) {
          return;
        }
        captureAndRender(captured, article, article);
        return;
      }

      if (capturedUrls.has(captured.url)) return;
      capturedUrls.add(captured.url);
      captureAndRender(captured, article, article);
    });

    if (isSavedPage) {
      document.querySelectorAll(S().savedGridLinks).forEach((linkEl) => {
        const captured = window.SPOExtractor.extractFromSavedGridLink(linkEl);
        if (!captured.url || capturedUrls.has(captured.url)) return;
        capturedUrls.add(captured.url);
        chrome.runtime.sendMessage({ type: 'CAPTURE_POST', payload: captured });
      });
    }
  }

  function hookSaveButtonClicks() {
    document.addEventListener(
      'click',
      (evt) => {
        const target = evt.target;
        if (!(target instanceof Element)) return;
        const matchedSave = S().saveButton.some((sel) => {
          try {
            return Boolean(target.closest(sel) || target.querySelector?.(sel));
          } catch (_e) {
            return false;
          }
        });
        if (!matchedSave) return;

        const article = target.closest(S().postArticle);
        const container = article || document.body;
        const captured = article
          ? window.SPOExtractor.extractFromArticle(article, 'save_click')
          : {
              url: window.SPOExtractor.normalizePostUrl(window.location.href),
              platform: 'instagram',
              source: 'save_click',
              media_type: 'unknown'
            };

        setTimeout(() => {
          captureAndRender(captured, container, article);
        }, 350);
      },
      true
    );
  }

  async function init() {
    const resp = await chrome.runtime.sendMessage({ type: 'GET_SETTINGS' });
    if (resp?.ok && resp.data) {
      settingsCache = resp.data;
    }
    hookSaveButtonClicks();
    scanVisiblePosts();

    const observer = new MutationObserver(() => {
      scanVisiblePosts();
    });
    observer.observe(document.body, { childList: true, subtree: true });
  }

  init();
})();
