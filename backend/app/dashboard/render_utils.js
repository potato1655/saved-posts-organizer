(function (root, factory) {
  const api = factory();
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  }
  if (root) {
    root.DashboardUtils = api;
  }
})(typeof window !== "undefined" ? window : globalThis, function () {
  "use strict";

  const SESSION_TOKEN_KEY = "saved_posts_dashboard_token";

  const STAGE_STATUS_META = {
    pending: { label: "Waiting", badgeClass: "stage-pending", symbol: "○" },
    running: { label: "Running", badgeClass: "stage-running", symbol: "◉" },
    completed: { label: "Completed", badgeClass: "stage-completed", symbol: "✓" },
    partial: { label: "Partial", badgeClass: "stage-partial", symbol: "◐" },
    skipped: { label: "Skipped", badgeClass: "stage-skipped", symbol: "↷" },
    unavailable: { label: "Unavailable", badgeClass: "stage-unavailable", symbol: "⊘" },
    failed: { label: "Failed", badgeClass: "stage-failed", symbol: "✕" },
  };

  const POST_STATUS_LABELS = {
    pending_analysis: "Pending",
    analyzing: "Analyzing",
    analyzed: "Analyzed",
    needs_review: "Needs Review",
    failed: "Failed",
    moved: "Moved",
  };

  const PLATFORM_LABELS = {
    instagram: "Instagram",
    x: "X (Twitter)",
    twitter: "X (Twitter)",
  };

  function formatPlatform(platform) {
    const key = String(platform || "unknown").toLowerCase().trim();
    return PLATFORM_LABELS[key] || (key ? key.charAt(0).toUpperCase() + key.slice(1) : "Unknown");
  }

  function safeHttpUrl(rawUrl) {
    if (typeof rawUrl !== "string") return null;
    const trimmed = rawUrl.trim();
    if (!trimmed) return null;
    try {
      const parsed = new URL(trimmed);
      if (parsed.protocol === "http:" || parsed.protocol === "https:") {
        return parsed.toString();
      }
      return null;
    } catch (_err) {
      return null;
    }
  }

  function formatTimestamp(value) {
    if (!value || typeof value !== "string") return "—";
    const ms = Date.parse(value);
    if (Number.isNaN(ms)) return value;
    const d = new Date(ms);
    return d.toLocaleString(undefined, {
      month: "short",
      day: "numeric",
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
    });
  }

  function formatConfidence(value) {
    if (typeof value !== "number" || Number.isNaN(value)) return "—";
    const pct = Math.round(Math.max(0, Math.min(1, value)) * 100);
    return `${value.toFixed(2)} (${pct}%)`;
  }

  function formatPostStatus(status) {
    return POST_STATUS_LABELS[status] || status || "Unknown";
  }

  function computeBudgetState(budget) {
    if (!budget || typeof budget !== "object") {
      return {
        level: "unknown",
        message: "Budget telemetry unavailable.",
        requestPct: 0,
        tokenPct: 0,
      };
    }
    const reqUsed = Number(budget.monthly_requests_used || 0);
    const reqCap = Number(budget.monthly_request_budget || 0);
    const tokUsed = Number(budget.monthly_tokens_used || 0);
    const tokCap = Number(budget.monthly_token_budget || 0);

    const requestPct =
      typeof budget.request_pct === "number"
        ? budget.request_pct
        : reqCap > 0
          ? Math.round((reqUsed / reqCap) * 1000) / 10
          : 0;
    const tokenPct =
      typeof budget.token_pct === "number"
        ? budget.token_pct
        : tokCap > 0
          ? Math.round((tokUsed / tokCap) * 1000) / 10
          : 0;

    const maxPct = Math.max(requestPct, tokenPct);
    const warning = budget.budget_warning;

    if (warning === "exceeded" || budget.llm_budget_remaining === false || maxPct >= 100) {
      return {
        level: "exceeded",
        message: "Monthly AI budget exhausted. New cloud LLM calls will be queued or fall back to local Ollama.",
        requestPct,
        tokenPct,
      };
    }
    if (warning === "approaching_limit" || maxPct >= 80) {
      return {
        level: "approaching",
        message: `Approaching monthly AI budget limit (${maxPct.toFixed(1)}% used).`,
        requestPct,
        tokenPct,
      };
    }
    return {
      level: "ok",
      message: "Within monthly AI processing budget.",
      requestPct,
      tokenPct,
    };
  }

  function buildPipelineStageViewModels(progress) {
    if (!progress || !Array.isArray(progress.stages)) {
      return [];
    }
    const currentStage = progress.current_stage || null;
    return progress.stages.map((stage) => {
      const rawStatus = typeof stage.status === "string" ? stage.status : "pending";
      const meta = STAGE_STATUS_META[rawStatus] || STAGE_STATUS_META.pending;
      const isCurrent = Boolean(
        currentStage && stage.key === currentStage && rawStatus === "running"
      );
      return {
        key: String(stage.key || ""),
        label: String(stage.label || stage.key || "Stage"),
        status: rawStatus,
        statusLabel: meta.label,
        badgeClass: meta.badgeClass,
        symbol: meta.symbol,
        isCurrent,
        startedAt: stage.started_at || null,
        completedAt: stage.completed_at || null,
        detail: typeof stage.detail === "string" ? stage.detail : "",
      };
    });
  }

  function buildPostsQueryParams(state) {
    const params = new URLSearchParams();
    const status = state && state.status ? String(state.status) : "all";
    const platform = state && state.platform ? String(state.platform) : "all";
    const q = state && state.q ? String(state.q).trim() : "";
    const page = state && state.page ? Math.max(1, Number(state.page) || 1) : 1;
    const pageSize =
      state && state.pageSize ? Math.max(1, Math.min(100, Number(state.pageSize) || 20)) : 20;

    params.set("status", status);
    if (platform && platform !== "all") {
      params.set("platform", platform);
    }
    if (q) {
      params.set("q", q);
    }
    params.set("page", String(page));
    params.set("page_size", String(pageSize));
    return params.toString();
  }

  function buildJobsQueryParams(state) {
    const params = new URLSearchParams();
    const status = state && state.status ? String(state.status) : "all";
    const page = state && state.page ? Math.max(1, Number(state.page) || 1) : 1;
    const pageSize =
      state && state.pageSize ? Math.max(1, Math.min(100, Number(state.pageSize) || 25)) : 25;

    params.set("status", status);
    params.set("page", String(page));
    params.set("page_size", String(pageSize));
    return params.toString();
  }

  function createTokenStore(storage) {
    const backing =
      storage ||
      (typeof window !== "undefined" && window.sessionStorage
        ? window.sessionStorage
        : null);

    return {
      get() {
        if (!backing) return "";
        try {
          return String(backing.getItem(SESSION_TOKEN_KEY) || "").trim();
        } catch (_err) {
          return "";
        }
      },
      set(token) {
        if (!backing) return;
        const clean = String(token || "").trim();
        if (!clean) {
          backing.removeItem(SESSION_TOKEN_KEY);
        } else {
          backing.setItem(SESSION_TOKEN_KEY, clean);
        }
      },
      clear() {
        if (!backing) return;
        try {
          backing.removeItem(SESSION_TOKEN_KEY);
        } catch (_err) {
          // ignore
        }
      },
      hasToken() {
        return Boolean(this.get());
      },
    };
  }

  function createEl(doc, tag, opts) {
    const el = doc.createElement(tag);
    if (!opts) return el;
    if (opts.className) el.className = opts.className;
    if (opts.text !== undefined && opts.text !== null) {
      el.textContent = String(opts.text);
    }
    if (opts.attrs && typeof opts.attrs === "object") {
      for (const [k, v] of Object.entries(opts.attrs)) {
        if (v !== undefined && v !== null) {
          el.setAttribute(k, String(v));
        }
      }
    }
    if (Array.isArray(opts.children)) {
      for (const child of opts.children) {
        if (child) el.appendChild(child);
      }
    }
    return el;
  }

  function renderSafeLink(doc, rawUrl, label, className) {
    const verified = safeHttpUrl(rawUrl);
    if (verified) {
      return createEl(doc, "a", {
        className: className || "safe-link",
        text: label || verified,
        attrs: {
          href: verified,
          target: "_blank",
          rel: "noopener noreferrer",
        },
      });
    }
    return createEl(doc, "span", {
      className: "unsafe-link",
      text: label ? `${label} (${String(rawUrl || "invalid URL")})` : String(rawUrl || "—"),
      attrs: { title: "Blocked non-HTTP(S) or invalid URL" },
    });
  }

  function renderEmptyState(doc, container, title, detail) {
    container.textContent = "";
    container.appendChild(
      createEl(doc, "div", {
        className: "empty-state",
        children: [
          createEl(doc, "p", { className: "empty-title", text: title }),
          detail ? createEl(doc, "p", { className: "empty-detail", text: detail }) : null,
        ],
      })
    );
  }

  function renderPipelineMap(doc, container, progress) {
    container.textContent = "";
    const stages = buildPipelineStageViewModels(progress);
    if (!stages.length) {
      renderEmptyState(
        doc,
        container,
        "Pipeline telemetry unavailable",
        "No persisted stage history has been recorded for this post yet."
      );
      return;
    }

    const sourceNote = progress.legacy_inferred
      ? "Legacy DB inference (no stage execution log or Phase 2B.1 checkpoint)"
      : "Stage execution log (reusable checkpoints planned in Phase 2B.1)";

    const header = createEl(doc, "div", {
      className: "pipeline-header",
      children: [
        createEl(doc, "span", {
          className: "pipeline-current-label",
          text: `Current stage: ${progress.current_stage || "complete"}`,
        }),
        createEl(doc, "span", {
          className: "pipeline-updated",
          text: `${sourceNote} • Updated ${formatTimestamp(progress.updated_at)}`,
        }),
      ],
    });
    container.appendChild(header);

    const list = createEl(doc, "ol", {
      className: "pipeline-stages",
      attrs: { "aria-label": "Analysis pipeline stages" },
    });

    stages.forEach((stage, idx) => {
      const li = createEl(doc, "li", {
        className: `pipeline-stage ${stage.badgeClass}${stage.isCurrent ? " is-current" : ""}`,
        attrs: { "data-stage-key": stage.key, "data-stage-status": stage.status },
      });

      const marker = createEl(doc, "div", {
        className: "stage-marker",
        text: stage.symbol,
        attrs: { "aria-hidden": "true" },
      });

      const titleRow = createEl(doc, "div", {
        className: "stage-title-row",
        children: [
          createEl(doc, "span", {
            className: "stage-index",
            text: `${idx + 1}.`,
          }),
          createEl(doc, "span", {
            className: "stage-label",
            text: stage.label,
          }),
          createEl(doc, "span", {
            className: `status-pill ${stage.badgeClass}`,
            text: stage.statusLabel,
          }),
        ],
      });

      const detailEl = createEl(doc, "p", {
        className: "stage-detail",
        text: stage.detail || "No stage detail recorded.",
      });

      const timingText = stage.completedAt
        ? `Started ${formatTimestamp(stage.startedAt)} • Finished ${formatTimestamp(stage.completedAt)}`
        : stage.startedAt
          ? `Started ${formatTimestamp(stage.startedAt)}`
          : "Not started";

      const timingEl = createEl(doc, "div", {
        className: "stage-timing",
        text: timingText,
      });

      const body = createEl(doc, "div", {
        className: "stage-body",
        children: [titleRow, detailEl, timingEl],
      });

      li.appendChild(marker);
      li.appendChild(body);
      list.appendChild(li);
    });

    container.appendChild(list);
  }

  return {
    SESSION_TOKEN_KEY,
    STAGE_STATUS_META,
    safeHttpUrl,
    formatTimestamp,
    formatConfidence,
    formatPostStatus,
    formatPlatform,
    computeBudgetState,
    buildPipelineStageViewModels,
    buildPostsQueryParams,
    buildJobsQueryParams,
    createTokenStore,
    createEl,
    renderSafeLink,
    renderEmptyState,
    renderPipelineMap,
  };
});
