(function (root, factory) {
  const utils =
    typeof module !== "undefined" && module.exports && typeof require === "function"
      ? require("./render_utils.js")
      : root.DashboardUtils;
  const api = factory(utils);
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  }
  if (root) {
    root.DashboardApp = api;
  }
})(typeof window !== "undefined" ? window : globalThis, function (Utils) {
  "use strict";

  const POLL_INTERVAL_MS = 2500;

  function statusPillClass(status) {
    switch (status) {
      case "analyzed":
      case "completed":
      case "moved":
      case "ok":
      case "success":
        return "status-pill status-ok";
      case "analyzing":
      case "running":
        return "status-pill status-info";
      case "pending_analysis":
      case "needs_review":
      case "retry_wait":
      case "queued":
      case "partial":
      case "partially_checked":
      case "degraded":
      case "rate_limited":
      case "deferred":
        return "status-pill status-warn";
      case "failed":
      case "error":
      case "unavailable":
        return "status-pill status-danger";
      default:
        return "status-pill status-neutral";
    }
  }

  function createDashboardController(env) {
    const win = env.window;
    const doc = env.document;
    const fetchFn = env.fetch;
    const confirmFn = env.confirm || ((msg) => (win.confirm ? win.confirm(msg) : false));
    const urlApi = env.URL || (win && win.URL) || null;
    const tokenStore = Utils.createTokenStore(env.sessionStorage || (win && win.sessionStorage));

    const state = {
      activeView: "overview",
      postsStatus: "all",
      postsPlatform: "all",
      postsQuery: "",
      postsPage: 1,
      postsPageSize: 25,
      queueStatus: "all",
      queuePage: 1,
      queuePageSize: 25,
      selectedPostId: null,
      isRefreshing: false,
      pollTimer: null,
      searchDebounce: null,
      connected: false,
      lastRefreshIso: null,
      authMethod: null,
      csrfToken: null,
      blobUrls: new Map(),
      latestSummary: null,
    };

    function hasAuth() {
      return Boolean(state.authMethod === "session_cookie" || tokenStore.hasToken());
    }

    const $ = (id) => doc.getElementById(id);

    function revokeAllBlobs() {
      if (!urlApi || typeof urlApi.revokeObjectURL !== "function") {
        state.blobUrls.clear();
        return;
      }
      for (const blobUrl of state.blobUrls.values()) {
        try {
          urlApi.revokeObjectURL(blobUrl);
        } catch (_err) {
          // ignore
        }
      }
      state.blobUrls.clear();
    }

    function setConnectionStatus(kind, label) {
      const badge = $("connection-badge");
      if (!badge) return;
      badge.className = `status-pill ${kind}`;
      badge.textContent = label;
    }

    function setOfflineBanner(visible, message) {
      const banner = $("offline-banner");
      const text = $("offline-banner-text");
      if (!banner) return;
      banner.hidden = !visible;
      if (text && message) {
        text.textContent = message;
      }
    }

    function updateRefreshTimestamp() {
      const label = $("last-refresh-label");
      if (!label) return;
      label.textContent = state.lastRefreshIso
        ? `Synced ${Utils.formatTimestamp(state.lastRefreshIso)}`
        : "Not synced";
    }

    function showAuthGate(errorMessage) {
      stopPolling();
      revokeAllBlobs();
      const authPanel = $("auth-panel");
      const workspace = $("dashboard-workspace");
      const logoutBtn = $("logout-btn");
      const errEl = $("auth-error");
      if (authPanel) authPanel.hidden = false;
      if (workspace) workspace.hidden = true;
      if (logoutBtn) logoutBtn.hidden = true;
      setConnectionStatus("status-warn", "Auth Required");
      setOfflineBanner(false);
      if (errEl) {
        errEl.textContent = errorMessage || "";
        errEl.hidden = !errorMessage;
      }
    }

    function showWorkspace() {
      const authPanel = $("auth-panel");
      const workspace = $("dashboard-workspace");
      const logoutBtn = $("logout-btn");
      const errEl = $("auth-error");
      if (authPanel) authPanel.hidden = true;
      if (workspace) workspace.hidden = false;
      if (logoutBtn) logoutBtn.hidden = false;
      if (errEl) errEl.hidden = true;
    }

    async function apiFetchJson(path, options) {
      if (!hasAuth()) {
        const authErr = new Error("Dashboard authentication required");
        authErr.status = 401;
        throw authErr;
      }
      const opts = Object.assign({ credentials: "same-origin" }, options || {});
      const headers = Object.assign({}, opts.headers || {});
      const token = tokenStore.get();
      if (state.authMethod !== "session_cookie" && token) {
        headers.Authorization = `Bearer ${token}`;
      }
      const method = String(opts.method || "GET").toUpperCase();
      if (
        state.authMethod === "session_cookie" &&
        state.csrfToken &&
        ["POST", "PATCH", "PUT", "DELETE"].includes(method)
      ) {
        headers["X-CSRF-Token"] = state.csrfToken;
      }
      opts.headers = headers;

      const response = await fetchFn(path, opts);
      if (response.status === 401 || response.status === 403) {
        const err = new Error("Unauthorized or CSRF validation failed.");
        err.status = response.status;
        throw err;
      }
      if (!response.ok) {
        let detail = `HTTP ${response.status}`;
        try {
          const payload = await response.json();
          if (payload && payload.detail) detail = String(payload.detail);
        } catch (_err) {
          // ignore
        }
        const err = new Error(detail);
        err.status = response.status;
        throw err;
      }
      return response.json();
    }

    async function checkSessionStatus() {
      try {
        const resp = await fetchFn("/dashboard/api/auth/session", {
          credentials: "same-origin",
        });
        if (!resp.ok) return false;
        const data = await resp.json();
        if (data && data.authenticated) {
          state.authMethod = data.auth_method || "session_cookie";
          state.csrfToken = data.csrf_token || null;
          return true;
        }
      } catch (_err) {
        // offline or unavailable
      }
      return false;
    }

    async function loadThumbnailIntoImg(postId, imgEl) {
      if (!hasAuth() || !imgEl) return;
      if (state.blobUrls.has(postId)) {
        imgEl.src = state.blobUrls.get(postId);
        return;
      }
      try {
        const headers = {};
        const token = tokenStore.get();
        if (state.authMethod !== "session_cookie" && token) {
          headers.Authorization = `Bearer ${token}`;
        }
        const resp = await fetchFn(`/dashboard/api/posts/${encodeURIComponent(postId)}/thumbnail`, {
          credentials: "same-origin",
          headers,
        });
        if (!resp.ok) return;
        const blob = await resp.blob();
        if (!urlApi || typeof urlApi.createObjectURL !== "function") return;
        const objUrl = urlApi.createObjectURL(blob);
        state.blobUrls.set(postId, objUrl);
        imgEl.src = objUrl;
      } catch (_err) {
        // leave placeholder
      }
    }

    function setActiveView(viewName) {
      state.activeView = viewName;
      doc.querySelectorAll(".nav-tab").forEach((btn) => {
        const active = btn.getAttribute("data-view") === viewName;
        btn.classList.toggle("is-active", active);
        btn.setAttribute("aria-selected", active ? "true" : "false");
      });
      ["overview", "posts", "queue", "inspector"].forEach((name) => {
        const section = $(`view-${name}`);
        if (!section) return;
        section.hidden = name !== viewName;
        section.classList.toggle("is-active", name === viewName);
      });
    }

    function renderKvGrid(container, items) {
      if (!container) return;
      container.textContent = "";
      items.forEach(([k, v]) => {
        container.appendChild(
          Utils.createEl(doc, "div", {
            className: "kv-item",
            children: [
              Utils.createEl(doc, "span", { className: "kv-key", text: k }),
              Utils.createEl(doc, "span", { className: "kv-val", text: String(v) }),
            ],
          })
        );
      });
    }

    function renderProcessingControls(processing, sys) {
      const proc = processing || {};
      const statePill = $("processing-state-pill");
      const detailEl = $("processing-state-detail");
      const pauseBtn = $("worker-pause-btn");
      const resumeBtn = $("worker-resume-btn");
      const clearBtn = $("clear-suspension-btn");

      const pState = proc.state || "normal";
      if (statePill) {
        if (pState === "normal") {
          statePill.className = "status-pill status-ok";
          statePill.textContent = proc.label || "Running Normally";
        } else if (pState === "manually_paused") {
          statePill.className = "status-pill status-warn";
          statePill.textContent = proc.label || "Analysis Paused";
        } else if (pState === "provider_suspended") {
          statePill.className = "status-pill status-danger";
          statePill.textContent = proc.label || "Provider Suspended";
        } else {
          statePill.className = "status-pill status-neutral";
          statePill.textContent = proc.label || "Worker Disabled";
        }
      }

      if (detailEl) {
        const parts = [];
        if (proc.reason) parts.push(proc.reason);
        if (proc.blocking_suspension) {
          const s = proc.blocking_suspension;
          if (s.requires_manual_action) {
            parts.push("Manual action required before retry");
          } else if (s.suspended_until) {
            parts.push(`Earliest retry: ${Utils.formatTimestamp(s.suspended_until)}`);
          }
        }
        if (proc.hard_override && proc.manual_paused) {
          parts.push("(Persisted manual pause also set)");
        }
        detailEl.textContent = parts.join(" • ") || "Background worker eligible to process queued jobs.";
      }

      const isManualPaused = Boolean(proc.manual_paused);
      if (pauseBtn) {
        pauseBtn.hidden = isManualPaused;
      }
      if (resumeBtn) {
        resumeBtn.hidden = !isManualPaused;
        resumeBtn.disabled = false;
        resumeBtn.title = proc.hard_override
          ? "Clears persisted pause; ENABLE_BACKGROUND_WORKER=false still prevents dispatch"
          : "";
      }
      if (clearBtn) {
        const blocking = proc.blocking_suspension || null;
        clearBtn.hidden = !blocking;
        if (blocking) {
          clearBtn.setAttribute("data-provider", blocking.provider || "gemini");
        }
      }
    }

    function renderOverview(summary) {
      state.latestSummary = summary;
      renderProcessingControls(summary.processing || {}, summary.system || {});
      const counts = summary.post_counts || {};
      const cardsRoot = $("overview-post-cards");
      if (cardsRoot) {
        cardsRoot.querySelectorAll("[data-metric]").forEach((el) => {
          const key = el.getAttribute("data-metric");
          el.textContent = String(counts[key] ?? 0);
        });
      }

      const jobCounts = summary.job_counts || {};
      renderKvGrid($("queue-health-grid"), [
        ["Queue Depth", jobCounts.queue_depth ?? 0],
        ["Queued Jobs", jobCounts.queued ?? 0],
        ["Running Jobs", jobCounts.running ?? 0],
        ["Retry Waiting", jobCounts.retry_wait ?? 0],
        ["Deferred (Quota)", jobCounts.deferred ?? 0],
        ["Interrupted Leases", jobCounts.stale_running ?? 0],
        ["Recoverable Failures", jobCounts.recoverable_failed ?? 0],
        ["Completed Jobs", jobCounts.completed ?? 0],
        ["Permanently Failed", jobCounts.failed ?? 0],
      ]);

      const sys = summary.system || {};
      const healthPill = $("system-health-pill");
      if (healthPill) {
        healthPill.className = statusPillClass(sys.health || "neutral");
        healthPill.textContent = sys.health === "ok" ? "Backend Healthy" : "Degraded";
      }

      renderKvGrid($("system-runtime-grid"), [
        ["Active Provider Mode", sys.provider_mode || "gemini"],
        ["Background Worker ENV", sys.enable_background_worker === false ? "Disabled Override" : "Enabled"],
        ["Local-Only Mode", sys.local_only_mode ? "Enabled (Offline)" : "Disabled"],
        ["Debug Mode", sys.debug_mode ? "Enabled" : "Disabled"],
        ["Gemini Configured", sys.gemini_configured ? sys.gemini_model : "No"],
        ["Ollama Status", sys.ollama_enabled ? (sys.ollama_model || "Enabled") : "Disabled"],
        ["Incomplete Media Posts", counts.incomplete_media ?? 0],
      ]);

      const budget = summary.budget || {};
      const budgetState = Utils.computeBudgetState(budget);
      const budgetPill = $("budget-pill");
      if (budgetPill) {
        if (budgetState.level === "exceeded") {
          budgetPill.className = "status-pill status-danger";
          budgetPill.textContent = "Exceeded";
        } else if (budgetState.level === "approaching") {
          budgetPill.className = "status-pill status-warn";
          budgetPill.textContent = "Approaching Limit";
        } else {
          budgetPill.className = "status-pill status-ok";
          budgetPill.textContent = "Healthy";
        }
      }

      const budgetAlert = $("budget-alert");
      if (budgetAlert) {
        if (budgetState.level === "approaching" || budgetState.level === "exceeded") {
          budgetAlert.hidden = false;
          budgetAlert.className =
            budgetState.level === "exceeded" ? "banner banner-danger" : "banner banner-warn";
          budgetAlert.textContent = budgetState.message;
        } else {
          budgetAlert.hidden = true;
          budgetAlert.textContent = "";
        }
      }

      const reqLabel = $("budget-req-label");
      const tokLabel = $("budget-tok-label");
      const reqBar = $("budget-req-bar");
      const tokBar = $("budget-tok-bar");
      if (reqLabel) {
        reqLabel.textContent = `${budget.monthly_requests_used ?? 0} / ${budget.monthly_request_budget ?? 0} (${budgetState.requestPct.toFixed(1)}%)`;
      }
      if (tokLabel) {
        tokLabel.textContent = `${budget.monthly_tokens_used ?? 0} / ${budget.monthly_token_budget ?? 0} (${budgetState.tokenPct.toFixed(1)}%)`;
      }
      if (reqBar) {
        reqBar.style.width = `${Math.min(100, budgetState.requestPct)}%`;
        reqBar.className = `progress-fill${budgetState.requestPct >= 100 ? " is-danger" : budgetState.requestPct >= 80 ? " is-warn" : ""}`;
      }
      if (tokBar) {
        tokBar.style.width = `${Math.min(100, budgetState.tokenPct)}%`;
        tokBar.className = `progress-fill${budgetState.tokenPct >= 100 ? " is-danger" : budgetState.tokenPct >= 80 ? " is-warn" : ""}`;
      }

      renderKvGrid($("budget-meta-grid"), [
        ["Cloud Requests Remaining", budget.monthly_requests_remaining ?? 0],
        ["Cloud Tokens Remaining", budget.monthly_tokens_remaining ?? 0],
        ["Local (Ollama) Month", `${budget.local_requests_used ?? 0} req / ${budget.local_tokens_used ?? 0} tok`],
        ["Mock / Offline Month", `${budget.mock_requests_used ?? 0} req / ${budget.mock_tokens_used ?? 0} tok`],
        ["Daily Moves Today", `${budget.daily_moves_used ?? 0} / ${budget.daily_move_cap ?? 0}`],
      ]);

      renderProviderObservability(summary.providers || {});
      renderAdaptiveRouting(summary.adaptive_routing || null, summary.budget || {});
      renderActivityPosts($("recent-posts-list"), summary.recent_captured_posts || []);
      renderActivityJobs($("recent-jobs-list"), summary.recent_completed_jobs || []);
      renderActivityFailures($("recent-failures-list"), summary.recent_failures || []);
    }

    function formatUsageProvenanceLabel(value) {
      switch (String(value || "").trim().toLowerCase()) {
        case "provider_reported":
          return "Provider reported";
        case "partially_estimated":
          return "Partially estimated";
        case "estimated":
          return "Estimated";
        default:
          return "Unknown";
      }
    }

    function renderProviderEventsTable(container, events, showPostColumn) {
      if (!container) return;
      container.textContent = "";
      if (!Array.isArray(events) || !events.length) {
        Utils.renderEmptyState(
          doc,
          container,
          "No provider calls recorded yet",
          "LLM call outcomes, tokens, latency, and rate-limit events will appear here after analysis runs."
        );
        return;
      }

      const table = Utils.createEl(doc, "table", { className: "data-table" });
      table.appendChild(
        Utils.createEl(doc, "thead", {
          children: [
            Utils.createEl(doc, "tr", {
              children: [
                Utils.createEl(doc, "th", { text: "Time" }),
                showPostColumn ? Utils.createEl(doc, "th", { text: "Post" }) : null,
                Utils.createEl(doc, "th", { text: "Operation" }),
                Utils.createEl(doc, "th", { text: "Provider & Model" }),
                Utils.createEl(doc, "th", { text: "Outcome" }),
                Utils.createEl(doc, "th", { text: "Tokens (Recorded Total / Est In)" }),
                Utils.createEl(doc, "th", { text: "Latency / Cooldown / Error" }),
              ],
            }),
          ],
        })
      );

      const tbody = Utils.createEl(doc, "tbody");
      events.forEach((ev) => {
        let postCell = null;
        if (showPostColumn) {
          if (ev.post_id) {
            const btn = Utils.createEl(doc, "button", {
              className: "btn btn-ghost btn-small",
              text: String(ev.post_id).slice(0, 10),
              attrs: { type: "button" },
            });
            btn.addEventListener("click", () => openInspector(ev.post_id));
            postCell = Utils.createEl(doc, "td", { children: [btn] });
          } else {
            postCell = Utils.createEl(doc, "td", { text: "—" });
          }
        }

        const detailParts = [`${ev.duration_ms ?? 0}ms`];
        if (ev.http_status) detailParts.push(`HTTP ${ev.http_status}`);
        if (ev.error_category) detailParts.push(ev.error_category);
        if (ev.retry_after_seconds != null) detailParts.push(`retry ${ev.retry_after_seconds}s`);

        const errChildren = [
          Utils.createEl(doc, "div", { className: "muted-meta", text: detailParts.join(" • ") }),
          ev.sanitized_error
            ? Utils.createEl(doc, "div", { className: "form-error", text: ev.sanitized_error })
            : null,
        ];

        const row = Utils.createEl(doc, "tr", {
          children: [
            Utils.createEl(doc, "td", { text: Utils.formatTimestamp(ev.created_at) }),
            postCell,
            Utils.createEl(doc, "td", { text: ev.operation || "llm_call" }),
            Utils.createEl(doc, "td", {
              children: [
                Utils.createEl(doc, "strong", { text: `${ev.provider} / ${ev.model_id}` }),
                ev.used_fallback
                  ? Utils.createEl(doc, "div", { className: "muted-meta", text: "Fallback call" })
                  : null,
              ],
            }),
            Utils.createEl(doc, "td", {
              children: [
                Utils.createEl(doc, "span", {
                  className: statusPillClass(ev.outcome),
                  text: ev.outcome || "unknown",
                }),
              ],
            }),
            Utils.createEl(doc, "td", {
              text: `${ev.actual_tokens ?? 0} total (${formatUsageProvenanceLabel(ev.usage_provenance)}) / ${ev.estimated_input_tokens ?? 0} est in`,
            }),
            Utils.createEl(doc, "td", { children: errChildren }),
          ],
        });
        tbody.appendChild(row);
      });
      table.appendChild(tbody);
      container.appendChild(table);
    }

    function renderProviderObservability(providers) {
      const cfg = providers.configured || {};
      const limits = providers.configured_provider_limits || {};
      const obs = providers.observed_usage || {};
      const lastSuccess = providers.last_success || null;
      const latestError = providers.latest_error || null;
      const activeCooldowns = Array.isArray(providers.active_cooldowns) ? providers.active_cooldowns : [];

      const modePill = $("provider-mode-pill");
      if (modePill) {
        modePill.className = "status-pill status-neutral";
        modePill.textContent = `Mode: ${cfg.provider_mode || "gemini"}`;
      }

      const cooldownAlert = $("cooldown-alert");
      if (cooldownAlert) {
        if (activeCooldowns.length) {
          const next = activeCooldowns[0];
          cooldownAlert.hidden = false;
          cooldownAlert.textContent =
            `${activeCooldowns.length} job(s) waiting in cooldown/retry backoff. Next retry: ${Utils.formatTimestamp(next.next_run_at)} (${next.reason || "deferred"}).`;
        } else {
          cooldownAlert.hidden = true;
          cooldownAlert.textContent = "";
        }
      }

      renderKvGrid($("provider-config-grid"), [
        ["Configured Provider Mode", cfg.provider_mode || "gemini"],
        ["Primary Gemini Model", cfg.primary_gemini_model || "—"],
        ["Gemini Key Set", cfg.gemini_configured ? "Yes" : "No"],
        [
          "Ollama Status",
          cfg.ollama_enabled
            ? `Enabled (${cfg.ollama_vision_model || "—"} / ${cfg.ollama_text_model || "—"})`
            : "Disabled",
        ],
      ]);

      const fmtWin = (winObj) => {
        if (!winObj) return "0 calls / 0 tokens";
        const gem = (winObj.by_provider && winObj.by_provider.gemini) || null;
        const gemNote = gem ? ` (Gemini: ${gem.calls} calls, ${gem.actual_tokens} tok)` : "";
        return `${winObj.total_calls ?? 0} calls / ${winObj.actual_tokens ?? 0} tok${gemNote}`;
      };
      const fmtLimit = (v, unit) => (v !== null && v !== undefined ? `${v} ${unit}` : "Not configured");

      renderKvGrid($("provider-limits-grid"), [
        ["User Limit: RPM", fmtLimit(limits.rpm_limit, "req/min")],
        ["User Limit: TPM", fmtLimit(limits.tpm_limit, "tok/min")],
        ["User Limit: RPD", fmtLimit(limits.rpd_limit, "req/day")],
        ["Observed RPM/TPM (Last 1m)", fmtWin(obs.last_minute)],
        ["Observed RPD/Tokens (Today UTC)", fmtWin(obs.today_utc)],
        ["Observed Month (UTC)", fmtWin(obs.current_month)],
      ]);

      renderKvGrid($("provider-health-grid"), [
        [
          "Last Successful Call",
          lastSuccess
            ? `${lastSuccess.provider}/${lastSuccess.model_id} • ${Utils.formatTimestamp(lastSuccess.created_at)}`
            : "None recorded",
        ],
        [
          "Latest Error / Category",
          latestError
            ? `${latestError.error_category || latestError.outcome}${latestError.http_status ? ` (HTTP ${latestError.http_status})` : ""}`
            : "None",
        ],
        [
          "Retry / Cooldown Window",
          latestError && latestError.cooldown_until
            ? Utils.formatTimestamp(latestError.cooldown_until)
            : activeCooldowns.length
              ? Utils.formatTimestamp(activeCooldowns[0].next_run_at)
              : "None active",
        ],
      ]);

      const modelsRoot = $("provider-models-table");
      if (modelsRoot) {
        modelsRoot.textContent = "";
        const perModel = Array.isArray(providers.per_provider_model) ? providers.per_provider_model : [];
        if (!perModel.length) {
          Utils.renderEmptyState(
            doc,
            modelsRoot,
            "No model metrics recorded yet",
            "Per-provider and per-model call counts appear once analysis executes."
          );
        } else {
          const table = Utils.createEl(doc, "table", { className: "data-table" });
          table.appendChild(
            Utils.createEl(doc, "thead", {
              children: [
                Utils.createEl(doc, "tr", {
                  children: [
                    Utils.createEl(doc, "th", { text: "Provider / Model" }),
                    Utils.createEl(doc, "th", { text: "Calls" }),
                    Utils.createEl(doc, "th", { text: "OK / 429 / Deferred / Fail" }),
                    Utils.createEl(doc, "th", { text: "Tokens (Recorded Total / Est In)" }),
                  ],
                }),
              ],
            })
          );
          const tbody = Utils.createEl(doc, "tbody");
          perModel.forEach((m) => {
            tbody.appendChild(
              Utils.createEl(doc, "tr", {
                children: [
                  Utils.createEl(doc, "td", {
                    children: [
                      Utils.createEl(doc, "strong", { text: `${m.provider} / ${m.model_id}` }),
                      m.fallback_calls
                        ? Utils.createEl(doc, "div", { className: "muted-meta", text: `${m.fallback_calls} fallback call(s)` })
                        : null,
                    ],
                  }),
                  Utils.createEl(doc, "td", { text: String(m.total_calls ?? 0) }),
                  Utils.createEl(doc, "td", {
                    text: `${m.success_calls ?? 0} / ${m.rate_limited_calls ?? 0} / ${m.deferred_calls ?? 0} / ${m.failed_calls ?? 0}`,
                  }),
                  Utils.createEl(doc, "td", {
                    children: [
                      Utils.createEl(doc, "div", {
                        text: `${m.actual_tokens ?? 0} total / ${m.estimated_input_tokens ?? 0} est in`,
                      }),
                      Utils.createEl(doc, "div", {
                        className: "muted-meta",
                        text: `Provider reported: ${m.provider_reported_calls ?? 0} · Partially estimated: ${m.partially_estimated_calls ?? 0} · Estimated: ${m.estimated_calls ?? 0} · Unknown: ${m.unknown_provenance_calls ?? 0}`,
                      }),
                    ],
                  }),
                ],
              })
            );
          });
          table.appendChild(tbody);
          modelsRoot.appendChild(table);
        }
      }

      renderProviderEventsTable($("provider-events-table"), providers.recent_events || [], true);
    }

    function renderAdaptiveRouting(adaptive, budget) {
      const pill = $("adaptive-routing-pill");
      const grid = $("adaptive-routing-summary-grid");
      const root = $("adaptive-catalog-table");
      if (!pill || !grid || !root) return;
      if (!adaptive) {
        pill.className = "status-pill status-neutral";
        pill.textContent = "Disabled (default)";
        renderKvGrid(grid, []);
        root.textContent = "";
        return;
      }

      const enabled = Boolean(adaptive.enabled);
      pill.className = enabled ? "status-pill status-ok" : "status-pill status-neutral";
      pill.textContent = adaptive.mode_label || (enabled ? "Enabled" : "Disabled (default)");

      const disclaimer = $("adaptive-routing-disclaimer");
      if (disclaimer && adaptive.estimate_disclaimer) {
        disclaimer.textContent = adaptive.estimate_disclaimer;
      }

      const curSel = adaptive.current_selection || {};
      renderKvGrid(grid, [
        ["Routing State", adaptive.mode_label || (enabled ? "Enabled" : "Disabled (default)")],
        ["Selected Model", curSel.selected_model || "None eligible"],
        ["Selection Reason", curSel.selection_reason || curSel.summary_reason || "—"],
        ["Verified / Unverified", `${adaptive.verified_models_count ?? 0} / ${adaptive.unverified_models_count ?? 0}`],
        ["Eligible Models", adaptive.eligible_models_count ?? 0],
        ["Active Cooldowns", (adaptive.active_cooldowns || []).length],
        ["Next Eligible Time", adaptive.next_eligible_at || "Now / unknown"],
        ["Deferred Jobs", adaptive.deferred_jobs_count ?? 0],
        ["Monthly Budget", `${budget.monthly_requests_used ?? 0} / ${budget.monthly_request_budget ?? 0} req`],
      ]);

      root.textContent = "";
      const models = adaptive.models || [];
      if (!models.length) {
        root.appendChild(
          Utils.createEl(doc, "div", { className: "empty-state-inline", text: "No Gemini models configured." })
        );
        return;
      }
      const table = Utils.createEl(doc, "table", { className: "data-table" });
      table.appendChild(
        Utils.createEl(doc, "thead", {
          children: [
            Utils.createEl(doc, "tr", {
              children: [
                Utils.createEl(doc, "th", { text: "Model / Pool" }),
                Utils.createEl(doc, "th", { text: "Status" }),
                Utils.createEl(doc, "th", { text: "Capabilities" }),
                Utils.createEl(doc, "th", { text: "Configured Ceilings (RPM/TPM/RPD)" }),
                Utils.createEl(doc, "th", { text: "Local Est. Usage" }),
                Utils.createEl(doc, "th", { text: "Est. Available" }),
                Utils.createEl(doc, "th", { text: "Eligibility / Cooldown" }),
              ],
            }),
          ],
        })
      );
      const tbody = Utils.createEl(doc, "tbody");
      const fmtLim = (v) => (v === null || v === undefined ? "Unset" : String(v));
      const fmtAvail = (v) => (v === null || v === undefined ? "—" : String(v));
      models.forEach((m) => {
        const caps = m.capabilities || {};
        const capList = [];
        if (caps.text) capList.push("Text");
        if (caps.vision) capList.push("Vision");
        if (caps.structured_json) capList.push("JSON");
        const ceil = m.configured_ceilings || {};
        const use = m.local_estimated_usage || {};
        const av = m.estimated_available_capacity || {};
        const statusParts = [];
        statusParts.push(m.verified ? "Verified" : "Unverified");
        if (m.is_paid_only) statusParts.push("Paid-only");
        else if (m.free_tier_eligible) statusParts.push("Free-tier");
        if (!m.enabled) statusParts.push("Disabled");
        const reasonText = m.eligible
          ? `Eligible (${m.selection_reason || "ready"})`
          : m.rejection_reason || "Ineligible";
        tbody.appendChild(
          Utils.createEl(doc, "tr", {
            children: [
              Utils.createEl(doc, "td", {
                children: [
                  Utils.createEl(doc, "strong", { text: String(m.model_id || "") }),
                  Utils.createEl(doc, "div", { className: "muted-meta", text: String(m.quota_pool_id || "") }),
                ],
              }),
              Utils.createEl(doc, "td", { text: statusParts.join(" · ") }),
              Utils.createEl(doc, "td", { text: capList.join(", ") || "—" }),
              Utils.createEl(doc, "td", {
                text: `${fmtLim(ceil.rpm_limit)} / ${fmtLim(ceil.tpm_limit)} / ${fmtLim(ceil.rpd_limit)}`,
              }),
              Utils.createEl(doc, "td", {
                text: `${use.model_rpm ?? 0} / ${use.model_input_tpm ?? 0} / ${use.model_rpd ?? 0}`,
              }),
              Utils.createEl(doc, "td", {
                text: `${fmtAvail(av.rpm)} / ${fmtAvail(av.input_tpm)} / ${fmtAvail(av.rpd)}`,
              }),
              Utils.createEl(doc, "td", { text: reasonText }),
            ],
          })
        );
      });
      table.appendChild(tbody);
      root.appendChild(table);
    }

    function renderActivityPosts(container, posts) {
      if (!container) return;
      container.textContent = "";
      if (!posts.length) {
        Utils.renderEmptyState(
          doc,
          container,
          "No captured posts yet",
          "Capture posts via the browser extension or load fixtures."
        );
        return;
      }
      posts.forEach((p) => {
        const item = Utils.createEl(doc, "div", {
          className: "activity-item is-clickable",
          children: [
            Utils.createEl(doc, "div", {
              className: "activity-top",
              children: [
                Utils.createEl(doc, "strong", { text: p.author || p.shortcode || p.id.slice(0, 8) }),
                Utils.createEl(doc, "span", {
                  className: statusPillClass(p.status),
                  text: Utils.formatPostStatus(p.status),
                }),
              ],
            }),
            Utils.createEl(doc, "div", {
              className: "muted-meta",
              text: p.caption_excerpt || "(no caption)",
            }),
            Utils.createEl(doc, "div", {
              className: "muted-meta",
              text: `${p.media_type} • Stage: ${p.current_stage || "capture"} • ${Utils.formatTimestamp(p.created_at)}`,
            }),
          ],
        });
        item.addEventListener("click", () => openInspector(p.id));
        container.appendChild(item);
      });
    }

    function renderActivityJobs(container, jobs) {
      if (!container) return;
      container.textContent = "";
      if (!jobs.length) {
        Utils.renderEmptyState(doc, container, "No completed jobs yet", "Completed analysis jobs will appear here.");
        return;
      }
      jobs.forEach((j) => {
        const item = Utils.createEl(doc, "div", {
          className: "activity-item is-clickable",
          children: [
            Utils.createEl(doc, "div", {
              className: "activity-top",
              children: [
                Utils.createEl(doc, "strong", { text: `${j.job_type} (#${j.id})` }),
                Utils.createEl(doc, "span", {
                  className: statusPillClass(j.status),
                  text: j.status,
                }),
              ],
            }),
            Utils.createEl(doc, "div", {
              className: "muted-meta",
              text: `${j.post_author || j.post_id.slice(0, 8)} • attempts ${j.attempts}/${j.max_attempts}`,
            }),
            Utils.createEl(doc, "div", {
              className: "muted-meta",
              text: `Finished ${Utils.formatTimestamp(j.updated_at)}`,
            }),
          ],
        });
        item.addEventListener("click", () => openInspector(j.post_id));
        container.appendChild(item);
      });
    }

    function renderActivityFailures(container, failures) {
      if (!container) return;
      container.textContent = "";
      if (!failures.length) {
        Utils.renderEmptyState(doc, container, "No recent failures", "All recent analysis tasks completed without errors.");
        return;
      }
      failures.forEach((f) => {
        const item = Utils.createEl(doc, "div", {
          className: "activity-item is-clickable",
          children: [
            Utils.createEl(doc, "div", {
              className: "activity-top",
              children: [
                Utils.createEl(doc, "strong", { text: f.author || f.id.slice(0, 8) }),
                Utils.createEl(doc, "span", {
                  className: statusPillClass(f.status),
                  text: Utils.formatPostStatus(f.status),
                }),
              ],
            }),
            Utils.createEl(doc, "div", {
              className: "form-error",
              text: f.last_error || "Unknown failure",
            }),
            Utils.createEl(doc, "div", {
              className: "muted-meta",
              text: Utils.formatTimestamp(f.updated_at),
            }),
          ],
        });
        item.addEventListener("click", () => openInspector(f.id));
        container.appendChild(item);
      });
    }

    function renderPostsTable(data) {
      const container = $("posts-container");
      const pageInfo = $("posts-page-info");
      const prevBtn = $("posts-prev-btn");
      const nextBtn = $("posts-next-btn");
      if (!container) return;

      container.textContent = "";
      const items = Array.isArray(data.items) ? data.items : [];
      if (!items.length) {
        Utils.renderEmptyState(
          doc,
          container,
          "No matching posts",
          "Try clearing the search box or switching status filters."
        );
      } else {
        const table = Utils.createEl(doc, "table", { className: "data-table" });
        const thead = Utils.createEl(doc, "thead", {
          children: [
            Utils.createEl(doc, "tr", {
              children: [
                Utils.createEl(doc, "th", { text: "Post" }),
                Utils.createEl(doc, "th", { text: "Type & Media" }),
                Utils.createEl(doc, "th", { text: "Analysis & Stage" }),
                Utils.createEl(doc, "th", { text: "Collection & Claims" }),
                Utils.createEl(doc, "th", { text: "Timestamps" }),
                Utils.createEl(doc, "th", { text: "Inspect" }),
              ],
            }),
          ],
        });
        table.appendChild(thead);

        const tbody = Utils.createEl(doc, "tbody");
        items.forEach((post) => {
          let thumbEl;
          if (post.has_thumbnail) {
            thumbEl = Utils.createEl(doc, "img", {
              className: "post-thumb",
              attrs: { alt: `Thumbnail for ${post.author || post.id}` },
            });
            loadThumbnailIntoImg(post.id, thumbEl);
          } else {
            thumbEl = Utils.createEl(doc, "div", {
              className: "post-thumb-placeholder",
              text: post.media_type === "video" || post.media_type === "reel" ? "Reel" : "No img",
            });
          }

          const postCell = Utils.createEl(doc, "td", {
            children: [
              Utils.createEl(doc, "div", {
                className: "post-cell-main",
                children: [
                  thumbEl,
                  Utils.createEl(doc, "div", {
                    children: [
                      Utils.createEl(doc, "strong", {
                        text: post.author || post.shortcode || post.id.slice(0, 10),
                      }),
                      Utils.createEl(doc, "p", {
                        className: "excerpt-text",
                        text: post.caption_excerpt || "(no caption captured)",
                      }),
                      Utils.renderSafeLink(
                        doc,
                        post.url,
                        `Open on ${Utils.formatPlatform(post.platform)}`
                      ),
                    ],
                  }),
                ],
              }),
            ],
          });

          const warnings = Array.isArray(post.unavailable_layers) ? post.unavailable_layers : [];
          const evidence = post.media_evidence || {};
          const mediaCell = Utils.createEl(doc, "td", {
            children: [
              Utils.createEl(doc, "div", {
                text: `${Utils.formatPlatform(post.platform)} • ${post.media_type || "unknown"}`,
              }),
              evidence.label
                ? Utils.createEl(doc, "div", {
                    className: "muted-meta",
                    text: evidence.label,
                  })
                : null,
              warnings.length
                ? Utils.createEl(doc, "span", {
                    className: "status-pill status-warn",
                    text: `Incomplete (${warnings.length})`,
                    attrs: { title: warnings.join(", ") },
                  })
                : null,
            ],
          });

          const llmInfo = post.llm_usage || {};
          const stageCell = Utils.createEl(doc, "td", {
            children: [
              Utils.createEl(doc, "span", {
                className: statusPillClass(post.status),
                text: Utils.formatPostStatus(post.status),
              }),
              post.analysis_stale
                ? Utils.createEl(doc, "span", {
                    className: "status-pill status-warn",
                    text: post.reanalysis_in_progress ? "Stale — Refresh Pending" : "Analysis Stale",
                  })
                : null,
              Utils.createEl(doc, "div", {
                className: "muted-meta",
                text: `Stage: ${post.current_stage || "capture"}`,
              }),
              post.analysis_stale && post.ai_summary
                ? Utils.createEl(doc, "div", {
                    className: "muted-meta",
                    text: `Showing prior analysis (rev ${post.analysis_evidence_revision || 0} of ${post.evidence_revision || 1})`,
                  })
                : null,
              Utils.createEl(doc, "div", {
                className: "muted-meta",
                text: `LLM: ${llmInfo.mode_label || "Pending / Not called"} • Conf: ${Utils.formatConfidence(post.confidence)}`,
              }),
            ],
          });

          const collectionCell = Utils.createEl(doc, "td", {
            children: [
              Utils.createEl(doc, "div", {
                text: post.final_collection || post.suggested_collection || "Uncategorized",
              }),
              Utils.createEl(doc, "div", {
                className: "muted-meta",
                text: `Fact-check: ${post.fact_check_status || "not_checked"}`,
              }),
              post.signals_mismatch
                ? Utils.createEl(doc, "span", {
                    className: "status-pill status-warn",
                    text: "Signals mismatch",
                  })
                : null,
            ],
          });

          const timeCell = Utils.createEl(doc, "td", {
            children: [
              Utils.createEl(doc, "div", {
                className: "muted-meta",
                text: `Captured: ${Utils.formatTimestamp(post.created_at)}`,
              }),
              Utils.createEl(doc, "div", {
                className: "muted-meta",
                text: `Updated: ${Utils.formatTimestamp(post.updated_at)}`,
              }),
            ],
          });

          const inspectBtn = Utils.createEl(doc, "button", {
            className: "btn btn-secondary btn-small",
            text: "Inspect",
            attrs: { type: "button" },
          });
          inspectBtn.addEventListener("click", () => openInspector(post.id));
          const actionCell = Utils.createEl(doc, "td", { children: [inspectBtn] });

          const tr = Utils.createEl(doc, "tr", {
            children: [postCell, mediaCell, stageCell, collectionCell, timeCell, actionCell],
          });
          tbody.appendChild(tr);
        });
        table.appendChild(tbody);
        container.appendChild(table);
      }

      const page = data.page || 1;
      const totalPages = data.total_pages || 1;
      if (pageInfo) {
        pageInfo.textContent = `Page ${page} of ${totalPages} (${data.total ?? items.length} posts)`;
      }
      if (prevBtn) prevBtn.disabled = page <= 1;
      if (nextBtn) nextBtn.disabled = page >= totalPages;
    }

    function renderQueueTable(data) {
      const container = $("queue-container");
      const strip = $("queue-counts-strip");
      const pageInfo = $("queue-page-info");
      const prevBtn = $("queue-prev-btn");
      const nextBtn = $("queue-next-btn");

      const counts = data.counts || {};
      if (strip) {
        strip.textContent =
          `Queued: ${counts.queued ?? 0} • Running: ${counts.running ?? 0} • Retry wait: ${counts.retry_wait ?? 0} ` +
          `(Deferred: ${counts.deferred ?? 0}) • Interrupted: ${counts.stale_running ?? 0} • ` +
          `Failed: ${counts.failed ?? 0} (Recoverable: ${counts.recoverable_failed ?? 0}) • Completed: ${counts.completed ?? 0}`;
      }

      if (!container) return;
      container.textContent = "";
      const items = Array.isArray(data.items) ? data.items : [];
      if (!items.length) {
        Utils.renderEmptyState(
          doc,
          container,
          "No jobs in this queue view",
          "The background queue currently has no matching jobs."
        );
      } else {
        const table = Utils.createEl(doc, "table", { className: "data-table" });
        table.appendChild(
          Utils.createEl(doc, "thead", {
            children: [
              Utils.createEl(doc, "tr", {
                children: [
                  Utils.createEl(doc, "th", { text: "Job" }),
                  Utils.createEl(doc, "th", { text: "Post" }),
                  Utils.createEl(doc, "th", { text: "Status & Stage" }),
                  Utils.createEl(doc, "th", { text: "Attempts" }),
                  Utils.createEl(doc, "th", { text: "Next Retry" }),
                  Utils.createEl(doc, "th", { text: "Last Error" }),
                  Utils.createEl(doc, "th", { text: "Updated" }),
                ],
              }),
            ],
          })
        );

        const tbody = Utils.createEl(doc, "tbody");
        items.forEach((job) => {
          const rowClass =
            job.status === "running"
              ? "row-highlight-running"
              : job.status === "retry_wait"
                ? "row-highlight-retry"
                : "";

          const postLinkBtn = Utils.createEl(doc, "button", {
            className: "btn btn-ghost btn-small",
            text: job.post_author ? `${job.post_author} (${job.post_id.slice(0, 8)})` : job.post_id.slice(0, 12),
            attrs: { type: "button" },
          });
          postLinkBtn.addEventListener("click", () => openInspector(job.post_id));

          const tr = Utils.createEl(doc, "tr", {
            className: rowClass,
            children: [
              Utils.createEl(doc, "td", {
                children: [
                  Utils.createEl(doc, "strong", { text: `#${job.id}` }),
                  Utils.createEl(doc, "div", { className: "muted-meta", text: job.job_type }),
                ],
              }),
              Utils.createEl(doc, "td", {
                children: [
                  postLinkBtn,
                  Utils.createEl(doc, "div", {
                    className: "muted-meta",
                    text: job.post_media_type || "",
                  }),
                ],
              }),
              Utils.createEl(doc, "td", {
                children: [
                  Utils.createEl(doc, "span", {
                    className: statusPillClass(job.status),
                    text:
                      job.status === "retry_wait"
                        ? job.is_cooldown
                          ? "Cooldown / Quota Deferred"
                          : "Retry Wait (Error Backoff)"
                        : job.status,
                  }),
                  Utils.createEl(doc, "div", {
                    className: "muted-meta",
                    text: `Stage: ${job.current_stage || "capture"}`,
                  }),
                ],
              }),
              Utils.createEl(doc, "td", {
                text: `${job.attempts} / ${job.max_attempts} (Def: ${job.deferrals_count ?? 0})`,
              }),
              Utils.createEl(doc, "td", { text: Utils.formatTimestamp(job.next_run_at) }),
              Utils.createEl(doc, "td", {
                children: [
                  job.last_error
                    ? Utils.createEl(doc, "span", { className: "form-error", text: job.last_error })
                    : Utils.createEl(doc, "span", { className: "muted-meta", text: "—" }),
                ],
              }),
              Utils.createEl(doc, "td", { text: Utils.formatTimestamp(job.updated_at) }),
            ],
          });
          tbody.appendChild(tr);
        });
        table.appendChild(tbody);
        container.appendChild(table);
      }

      const page = data.page || 1;
      const totalPages = data.total_pages || 1;
      if (pageInfo) {
        pageInfo.textContent = `Page ${page} of ${totalPages} (${data.total ?? items.length} jobs)`;
      }
      if (prevBtn) prevBtn.disabled = page <= 1;
      if (nextBtn) nextBtn.disabled = page >= totalPages;
    }

    function appendField(parent, label, valueText) {
      parent.appendChild(
        Utils.createEl(doc, "div", {
          className: "field-block",
          children: [
            Utils.createEl(doc, "span", { className: "field-label", text: label }),
            Utils.createEl(doc, "p", { className: "field-value", text: valueText || "—" }),
          ],
        })
      );
    }

    function renderInspector(post) {
      const emptyBox = $("inspector-empty");
      const contentBox = $("inspector-content");
      if (!post) {
        if (emptyBox) emptyBox.hidden = false;
        if (contentBox) contentBox.hidden = true;
        return;
      }
      if (emptyBox) emptyBox.hidden = true;
      if (contentBox) contentBox.hidden = false;

      const badges = $("inspector-badges");
      if (badges) {
        badges.textContent = "";
        badges.appendChild(
          Utils.createEl(doc, "span", {
            className: statusPillClass(post.status),
            text: Utils.formatPostStatus(post.status),
          })
        );
        badges.appendChild(
          Utils.createEl(doc, "span", {
            className: "status-pill status-neutral",
            text: Utils.formatPlatform(post.platform),
          })
        );
        badges.appendChild(
          Utils.createEl(doc, "span", {
            className: "status-pill status-neutral",
            text: post.media_type || "unknown",
          })
        );
        if (post.llm_usage && post.llm_usage.mode_label) {
          badges.appendChild(
            Utils.createEl(doc, "span", {
              className: "status-pill status-neutral",
              text: `LLM: ${post.llm_usage.mode_label}`,
            })
          );
        }
        if (post.signals_mismatch) {
          badges.appendChild(
            Utils.createEl(doc, "span", {
              className: "status-pill status-warn",
              text: "Signals Mismatch",
            })
          );
        }
        if (post.analysis_stale) {
          badges.appendChild(
            Utils.createEl(doc, "span", {
              className: "status-pill status-warn",
              text: "Analysis Stale",
            })
          );
        }
      }

      const titleEl = $("inspector-title");
      const subtitleEl = $("inspector-subtitle");
      if (titleEl) titleEl.textContent = post.author || post.shortcode || post.id;
      if (subtitleEl) {
        subtitleEl.textContent = `ID: ${post.id} • Captured ${Utils.formatTimestamp(post.created_at)} • Updated ${Utils.formatTimestamp(post.updated_at)}`;
      }

      const linkSlot = $("inspector-source-link-slot");
      if (linkSlot) {
        linkSlot.textContent = "";
        linkSlot.appendChild(
          Utils.renderSafeLink(
            doc,
            post.url,
            `Open on ${Utils.formatPlatform(post.platform)}`,
            "btn btn-secondary"
          )
        );
      }

      const warningSlot = $("inspector-warning-slot");
      if (warningSlot) {
        warningSlot.textContent = "";
        if (post.analysis_stale) {
          const staleMsg = post.previous_analysis || post.ai_summary
            ? `Analysis Stale (analyzed evidence rev ${post.analysis_evidence_revision || 0}, current capture rev ${post.evidence_revision || 1}) — previous valid analysis is preserved until the pending/running refresh completes.`
            : `Analysis Stale (capture evidence changed mid-run to rev ${post.evidence_revision || 1}) — awaiting incremental refresh before marking current.`;
          warningSlot.appendChild(
            Utils.createEl(doc, "div", {
              className: "banner banner-warn",
              text: staleMsg,
            })
          );
        }
        if (post.reanalysis_in_progress) {
          warningSlot.appendChild(
            Utils.createEl(doc, "div", {
              className: "banner banner-warn",
              text: "Re-analysis in progress — previous successful analysis remains preserved until completion.",
            })
          );
        }
        if (post.reanalysis_last_error) {
          warningSlot.appendChild(
            Utils.createEl(doc, "div", {
              className: "banner banner-danger",
              text: `Latest Re-analysis Error (previous result preserved): ${post.reanalysis_last_error}`,
            })
          );
        }
        const unavailable = Array.isArray(post.unavailable_layers) ? post.unavailable_layers : [];
        if (unavailable.length) {
          warningSlot.appendChild(
            Utils.createEl(doc, "div", {
              className: "banner banner-warn",
              text: `Incomplete Media / Unavailable Layers: ${unavailable.join(", ")}`,
            })
          );
        }
        if (post.last_error) {
          warningSlot.appendChild(
            Utils.createEl(doc, "div", {
              className: "banner banner-danger",
              text: `Last Error: ${post.last_error}`,
            })
          );
        }
      }

      const pipelineEl = $("inspector-pipeline-map");
      if (pipelineEl) {
        Utils.renderPipelineMap(doc, pipelineEl, post.analysis_progress);
      }

      const cpStrip = $("inspector-checkpoints-strip");
      if (cpStrip) {
        cpStrip.textContent = "";
        const cps = Array.isArray(post.stage_checkpoints) ? post.stage_checkpoints : [];
        cps.forEach((cp) => {
          const prov = cp.provider ? ` [${cp.provider}${cp.model ? `/${cp.model}` : ""}]` : "";
          cpStrip.appendChild(
            Utils.createEl(doc, "span", {
              className: "checkpoint-chip",
              text: `${cp.stage_key}: ${cp.status}${prov} (#${cp.input_fingerprint || ""})`,
            })
          );
        });
      }

      const capturePanel = $("inspector-capture-panel");
      if (capturePanel) {
        capturePanel.textContent = "";
        const ev = post.media_evidence || {};
        if (post.has_thumbnail) {
          const img = Utils.createEl(doc, "img", {
            className: "inspector-thumb",
            attrs: {
              alt: ev.thumbnail_source === "video_frame"
                ? "Sampled video frame preview"
                : "Cached thumbnail preview (not analyzed video frames)",
            },
          });
          loadThumbnailIntoImg(post.id, img);
          capturePanel.appendChild(img);
          capturePanel.appendChild(
            Utils.createEl(doc, "span", {
              className: "muted-meta",
              text: ev.label || (ev.thumbnail_only ? "Thumbnail only (video frames unavailable)" : "Cached preview image"),
            })
          );
        } else if (ev.label) {
          appendField(capturePanel, "Visual Evidence Coverage", ev.label);
        }
        appendField(capturePanel, "Caption", post.caption);
        appendField(
          capturePanel,
          "Hashtags",
          Array.isArray(post.hashtags) && post.hashtags.length ? post.hashtags.map((h) => `#${h}`).join(" ") : "None"
        );
        appendField(
          capturePanel,
          "Top Comments",
          Array.isArray(post.top_comments) && post.top_comments.length
            ? post.top_comments.join("\n• ")
            : "None captured"
        );
        appendField(
          capturePanel,
          "Cached Media Files",
          Array.isArray(post.media_paths) && post.media_paths.length
            ? `${post.media_paths.length} cached local media asset(s)`
            : "No cached media files"
        );
      }

      const aiPanel = $("inspector-ai-panel");
      if (aiPanel) {
        aiPanel.textContent = "";
        appendField(aiPanel, "AI Summary", post.ai_summary || "Pending analysis");
        appendField(aiPanel, "Why You Probably Saved This", post.why_saved || "—");
        appendField(aiPanel, "Content Type", post.content_type || "—");
        appendField(aiPanel, "Suggested Collection", post.suggested_collection || "—");
        appendField(aiPanel, "Final Collection", post.final_collection || "Not moved");
        appendField(aiPanel, "Confidence", Utils.formatConfidence(post.confidence));
        if (post.signals_mismatch_reason) {
          appendField(aiPanel, "Signals Mismatch Explanation", post.signals_mismatch_reason);
        }
        const tags = Array.isArray(post.tags) ? post.tags : [];
        const tagBlock = Utils.createEl(doc, "div", {
          className: "field-block",
          children: [Utils.createEl(doc, "span", { className: "field-label", text: "Topic Tags" })],
        });
        if (tags.length) {
          const list = Utils.createEl(doc, "div", { className: "tag-list" });
          tags.forEach((t) => list.appendChild(Utils.createEl(doc, "span", { className: "tag-chip", text: t })));
          tagBlock.appendChild(list);
        } else {
          tagBlock.appendChild(Utils.createEl(doc, "p", { className: "field-value", text: "None" }));
        }
        aiPanel.appendChild(tagBlock);
      }

      const fcPanel = $("inspector-factcheck-panel");
      if (fcPanel) {
        fcPanel.textContent = "";
        appendField(fcPanel, "Overall Fact-Check Status", post.fact_check_status || "not_checked");
        const results = Array.isArray(post.fact_check_results) ? post.fact_check_results : [];
        if (!results.length) {
          fcPanel.appendChild(
            Utils.createEl(doc, "p", { className: "muted-meta", text: "No fact-check results recorded." })
          );
        } else {
          const list = Utils.createEl(doc, "div", { className: "subcard-list" });
          results.forEach((fc) => {
            const card = Utils.createEl(doc, "div", {
              className: "subcard",
              children: [
                Utils.createEl(doc, "div", {
                  className: "activity-top",
                  children: [
                    Utils.createEl(doc, "strong", { text: fc.claim || "Claim" }),
                    Utils.createEl(doc, "span", {
                      className: "status-pill status-neutral",
                      text: fc.verdict || "unverifiable",
                    }),
                  ],
                }),
                fc.explanation
                  ? Utils.createEl(doc, "p", { className: "muted-meta", text: fc.explanation })
                  : null,
              ],
            });
            const sources = Array.isArray(fc.sources) ? fc.sources : [];
            if (sources.length) {
              const srcRow = Utils.createEl(doc, "div", { className: "tag-list" });
              sources.forEach((s) => {
                const raw = typeof s === "string" ? s : s && s.url;
                const title = typeof s === "object" && s && s.title ? s.title : raw;
                srcRow.appendChild(Utils.renderSafeLink(doc, raw, title || "Source"));
              });
              card.appendChild(srcRow);
            }
            list.appendChild(card);
          });
          fcPanel.appendChild(list);
        }
      }

      const notesPanel = $("inspector-notes-panel");
      if (notesPanel) {
        notesPanel.textContent = "";
        appendField(notesPanel, "Personal Note", post.user_note || "No personal note");
        appendField(notesPanel, "Your Saved Reason", post.user_reason || "—");
        const history = Array.isArray(post.correction_history) ? post.correction_history : [];
        const histHeader = Utils.createEl(doc, "span", {
          className: "field-label",
          text: `Correction History (${history.length})`,
        });
        notesPanel.appendChild(histHeader);
        if (!history.length) {
          notesPanel.appendChild(
            Utils.createEl(doc, "p", { className: "muted-meta", text: "No user corrections recorded yet." })
          );
        } else {
          const list = Utils.createEl(doc, "div", { className: "subcard-list" });
          history
            .slice()
            .reverse()
            .forEach((entry) => {
              list.appendChild(
                Utils.createEl(doc, "div", {
                  className: "subcard",
                  children: [
                    Utils.createEl(doc, "div", {
                      className: "muted-meta",
                      text: `Updated ${Utils.formatTimestamp(entry.timestamp)}`,
                    }),
                    Utils.createEl(doc, "p", {
                      className: "field-value",
                      text: entry.note || entry.reason || JSON.stringify(entry),
                    }),
                  ],
                })
              );
            });
          notesPanel.appendChild(list);
        }
      }

      renderProviderEventsTable($("inspector-provider-events"), post.provider_events || [], false);
    }

    async function refreshAll(options) {
      const opts = options || {};
      if (!hasAuth()) {
        showAuthGate();
        return;
      }
      if (state.isRefreshing) {
        return;
      }
      state.isRefreshing = true;

      try {
        showWorkspace();
        if (opts.showLoading) {
          const loadingId =
            state.activeView === "posts"
              ? "posts-loading"
              : state.activeView === "queue"
                ? "queue-loading"
                : "overview-loading";
          const loader = $(loadingId);
          if (loader) loader.hidden = false;
        }

        const summary = await apiFetchJson("/dashboard/api/summary");
        renderOverview(summary);

        if (state.activeView === "posts") {
          const qs = Utils.buildPostsQueryParams({
            status: state.postsStatus,
            platform: state.postsPlatform,
            q: state.postsQuery,
            page: state.postsPage,
            pageSize: state.postsPageSize,
          });
          const postsData = await apiFetchJson(`/dashboard/api/posts?${qs}`);
          renderPostsTable(postsData);
        } else if (state.activeView === "queue") {
          const qs = Utils.buildJobsQueryParams({
            status: state.queueStatus,
            page: state.queuePage,
            pageSize: state.queuePageSize,
          });
          const queueData = await apiFetchJson(`/dashboard/api/jobs?${qs}`);
          renderQueueTable(queueData);
        } else if (state.activeView === "inspector" && state.selectedPostId) {
          const postData = await apiFetchJson(
            `/dashboard/api/posts/${encodeURIComponent(state.selectedPostId)}`
          );
          renderInspector(postData);
        }

        state.connected = true;
        state.lastRefreshIso = new Date().toISOString();
        setConnectionStatus("status-ok", "Connected");
        setOfflineBanner(false);
        updateRefreshTimestamp();
      } catch (err) {
        if (err && (err.status === 401 || err.status === 403)) {
          tokenStore.clear();
          state.authMethod = null;
          state.csrfToken = null;
          showAuthGate("Session expired or invalid credentials. Click Open Dashboard in the extension or paste LOCAL_API_TOKEN.");
        } else {
          state.connected = false;
          setConnectionStatus("status-danger", "Disconnected");
          setOfflineBanner(
            true,
            `Cannot reach local backend (${err && err.message ? err.message : "network error"}). Retrying automatically…`
          );
        }
      } finally {
        ["overview-loading", "posts-loading", "queue-loading"].forEach((id) => {
          const el = $(id);
          if (el) el.hidden = true;
        });
        state.isRefreshing = false;
      }
    }

    async function openInspector(postId) {
      state.selectedPostId = postId;
      setActiveView("inspector");
      await refreshAll({ showLoading: true });
    }

    async function handleReanalyzeClick() {
      if (!state.selectedPostId) return;
      const ok = confirmFn(
        "Queue a fresh AI analysis run for this post? Existing notes and corrections will be preserved."
      );
      if (!ok) return;
      const btn = $("inspector-reanalyze-btn");
      if (btn) btn.disabled = true;
      try {
        const result = await apiFetchJson(`/dashboard/api/posts/${encodeURIComponent(state.selectedPostId)}/reanalyze`, {
          method: "POST",
        });
        await refreshAll({ showLoading: false });
        if (result && result.dispatch_allowed === false && result.message) {
          const warningSlot = $("inspector-warning-slot");
          if (warningSlot) {
            warningSlot.prepend(
              Utils.createEl(doc, "div", {
                className: "banner banner-warn",
                text: result.message,
              })
            );
          }
        }
      } catch (err) {
        if (err && (err.status === 401 || err.status === 403)) {
          tokenStore.clear();
          state.authMethod = null;
          state.csrfToken = null;
          showAuthGate("Authentication failed while queueing re-analysis.");
        } else {
          setOfflineBanner(true, `Failed to queue re-analysis: ${err && err.message ? err.message : "error"}`);
        }
      } finally {
        if (btn) btn.disabled = false;
      }
    }

    async function handleWorkerAction(path, btnEl) {
      if (btnEl) btnEl.disabled = true;
      try {
        await apiFetchJson(path, { method: "POST", body: JSON.stringify({}) });
        await refreshAll({ showLoading: false });
      } catch (err) {
        setOfflineBanner(true, `Worker control request failed: ${err && err.message ? err.message : "error"}`);
      } finally {
        if (btnEl) btnEl.disabled = false;
      }
    }

    function startPolling() {
      stopPolling();
      if (!hasAuth()) return;
      state.pollTimer = win.setInterval(() => {
        if (doc.hidden) return;
        refreshAll({ showLoading: false });
      }, POLL_INTERVAL_MS);
    }

    function stopPolling() {
      if (state.pollTimer !== null) {
        win.clearInterval(state.pollTimer);
        state.pollTimer = null;
      }
    }

    function bindEvents() {
      const authForm = $("auth-form");
      if (authForm) {
        authForm.addEventListener("submit", async (e) => {
          e.preventDefault();
          const input = $("token-input");
          const raw = input ? input.value.trim() : "";
          if (!raw) {
            showAuthGate("Please paste your LOCAL_API_TOKEN or use Open Dashboard from the extension.");
            return;
          }
          state.authMethod = "bearer";
          state.csrfToken = null;
          tokenStore.set(raw);
          if (input) input.value = "";
          await refreshAll({ showLoading: true });
          if (hasAuth()) {
            startPolling();
          }
        });
      }

      const logoutBtn = $("logout-btn");
      if (logoutBtn) {
        logoutBtn.addEventListener("click", async () => {
          if (state.authMethod === "session_cookie") {
            try {
              await fetchFn("/dashboard/auth/logout", {
                method: "POST",
                credentials: "same-origin",
                headers: state.csrfToken ? { "X-CSRF-Token": state.csrfToken } : {},
              });
            } catch (_err) {
              // ignore network errors during local logout
            }
          }
          tokenStore.clear();
          state.authMethod = null;
          state.csrfToken = null;
          state.selectedPostId = null;
          showAuthGate();
        });
      }

      const refreshBtn = $("refresh-btn");
      if (refreshBtn) {
        refreshBtn.addEventListener("click", () => refreshAll({ showLoading: true }));
      }

      doc.querySelectorAll(".nav-tab").forEach((btn) => {
        btn.addEventListener("click", async () => {
          const view = btn.getAttribute("data-view");
          if (!view) return;
          setActiveView(view);
          await refreshAll({ showLoading: true });
        });
      });

      const postsFilters = $("posts-status-filters");
      if (postsFilters) {
        postsFilters.querySelectorAll(".chip").forEach((chip) => {
          chip.addEventListener("click", async () => {
            postsFilters.querySelectorAll(".chip").forEach((c) => c.classList.remove("is-active"));
            chip.classList.add("is-active");
            state.postsStatus = chip.getAttribute("data-status") || "all";
            state.postsPage = 1;
            await refreshAll({ showLoading: true });
          });
        });
      }

      const searchInput = $("posts-search-input");
      if (searchInput) {
        searchInput.addEventListener("input", () => {
          state.postsQuery = searchInput.value;
          state.postsPage = 1;
          if (state.searchDebounce) win.clearTimeout(state.searchDebounce);
          state.searchDebounce = win.setTimeout(() => {
            refreshAll({ showLoading: true });
          }, 250);
        });
      }

      const platformSelect = $("posts-platform-filter");
      if (platformSelect) {
        platformSelect.addEventListener("change", async () => {
          state.postsPlatform = platformSelect.value || "all";
          state.postsPage = 1;
          await refreshAll({ showLoading: true });
        });
      }

      const pageSizeSelect = $("posts-page-size");
      if (pageSizeSelect) {
        pageSizeSelect.addEventListener("change", async () => {
          state.postsPageSize = Number(pageSizeSelect.value) || 25;
          state.postsPage = 1;
          await refreshAll({ showLoading: true });
        });
      }

      const postsPrev = $("posts-prev-btn");
      if (postsPrev) {
        postsPrev.addEventListener("click", async () => {
          if (state.postsPage > 1) {
            state.postsPage -= 1;
            await refreshAll({ showLoading: true });
          }
        });
      }

      const postsNext = $("posts-next-btn");
      if (postsNext) {
        postsNext.addEventListener("click", async () => {
          state.postsPage += 1;
          await refreshAll({ showLoading: true });
        });
      }

      const queueFilters = $("queue-status-filters");
      if (queueFilters) {
        queueFilters.querySelectorAll(".chip").forEach((chip) => {
          chip.addEventListener("click", async () => {
            queueFilters.querySelectorAll(".chip").forEach((c) => c.classList.remove("is-active"));
            chip.classList.add("is-active");
            state.queueStatus = chip.getAttribute("data-status") || "all";
            state.queuePage = 1;
            await refreshAll({ showLoading: true });
          });
        });
      }

      const queuePrev = $("queue-prev-btn");
      if (queuePrev) {
        queuePrev.addEventListener("click", async () => {
          if (state.queuePage > 1) {
            state.queuePage -= 1;
            await refreshAll({ showLoading: true });
          }
        });
      }

      const queueNext = $("queue-next-btn");
      if (queueNext) {
        queueNext.addEventListener("click", async () => {
          state.queuePage += 1;
          await refreshAll({ showLoading: true });
        });
      }

      const backBtn = $("inspector-back-btn");
      if (backBtn) {
        backBtn.addEventListener("click", async () => {
          setActiveView("posts");
          await refreshAll({ showLoading: true });
        });
      }

      const browseBtn = $("inspector-browse-btn");
      if (browseBtn) {
        browseBtn.addEventListener("click", async () => {
          setActiveView("posts");
          await refreshAll({ showLoading: true });
        });
      }

      const reanalyzeBtn = $("inspector-reanalyze-btn");
      if (reanalyzeBtn) {
        reanalyzeBtn.addEventListener("click", handleReanalyzeClick);
      }

      const pauseBtn = $("worker-pause-btn");
      if (pauseBtn) {
        pauseBtn.addEventListener("click", () => handleWorkerAction("/dashboard/api/worker/pause", pauseBtn));
      }

      const resumeBtn = $("worker-resume-btn");
      if (resumeBtn) {
        resumeBtn.addEventListener("click", () => handleWorkerAction("/dashboard/api/worker/resume", resumeBtn));
      }

      const clearSuspBtn = $("clear-suspension-btn");
      if (clearSuspBtn) {
        clearSuspBtn.addEventListener("click", () => {
          const prov = clearSuspBtn.getAttribute("data-provider") || "gemini";
          handleWorkerAction(`/dashboard/api/providers/${encodeURIComponent(prov)}/clear-suspension`, clearSuspBtn);
        });
      }

      doc.addEventListener("visibilitychange", () => {
        if (!doc.hidden && hasAuth()) {
          refreshAll({ showLoading: false });
        }
      });
    }

    async function init() {
      bindEvents();
      setActiveView("overview");
      const hasCookieSession = await checkSessionStatus();
      if (hasCookieSession || tokenStore.hasToken()) {
        if (!hasCookieSession && tokenStore.hasToken()) {
          state.authMethod = "bearer";
        }
        await refreshAll({ showLoading: true });
        if (hasAuth()) {
          startPolling();
        }
      } else {
        showAuthGate();
      }
    }

    return {
      state,
      tokenStore,
      init,
      checkSessionStatus,
      refreshAll,
      openInspector,
      setActiveView,
      renderOverview,
      renderPostsTable,
      renderQueueTable,
      renderInspector,
      showAuthGate,
      startPolling,
      stopPolling,
    };
  }

  if (typeof window !== "undefined" && typeof document !== "undefined") {
    const start = () => {
      const controller = createDashboardController({
        window,
        document,
        fetch: window.fetch.bind(window),
        sessionStorage: window.sessionStorage,
      });
      window.__dashboardController = controller;
      controller.init();
    };
    if (document.readyState === "loading") {
      document.addEventListener("DOMContentLoaded", start);
    } else {
      start();
    }
  }

  return {
    POLL_INTERVAL_MS,
    createDashboardController,
  };
});
