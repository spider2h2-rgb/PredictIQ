// Shared PredictIQ API client, JWT management, and UI helpers.
window.PredictIQ = (() => {
  const API_BASE = "/api/v1";
  const ACCESS_KEY = "predictiq_access_token";
  const REFRESH_KEY = "predictiq_refresh_token";
  const USER_KEY = "predictiq_user";

  function getAccessToken() {
    return localStorage.getItem(ACCESS_KEY);
  }

  function getRefreshToken() {
    return localStorage.getItem(REFRESH_KEY);
  }

  function getUser() {
    const raw = localStorage.getItem(USER_KEY);
    if (!raw) return null;
    try {
      return JSON.parse(raw);
    } catch {
      return null;
    }
  }

  function saveAuth(payload) {
    if (payload.access) localStorage.setItem(ACCESS_KEY, payload.access);
    if (payload.refresh) localStorage.setItem(REFRESH_KEY, payload.refresh);
    if (payload.user) localStorage.setItem(USER_KEY, JSON.stringify(payload.user));
  }

  function clearAuth() {
    localStorage.removeItem(ACCESS_KEY);
    localStorage.removeItem(REFRESH_KEY);
    localStorage.removeItem(USER_KEY);
  }

  function requireAuth() {
    if (!getAccessToken()) {
      window.location.href = "/login/";
      return false;
    }
    return true;
  }

  async function refreshAccessToken() {
    const refresh = getRefreshToken();
    if (!refresh) return false;
    const res = await fetch(`${API_BASE}/auth/refresh/`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ refresh }),
    });
    if (!res.ok) {
      clearAuth();
      return false;
    }
    const data = await res.json();
    if (data.access) {
      localStorage.setItem(ACCESS_KEY, data.access);
      return true;
    }
    return false;
  }

  async function request(path, options = {}, retry = true) {
    const headers = {
      "Content-Type": "application/json",
      ...(options.headers || {}),
    };
    const token = getAccessToken();
    if (token && !options.skipAuth) {
      headers.Authorization = `Bearer ${token}`;
    }

    const res = await fetch(`${API_BASE}${path}`, { ...options, headers });
    if (res.status === 401 && retry && !options.skipAuth) {
      const refreshed = await refreshAccessToken();
      if (refreshed) {
        return request(path, options, false);
      }
      clearAuth();
      window.location.href = "/login/";
      throw new Error("Session expired. Please log in again.");
    }

    const text = await res.text();
    let data = {};
    try {
      data = text ? JSON.parse(text) : {};
    } catch {
      data = { detail: text || "Unexpected server response." };
    }

    if (!res.ok) {
      const detail = data.detail;
      let msg = `Request failed (${res.status})`;
      if (typeof detail === "string") {
        msg = detail;
      } else if (detail && typeof detail === "object") {
        msg = Object.entries(detail)
          .map(([k, v]) => `${k}: ${Array.isArray(v) ? v.join(", ") : v}`)
          .join(" | ");
      }
      throw new Error(msg);
    }
    return data;
  }

  async function logout() {
    try {
      const refresh = getRefreshToken();
      await request("/auth/logout/", {
        method: "POST",
        body: JSON.stringify({ refresh }),
      }, false);
    } catch {
      // Ignore network errors during logout cleanup
    } finally {
      clearAuth();
      window.location.href = "/login/";
    }
  }

  function statusBadge(status) {
    const s = String(status || "UNKNOWN").toUpperCase();
    const styles = {
      HEALTHY: "border-emerald-500/30 bg-emerald-500/15 text-emerald-300",
      LOW: "border-emerald-500/30 bg-emerald-500/15 text-emerald-300",
      WARNING: "border-amber-500/30 bg-amber-500/15 text-amber-300",
      MEDIUM: "border-amber-500/30 bg-amber-500/15 text-amber-300",
      CRITICAL: "border-rose-500/30 bg-rose-500/15 text-rose-300",
      HIGH: "border-rose-500/30 bg-rose-500/15 text-rose-300",
      OFFLINE: "border-slate-600 bg-slate-800 text-slate-300",
    };
    const cls = styles[s] || "border-slate-600 bg-slate-800 text-slate-300";
    return `<span class="inline-flex items-center rounded-full border px-2.5 py-0.5 text-xs font-semibold ${cls}">${s}</span>`;
  }

  function formatDate(iso) {
    if (!iso) return "—";
    const d = new Date(iso);
    return Number.isNaN(d.getTime()) ? String(iso) : d.toLocaleString();
  }

  function formatProb(prob) {
    if (prob === null || prob === undefined) return "—";
    return `${(Number(prob) * 100).toFixed(2)}%`;
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#39;");
  }

  async function _rawFetch(path, options = {}, retry = true) {
    const headers = { ...(options.headers || {}) };
    const token = getAccessToken();
    if (token && !options.skipAuth) {
      headers.Authorization = `Bearer ${token}`;
    }
    const res = await fetch(`${API_BASE}${path}`, { ...options, headers });
    if (res.status === 401 && retry && !options.skipAuth) {
      const refreshed = await refreshAccessToken();
      if (refreshed) {
        return _rawFetch(path, options, false);
      }
      clearAuth();
      window.location.href = "/login/";
      throw new Error("Session expired. Please log in again.");
    }
    return res;
  }

  async function requestFormData(path, formData, retry = true) {
    const res = await _rawFetch(path, { method: "POST", body: formData }, retry);
    const text = await res.text();
    let data = {};
    try {
      data = text ? JSON.parse(text) : {};
    } catch {
      data = { detail: text || "Unexpected server response." };
    }
    if (!res.ok) {
      const detail = data.detail;
      let msg = `Upload failed (${res.status})`;
      if (typeof detail === "string") msg = detail;
      else if (detail && typeof detail === "object") {
        msg = Object.entries(detail).map(([k, v]) => `${k}: ${Array.isArray(v) ? v.join(", ") : v}`).join(" | ");
      }
      throw new Error(msg);
    }
    return data;
  }

  async function downloadFile(path, fallbackFilename, retry = true) {
    const res = await _rawFetch(path, { method: "GET" }, retry);
    if (!res.ok) {
      const text = await res.text();
      let msg = `Download failed (${res.status})`;
      try {
        const err = JSON.parse(text);
        if (err.detail) msg = err.detail;
      } catch {
        if (text) msg = text;
      }
      throw new Error(msg);
    }
    const blob = await res.blob();
    const disp = res.headers.get("Content-Disposition") || "";
    const match = disp.match(/filename="?([^"]+)"?/i);
    const filename = (match && match[1]) || fallbackFilename;
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function sourceBadge(source) {
    const s = String(source || "legacy").toLowerCase();
    const styles = {
      production: "border-sky-500/30 bg-sky-500/15 text-sky-300",
      simulator: "border-purple-500/30 bg-purple-500/15 text-purple-300",
      seed: "border-slate-600 bg-slate-800 text-slate-300",
      legacy: "border-amber-500/30 bg-amber-500/15 text-amber-300",
    };
    const cls = styles[s] || styles.legacy;
    return `<span class="inline-flex items-center rounded border px-2 py-0.5 text-[11px] font-medium uppercase ${cls}">${escapeHtml(s)}</span>`;
  }

  function outcomeBadge(outcome, label) {
    const o = String(outcome || "PENDING").toUpperCase();
    const styles = {
      FAULT_FOUND: "border-rose-500/30 bg-rose-500/15 text-rose-300",
      NO_FAULT_FOUND: "border-emerald-500/30 bg-emerald-500/15 text-emerald-300",
      FOLLOW_UP_NEEDED: "border-amber-500/30 bg-amber-500/15 text-amber-300",
      PENDING: "border-sky-500/30 bg-sky-500/15 text-sky-300",
    };
    const cls = styles[o] || styles.PENDING;
    return `<span class="inline-flex items-center rounded border px-2 py-0.5 text-[11px] font-semibold ${cls}">${escapeHtml(label || o)}</span>`;
  }

  function renderRecommendations(recs) {
    if (!Array.isArray(recs) || !recs.length) {
      return `<div class="rounded-lg border border-slate-800 bg-slate-950 p-3 text-xs text-slate-400">No specific maintenance actions flagged.</div>`;
    }
    return `<div class="space-y-2">${recs.map((r) => {
      const p = String(r.priority || "INFO").toUpperCase();
      const boxCls = p === "CRITICAL"
        ? "border-rose-500/30 bg-rose-500/10"
        : p === "WARNING"
          ? "border-amber-500/30 bg-amber-500/10"
          : "border-emerald-500/30 bg-emerald-500/10";
      const tagCls = p === "CRITICAL"
        ? "text-rose-300"
        : p === "WARNING"
          ? "text-amber-300"
          : "text-emerald-300";
      return `
        <div class="rounded-lg border ${boxCls} p-3 text-xs">
          <div class="flex flex-wrap items-center justify-between gap-2">
            <span class="font-semibold text-white">${escapeHtml(r.title)}</span>
            <span class="font-semibold uppercase ${tagCls}">${escapeHtml(p)} · ${escapeHtml(r.category)}</span>
          </div>
          <p class="mt-1 leading-relaxed text-slate-200">${escapeHtml(r.action)}</p>
          <div class="mt-1 text-[11px] text-slate-400">Trigger: ${escapeHtml(r.trigger)}</div>
        </div>
      `;
    }).join("")}</div>`;
  }

  return {
    request,
    requestFormData,
    downloadFile,
    renderRecommendations,
    sourceBadge,
    outcomeBadge,
    saveAuth,
    clearAuth,
    getUser,
    getAccessToken,
    requireAuth,
    logout,
    statusBadge,
    formatDate,
    formatProb,
    escapeHtml,
  };
})();
