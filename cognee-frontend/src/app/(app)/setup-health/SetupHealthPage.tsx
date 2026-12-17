"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import { TrackPageView } from "@/modules/analytics";
import {
  fetchSetupHealth,
  testComponent,
  testEndToEnd,
  type ComponentTestResult,
  type EndToEndResult,
  type SetupHealthReport,
} from "@/modules/health/health";
import styles from "../settings/SettingsPage.module.css";

function badge(status?: string | boolean | null) {
  const s = typeof status === "boolean" ? (status ? "healthy" : "unhealthy") : (status || "unknown");
  const v = String(s).toLowerCase();
  // Dark-theme semantic fills: translucent tint + semantic text, matching the
  // rest of the app (SetupConnectorCard, connections, sessions).
  if (["healthy", "ready", "ok", "pass", "true"].includes(v)) {
    return { label: String(s), color: "#22C55E", bg: "rgba(34,197,94,0.14)", border: "rgba(34,197,94,0.35)" };
  }
  if (["degraded", "warning"].includes(v)) {
    return { label: String(s), color: "#F59E0B", bg: "rgba(245,158,11,0.14)", border: "rgba(245,158,11,0.35)" };
  }
  if (v === "superseded") {
    return { label: "Superseded", color: "#F59E0B", bg: "rgba(245,158,11,0.14)", border: "rgba(245,158,11,0.35)" };
  }
  if (["unhealthy", "not ready", "fail", "error", "false"].includes(v)) {
    return { label: String(s), color: "#FF8A8A", bg: "rgba(239,68,68,0.15)", border: "rgba(239,68,68,0.35)" };
  }
  return { label: String(s), color: "rgba(237,236,234,0.7)", bg: "rgba(255,255,255,0.06)", border: "rgba(255,255,255,0.14)" };
}

function StatusPill({ value }: { value?: string | boolean | null }) {
  const b = badge(value);
  return <span style={{ display: "inline-block", padding: "2px 8px", borderRadius: 999, fontSize: 12, fontWeight: 600, color: b.color, background: b.bg, border: `1px solid ${b.border}` }}>{b.label}</span>;
}

function fmtTime(v?: string | null) {
  if (!v) return "Never / not recorded";
  const d = new Date(v);
  if (Number.isNaN(d.getTime())) return v;
  return d.toLocaleString();
}

export function isSupersededError(error: { superseded?: boolean; superseded_at?: string | null; status?: string | null }) {
  return error.superseded === true
    || Boolean(error.superseded_at)
    || error.status?.toLowerCase() === "superseded";
}

// "Endpoint configured" and "API key configured" are facts, not health checks:
// a hosted provider uses its SDK default endpoint when none is set, and a local
// embedding model needs no key. Absence is neutral here; config validity is
// reported by its own row, so do not turn a normal default into a red badge.
const LOCAL_LLM_PROVIDERS = new Set(["ollama", "llama_cpp", "mcp-sampling"]);
const LOCAL_EMBEDDING_PROVIDERS = new Set(["fastembed", "ollama", "llama_cpp"]);

function ConfiguredValue({ configured, absent }: { configured?: boolean | null; absent: string }) {
  return configured
    ? <span style={{ color: "#22C55E" }}>Configured</span>
    : <span style={{ color: "rgba(237,236,234,0.55)" }}>{absent}</span>;
}

// The report leaves LLM/embedding connectivity "degraded" because it does not
// call the provider on page load. Once "Test connection" has run, that result is
// the live connectivity: show it instead of the stale "not checked" state.
function liveState(
  connectivity: { status?: string; details?: string } | null | undefined,
  result: ComponentTestResult | undefined,
) {
  if (result) {
    return {
      status: result.passed ? "healthy" : "unhealthy",
      details: result.details || (result.passed ? "Test passed." : "Test failed."),
    };
  }
  return {
    status: connectivity?.status || "not checked",
    details: connectivity?.details || "Not checked yet",
  };
}

function Card({ title, subtitle, children }: { title: string; subtitle?: string; children: React.ReactNode }) {
  return (
    <section className={styles.card} aria-labelledby={title.replace(/\s+/g, "-").toLowerCase()}>
      <h2 id={title.replace(/\s+/g, "-").toLowerCase()}>{title}</h2>
      {subtitle ? <p className={styles.subtitle}>{subtitle}</p> : null}
      <div className={styles.section}>{children}</div>
    </section>
  );
}

function Row({ label, value }: { label: string; value: React.ReactNode }) {
  return (
    <div style={{ display: "flex", justifyContent: "space-between", gap: 12, padding: "6px 0", borderBottom: "1px solid rgba(255,255,255,0.08)" }}>
      <span style={{ fontSize: 13, color: "rgba(237,236,234,0.6)" }}>{label}</span>
      <span style={{ fontSize: 13, color: "#edecea", textAlign: "right", wordBreak: "break-word" }}>{value}</span>
    </div>
  );
}

export default function SetupHealthPage() {
  const [report, setReport] = useState<SetupHealthReport | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [componentResults, setComponentResults] = useState<Record<string, ComponentTestResult>>({});
  const [testing, setTesting] = useState<Record<string, boolean>>({});
  const [e2e, setE2e] = useState<EndToEndResult | null>(null);
  const [e2eLoading, setE2eLoading] = useState(false);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await fetchSetupHealth();
      setReport(data);
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : "Failed to load setup health report");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => { void load(); }, [load]);

  const runTest = async (component: string) => {
    setTesting((s) => ({ ...s, [component]: true }));
    try {
      const result = await testComponent(component);
      setComponentResults((s) => ({ ...s, [component]: result }));
    } catch (e: unknown) {
      setComponentResults((s) => ({ ...s, [component]: { component, status: "error", passed: false, details: e instanceof Error ? e.message : "Test failed" } }));
    } finally {
      setTesting((s) => ({ ...s, [component]: false }));
    }
  };

  const runE2E = async () => {
    setE2eLoading(true);
    try {
      const result = await testEndToEnd();
      setE2e(result);
    } catch (e: unknown) {
      setE2e({ status: "fail", passed: false, details: e instanceof Error ? e.message : "End-to-end test failed", steps: [] });
    } finally {
      setE2eLoading(false);
    }
  };

  const webUiStatus = "ready"; // this page rendered

  const overall = report?.status || (error ? "unhealthy" : "unknown");

  // The report compares config with the recorded datasets; clicking "Test
  // connection" on embedding adds the live probe result, so prefer that.
  const embeddingAgreement =
    componentResults["embedding_service"]?.dimension_agreement ??
    report?.embedding.dimension_agreement;

  const llmLive = liveState(report?.llm.connectivity, componentResults["llm_provider"]);
  const embeddingLive = liveState(report?.embedding.connectivity, componentResults["embedding_service"]);
  const llmKeyAbsent = LOCAL_LLM_PROVIDERS.has((report?.llm.provider || "").toLowerCase())
    ? "Not required (local provider)"
    : "Not set";
  const embeddingKeyAbsent = LOCAL_EMBEDDING_PROVIDERS.has((report?.embedding.provider || "").toLowerCase())
    ? "Not required (local model)"
    : "Not set";

  const componentCards = useMemo(() => {
    if (!report) return [];
    return [
      { key: "relational_db", title: "Relational DB", provider: report.relational_db.provider, configured: report.relational_db.configured, connectivity: report.relational_db.connectivity },
      { key: "vector_db", title: "Vector DB", provider: report.vector_db.provider, configured: report.vector_db.configured, connectivity: report.vector_db.connectivity },
      { key: "graph_db", title: "Graph DB", provider: report.graph_db.provider, configured: report.graph_db.configured, connectivity: report.graph_db.connectivity },
      { key: "file_storage", title: "File Storage", provider: report.file_storage.provider, configured: report.file_storage.configured, connectivity: report.file_storage.connectivity },
      { key: "llm_provider", title: "LLM Provider", provider: report.llm.provider, configured: report.llm.config.valid || report.llm.api_key_configured || report.llm.endpoint_configured, connectivity: report.llm.connectivity },
      { key: "embedding_service", title: "Embedding Service", provider: report.embedding.provider, configured: report.embedding.config.valid, connectivity: report.embedding.connectivity },
    ];
  }, [report]);

  return (
    <div className={styles.page}>
      <TrackPageView page="Setup Health" />
      <header className={styles.header} style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: 16 }}>
        <div>
          <h1>Setup &amp; Integration Health</h1>
          <p>Check local configuration, live connectivity, and real end-to-end memory verification. Secrets are never shown.</p>
        </div>
        <button onClick={() => void load()} disabled={loading} style={{ padding: "8px 12px", borderRadius: 8, border: "1px solid rgba(255,255,255,0.18)", background: "rgba(255,255,255,0.06)", color: "#edecea", cursor: "pointer" }}>
          {loading ? "Refreshing..." : "Refresh"}
        </button>
      </header>

      {error ? <div style={{ marginBottom: 16, padding: 12, borderRadius: 8, background: "rgba(220,38,38,0.12)", color: "#fca5a5", border: "1px solid rgba(220,38,38,0.3)" }}>{error}</div> : null}

      <div className={styles.grid}>
        <Card title="Overall Status" subtitle="API is reachable. Web UI status is reported by this page.">
          <Row label="Overall" value={<StatusPill value={overall} />} />
          <Row label="API" value={<StatusPill value={report?.api?.status || (error ? "not ready" : "ready")} />} />
          <Row label="Web UI" value={<StatusPill value={webUiStatus} />} />
          <Row label="Version" value={report?.version || "unknown"} />
          <Row label="Checked at" value={fmtTime(report?.timestamp)} />
          <p className={styles.subtitle} style={{ marginTop: 8 }}>Statuses are separated: config validity, live connectivity, and end-to-end verification.</p>
        </Card>

        <Card title="LLM Configuration" subtitle="Safe fields only (no API keys/endpoints/secrets).">
          <Row label="Provider" value={report?.llm.provider || "unknown"} />
          <Row label="Model" value={report?.llm.model || "unknown"} />
          <Row label="Endpoint type" value={report?.llm.endpoint_type || "unknown"} />
          <Row label="Endpoint configured" value={<ConfiguredValue configured={report?.llm.endpoint_configured} absent="Using provider default" />} />
          <Row label="API key configured" value={<ConfiguredValue configured={report?.llm.api_key_configured} absent={llmKeyAbsent} />} />
          <Row label="Config valid" value={<StatusPill value={!!report?.llm.config.valid} />} />
          <Row label="Live connectivity" value={<StatusPill value={llmLive.status} />} />
          <p className={styles.subtitle} style={{ marginTop: 8 }}>{report?.llm.config.details}</p>
        </Card>

        <Card title="Embedding Configuration" subtitle="Safe fields only (no API keys/endpoints/secrets).">
          <Row label="Provider" value={report?.embedding.provider || "unknown"} />
          <Row label="Model" value={report?.embedding.model || "unknown"} />
          <Row label="Vector dimension" value={report?.embedding.vector_dimension ?? "unknown"} />
          <Row label="Endpoint type" value={report?.embedding.endpoint_type || "unknown"} />
          <Row label="Endpoint configured" value={<ConfiguredValue configured={report?.embedding.endpoint_configured} absent="Using provider default" />} />
          <Row label="API key configured" value={<ConfiguredValue configured={report?.embedding.api_key_configured} absent={embeddingKeyAbsent} />} />
          <Row label="Config valid" value={<StatusPill value={!!report?.embedding.config.valid} />} />
          <Row label="Live connectivity" value={<StatusPill value={embeddingLive.status} />} />
          <Row label="Dimension agreement" value={<StatusPill value={embeddingAgreement?.status || "not checked"} />} />
          <Row
            label="Configured / probe"
            value={`${embeddingAgreement?.configured_dimension ?? "unknown"} / ${embeddingAgreement?.probe_dimension ?? "not run"}`}
          />
          <Row
            label="Datasets checked"
            value={`${embeddingAgreement?.datasets_checked ?? 0} (${embeddingAgreement?.mismatched_datasets?.length ?? 0} mismatch)`}
          />
          <p className={styles.subtitle} style={{ marginTop: 8 }}>{report?.embedding.config.details}</p>
          {embeddingAgreement?.details ? (
            <p className={styles.subtitle} style={{ marginTop: 8 }}>{embeddingAgreement.details}</p>
          ) : null}
          {embeddingAgreement?.mismatched_datasets?.length ? (
            <div style={{ marginTop: 6 }}>
              {embeddingAgreement.mismatched_datasets.map((dataset) => (
                <p key={dataset.dataset_id} className={styles.subtitle} style={{ margin: 0 }}>
                  {dataset.dataset_name || dataset.dataset_id}: built with {dataset.stored_model || "an earlier model"} ({dataset.stored_dimension ?? "unknown"} dimensions)
                </p>
              ))}
            </div>
          ) : null}
          {embeddingAgreement?.remediation ? (
            <p className={styles.subtitle} style={{ marginTop: 8 }}>
              <strong>Remediation:</strong> {embeddingAgreement.remediation}
            </p>
          ) : null}
        </Card>

        <Card title="Structured Output" subtitle="Capability/config status used by local cognify/memory flows.">
          <Row label="Framework" value={report?.llm.structured_output_framework || "unknown"} />
          <Row label="Instructor mode" value={report?.llm.instructor_mode || "n/a"} />
          <Row label="Configured/capable" value={<StatusPill value={!!report?.llm.structured_output_capable} />} />
          <p className={styles.subtitle} style={{ marginTop: 8 }}>{report?.llm.structured_output_status}</p>
        </Card>

        <Card title="Datasets & Last Operations" subtitle="Shows whether data exists and when core operations last succeeded.">
          <Row label="Datasets available" value={<StatusPill value={!!report?.datasets.available} />} />
          <Row label="Dataset count" value={report?.datasets.dataset_count ?? 0} />
          <Row label="Last ingestion (add)" value={fmtTime(report?.datasets.last_ingestion?.timestamp)} />
          <Row label="Last cognify" value={fmtTime(report?.datasets.last_cognify?.timestamp)} />
          <Row label="Last search" value={fmtTime(report?.datasets.last_search?.timestamp)} />
        </Card>

        <Card title="End-to-End Verification" subtitle="Runs a temporary write/read/delete probe (requires auth).">
          <p className={styles.subtitle}>This proves actual memory write/read, not just config or connectivity.</p>
          <button onClick={() => void runE2E()} disabled={e2eLoading} style={{ marginTop: 8, padding: "8px 12px", borderRadius: 8, border: "1px solid rgba(255,255,255,0.18)", background: "rgba(255,255,255,0.06)", color: "#edecea", cursor: "pointer" }}>
            {e2eLoading ? "Running..." : "Run end-to-end test"}
          </button>
          {e2e ? (
            <div style={{ marginTop: 10 }}>
              <Row label="Result" value={<StatusPill value={e2e.passed ? "pass" : "fail"} />} />
              <Row label="Details" value={e2e.details} />
              {e2e.steps?.map((s, i) => (
                <Row key={i} label={`Step: ${s.step}`} value={<span><StatusPill value={s.passed ? "pass" : "fail"} /> <span style={{ marginLeft: 8 }}>{s.details}</span></span>} />
              ))}
              {e2e.remediation ? <p className={styles.subtitle} style={{ marginTop: 8 }}><strong>Remediation:</strong> {e2e.remediation}</p> : null}
            </div>
          ) : null}
        </Card>
      </div>

      <h2 style={{ margin: "20px 0 10px", fontSize: 16 }}>Component Tests</h2>
      <div className={styles.grid}>
        {componentCards.map((c) => {
          const r = componentResults[c.key];
          const live = liveState(c.connectivity, r);
          return (
            <Card key={c.key} title={c.title} subtitle={`Provider: ${c.provider || "unknown"}`}>
              <Row label="Configured" value={<StatusPill value={c.configured} />} />
              <Row label="Live connectivity" value={<StatusPill value={live.status} />} />
              <Row label="Details" value={live.details} />
              <button onClick={() => void runTest(c.key)} disabled={!!testing[c.key]} style={{ marginTop: 8, padding: "8px 12px", borderRadius: 8, border: "1px solid rgba(255,255,255,0.18)", background: "rgba(255,255,255,0.06)", color: "#edecea", cursor: "pointer" }}>
                {testing[c.key] ? "Testing..." : "Test connection"}
              </button>
              {r?.remediation ? <p className={styles.subtitle} style={{ marginTop: 8 }}><strong>Remediation:</strong> {r.remediation}</p> : null}
            </Card>
          );
        })}
      </div>

      <h2 style={{ margin: "20px 0 10px", fontSize: 16 }}>Recent Errors</h2>
      <section className={styles.card}>
        <p className={styles.subtitle}>Recent pipeline/operation errors (sanitized). Secrets are redacted.</p>
        {(!report?.recent_errors || report.recent_errors.length === 0) ? (
          <p className={styles.subtitle} style={{ marginTop: 8 }}>No recent errors recorded.</p>
        ) : (
          <div style={{ marginTop: 8, display: "flex", flexDirection: "column", gap: 10 }}>
            {report.recent_errors.map((err, i) => {
              const superseded = isSupersededError(err);
              return (
              <div key={i} style={{
                border: superseded ? "1px solid rgba(245,158,11,0.25)" : "1px solid rgba(220,38,38,0.25)",
                background: superseded ? "rgba(245,158,11,0.08)" : "rgba(220,38,38,0.08)",
                borderRadius: 8,
                padding: 10,
              }}>
                <div style={{ display: "flex", justifyContent: "space-between", gap: 8, flexWrap: "wrap" }}>
                  <strong style={{ fontSize: 13, color: "#edecea" }}>{err.component}{err.operation ? ` / ${err.operation}` : ""}</strong>
                  <span style={{ display: "flex", gap: 8, alignItems: "center", fontSize: 12, color: "rgba(237,236,234,0.6)" }}>
                    {superseded ? <StatusPill value="superseded" /> : null}
                    <span>{fmtTime(err.timestamp)}</span>
                  </span>
                </div>
                <div style={{ fontSize: 13, marginTop: 6, color: superseded ? "rgba(237,236,234,0.75)" : "#fca5a5" }}>{err.error}</div>
                {err.superseded_at ? (
                  <div style={{ fontSize: 12, marginTop: 6, color: "rgba(237,236,234,0.6)" }}>
                    Superseded by a successful run at {fmtTime(err.superseded_at)}
                  </div>
                ) : null}
                {err.remediation ? <div style={{ fontSize: 12, marginTop: 6, color: "rgba(237,236,234,0.75)" }}><strong>Remediation:</strong> {err.remediation}</div> : null}
              </div>
              );
            })}
          </div>
        )}
      </section>
    </div>
  );
}
