"use client";

import { type ReactElement, useCallback, useEffect, useRef, useState } from "react";
import {
  localFolderApi,
  localFolderError,
  optionsForPreset,
  serverDefaultsText,
  validateLocalFolderOptions,
  type BrowseEntry,
  type DatasetSummary,
  type DetectedMapping,
  type LocalFolderOptions,
  type LocalFolderRunFile,
  type LocalFolderSource,
  type MountInfo,
  type ProcessingPreset,
  type SyncPolicyInfo,
} from "@/modules/integrations/localFolderApi";

// Tile board (FR-0032 P4 redesign, docs/ux/local-folders-flow.md): one tile per
// folder↔dataset pairing — real sources and server-detected pairings — plus a
// New-mapping tile. Tiles are click-scoped into a batch tray; Preview all /
// Apply ready runs per-source runs and lets each tile narrate its own state.

const TILE_BORDER = "1px solid rgba(255,255,255,0.12)";
const MUTED = "rgba(237,236,234,0.6)";

const buttonStyle = {
  background: "rgba(255,255,255,0.06)",
  border: "1px solid rgba(255,255,255,0.18)",
  borderRadius: 6,
  color: "#FFFFFF",
  WebkitTextFillColor: "#FFFFFF",
  cursor: "pointer",
  fontSize: 13,
  fontWeight: 500,
  minHeight: 36,
  padding: "6px 12px",
} as const;

const scopedButtonStyle = {
  ...buttonStyle,
  background: "rgba(101,16,244,0.35)",
  borderColor: "#6510F4",
} as const;

const inputStyle = {
  background: "rgba(255,255,255,0.06)",
  border: "1px solid rgba(255,255,255,0.14)",
  borderRadius: 6,
  color: "#FFFFFF",
  fontSize: 13,
  padding: "6px 8px",
} as const;

function isTransportError(error: unknown): boolean {
  return error instanceof Error && error.message.includes("No connection");
}

function countsText(source: LocalFolderSource): string {
  const counts = source.last_run?.counts;
  if (!counts) return "no runs yet";
  const parts = Object.entries(counts)
    .filter(([, value]) => value > 0)
    .map(([name, value]) => `${name} ${value}`);
  return parts.join(" · ") || "no drift";
}

function presetLabel(source: LocalFolderSource): string {
  const options = source.options ?? {};
  if (options.processing_mode === "sequential" && options.data_per_batch === 1) return "Small memory";
  if (options.processing_mode || options.data_per_batch || options.chunks_per_batch) return "Custom";
  return "Cognee default";
}

interface WizardState {
  step: 1 | 2 | 3;
  datasetId: string;
  folderPath: string;
  entries: BrowseEntry[];
  preset: ProcessingPreset;
  processingMode: "" | "parallel" | "sequential";
  dataPerBatch: string;
  chunksPerBatch: string;
  // FR-0033: what to do when the folder has no .cogneeignore yet.
  cogneeignoreChoice: "" | "default" | "custom";
  customIgnoreText: string;
  hasCogneeignore?: boolean;
}

export default function LocalFoldersSection(): ReactElement {
  const [mounts, setMounts] = useState<MountInfo | null>(null);
  const [sources, setSources] = useState<LocalFolderSource[]>([]);
  const [detected, setDetected] = useState<DetectedMapping[]>([]);
  const [datasets, setDatasets] = useState<DatasetSummary[]>([]);
  const [scope, setScope] = useState<Set<string>>(new Set());
  const [expanded, setExpanded] = useState<string | null>(null);
  const [tileErrors, setTileErrors] = useState<Record<string, string>>({});
  const [actingKeys, setActingKeys] = useState<Set<string>>(new Set());
  const [transportError, setTransportError] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [wizardError, setWizardError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [wizard, setWizard] = useState<WizardState | null>(null);
  const [policies, setPolicies] = useState<Record<string, SyncPolicyInfo | null>>({});
  const [recentActionAt, setRecentActionAt] = useState(0);
  const scopeRef = useRef(scope);
  scopeRef.current = scope;

  const datasetName = useCallback(
    (id: string) => datasets.find((d) => d.id === id)?.name ?? id,
    [datasets],
  );

  const refresh = useCallback(async () => {
    try {
      const [mountInfo, sourceList, detectedList, datasetList] = await Promise.all([
        localFolderApi.mounts(),
        localFolderApi.listSources(),
        localFolderApi.detected(),
        localFolderApi.listDatasets().catch(() => [] as DatasetSummary[]),
      ]);
      setMounts(mountInfo);
      setSources(sourceList.sources ?? []);
      setDetected(detectedList.detected ?? []);
      setDatasets(datasetList);
      setTransportError(null);
      setError(null);
    } catch (err) {
      if (isTransportError(err)) {
        setTransportError(
          "Can't reach the API. Is the team stack running, and did you open this UI at http://127.0.0.1:3000 (the origin the API allows)?",
        );
      } else {
        setError(localFolderError(err));
      }
    }
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  const anyActive = sources.some(
    (s) => s.last_run?.state === "running" || s.last_run?.state === "queued",
  );

  // Poll-narrate while runs are in flight (or just started).
  useEffect(() => {
    if (!anyActive && Date.now() - recentActionAt > 20000) return;
    const timer = setInterval(() => void refresh(), 3000);
    return () => clearInterval(timer);
  }, [anyActive, recentActionAt, refresh]);

  const sourceKey = (id: string) => `src:${id}`;
  const detectedKey = (m: DetectedMapping) => `det:${m.dataset_id}|${m.folder_path}`;

  const toggleScope = (key: string) => {
    setScope((prev) => {
      const next = new Set(prev);
      if (next.has(key)) next.delete(key);
      else next.add(key);
      return next;
    });
  };

  const setTileError = (key: string, message: string | null) =>
    setTileErrors((prev) => ({ ...prev, [key]: message ?? "" }));

  const runFor = async (key: string, action: () => Promise<unknown>) => {
    setBusy(true);
    setActingKeys((prev) => new Set(prev).add(key));
    setRecentActionAt(Date.now());
    setTileError(key, null);
    try {
      await action();
    } catch (err) {
      if (isTransportError(err)) {
        setTransportError(
          "Can't reach the API. Is the team stack running, and did you open this UI at http://127.0.0.1:3000?",
        );
      } else {
        setTileError(key, localFolderError(err));
      }
    } finally {
      setActingKeys((prev) => {
        const next = new Set(prev);
        next.delete(key);
        return next;
      });
      setBusy(false);
      await refresh();
    }
  };

  const bindDetected = async (mapping: DetectedMapping): Promise<LocalFolderSource> => {
    const created = await localFolderApi.createSource({
      root: mapping.folder_path,
      dataset_id: mapping.dataset_id,
      options: {},
    });
    return created;
  };

  const resolveScopedSource = async (key: string): Promise<LocalFolderSource | null> => {
    if (key.startsWith("src:")) {
      return sources.find((s) => s.id === key.slice(4)) ?? null;
    }
    const mapping = detected.find((m) => detectedKey(m) === key);
    if (!mapping) return null;
    // Scoping a detected tile binds it (create + adopt), then previews.
    const created = await bindDetected(mapping);
    setScope((prev) => {
      const next = new Set(prev);
      next.delete(key);
      next.add(sourceKey(created.id));
      return next;
    });
    return created;
  };

  const previewAll = async () => {
    setBusy(true);
    setRecentActionAt(Date.now());
    for (const key of [...scopeRef.current]) {
      setActingKeys((prev) => new Set(prev).add(key));
      try {
        const source = await resolveScopedSource(key);
        if (source) await localFolderApi.preview(source.id);
      } catch (err) {
        if (isTransportError(err)) {
          setTransportError(
            "Can't reach the API. Is the team stack running, and did you open this UI at http://127.0.0.1:3000?",
          );
        } else {
          setTileError(key, localFolderError(err));
        }
      } finally {
        setActingKeys((prev) => {
          const next = new Set(prev);
          next.delete(key);
          return next;
        });
      }
    }
    setBusy(false);
    await refresh();
  };

  const readySources = sources.filter(
    (s) =>
      scope.has(sourceKey(s.id)) &&
      !s.requires_preview &&
      s.last_run?.mode === "preview" &&
      s.last_run?.state === "done",
  );
  const scopedCount = scope.size;

  const applyReady = async () => {
    setBusy(true);
    setRecentActionAt(Date.now());
    for (const source of readySources) {
      try {
        await localFolderApi.sync(source.id);
      } catch (err) {
        setTileError(sourceKey(source.id), localFolderError(err));
      }
    }
    setBusy(false);
    await refresh();
  };

  const openBrowseInto = async (path: string) => {
    try {
      const result = await localFolderApi.browse(path || undefined);
      setWizard((w) =>
        w
          ? {
              ...w,
              folderPath: result.path,
              entries: result.entries,
              hasCogneeignore: result.has_cogneeignore ?? false,
            }
          : w,
      );
    } catch (err) {
      setError(localFolderError(err));
    }
  };

  const openWizard = () => {
    setWizard({
      step: 1,
      datasetId: datasets[0]?.id ?? "",
      folderPath: mounts?.roots[0] ?? "",
      entries: [],
      preset: "default",
      processingMode: "",
      dataPerBatch: "",
      chunksPerBatch: "",
      cogneeignoreChoice: "",
      customIgnoreText: "",
    });
    if (mounts?.roots[0]) void openBrowseInto(mounts.roots[0]);
  };

  const wizardAdoptionCount = (): number | null => {
    if (!wizard) return null;
    const hit = detected.find(
      (m) => m.dataset_id === wizard.datasetId && m.folder_path === wizard.folderPath,
    );
    return hit?.document_count ?? null;
  };

  const confirmWizard = async () => {
    if (!wizard) return;
    const custom: LocalFolderOptions = {};
    if (wizard.cogneeignoreChoice) custom.cogneeignore_choice = wizard.cogneeignoreChoice;
    if (wizard.cogneeignoreChoice === "custom") {
      custom.custom_cogneeignore_text = wizard.customIgnoreText;
    }
    if (wizard.processingMode) custom.processing_mode = wizard.processingMode;
    if (wizard.dataPerBatch) custom.data_per_batch = Number(wizard.dataPerBatch);
    if (wizard.chunksPerBatch) custom.chunks_per_batch = Number(wizard.chunksPerBatch);
    const options = optionsForPreset(wizard.preset, custom);
    const invalid = validateLocalFolderOptions(options);
    if (invalid) {
      setWizardError(invalid);
      return;
    }
    setWizardError(null);
    setBusy(true);
    try {
      const created = await localFolderApi.createSource({
        root: wizard.folderPath,
        dataset_id: wizard.datasetId,
        options,
      });
      setWizard(null);
      setScope((prev) => new Set(prev).add(sourceKey(created.id)));
      await localFolderApi
        .preview(created.id)
        .catch((err) => setTileError(sourceKey(created.id), `Preview failed: ${localFolderError(err)}`));
      setRecentActionAt(Date.now());
    } catch (err) {
      if (isTransportError(err)) {
        const message =
          "Can't reach the API. Is the team stack running, and did you open this UI at http://127.0.0.1:3000?";
        setTransportError(message);
        setWizardError(message);
      } else {
        setWizardError(localFolderError(err));
      }
    } finally {
      setBusy(false);
      await refresh();
    }
  };

  const loadPolicy = async (source: LocalFolderSource) => {
    try {
      const policy = await localFolderApi.getPolicy(source.account_id);
      setPolicies((p) => ({ ...p, [source.id]: policy }));
    } catch {
      setPolicies((p) => ({ ...p, [source.id]: null }));
    }
  };

  const tileState = (source: LocalFolderSource): string => {
    if (source.last_run?.state === "running" || source.last_run?.state === "queued") {
      return `Running · ${source.last_run.phase ?? source.last_run.state}`;
    }
    if (source.requires_preview) return "Preview required";
    if (source.last_run?.state === "blocked") return "Blocked";
    if (source.last_run?.state === "failed") return "Failed — see Details";
    if (source.last_run?.state === "stopped") return "Stopped";
    if (source.last_run?.state === "done") return source.last_run.mode === "preview" ? "Preview done" : "Synced";
    return "Not run yet";
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
      <div>
        <h3 style={{ fontSize: 15, fontWeight: 600, color: "#EDECEA", margin: 0 }}>Local folders</h3>
        <p style={{ fontSize: 13, color: "rgba(237,236,234,0.55)", margin: "4px 0 0" }}>
          One tile per folder ↔ dataset pairing. Scope tiles into a resync tray, preview all,
          then apply the ready ones. Detected tiles are folders your datasets already contain
          documents from — scoping one binds it (adopting those documents) and previews.
          {mounts?.team_stack
            ? " Slots are mounted by cognee_team.py up; deployment memory settings are container environment and read-only here."
            : ""}
        </p>
      </div>

      {transportError && (
        <div
          role="alert"
          style={{ border: "1px solid #EF4444", borderRadius: 8, padding: "10px 12px", display: "flex", gap: 10, alignItems: "center" }}
        >
          <p style={{ color: "#FCA5A5", fontSize: 13, margin: 0, flex: 1 }}>{transportError}</p>
          <button style={buttonStyle} onClick={() => void refresh()}>
            Retry
          </button>
        </div>
      )}
      {error && <p style={{ color: "#EF4444", fontSize: 13, margin: 0 }}>{error}</p>}

      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(300px, 1fr))", gap: 12 }}>
        {sources.map((source) => {
          const key = sourceKey(source.id);
          const inScope = scope.has(key);
          const running = source.last_run?.state === "running" || source.last_run?.state === "queued";
          const isExpanded = expanded === key;
          const policy = policies[source.id];
          return (
            <article key={key} style={{ border: TILE_BORDER, borderRadius: 10, padding: "12px 14px", display: "flex", flexDirection: "column", gap: 8 }}>
              <div style={{ display: "flex", flexDirection: "column", gap: 2 }}>
                <span style={{ fontSize: 14, fontWeight: 600, color: "#EDECEA" }}>
                  {datasetName(source.dataset_id)}
                </span>
                <span style={{ fontSize: 12, color: MUTED, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }} title={source.root_uri}>
                  {source.root_uri.replace("file://", "")}
                </span>
              </div>
              <p aria-live="polite" style={{ fontSize: 12, color: MUTED, margin: 0 }}>
                {tileState(source)} · {countsText(source)} · {presetLabel(source)}
                {actingKeys.has(key) ? " · Working…" : ""}
              </p>
              {tileErrors[key] && <p style={{ color: "#EF4444", fontSize: 12, margin: 0 }}>{tileErrors[key]}</p>}
              <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
                <button
                  style={inScope ? scopedButtonStyle : buttonStyle}
                  aria-pressed={inScope}
                  onClick={() => toggleScope(key)}
                >
                  {inScope ? "In scope ✓" : "Add to resync"}
                </button>
                <button style={buttonStyle} disabled={busy || running} onClick={() => void runFor(key, () => localFolderApi.preview(source.id))}>
                  Preview
                </button>
                <button
                  style={buttonStyle}
                  disabled={busy || running || source.requires_preview || source.last_run?.mode !== "preview" || source.last_run?.state !== "done"}
                  title={source.requires_preview ? "Run a preview first" : "Apply the previewed drift"}
                  onClick={() => void runFor(key, () => localFolderApi.sync(source.id))}
                >
                  Apply
                </button>
                {running && (
                  <button style={buttonStyle} disabled={busy} onClick={() => void runFor(key, () => localFolderApi.stop(source.id))}>
                    Stop
                  </button>
                )}
                {source.last_run?.state === "blocked" &&
                  source.last_run?.error_class?.startsWith("cogneeignore") && (
                    <>
                      {source.cogneeignore?.writable !== false && (
                        <button
                          style={buttonStyle}
                          disabled={busy}
                          title="FR-0033: rewrite the approved .cogneeignore at the source root"
                          onClick={() => {
                            const needsCustomText =
                              source.options?.cogneeignore_choice === "custom" &&
                              !source.options?.custom_cogneeignore_text;
                            const customText = needsCustomText
                              ? window.prompt(
                                  "Paste the custom .cogneeignore content to restore (may be empty):",
                                )
                              : undefined;
                            if (needsCustomText && customText === null) return;
                            void runFor(key, () =>
                              localFolderApi.restoreCogneeignore(source.id, customText ?? undefined),
                            );
                          }}
                        >
                          Restore .cogneeignore
                        </button>
                      )}
                      <button
                        style={buttonStyle}
                        disabled={busy}
                        title="Download cogneeignore.zip containing the exact .cogneeignore template; unzip it into the source root on the host"
                        onClick={() => {
                          void localFolderApi
                            .downloadCogneeignoreTemplate()
                            .catch((err) => setTileError(key, localFolderError(err)));
                        }}
                      >
                        Download .cogneeignore
                      </button>
                      <button
                        style={buttonStyle}
                        disabled={busy}
                        title="Re-check whether .cogneeignore now exists at the source root"
                        onClick={() => void runFor(key, () => localFolderApi.cogneeignoreState(source.id))}
                      >
                        Recheck
                      </button>
                      <p style={{ fontSize: 12, color: MUTED, margin: 0, flexBasis: "100%" }}>
                        Downloaded `cogneeignore.zip`? Unzip it in the source folder on the
                        host — it contains `.cogneeignore` (show hidden files if needed) —
                        then Recheck.
                      </p>
                      {source.last_run?.error_class === "cogneeignore_compressed" && (
                        <p
                          role="alert"
                          style={{ fontSize: 12, color: "#F59E0B", margin: 0, flexBasis: "100%" }}
                        >
                          A compressed `cogneeignore.zip` was detected in this folder.
                          Unzip it there first (it contains `.cogneeignore`) — folder
                          sync/add can then proceed.
                        </p>
                      )}
                    </>
                  )}
                <button
                  style={buttonStyle}
                  aria-expanded={isExpanded}
                  onClick={() => {
                    const next = isExpanded ? null : key;
                    setExpanded(next);
                    if (next) void loadPolicy(source);
                  }}
                >
                  {isExpanded ? "Hide details" : "Details"}
                </button>
              </div>
              {isExpanded && (
                <div style={{ display: "flex", flexDirection: "column", gap: 8, borderTop: TILE_BORDER, paddingTop: 8 }}>
                  <p style={{ fontSize: 12, color: MUTED, margin: 0 }}>
                    Dataset {source.dataset_id}
                    {source.last_run
                      ? ` · last run ${source.last_run.mode} (${source.last_run.trigger}) ${source.last_run.state}`
                      : " · no runs yet"}
                    {source.last_run?.scan_status ? ` · scan ${source.last_run.scan_status} (${source.last_run.scan_finding_count ?? 0} findings)` : ""}
                  </p>
                  {serverDefaultsText(source.server_default_options) && (
                    <p style={{ fontSize: 12, color: MUTED, margin: 0 }}>
                      Processing when unset: {serverDefaultsText(source.server_default_options)}
                    </p>
                  )}
                  <ScheduleEditor
                    source={source}
                    policy={policy}
                    onChanged={() => void loadPolicy(source)}
                    onError={(message) => setTileError(key, message)}
                  />
                  <RunFilesList runId={source.last_run?.id ?? null} />
                  <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
                    {source.last_run?.error_class === "mount_changed" && (
                      <button
                        style={buttonStyle}
                        disabled={busy || running}
                        onClick={() => {
                          if (window.confirm(`Rebind ${source.root_uri} to the mount now at this slot? A preview is required before the next apply.`)) {
                            void runFor(key, () => localFolderApi.rebindSource(source.id));
                          }
                        }}
                      >
                        Rebind mount
                      </button>
                    )}
                    <button
                      style={buttonStyle}
                      disabled={busy}
                      onClick={() => {
                        if (window.confirm(`Remove source for ${source.root_uri}? Documents stay in the dataset.`)) {
                          void runFor(key, () => localFolderApi.removeSource(source.id));
                        }
                      }}
                    >
                      Remove source
                    </button>
                  </div>
                </div>
              )}
            </article>
          );
        })}

        {detected.map((mapping) => {
          const key = detectedKey(mapping);
          const inScope = scope.has(key);
          return (
            <article key={key} style={{ border: `1px dashed rgba(255,255,255,0.25)`, borderRadius: 10, padding: "12px 14px", display: "flex", flexDirection: "column", gap: 8 }}>
              <div style={{ display: "flex", flexDirection: "column", gap: 2 }}>
                <span style={{ fontSize: 14, fontWeight: 600, color: "#EDECEA" }}>
                  {mapping.dataset_name ?? datasetName(mapping.dataset_id)}
                </span>
                <span style={{ fontSize: 12, color: MUTED, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }} title={mapping.folder_path}>
                  {mapping.folder_path}
                </span>
              </div>
              <p style={{ fontSize: 12, color: "#F59E0B", margin: 0 }}>
                Detected · not yet a source · {mapping.document_count} documents found
                {actingKeys.has(key) ? " · Working…" : ""}
              </p>
              {tileErrors[key] && <p style={{ color: "#EF4444", fontSize: 12, margin: 0 }}>{tileErrors[key]}</p>}
              <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
                <button style={inScope ? scopedButtonStyle : buttonStyle} aria-pressed={inScope} onClick={() => toggleScope(key)}>
                  {inScope ? "In scope ✓ — binds on Preview" : "Add to resync"}
                </button>
                <button
                  style={buttonStyle}
                  aria-expanded={expanded === key}
                  onClick={() => setExpanded(expanded === key ? null : key)}
                >
                  {expanded === key ? "Hide details" : "Details"}
                </button>
              </div>
              {expanded === key && (
                <div style={{ display: "flex", flexDirection: "column", gap: 6, borderTop: TILE_BORDER, paddingTop: 8 }}>
                  <p style={{ fontSize: 12, color: MUTED, margin: 0 }}>
                    Dataset {mapping.dataset_id}
                    <br />
                    Folder {mapping.folder_path}
                    <br />
                    {mapping.document_count} documents already in this dataset came from this folder.
                    Scoping this tile (or pressing below) creates the source, adopts those
                    documents as members, and previews the drift — nothing is re-ingested or
                    forgotten until you press Apply.
                  </p>
                  <div style={{ display: "flex", gap: 8 }}>
                    <button
                      style={buttonStyle}
                      disabled={busy}
                      onClick={() =>
                        void runFor(key, async () => {
                          const created = await bindDetected(mapping);
                          setScope((prev) => {
                            const next = new Set(prev);
                            next.delete(key);
                            next.add(sourceKey(created.id));
                            return next;
                          });
                          await localFolderApi.preview(created.id);
                        })
                      }
                    >
                      Create source & preview
                    </button>
                  </div>
                </div>
              )}
            </article>
          );
        })}

        <button
          onClick={openWizard}
          style={{ ...buttonStyle, borderStyle: "dashed", minHeight: 120, display: "flex", flexDirection: "column", gap: 4, alignItems: "center", justifyContent: "center" }}
        >
          <span style={{ fontSize: 20 }}>＋</span>
          <span>New folder mapping</span>
          <span style={{ fontSize: 12, color: MUTED }}>Bind a folder that has no documents yet</span>
        </button>
      </div>

      {mounts && mounts.roots.length === 0 && (
        <p style={{ fontSize: 13, color: "#F59E0B", margin: 0 }}>
          No mounts configured — is the API running with COGNEE_ALLOWED_LOCAL_FILE_ROOTS set?
        </p>
      )}
      {sources.length === 0 && detected.length === 0 && mounts && mounts.roots.length > 0 && (
        <p style={{ fontSize: 13, color: MUTED, margin: 0 }}>
          No sources or detected folders yet. Use “New folder mapping” to bind a folder.
        </p>
      )}

      {scopedCount > 0 && (
        <div
          style={{
            position: "sticky",
            bottom: 12,
            border: "1px solid #6510F4",
            borderRadius: 10,
            background: "rgba(20,16,28,0.97)",
            padding: "10px 14px",
            display: "flex",
            gap: 10,
            alignItems: "center",
            flexWrap: "wrap",
          }}
        >
          <span style={{ fontSize: 13, color: "#EDECEA", fontWeight: 600 }}>
            Resync scope: {scopedCount} mapping{scopedCount === 1 ? "" : "s"}
          </span>
          <button style={buttonStyle} disabled={busy} onClick={() => void previewAll()}>
            Preview all
          </button>
          <button
            style={buttonStyle}
            disabled={busy || readySources.length === 0}
            title={readySources.length === 0 ? "No scoped source has a finished preview yet" : undefined}
            onClick={() => void applyReady()}
          >
            Apply ready ({readySources.length} of {scopedCount})
          </button>
          <button style={buttonStyle} disabled={busy} onClick={() => setScope(new Set())}>
            Clear scope
          </button>
          {readySources.length === 0 && (
            <span style={{ fontSize: 12, color: MUTED }}>
              Apply unlocks per tile after its preview finishes — run Preview all first.
            </span>
          )}
        </div>
      )}

      {wizard && (
        <div style={{ border: TILE_BORDER, borderRadius: 10, padding: 14, display: "flex", flexDirection: "column", gap: 10 }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <h4 style={{ margin: 0, fontSize: 14, color: "#EDECEA" }}>
              New folder mapping — step {wizard.step} of 3
            </h4>
            <button style={buttonStyle} onClick={() => setWizard(null)}>
              Cancel
            </button>
          </div>

          {wizard.step === 1 && (
            <label style={{ display: "flex", flexDirection: "column", gap: 6, fontSize: 13, color: "#EDECEA" }}>
              Dataset
              <select
                style={inputStyle}
                value={wizard.datasetId}
                onChange={(e) => setWizard({ ...wizard, datasetId: e.target.value })}
              >
                {datasets.map((d) => (
                  <option key={d.id} value={d.id}>
                    {d.name}
                  </option>
                ))}
                {datasets.length === 0 && <option value="">(no datasets found)</option>}
              </select>
              <span style={{ fontSize: 11, color: MUTED }}>{wizard.datasetId}</span>
              <button
                style={{ ...buttonStyle, alignSelf: "flex-start" }}
                disabled={!wizard.datasetId}
                onClick={() => setWizard({ ...wizard, step: 2 })}
              >
                Continue
              </button>
            </label>
          )}

          {wizard.step === 2 && (
            <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
              <p style={{ fontSize: 13, color: "#EDECEA", margin: 0 }}>
                Folder for <strong>{datasetName(wizard.datasetId)}</strong> — click a slot, then a folder; the highlighted folder is the root:
              </p>
              <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
                {(mounts?.roots ?? []).map((root) => (
                  <button key={root} style={wizard.folderPath === root ? scopedButtonStyle : buttonStyle} onClick={() => void openBrowseInto(root)}>
                    {root}
                  </button>
                ))}
                {(mounts?.slots ?? []).map((slot) => (
                  <button
                    key={slot.path}
                    style={wizard.folderPath === slot.path ? scopedButtonStyle : buttonStyle}
                    title={slot.host_path ? `Host: ${slot.host_path}` : "Slot not configured on this host"}
                    onClick={() => void openBrowseInto(slot.path)}
                  >
                    slot {slot.slot} — {slot.path}
                  </button>
                ))}
              </div>
              <p style={{ fontSize: 13, color: MUTED, margin: 0 }}>
                Selected: <span style={{ color: "#FFFFFF" }}>{wizard.folderPath}</span>
              </p>
              <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                {wizard.entries.map((entry) => (
                  <button
                    key={entry.path}
                    style={wizard.folderPath === entry.path ? scopedButtonStyle : buttonStyle}
                    disabled={entry.ignored}
                    title={entry.ignored ? "Ignored by cogneeignore rules" : entry.path}
                    onClick={() => void openBrowseInto(entry.path)}
                  >
                    {entry.name}/{entry.ignored ? " (ignored)" : ""}
                  </button>
                ))}
              </div>
              <div style={{ display: "flex", gap: 8 }}>
                <button style={buttonStyle} onClick={() => setWizard({ ...wizard, step: 1 })}>
                  Back
                </button>
                <button style={buttonStyle} onClick={() => setWizard({ ...wizard, step: 3 })}>
                  Continue
                </button>
              </div>
            </div>
          )}

          {wizard.step === 3 && (
            <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
              <label style={{ display: "flex", flexDirection: "column", gap: 6, fontSize: 13, color: "#EDECEA" }}>
                Processing preset
                <select
                  style={inputStyle}
                  value={wizard.preset}
                  onChange={(e) => setWizard({ ...wizard, preset: e.target.value as ProcessingPreset })}
                >
                  <option value="default">Cognee default (server settings)</option>
                  <option value="small">Small memory footprint (sequential · 1 doc · 16 chunks/batch)</option>
                  <option value="custom">Custom</option>
                </select>
              </label>
              <label style={{ display: "flex", flexDirection: "column", gap: 6, fontSize: 13, color: "#EDECEA" }}>
                .cogneeignore at the folder root (required — FR-0033)
                <select
                  style={inputStyle}
                  value={wizard.cogneeignoreChoice}
                  onChange={(e) => setWizard({ ...wizard, cogneeignoreChoice: e.target.value as WizardState["cogneeignoreChoice"] })}
                >
                  <option value="">Already present (required, or creation below)</option>
                  <option value="default">Create the standard template if missing</option>
                  <option value="custom">Create my custom file if missing</option>
                </select>
              </label>
              {wizard.cogneeignoreChoice === "custom" && (
                <textarea
                  style={{ ...inputStyle, minHeight: 90, fontFamily: "monospace" }}
                  placeholder="Custom .cogneeignore contents (may be empty)"
                  value={wizard.customIgnoreText}
                  onChange={(e) => setWizard({ ...wizard, customIgnoreText: e.target.value })}
                />
              )}
              <p style={{ fontSize: 12, color: MUTED, margin: 0 }}>
                {wizard.hasCogneeignore === true
                  ? ".cogneeignore present at the folder root ✓"
                  : wizard.hasCogneeignore === false
                    ? "No .cogneeignore at the folder root — choose creation above, or place one on the host first (team mounts are read-only in the container)."
                    : ""}
              </p>
              <button
                style={buttonStyle}
                onClick={() => {
                  void localFolderApi
                    .downloadCogneeignoreTemplate()
                    .catch((err) => setError(localFolderError(err)));
                }}
              >
                Download standard .cogneeignore
              </button>
              <p style={{ fontSize: 12, color: MUTED, margin: 0 }}>
                The download is a zip containing `.cogneeignore` — unzip it in the folder
                above (show hidden files if you don&apos;t see it afterwards).
              </p>
              {wizard.preset === "custom" && (
                <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
                  <select
                    style={inputStyle}
                    value={wizard.processingMode}
                    onChange={(e) => setWizard({ ...wizard, processingMode: e.target.value as WizardState["processingMode"] })}
                  >
                    <option value="">processing_mode: server default</option>
                    <option value="parallel">parallel</option>
                    <option value="sequential">sequential</option>
                  </select>
                  <input style={{ ...inputStyle, width: 130 }} placeholder="data_per_batch" inputMode="numeric" value={wizard.dataPerBatch} onChange={(e) => setWizard({ ...wizard, dataPerBatch: e.target.value })} />
                  <input style={{ ...inputStyle, width: 140 }} placeholder="chunks_per_batch" inputMode="numeric" value={wizard.chunksPerBatch} onChange={(e) => setWizard({ ...wizard, chunksPerBatch: e.target.value })} />
                </div>
              )}
              <p style={{ fontSize: 13, color: MUTED, margin: 0 }}>
                {wizard.folderPath} → {datasetName(wizard.datasetId)} ·{" "}
                {wizard.preset === "small" ? "Small memory footprint" : wizard.preset === "custom" ? "Custom" : "Cognee default"}
                {wizardAdoptionCount() != null
                  ? ` · ${wizardAdoptionCount()} existing documents will be adopted`
                  : " · first apply will need a preview"}
              </p>
              {wizard.hasCogneeignore === false && mounts?.team_stack && (
                <p style={{ fontSize: 12, color: "#F59E0B", margin: 0 }}>
                  Team mounts are read-only in the container: download the zip above,
                  unzip it at{" "}
                  {(() => {
                    const slot = mounts.slots.find(
                      (s) => wizard.folderPath === `/sources/${s.slot}` || wizard.folderPath.startsWith(`/sources/${s.slot}/`),
                    );
                    if (!slot?.host_path) return "the host folder for this slot";
                    const suffix = wizard.folderPath.slice(`/sources/${slot.slot}`.length);
                    return `${slot.host_path}${suffix}`;
                  })()}{" "}
                  on the host, then Recheck.
                </p>
              )}
              {wizardError && (
                <p role="alert" style={{ fontSize: 13, color: "#EF4444", margin: 0 }}>
                  {wizardError}
                </p>
              )}
              <div style={{ display: "flex", gap: 8 }}>
                <button style={buttonStyle} onClick={() => setWizard({ ...wizard, step: 2 })}>
                  Back
                </button>
                {wizard.hasCogneeignore === false && (
                  <button
                    style={buttonStyle}
                    disabled={busy}
                    title="Re-check whether .cogneeignore now exists at the folder root"
                    onClick={() => void openBrowseInto(wizard.folderPath)}
                  >
                    Recheck folder
                  </button>
                )}
                <button
                  style={buttonStyle}
                  disabled={busy || (wizard.hasCogneeignore === false && !wizard.cogneeignoreChoice)}
                  title={
                    wizard.hasCogneeignore === false && !wizard.cogneeignoreChoice
                      ? "Choose a .cogneeignore creation option above, or place the file on the host and Recheck"
                      : undefined
                  }
                  onClick={() => void confirmWizard()}
                >
                  {busy ? "Creating source…" : "Create source & preview"}
                </button>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

function ScheduleEditor({
  source,
  policy,
  onChanged,
  onError,
}: {
  source: LocalFolderSource;
  policy: SyncPolicyInfo | null | undefined;
  onChanged: () => void;
  onError: (message: string) => void;
}): ReactElement {
  const [interval, setInterval] = useState("1440");
  const [weekdays, setWeekdays] = useState("0,1,2,3,4,5,6");
  const [timezone, setTimezone] = useState("UTC");
  const [busy, setBusy] = useState(false);

  const act = async (run: () => Promise<unknown>) => {
    setBusy(true);
    try {
      await run();
      onChanged();
    } catch (err) {
      onError(localFolderError(err));
    } finally {
      setBusy(false);
    }
  };

  const intervalValue = policy?.interval_minutes ?? policy?.intervalMinutes;
  const scheduleText = policy
    ? `${intervalValue ? `${intervalValue} min` : "scheduled"}${policy.paused ? " · paused" : ""}`
    : "No schedule — syncs only when you press Preview/Apply";

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
      <p style={{ fontSize: 12, color: MUTED, margin: 0 }}>Schedule: {scheduleText}</p>
      <div style={{ display: "flex", gap: 6, flexWrap: "wrap", alignItems: "center" }}>
        <select style={inputStyle} aria-label="Interval minutes" value={interval} onChange={(e) => setInterval(e.target.value)}>
          {[15, 30, 60, 120, 240, 360, 480, 1440, 10080].map((m) => (
            <option key={m} value={m}>
              {m >= 1440 ? `${m / 1440} day(s)` : `${m} min`}
            </option>
          ))}
        </select>
        <input style={{ ...inputStyle, width: 150 }} aria-label="Weekdays (0=Monday)" value={weekdays} onChange={(e) => setWeekdays(e.target.value)} placeholder="0,1,2,3,4,5,6" />
        <input style={{ ...inputStyle, width: 150 }} aria-label="Timezone" value={timezone} onChange={(e) => setTimezone(e.target.value)} placeholder="UTC" />
        <button
          style={buttonStyle}
          disabled={busy}
          onClick={() =>
            void act(() =>
              localFolderApi.setPolicy(source.account_id, {
                interval_minutes: Number(interval),
                weekdays: weekdays.split(",").map((d) => Number(d.trim())).filter((n) => Number.isInteger(n)),
                timezone: timezone || "UTC",
              }),
            )
          }
        >
          Save schedule
        </button>
        <button style={buttonStyle} disabled={busy || !policy} onClick={() => void act(() => localFolderApi.pausePolicy(source.account_id))}>
          Pause
        </button>
        <button style={buttonStyle} disabled={busy || !policy} onClick={() => void act(() => localFolderApi.resumePolicy(source.account_id))}>
          Resume
        </button>
        <button style={buttonStyle} disabled={busy || !policy} onClick={() => void act(() => localFolderApi.clearPolicy(source.account_id))}>
          Clear
        </button>
      </div>
    </div>
  );
}

const RUN_FILE_CLASSES = ["", "new", "changed", "incomplete", "unchanged", "missing", "skipped"];

/** Paged per-file rows of the last run (FR-0032 P4): nothing is cut off — "Load more" pages until the server returns an empty page. */
function RunFilesList({ runId }: { runId: string | null }): ReactElement | null {
  const [fileClass, setFileClass] = useState("");
  const [rows, setRows] = useState<LocalFolderRunFile[]>([]);
  const [offset, setOffset] = useState(0);
  const [done, setDone] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(
    async (nextOffset: number, append: boolean) => {
      if (!runId) return;
      setLoading(true);
      setError(null);
      try {
        const page = await localFolderApi.listRunFiles(runId, nextOffset, 200, fileClass || undefined);
        const files = page.files ?? [];
        setRows((prev) => (append ? [...prev, ...files] : files));
        setOffset(nextOffset + files.length);
        setDone(files.length === 0);
      } catch (err) {
        setError(localFolderError(err));
      } finally {
        setLoading(false);
      }
    },
    [runId, fileClass],
  );

  useEffect(() => {
    setRows([]);
    setOffset(0);
    setDone(false);
    if (runId) void load(0, false);
  }, [runId, fileClass, load]);

  if (!runId) return null;
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
      <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
        <span style={{ fontSize: 12, fontWeight: 600, color: "#EDECEA" }}>Files in last run</span>
        <select
          style={inputStyle}
          aria-label="Filter run files by class"
          value={fileClass}
          onChange={(e) => setFileClass(e.target.value)}
        >
          {RUN_FILE_CLASSES.map((value) => (
            <option key={value || "all"} value={value}>
              {value || "all classes"}
            </option>
          ))}
        </select>
      </div>
      {error && <p style={{ color: "#EF4444", fontSize: 12, margin: 0 }}>{error}</p>}
      {rows.length === 0 && !loading && <p style={{ fontSize: 12, color: MUTED, margin: 0 }}>No file rows.</p>}
      {rows.map((row) => (
        <p key={`${row.relative_path}-${row.class}`} style={{ fontSize: 12, color: MUTED, margin: 0 }}>
          <span style={{ color: "#EDECEA" }}>{row.relative_path}</span> · {row.class} · {row.planned_action} ·{" "}
          {row.outcome}
          {row.error_class ? ` · ${row.error_class}` : ""}
          {row.skip_reason ? ` · skipped: ${row.skip_reason}` : ""}
        </p>
      ))}
      {!done && rows.length > 0 && (
        <button style={{ ...buttonStyle, alignSelf: "flex-start" }} disabled={loading} onClick={() => void load(offset, true)}>
          {loading ? "Loading…" : "Load more files"}
        </button>
      )}
    </div>
  );
}
