// Local-folder sources (FR-0032): browse server mounts, bind a root to a
// dataset, preview/apply drift, stop a run, and read run history. Scheduling
// itself is the generic sync-policy surface keyed by the source's account id.
import localFetch from "@/modules/instances/localFetch";

export interface LocalFolderOptions {
  documents_only?: boolean;
  processing_mode?: "parallel" | "sequential" | null;
  data_per_batch?: number | null;
  chunks_per_batch?: number | null;
  node_set?: string[] | null;
  exclude?: string[];
  // FR-0033 reconcile decision recorded at creation.
  cogneeignore_choice?: "default" | "custom" | null;
  custom_cogneeignore_text?: string | null;
  cogneeignore_template_version?: number | null;
}

export interface LocalFolderRun {
  id: string;
  mode: "preview" | "apply";
  trigger: string;
  state: string;
  phase?: string | null;
  counts?: Record<string, number> | null;
  applied_counts?: Record<string, number> | null;
  scan_status?: string | null;
  scan_finding_count?: number;
  error_class?: string | null;
  error_message?: string | null;
  started_at?: string | null;
  ended_at?: string | null;
}

export interface CogneeignoreState {
  present: boolean;
  compressed_present?: boolean;
  compressed_path?: string | null;
  writable: boolean;
  host_path: string | null;
  root: string;
  template_version: number;
}

export interface LocalFolderSource {
  id: string;
  account_id: string;
  root_uri: string;
  dataset_id: string;
  slot?: number | null;
  slot_host_path?: string | null;
  cogneeignore?: CogneeignoreState | null;
  options?: LocalFolderOptions | null;
  effective_options?: Record<string, unknown> | null;
  server_default_options?: Record<string, unknown> | null;
  requires_preview: boolean;
  preview_generation: number;
  last_run?: LocalFolderRun | null;
}

export interface LocalFolderMember {
  data_id: string;
  source_id: string;
  dataset_id: string;
  relative_path: string;
  processed: boolean;
}

export interface LocalFolderMembersResponse {
  members: LocalFolderMember[];
  can_write: boolean;
  can_delete: boolean;
}

/**
 * One-line rendering of the server's own processing defaults, e.g.
 * "server default: sequential, 16 chunks/batch". Null fields are the server
 * applying no dated default for that option, so they are left out.
 */
export function serverDefaultsText(defaults: Record<string, unknown> | null | undefined): string | null {
  if (!defaults) return null;
  const parts: string[] = [];
  if (typeof defaults.processing_mode === "string") parts.push(defaults.processing_mode);
  if (typeof defaults.chunks_per_batch === "number") parts.push(`${defaults.chunks_per_batch} chunks/batch`);
  if (typeof defaults.data_per_batch === "number") parts.push(`${defaults.data_per_batch} doc/batch`);
  return parts.length > 0 ? `server default: ${parts.join(", ")}` : null;
}

export interface LocalFolderRunFile {
  relative_path: string;
  class: string;
  planned_action: string;
  outcome: string;
  data_id?: string | null;
  error_class?: string | null;
  skip_reason?: string | null;
}

export interface MountInfo {
  roots: string[];
  slots: Array<{ slot: number; path: string; host_path: string | null }>;
  team_stack: boolean;
}

export interface BrowseEntry {
  name: string;
  path: string;
  ignored: boolean;
}

export type ProcessingPreset = "default" | "small" | "custom";

/**
 * Map a preset choice to stored processing options. "default" sends nothing
 * (server defaults apply); "small" is the low-memory profile proven on the
 * 16 GB team host; "custom" passes the caller's fields through.
 */
export function optionsForPreset(
  preset: ProcessingPreset,
  custom: LocalFolderOptions,
): LocalFolderOptions {
  if (preset === "small") {
    return { processing_mode: "sequential", data_per_batch: 1, chunks_per_batch: 16 };
  }
  if (preset === "custom") {
    return { ...custom };
  }
  return {};
}

/** The one combination the server refuses, caught before a request is sent. */
export function validateLocalFolderOptions(options: LocalFolderOptions): string | null {
  if (options.processing_mode === "sequential" && (options.data_per_batch ?? 1) > 1) {
    return "processing_mode 'sequential' processes one document at a time, so data_per_batch must be 1 or unset.";
  }
  if (options.data_per_batch != null && options.data_per_batch < 1) {
    return "data_per_batch must be a positive integer.";
  }
  if (options.chunks_per_batch != null && options.chunks_per_batch < 1) {
    return "chunks_per_batch must be a positive integer.";
  }
  return null;
}

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await localFetch(`/v1/integrations/local_folder/${path}`, options);
  const text = await response.text();
  const parsed = text ? JSON.parse(text) : {};
  if (response.ok === false) {
    // FR-0033 iteration: HTTP errors must throw (a 422 body returned as a
    // "successful" create made the wizard close without creating anything).
    // Structured gate refusals carry {code, message} in detail.
    const detail = (parsed as { detail?: unknown }).detail;
    const message =
      typeof detail === "string"
        ? detail
        : detail && typeof detail === "object" && "message" in detail
          ? String((detail as { message: unknown }).message)
          : `Request failed (${response.status})`;
    const error = new Error(message) as Error & { code?: string };
    if (detail && typeof detail === "object" && "code" in detail) {
      error.code = String((detail as { code: unknown }).code);
    }
    throw error;
  }
  return parsed as T;
}

export interface DetectedMapping {
  dataset_id: string;
  dataset_name: string | null;
  folder_path: string;
  root_uri: string;
  document_count: number;
}

export interface DatasetSummary {
  id: string;
  name: string;
}

export interface SyncPolicyInfo {
  interval_minutes?: number;
  intervalMinutes?: number;
  weekdays?: number[];
  timezone?: string;
  paused?: boolean;
  [key: string]: unknown;
}

function json(method: string, body?: unknown): RequestInit {
  return {
    method,
    headers: { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  };
}

export const localFolderApi = {
  mounts: () => request<MountInfo>("mounts"),
  detected: () => request<{ detected: DetectedMapping[] }>("detected"),
  listDatasets: async (): Promise<DatasetSummary[]> => {
    const response = await localFetch("/v1/datasets/");
    const body = await response.json();
    const rows = Array.isArray(body) ? body : [];
    return rows
      .filter((row: { id?: string; name?: string }) => row?.id && row?.name)
      .map((row: { id: string; name: string }) => ({ id: row.id, name: row.name }));
  },
  getPolicy: (accountId: string) =>
    request<SyncPolicyInfo>(`sync/policy?account_id=${encodeURIComponent(accountId)}`),
  setPolicy: (accountId: string, policy: { interval_minutes: number; weekdays: number[]; timezone: string }) =>
    request<SyncPolicyInfo>(
      `sync/policy?account_id=${encodeURIComponent(accountId)}`,
      json("PUT", policy),
    ),
  pausePolicy: (accountId: string) =>
    request<SyncPolicyInfo>(`sync/policy/pause?account_id=${encodeURIComponent(accountId)}`, json("POST", {})),
  resumePolicy: (accountId: string) =>
    request<SyncPolicyInfo>(`sync/policy/resume?account_id=${encodeURIComponent(accountId)}`, json("POST", {})),
  clearPolicy: (accountId: string) =>
    request<Record<string, never>>(`sync/policy?account_id=${encodeURIComponent(accountId)}`, {
      method: "DELETE",
    }),
  browse: (path?: string) =>
    request<{ path: string; entries: BrowseEntry[]; has_cogneeignore?: boolean }>(
      path ? `browse?path=${encodeURIComponent(path)}` : "browse",
    ),
  cogneeignoreTemplate: async (): Promise<string> => {
    const response = await localFetch("/v1/integrations/local_folder/cogneeignore-template");
    return response.text();
  },
  cogneeignoreState: (sourceId: string) =>
    request<{
      present: boolean;
      writable: boolean;
      host_path: string | null;
      root: string;
      template_version: number;
    }>(`sources/${sourceId}/cogneeignore-state`),
  // Download the template as a zip whose single entry is exactly
  // `.cogneeignore`. Browsers strip leading dots from download filenames
  // (and the save picker splits `.cogneeignore` into name+extension), so no
  // download attribute can produce the dotfile name directly; the archive
  // entry name is preserved verbatim on extraction.
  downloadCogneeignoreTemplate: async (): Promise<void> => {
    const response = await localFetch("/v1/integrations/local_folder/cogneeignore-template.zip");
    const blob = new Blob([await response.blob()], { type: "application/zip" });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "cogneeignore.zip";
    anchor.click();
    URL.revokeObjectURL(url);
  },
  listSources: () => request<{ sources: LocalFolderSource[] }>("sources"),
  getSource: (sourceId: string) => request<LocalFolderSource>(`sources/${sourceId}`),
  createSource: (input: { root: string; dataset_id: string; options?: LocalFolderOptions }) =>
    request<LocalFolderSource>("sources", json("POST", input)),
  editSource: (sourceId: string, options: LocalFolderOptions) =>
    request<LocalFolderSource>(`sources/${sourceId}`, json("PATCH", options)),
  rebindSource: (sourceId: string) =>
    request<LocalFolderSource>(`sources/${sourceId}/rebind`, json("POST", {})),
  removeSource: (sourceId: string, forgetDocuments = false) =>
    request<{ removed: boolean }>(
      `sources/${sourceId}?forget_documents=${forgetDocuments}`,
      { method: "DELETE" },
    ),
  preview: (sourceId: string) =>
    request<{ accepted: boolean }>(`sources/${sourceId}/preview`, json("POST", { trigger: "ui" })),
  sync: (sourceId: string) =>
    request<{ accepted: boolean }>(`sources/${sourceId}/sync`, json("POST", { trigger: "ui" })),
  stop: (sourceId: string) =>
    request<{ stopped: boolean; run_id: string }>(`sources/${sourceId}/stop`, json("POST", {})),
  listRuns: (sourceId: string, offset = 0, limit = 50) =>
    request<{ runs: LocalFolderRun[] }>(`sources/${sourceId}/runs?offset=${offset}&limit=${limit}`),
  getRun: (runId: string) => request<LocalFolderRun>(`runs/${runId}`),
  listRunFiles: (runId: string, offset = 0, limit = 200, fileClass?: string) =>
    request<{ files: LocalFolderRunFile[] }>(
      `runs/${runId}/files?offset=${offset}&limit=${limit}${fileClass ? `&class=${encodeURIComponent(fileClass)}` : ""}`,
    ),
  listMembers: (datasetId: string) =>
    request<LocalFolderMembersResponse>(`members?dataset_id=${encodeURIComponent(datasetId)}`),
  resyncItem: (sourceId: string, dataId: string) =>
    request<{ action: string }>(`sources/${sourceId}/items/${dataId}/resync`, json("POST", {})),
  forgetAndExcludeItem: (sourceId: string, dataId: string) =>
    request<{ action: string }>(
      `sources/${sourceId}/items/${dataId}/forget-and-exclude`,
      json("POST", {}),
    ),
  restoreCogneeignore: (sourceId: string, customText?: string) =>
    request<{ state: string; root: string }>(
      `sources/${sourceId}/restore-cogneeignore`,
      json("POST", customText === undefined ? {} : { custom_cogneeignore_text: customText }),
    ),
};

export function localFolderError(error: unknown): string {
  return error instanceof Error ? error.message : "The local folder request failed.";
}
