import localFetch from "@/modules/instances/localFetch";

export type ComponentState = {
  status: string;
  provider?: string | null;
  response_time_ms?: number | null;
  details?: string;
  configured?: boolean | null;
  connected?: boolean | null;
};

export type SetupHealthReport = {
  status: string;
  timestamp: string;
  version: string;
  api: { status: string; health?: string };
  web_ui: { status: string; details?: string };
  llm: {
    provider: string;
    model: string;
    endpoint_type: string;
    endpoint_configured: boolean;
    api_key_configured: boolean;
    structured_output_framework: string;
    instructor_mode: string;
    structured_output_capable: boolean;
    structured_output_status: string;
    config: { valid: boolean; details: string };
    connectivity?: ComponentState | null;
  };
  embedding: {
    provider?: string | null;
    model?: string | null;
    vector_dimension?: number | null;
    endpoint_type: string;
    endpoint_configured: boolean;
    api_key_configured: boolean;
    config: { valid: boolean; details: string };
    connectivity?: ComponentState | null;
  };
  relational_db: { name: string; provider?: string | null; configured: boolean; connectivity?: ComponentState | null };
  vector_db: { name: string; provider?: string | null; configured: boolean; connectivity?: ComponentState | null };
  graph_db: { name: string; provider?: string | null; configured: boolean; connectivity?: ComponentState | null };
  file_storage: { name: string; provider?: string | null; configured: boolean; connectivity?: ComponentState | null };
  datasets: {
    dataset_count: number;
    available: boolean;
    last_ingestion?: { timestamp?: string | null; dataset_id?: string | null; pipeline_name?: string; status?: string } | null;
    last_cognify?: { timestamp?: string | null; dataset_id?: string | null; pipeline_name?: string; status?: string } | null;
    last_search?: { timestamp?: string | null; query_type?: string; dataset_id?: string | null } | null;
  };
  recent_errors: Array<{ timestamp?: string | null; component: string; operation?: string | null; error: string; remediation?: string | null }>;
  capabilities: string[];
};

export type ComponentTestResult = {
  component: string;
  status: string;
  passed: boolean;
  provider?: string;
  response_time_ms?: number;
  details: string;
  remediation?: string | null;
};

export type EndToEndResult = {
  status: string;
  passed: boolean;
  dataset_name?: string;
  started_at?: string;
  finished_at?: string;
  steps: Array<{ step: string; passed: boolean; details: string }>;
  details: string;
  remediation?: string | null;
};

async function parseJson(res: Response) {
  const text = await res.text();
  try {
    return JSON.parse(text);
  } catch {
    return { detail: text || res.statusText };
  }
}

export async function fetchSetupHealth(): Promise<SetupHealthReport> {
  const res = await localFetch("/v1/health/setup");
  const data = await parseJson(res);
  if (!res.ok) throw new Error(data?.detail || data?.error || "Failed to load setup health report");
  return data;
}

export async function testComponent(component: string): Promise<ComponentTestResult> {
  const res = await localFetch(`/v1/health/setup/test/${encodeURIComponent(component)}`, {
    method: "POST",
  });
  const data = await parseJson(res);
  if (!res.ok && !data?.component) throw new Error(data?.detail || data?.error || "Component test failed");
  return data;
}

export async function testEndToEnd(): Promise<EndToEndResult> {
  const res = await localFetch("/v1/health/setup/test/end-to-end", {
    method: "POST",
  });
  const data = await parseJson(res);
  if (!res.ok && !data?.steps) throw new Error(data?.detail || data?.error || "End-to-end test failed");
  return data;
}
