import { CogneeInstance } from "../instances/types";

/**
 * Cooperative stop for a running background cognify (FR-0032 P4, FR-0027):
 * POST /v1/cognify/{datasetId}/cancel asks the API process driving the run
 * to cancel it; unfinished items roll back, completed ones stay. Resolves
 * once the cancel is requested, not when rollback finishes — polling the
 * dataset status stays the caller's job.
 */
export default async function cancelCognify(
  datasetId: string,
  instance: CogneeInstance,
): Promise<{ status: string; pipeline_run_id?: string }> {
  const response = await instance.fetch(`/v1/cognify/${datasetId}/cancel`, { method: "POST" });
  if (!response.ok) {
    throw new Error(`Cancel request failed: ${response.status}`);
  }
  return response.json();
}
