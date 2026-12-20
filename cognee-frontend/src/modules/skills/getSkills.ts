import { CogneeInstance } from "../instances/types";
import { mapSkill, type Skill, type SkillRaw } from "./types";

// GET /v1/skills/ pages with limit/offset and defaults to limit=200, so a
// single request silently truncates datasets with more skills than that
// (#4279). Ask for the router's maximum page size and keep paging until a
// short page comes back, so callers always get the complete list.
const PAGE_SIZE = 1000;

/**
 * List the skills available in a dataset, with publisher metadata.
 * Backed by GET /v1/skills?dataset_id=... on the tenant cognee pod.
 */
export default async function getSkills(
  instance: CogneeInstance,
  datasetId: string,
  includeInactive = false,
): Promise<Skill[]> {
  const skills: Skill[] = [];
  let previousFirstId: string | undefined;

  for (let offset = 0; ; offset += PAGE_SIZE) {
    const params = new URLSearchParams({
      dataset_id: datasetId,
      limit: String(PAGE_SIZE),
      offset: String(offset),
    });
    if (includeInactive) params.set("include_inactive", "true");

    const response = await instance.fetch(`/v1/skills/?${params.toString()}`, {
      method: "GET",
      headers: { "Content-Type": "application/json" },
    });
    const data: SkillRaw[] = await response.json();
    // An error object on any page means the list is incomplete; return
    // empty (the pre-pagination behaviour) instead of a partial list
    // that looks successful.
    if (!Array.isArray(data)) return [];

    // A pod that honours limit but ignores offset returns the same full
    // page forever; stop instead of paging (and growing memory) endlessly.
    if (data.length > 0 && data[0].id === previousFirstId) break;
    previousFirstId = data[0]?.id;

    skills.push(...data.map(mapSkill));
    if (data.length < PAGE_SIZE) break;
  }

  return skills;
}
