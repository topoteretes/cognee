/**
 * getSkills must return the complete list, not the backend's first page.
 *
 * GET /v1/skills/ defaults to limit=200 (#4279): a dataset with 378 skills
 * showed exactly 200 in the UI with no truncation indicator. The fake below
 * honours limit/offset the way the router does (default limit 200, max
 * 1000), so these tests fail if getSkills goes back to a single request.
 */

import type { CogneeInstance } from "../../instances/types";
import getSkills from "../getSkills";
import type { SkillRaw } from "../types";

function rawSkills(count: number): SkillRaw[] {
  return Array.from({ length: count }, (_, i) => ({
    id: `skill-${i}`,
    name: `Skill ${i}`,
  }));
}

function instanceServing(all: SkillRaw[] | unknown) {
  const urls: string[] = [];
  const fetch = jest.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    urls.push(url);
    if (!Array.isArray(all)) {
      return { json: async () => all } as Response;
    }
    const params = new URLSearchParams(url.split("?")[1]);
    const limit = Math.min(Number(params.get("limit") ?? 200), 1000);
    const offset = Number(params.get("offset") ?? 0);
    return { json: async () => all.slice(offset, offset + limit) } as Response;
  });
  const instance = { fetch } as unknown as CogneeInstance;
  return { instance, urls };
}

describe("getSkills", () => {
  it("pages past the backend's 200-skill default limit", async () => {
    const { instance, urls } = instanceServing(rawSkills(378));

    const skills = await getSkills(instance, "dataset-1");

    expect(skills).toHaveLength(378);
    expect(skills[377].id).toBe("skill-377");
    expect(urls).toHaveLength(1);
    expect(urls[0]).toContain("dataset_id=dataset-1");
    expect(urls[0]).toContain("limit=1000");
    expect(urls[0]).toContain("offset=0");
  });

  it("keeps paging until a short page, preserving order", async () => {
    const { instance, urls } = instanceServing(rawSkills(2500));

    const skills = await getSkills(instance, "dataset-1");

    expect(skills).toHaveLength(2500);
    expect(skills.map((s) => s.id)).toEqual(rawSkills(2500).map((s) => s.id));
    expect(urls.map((u) => new URLSearchParams(u.split("?")[1]).get("offset"))).toEqual([
      "0",
      "1000",
      "2000",
    ]);
  });

  it("stops after an empty page when the total is an exact page multiple", async () => {
    const { instance, urls } = instanceServing(rawSkills(2000));

    const skills = await getSkills(instance, "dataset-1");

    expect(skills).toHaveLength(2000);
    expect(urls).toHaveLength(3);
  });

  it("forwards include_inactive on every page", async () => {
    const { instance, urls } = instanceServing(rawSkills(1500));

    await getSkills(instance, "dataset-1", true);

    expect(urls).toHaveLength(2);
    for (const url of urls) {
      expect(url).toContain("include_inactive=true");
    }
  });

  it("stops if the pod ignores offset and repeats the first page", async () => {
    const all = rawSkills(1000);
    const fetch = jest.fn(async () => ({ json: async () => all }) as Response);
    const instance = { fetch } as unknown as CogneeInstance;

    const skills = await getSkills(instance, "dataset-1");

    expect(skills).toHaveLength(1000);
    expect(fetch).toHaveBeenCalledTimes(2);
  });

  it("returns an empty list for a non-array response", async () => {
    const { instance } = instanceServing({ error: "nope" });

    await expect(getSkills(instance, "dataset-1")).resolves.toEqual([]);
  });

  it("returns an empty list when a later page is a non-array error", async () => {
    const firstPage = rawSkills(1000);
    const fetch = jest
      .fn()
      .mockResolvedValueOnce({ json: async () => firstPage } as Response)
      .mockResolvedValueOnce({
        json: async () => ({ error: "nope" }),
      } as Response);
    const instance = { fetch } as unknown as CogneeInstance;

    await expect(getSkills(instance, "dataset-1")).resolves.toEqual([]);
    expect(fetch).toHaveBeenCalledTimes(2);
  });
});
