/**
 * @jest-environment node
 */
import fetchMock from "jest-fetch-mock";
import { NextRequest } from "next/server";
import { middleware } from "@/middleware";
import { GET as visualize } from "../visualize/route";
import { GET as schemaInventory } from "../schema/inventory/route";
import { GET as schemaProvenance } from "../schema/provenance/route";
import { GET as schemaProvenanceHtml } from "../schema-provenance/route";

const ROUTES = [
  ["visualize", visualize, "/api/visualize?dataset_id=d1"],
  ["schema/inventory", schemaInventory, "/api/schema/inventory?dataset_id=d1"],
  ["schema/provenance", schemaProvenance, "/api/schema/provenance"],
  ["schema-provenance", schemaProvenanceHtml, "/api/schema-provenance"],
] as const;

// jest.setup.ts swaps in jest-fetch-mock's Response, which has no static `json`
// (NextResponse.json calls it).
const ResponseWithJson = Response as typeof Response & { json?: unknown };
if (!ResponseWithJson.json) {
  ResponseWithJson.json = (data: unknown, init?: ResponseInit) =>
    new Response(JSON.stringify(data), {
      ...init,
      headers: { "content-type": "application/json", ...init?.headers },
    });
}

const loginCalls = () =>
  fetchMock.mock.calls.filter(([url]) => String(url).includes("/api/v1/auth/login"));

describe("server-side default-user login", () => {
  // Upstream removed the server-side login from these routes (the fork had gated it on
  // DEFAULT_USER_PASSWORD). They only forward what the browser sent.
  const saved = { ...process.env };

  beforeEach(() => {
    fetchMock.resetMocks();
    fetchMock.mockResponse("{}", { status: 401 });
    process.env.COGNEE_BACKEND_URL = "http://backend.test:8000";
  });

  afterEach(() => {
    process.env = { ...saved };
  });

  it.each(ROUTES)("%s does not log in when DEFAULT_USER_PASSWORD is unset", async (_name, handler, path) => {
    delete process.env.DEFAULT_USER_PASSWORD;
    await handler(new NextRequest(`http://127.0.0.1:3000${path}`));
    expect(loginCalls()).toHaveLength(0);
  });

  it.each(ROUTES)("%s does not send the old literal password", async (_name, handler, path) => {
    delete process.env.DEFAULT_USER_PASSWORD;
    await handler(new NextRequest(`http://127.0.0.1:3000${path}`));
    expect(JSON.stringify(fetchMock.mock.calls)).not.toContain("default_password");
  });

  it.each(ROUTES)("%s does not log in even when DEFAULT_USER_PASSWORD is set", async (_name, handler, path) => {
    process.env.DEFAULT_USER_PASSWORD = "configured-secret";
    await handler(new NextRequest(`http://127.0.0.1:3000${path}`));
    expect(loginCalls()).toHaveLength(0);
    expect(JSON.stringify(fetchMock.mock.calls)).not.toContain("configured-secret");
  });

  it.each(ROUTES)("%s forwards the credentials the browser sent", async (_name, handler, path) => {
    await handler(
      new NextRequest(`http://127.0.0.1:3000${path}`, { headers: { "x-api-key": "k" } }),
    );
    expect(loginCalls()).toHaveLength(0);
    expect(JSON.stringify(fetchMock.mock.calls)).toContain('"k"');
  });
});

describe("UI Host-header check", () => {
  const saved = process.env.ALLOWED_HOSTS;

  afterEach(() => {
    if (saved === undefined) delete process.env.ALLOWED_HOSTS;
    else process.env.ALLOWED_HOSTS = saved;
  });

  const request = (host: string) =>
    new NextRequest("http://127.0.0.1:3000/api/visualize", { headers: { host } });

  it("answers 400 to a foreign Host", () => {
    delete process.env.ALLOWED_HOSTS;
    expect(middleware(request("evil.example")).status).toBe(400);
  });

  it("passes loopback hosts through", () => {
    delete process.env.ALLOWED_HOSTS;
    for (const host of ["127.0.0.1:3000", "localhost:3000", "[::1]:3000"]) {
      expect(middleware(request(host)).status).toBe(200);
    }
  });

  it("honours ALLOWED_HOSTS", () => {
    process.env.ALLOWED_HOSTS = "ui.example.com";
    expect(middleware(request("ui.example.com")).status).toBe(200);
    expect(middleware(request("127.0.0.1:3000")).status).toBe(400);
  });
});
