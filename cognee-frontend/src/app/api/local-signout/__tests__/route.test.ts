/**
 * @jest-environment node
 */
import fetchMock from "jest-fetch-mock";
import { NextRequest } from "next/server";
import { GET } from "../route";

const SIGN_OUT_URL = "http://127.0.0.1:3000/api/local-signout";

function setCookies(response: Response): string[] {
  const headers = response.headers as Headers & { getSetCookie?: () => string[] };
  if (typeof headers.getSetCookie === "function") {
    return headers.getSetCookie();
  }
  const raw = headers.get("set-cookie");
  // jest-fetch-mock's Headers has no getSetCookie and comma-joins the values.
  return raw
    ? raw
        .split(/,(?=\s*[^;,=]+=)/)
        .map((cookie) => cookie.trim())
    : [];
}

function deletedCookie(response: Response, name: string): string | undefined {
  return setCookies(response).find((cookie) => cookie.startsWith(`${name}=`));
}

function request(url = SIGN_OUT_URL, headers: Record<string, string> = {}): Request {
  return new NextRequest(url, { headers });
}

describe("local sign-out route", () => {
  const savedBackendUrl = process.env.COGNEE_BACKEND_URL;

  beforeEach(() => {
    fetchMock.resetMocks();
    process.env.COGNEE_BACKEND_URL = "http://backend.test:8000";
  });

  afterEach(() => {
    if (savedBackendUrl === undefined) delete process.env.COGNEE_BACKEND_URL;
    else process.env.COGNEE_BACKEND_URL = savedBackendUrl;
  });

  it("forwards the backend's deletion of the default auth_token cookie", async () => {
    fetchMock.mockResponseOnce("{}", {
      status: 200,
      headers: { "set-cookie": "auth_token=; Path=/; Max-Age=0; HttpOnly" },
    });

    const response = await GET(request());

    expect(response.status).toBe(307);
    expect(response.headers.get("location")).toBe("/local-login");
    // The fallback cookie is set without HttpOnly, so the HttpOnly copy proves
    // the backend's own Set-Cookie was forwarded.
    expect(
      setCookies(response).some(
        (cookie) => cookie.startsWith("auth_token=") && cookie.includes("HttpOnly"),
      ),
    ).toBe(true);
  });

  it("forwards a renamed cookie set by AUTH_TOKEN_COOKIE_NAME", async () => {
    process.env.AUTH_TOKEN_COOKIE_NAME = "cognee_google_test_auth";
    fetchMock.mockResponseOnce("{}", {
      status: 200,
      headers: {
        "set-cookie": "cognee_google_test_auth=; Path=/; Max-Age=0; HttpOnly",
      },
    });

    const response = await GET(request());

    expect(deletedCookie(response, "cognee_google_test_auth")).toContain("Max-Age=0");
    delete process.env.AUTH_TOKEN_COOKIE_NAME;
  });

  it("still redirects and clears auth_token when the backend is down", async () => {
    fetchMock.mockRejectOnce(new TypeError("fetch failed"));

    const response = await GET(request());

    expect(response.status).toBe(307);
    expect(response.headers.get("location")).toBe("/local-login");
    expect(deletedCookie(response, "auth_token")).toContain("Max-Age=0");
    expect(deletedCookie(response, "fastapiusersauth")).toContain("Max-Age=0");
  });

  it("still redirects and clears auth_token when the backend answers 401", async () => {
    fetchMock.mockResponseOnce("{}", { status: 401 });

    const response = await GET(request());

    expect(response.status).toBe(307);
    expect(response.headers.get("location")).toBe("/local-login");
    expect(deletedCookie(response, "auth_token")).toContain("Max-Age=0");
  });

  it("never redirects to the server's 0.0.0.0 bind address", async () => {
    fetchMock.mockResponseOnce("{}", { status: 200 });

    const response = await GET(request("http://0.0.0.0:3000/api/local-signout"));

    expect(response.headers.get("location")).toBe("/local-login");
    expect(setCookies(response).join(",")).not.toContain("0.0.0.0");
  });

  it("ignores a forged Host header", async () => {
    fetchMock.mockResponseOnce("{}", { status: 200 });

    const response = await GET(
      request(SIGN_OUT_URL, { host: "evil.example:3000", "x-forwarded-host": "evil.example" }),
    );

    expect(response.headers.get("location")).toBe("/local-login");
  });

  it("sends the browser's cookie header to the backend logout call", async () => {
    fetchMock.mockResponseOnce("{}", { status: 200 });

    await GET(request(SIGN_OUT_URL, { cookie: "auth_token=session-value" }));

    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [url, init] = fetchMock.mock.calls[0];
    expect(String(url)).toBe("http://backend.test:8000/api/v1/auth/logout");
    expect(init?.method).toBe("POST");
    expect(new Headers(init?.headers).get("cookie")).toBe("auth_token=session-value");
  });
});
