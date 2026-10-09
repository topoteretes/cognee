import {
  DEFAULT_ALLOWED_HOSTS,
  hostWithoutPort,
  isHostAllowed,
  parseAllowedHosts,
} from "../hostAllowlist";

describe("parseAllowedHosts", () => {
  it.each([undefined, null, "", "   "])("gives the defaults for %p", (raw) => {
    expect(parseAllowedHosts(raw)).toEqual(DEFAULT_ALLOWED_HOSTS);
  });

  it("trims and lower-cases a list", () => {
    expect(parseAllowedHosts(" UI.Example.com , ,localhost ")).toEqual(["ui.example.com", "localhost"]);
  });
});

describe("hostWithoutPort", () => {
  it.each([
    ["localhost", "localhost"],
    ["127.0.0.1:3000", "127.0.0.1"],
    ["[::1]", "[::1]"],
    ["[::1]:3000", "[::1]"],
    ["Evil.Example:80", "evil.example"],
    ["", ""],
  ])("%p -> %p", (header, host) => {
    expect(hostWithoutPort(header)).toBe(host);
  });
});

describe("isHostAllowed", () => {
  const defaults = parseAllowedHosts(undefined);

  it.each(["localhost:3000", "127.0.0.1:3000", "127.0.0.1", "[::1]:3000", "cognee:8000"])(
    "allows %s by default",
    (host) => {
      expect(isHostAllowed(host, defaults)).toBe(true);
    },
  );

  it.each(["evil.example", "evil.example:3000", "127.0.0.1.evil.example", "evil.localhost", "", null, undefined])(
    "rejects %p by default",
    (host) => {
      expect(isHostAllowed(host, defaults)).toBe(false);
    },
  );

  it("a configured list replaces the defaults", () => {
    expect(isHostAllowed("ui.example.com", ["ui.example.com"])).toBe(true);
    expect(isHostAllowed("localhost", ["ui.example.com"])).toBe(false);
  });

  it("*.suffix matches subdomains only", () => {
    const list = ["*.example.com"];
    expect(isHostAllowed("a.example.com", list)).toBe(true);
    expect(isHostAllowed("example.com", list)).toBe(false);
    expect(isHostAllowed("badexample.com", list)).toBe(false);
  });

  it("* allows any host", () => {
    expect(isHostAllowed("evil.example", ["*"])).toBe(true);
  });
});
