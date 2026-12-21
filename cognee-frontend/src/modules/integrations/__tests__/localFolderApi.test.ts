import localFetch from "@/modules/instances/localFetch";
import {
  localFolderApi,
  optionsForPreset,
  serverDefaultsText,
  validateLocalFolderOptions,
} from "../localFolderApi";

jest.mock("@/modules/instances/localFetch", () => ({
  __esModule: true,
  default: jest.fn(),
}));

const mockFetch = localFetch as jest.MockedFunction<typeof localFetch>;

function respond(body: unknown) {
  mockFetch.mockResolvedValue({
    json: async () => body,
    text: async () => JSON.stringify(body),
  } as unknown as Response);
}

beforeEach(() => mockFetch.mockReset());

test("validate rejects sequential with data_per_batch above 1 before sending", () => {
  expect(
    validateLocalFolderOptions({ processing_mode: "sequential", data_per_batch: 16 }),
  ).toMatch(/sequential/);
  expect(
    validateLocalFolderOptions({ processing_mode: "sequential", data_per_batch: 1 }),
  ).toBeNull();
  expect(validateLocalFolderOptions({ processing_mode: "sequential" })).toBeNull();
});

test("presets map to stored options: default sends nothing, small is the 16 GB profile", () => {
  expect(optionsForPreset("default", { processing_mode: "sequential" })).toEqual({});
  expect(optionsForPreset("small", {})).toEqual({
    processing_mode: "sequential",
    data_per_batch: 1,
    chunks_per_batch: 16,
  });
  expect(optionsForPreset("custom", { chunks_per_batch: 8 })).toEqual({ chunks_per_batch: 8 });
});

test("createSource posts root, dataset and options to the local_folder routes", async () => {
  respond({ id: "src-1" });
  await localFolderApi.createSource({
    root: "/sources/1/docs",
    dataset_id: "ds-1",
    options: { documents_only: true },
  });
  const [url, options] = mockFetch.mock.calls[0];
  expect(url).toContain("/v1/integrations/local_folder/sources");
  expect(options?.method).toBe("POST");
  expect(JSON.parse(options?.body as string)).toEqual({
    root: "/sources/1/docs",
    dataset_id: "ds-1",
    options: { documents_only: true },
  });
});

test("preview and sync send the ui trigger; stop posts to the stop route", async () => {
  respond({});
  await localFolderApi.preview("src-1");
  await localFolderApi.sync("src-1");
  await localFolderApi.stop("src-1");
  const urls = mockFetch.mock.calls.map(([url]) => String(url));
  expect(urls[0]).toContain("/sources/src-1/preview");
  expect(urls[1]).toContain("/sources/src-1/sync");
  expect(urls[2]).toContain("/sources/src-1/stop");
});

test("listRunFiles pages with offset, limit and class filter", async () => {
  respond({ files: [] });
  await localFolderApi.listRunFiles("run-1", 400, 200, "missing");
  expect(String(mockFetch.mock.calls[0][0])).toContain("offset=400&limit=200&class=missing");
});

test("browse encodes the requested path", async () => {
  respond({ path: "/sources/1", entries: [] });
  await localFolderApi.browse("/sources/1/a b");
  expect(String(mockFetch.mock.calls[0][0])).toContain("path=%2Fsources%2F1%2Fa%20b");
});

test("listMembers asks for one dataset's members and permissions", async () => {
  respond({ members: [], can_write: false, can_delete: false });
  const body = await localFolderApi.listMembers("ds 1");
  expect(String(mockFetch.mock.calls[0][0])).toContain("/members?dataset_id=ds%201");
  expect(body.can_write).toBe(false);
});

test("rebindSource posts to the rebind route", async () => {
  respond({});
  await localFolderApi.rebindSource("src-1");
  expect(String(mockFetch.mock.calls[0][0])).toContain("/sources/src-1/rebind");
});

test("serverDefaultsText renders the literal server-default readout", () => {
  expect(
    serverDefaultsText({ processing_mode: "sequential", chunks_per_batch: 16, data_per_batch: null }),
  ).toBe("server default: sequential, 16 chunks/batch");
  expect(serverDefaultsText({ processing_mode: "parallel" })).toBe("server default: parallel");
  expect(serverDefaultsText(null)).toBeNull();
  expect(serverDefaultsText({})).toBeNull();
});

test("http errors throw with the structured gate code (wizard must surface them)", async () => {
  mockFetch.mockResolvedValue({
    ok: false,
    status: 422,
    text: async () =>
      JSON.stringify({
        detail: { code: "cogneeignore_unwritable", message: "not writable here" },
      }),
  } as unknown as Response);
  await expect(
    localFolderApi.createSource({ root: "/sources/1/docs", dataset_id: "ds-1", options: {} }),
  ).rejects.toMatchObject({ message: "not writable here", code: "cogneeignore_unwritable" });
});
