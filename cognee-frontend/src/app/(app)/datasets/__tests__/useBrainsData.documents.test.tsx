import { act, renderHook, waitFor } from "@testing-library/react";
import { useBrainsData } from "../useBrainsData";
import deleteDatasetData from "@/modules/datasets/deleteDatasetData";
import deleteDataset from "@/modules/datasets/deleteDataset";

const mockFetch = jest.fn();
const mockInstance = { name: "test", instanceId: "test", fetch: mockFetch };
const mockDatasets = [{ id: "a", name: "A" }, { id: "b", name: "B" }];
const mockStatuses = {};
jest.mock("@/modules/tenant/TenantProvider", () => ({
  useCogniInstance: () => ({ cogniInstance: mockInstance, isInitializing: false }),
  useTenant: () => ({ tenant: null }),
}));
jest.mock("@/ui/layout/FilterContext", () => ({
  useFilter: () => ({ datasets: mockDatasets, refreshDatasets: jest.fn() }),
}));
jest.mock("@/modules/datasets/getDatasets", () => ({ __esModule: true, default: async () => mockDatasets }));
jest.mock("@/modules/datasets/deleteDatasetData", () => ({ __esModule: true, default: jest.fn() }));
jest.mock("@/modules/datasets/deleteDataset", () => ({ __esModule: true, default: jest.fn() }));
jest.mock("@/modules/datasets/useDatasetStatuses", () => ({ useDatasetStatuses: () => ({ statusDetails: mockStatuses }) }));
let mockProcessing: { data: unknown; isError: boolean; refetch: jest.Mock } = { data: undefined, isError: false, refetch: jest.fn() };
jest.mock("@/modules/datasets/useDatasetProcessing", () => ({ useDatasetProcessing: () => mockProcessing }));
jest.mock("@/modules/configuration/userConfiguration", () => ({ loadGraphModelsConfig: async () => ({}) }));
jest.mock("@/modules/ingestion/useBrainUpload", () => ({ useBrainUpload: () => ({}) }));
jest.mock("@/modules/billing/useLowBalanceUploadWarning", () => ({ useLowBalanceUploadWarning: () => ({}) }));
jest.mock("@/modules/analytics", () => ({ trackEvent: jest.fn() }));
jest.mock("@/utils/monitoring", () => ({ captureException: jest.fn() }));
jest.mock("@mantine/notifications", () => ({ notifications: { show: jest.fn() } }));
const response = (body: unknown) => ({ ok: true, json: async () => body }) as Response;

test("finishing a deletion in A does not abort the selected dataset B request", async () => {
  let resolveDelete!: () => void;
  let resolveB!: (response: Response) => void;
  let bSignal: AbortSignal | undefined;
  jest.mocked(deleteDatasetData).mockImplementation(() => new Promise<void>(resolve => { resolveDelete = resolve; }));
  mockFetch.mockImplementation((url: string, options?: { signal?: AbortSignal }) => {
    if (url.endsWith("/count")) return Promise.resolve(response({ count: 1 }));
    if (url.includes("/a/data?")) return Promise.resolve(response([{ id: "a-file", name: "A" }]));
    if (url.includes("/b/data?")) {
      bSignal = options?.signal;
      return new Promise<Response>(resolve => { resolveB = resolve; });
    }
    return Promise.resolve(response({}));
  });
  const { result } = renderHook(useBrainsData);
  await waitFor(() => expect(result.current.isLoading).toBe(false));
  await act(async () => { await result.current.handleSelectDataset("a"); });
  let deleting!: Promise<void>;
  act(() => { deleting = result.current.handleDeleteFile("a-file"); });
  let selecting!: Promise<void>;
  act(() => { selecting = result.current.handleSelectDataset("b"); });
  await act(async () => { resolveDelete(); await deleting; });
  expect(bSignal?.aborted).toBe(false);
  await act(async () => { resolveB(response([{ id: "b-file", name: "B" }])); await selecting; });
  expect(result.current.selectedDocs).toEqual([{ id: "b-file", name: "B" }]);
});

test("marks each loaded document with its stored completion and attaches the counts to the selected dataset only", async () => {
  mockProcessing = {
    data: { total: 2, completed: 1, pending: 1, items: [{ id: "ready", name: "R", completed: true }, { id: "waiting", name: "W", completed: false }] },
    isError: false,
    refetch: jest.fn(),
  };
  mockFetch.mockImplementation((url: string) => {
    if (url.endsWith("/count")) return Promise.resolve(response({ count: 3 }));
    if (url.includes("/a/data?")) {
      return Promise.resolve(response([{ id: "ready", name: "R" }, { id: "waiting", name: "W" }, { id: "unknown", name: "U" }]));
    }
    return Promise.resolve(response({}));
  });
  const { result } = renderHook(useBrainsData);
  await waitFor(() => expect(result.current.isLoading).toBe(false));
  await act(async () => { await result.current.handleSelectDataset("a"); });
  expect(result.current.selectedDocs.map(doc => [doc.id, doc.completed])).toEqual([["ready", true], ["waiting", false], ["unknown", undefined]]);
  expect(result.current.datasets.find(d => d.id === "a")?.processingCounts?.pending).toBe(1);
  expect(result.current.datasets.find(d => d.id === "b")?.processingCounts).toBeUndefined();
  mockProcessing = { data: undefined, isError: false, refetch: jest.fn() };
});

test("failed dataset deletion keeps the dataset visible", async () => {
  jest.mocked(deleteDataset).mockRejectedValueOnce(new Error("delete failed"));
  mockFetch.mockImplementation(() => Promise.resolve(response({})));

  const { result } = renderHook(useBrainsData);
  await waitFor(() => expect(result.current.isLoading).toBe(false));

  act(() => {
    result.current.handleDelete(mockDatasets[0] as never);
  });

  await waitFor(() => expect(jest.mocked(deleteDataset)).toHaveBeenCalledWith("a", mockInstance));
  await waitFor(() => expect(result.current.datasets.some((dataset) => dataset.id === "a")).toBe(true));
});

test("successful dataset deletion removes the dataset", async () => {
  jest.mocked(deleteDataset).mockResolvedValueOnce({} as Response);
  mockFetch.mockImplementation(() => Promise.resolve(response({})));

  const { result } = renderHook(useBrainsData);
  await waitFor(() => expect(result.current.isLoading).toBe(false));

  act(() => {
    result.current.handleDelete(mockDatasets[0] as never);
  });

  await waitFor(() => expect(result.current.datasets.some((dataset) => dataset.id === "a")).toBe(false));
});
