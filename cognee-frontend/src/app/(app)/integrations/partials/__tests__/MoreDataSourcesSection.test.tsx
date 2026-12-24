import { fireEvent, render, screen } from "@testing-library/react";
import MoreDataSourcesSection from "../MoreDataSourcesSection";

const mockTrackEvent = jest.fn();
jest.mock("@/modules/analytics", () => ({
  trackEvent: (...args: unknown[]) => mockTrackEvent(...args),
}));

function cards(): HTMLElement[] {
  return screen.getAllByRole("button").filter((button) => button.classList.contains("ds-card"));
}

/** A card's name line: logo tile first, then name over description. */
function nameOf(card: HTMLElement): string {
  return card.children[1].children[0].textContent ?? "";
}

function cardNames(): string[] {
  return cards().map(nameOf);
}

describe("MoreDataSourcesSection", () => {
  beforeEach(() => mockTrackEvent.mockReset());

  it("sends every card's own name with its Connect click and its notify request", () => {
    render(<MoreDataSourcesSection />);

    for (const card of cards()) {
      const name = nameOf(card);
      fireEvent.click(card);
      expect(mockTrackEvent).toHaveBeenLastCalledWith({
        pageName: "Integrations",
        eventName: "data_source_connect_clicked",
        additionalProperties: { data_source: name },
      });

      fireEvent.click(screen.getByRole("button", { name: "Get notified once live" }));
      expect(mockTrackEvent).toHaveBeenLastCalledWith({
        pageName: "Integrations",
        eventName: "data_source_notify_requested",
        additionalProperties: { data_source: name },
      });

      fireEvent.click(screen.getByRole("button", { name: "Close" }));
    }
  });

  it("leaves out the connectors that are live above it, so their clicks never read as false-door demand", () => {
    render(<MoreDataSourcesSection />);

    const names = cardNames();
    for (const live of ["GitHub", "Google Drive", "Gmail", "Slack", "Linear", "Notion"]) expect(names).not.toContain(live);
  });

  it("offers the rest of the Atlassian suite, the Microsoft 365 apps, Salesforce and Obsidian", () => {
    render(<MoreDataSourcesSection />);

    expect(cardNames()).toEqual(
      expect.arrayContaining([
        "Trello",
        "Bitbucket",
        "Loom",
        "Jira Service Management",
        "SharePoint",
        "OneDrive",
        "Microsoft Teams",
        "Outlook",
        "OneNote",
        "Word",
        "Excel",
        "PowerPoint",
        "Obsidian",
        "Salesforce",
      ]),
    );
  });

  it("opens a request modal from 'Let us know' and submits without needing a mail client", () => {
    render(<MoreDataSourcesSection />);

    fireEvent.click(screen.getByRole("button", { name: "Let us know" }));
    const dialog = screen.getByRole("dialog", { name: "Request an integration" });
    expect(dialog).toBeTruthy();

    fireEvent.change(screen.getByLabelText("Data source name"), { target: { value: "Airtable" } });
    fireEvent.click(screen.getByRole("button", { name: "Send request" }));

    expect(mockTrackEvent).toHaveBeenLastCalledWith({
      pageName: "Integrations",
      eventName: "data_source_notify_requested",
      additionalProperties: { data_source: "Airtable" },
    });
    expect(screen.getByText(/recorded your request for/i)).toBeTruthy();
  });

  it("pre-fills the search query when opening the request modal from 'Request it'", () => {
    render(<MoreDataSourcesSection />);

    fireEvent.change(screen.getByLabelText("Search data sources"), { target: { value: "ClickUp" } });
    fireEvent.click(screen.getByRole("button", { name: "Request it" }));

    const input = screen.getByLabelText("Data source name") as HTMLInputElement;
    expect(input.value).toBe("ClickUp");

    fireEvent.click(screen.getByRole("button", { name: "Send request" }));
    expect(mockTrackEvent).toHaveBeenLastCalledWith({
      pageName: "Integrations",
      eventName: "data_source_notify_requested",
      additionalProperties: { data_source: "ClickUp" },
    });
  });
});
