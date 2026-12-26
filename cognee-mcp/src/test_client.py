#!/usr/bin/env python3
"""Smoke-test the public Cognee MCP memory tools."""

import asyncio
import logging
import os
from contextlib import asynccontextmanager
from uuid import uuid4

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from cognee.modules.preflight import llm_available

logger = logging.getLogger(__name__)

try:
    from .server import registry
    from .tool_registry import DEFAULT_TAG
except ImportError:
    from server import registry
    from tool_registry import DEFAULT_TAG

# Derived from the @registry.tool declarations rather than duplicated here, so
# adding or retiering a tool can't leave this list stale. The server runs in
# COGNEE_MCP_TOOL_MODE=default, so tools/list carries the pinned tools plus the
# two synthetic tools FastMCP's search transform adds.
SEARCH_TRANSFORM_TOOLS = {"search_tools", "call_tool"}
EXPECTED_TOOLS = set(registry.names_with_tag(DEFAULT_TAG)) | SEARCH_TRANSFORM_TOOLS

# Registered but not advertised in default mode; must still be callable by name.
HIDDEN_TOOL = "cognify_status"


class CogneeTestClient:
    """Test client for the public Cognee MCP tool surface."""

    def __init__(self):
        self.test_results = {}

    @asynccontextmanager
    async def mcp_server_session(self):
        """Start the MCP server over stdio and yield an initialized client session."""
        server_script = os.path.join(os.path.dirname(__file__), "server.py")
        server_params = StdioServerParameters(
            command="python",
            args=[server_script, "--transport", "stdio"],
            env=os.environ.copy(),
        )

        async with (
            stdio_client(server_params) as (read, write),
            ClientSession(read, write) as session,
        ):
            await session.initialize()
            yield session

    @staticmethod
    def _content_text(result) -> str:
        if not getattr(result, "content", None):
            return ""
        return "\n".join(getattr(item, "text", str(item)) for item in result.content)

    async def test_tool_discovery(self):
        """Verify the MCP server exposes only the supported memory tools."""
        print("\nTesting MCP tool discovery...")

        try:
            async with self.mcp_server_session() as session:
                tools_result = await session.list_tools()
                available_tools = {tool.name for tool in tools_result.tools}

            if available_tools != EXPECTED_TOOLS:
                missing = EXPECTED_TOOLS - available_tools
                unexpected = available_tools - EXPECTED_TOOLS
                raise AssertionError(
                    f"Tool surface mismatch. Missing: {sorted(missing)}. "
                    f"Unexpected: {sorted(unexpected)}."
                )

            self.test_results["tool_discovery"] = {
                "status": "PASS",
                "message": f"Found tools: {', '.join(sorted(available_tools))}",
            }
            print(f"PASS tool discovery: {', '.join(sorted(available_tools))}")
        except Exception as e:
            logger.debug(
                "Ignoring exception in CogneeTestClient.test_tool_discovery", exc_info=True
            )
            self.test_results["tool_discovery"] = {
                "status": "FAIL",
                "error": str(e),
                "message": "Tool discovery failed",
            }
            print(f"FAIL tool discovery: {e}")

    async def test_hidden_tool_is_still_callable(self):
        """An unadvertised tool must remain callable by name over the real protocol."""
        print("\nTesting hidden tool reachability...")

        try:
            async with self.mcp_server_session() as session:
                tools_result = await session.list_tools()
                if HIDDEN_TOOL in {tool.name for tool in tools_result.tools}:
                    raise AssertionError(f"{HIDDEN_TOOL} should not be advertised")

                direct = await session.call_tool(HIDDEN_TOOL, arguments={})
                if direct.is_error:
                    raise AssertionError(f"Direct call failed: {self._content_text(direct)}")

                found = await session.call_tool(
                    "search_tools", arguments={"query": "check ingestion status"}
                )
                if HIDDEN_TOOL not in self._content_text(found):
                    raise AssertionError(f"search_tools did not surface {HIDDEN_TOOL}")

            self.test_results["hidden_tool"] = {
                "status": "PASS",
                "message": f"{HIDDEN_TOOL} is searchable and directly callable while unlisted",
            }
            print("PASS hidden tool reachability")
        except Exception as e:
            logger.debug(
                "Ignoring exception in CogneeTestClient.test_hidden_tool_is_still_callable",
                exc_info=True,
            )
            self.test_results["hidden_tool"] = {
                "status": "FAIL",
                "error": str(e),
                "message": "Hidden tool reachability failed",
            }
            print(f"FAIL hidden tool reachability: {e}")

    async def test_memory_tools(self):
        """Exercise the three public tools without deleting existing memory."""
        print("\nTesting memory tool calls...")

        session_id = f"mcp-test-{uuid4().hex}"
        memory_text = f"Cognee MCP smoke memory {session_id}"

        try:
            async with self.mcp_server_session() as session:
                remember_result = await session.call_tool(
                    "remember",
                    arguments={"data": memory_text, "session_id": session_id},
                )
                recall_result = await session.call_tool(
                    "recall",
                    arguments={"query": session_id, "session_id": session_id, "top_k": 3},
                )
                forget_validation_result = await session.call_tool("forget", arguments={})

            remember_text = self._content_text(remember_result)
            recall_text = self._content_text(recall_result)
            forget_validation_text = self._content_text(forget_validation_result)

            if "Stored in session cache" not in remember_text:
                raise AssertionError(f"Unexpected remember response: {remember_text}")
            if session_id not in recall_text:
                raise AssertionError(f"Unexpected recall response: {recall_text}")
            if "Specify 'dataset_id' from list_datasets" not in forget_validation_text:
                raise AssertionError(
                    f"Unexpected forget validation response: {forget_validation_text}"
                )

            self.test_results["memory_tools"] = {
                "status": "PASS",
                "message": "remember, recall, and forget validation responded successfully",
            }
            print("PASS memory tools")
        except Exception as e:
            logger.debug("Ignoring exception in CogneeTestClient.test_memory_tools", exc_info=True)
            self.test_results["memory_tools"] = {
                "status": "FAIL",
                "error": str(e),
                "message": "Memory tool test failed",
            }
            print(f"FAIL memory tools: {e}")

    @staticmethod
    def _forget_ids(recall_text: str, needle: str) -> dict[str, str]:
        """The data_id and dataset_id on the first `refs:` line of the hit containing needle."""
        lines = recall_text.splitlines()
        for index, line in enumerate(lines):
            if needle not in line:
                continue
            for following in lines[index + 1 :]:
                following = following.strip()
                if following.startswith("["):
                    break
                if following.startswith("refs: "):
                    return dict(
                        part.split("=", 1) for part in following[len("refs: ") :].split(", ")
                    )
        raise AssertionError(f"No forget ids for the hit containing {needle!r}: {recall_text}")

    async def _create_dataset(self, session, name: str) -> str:
        result = await session.call_tool("create_dataset", arguments={"name": name})
        metadata = result.content[0].meta or {}
        if "cognee/dataset" not in metadata:
            raise AssertionError(f"create_dataset failed: {self._content_text(result)}")
        return metadata["cognee/dataset"]["dataset_id"]

    async def test_forget_one_memory(self, search_type: str | None):
        """Recall one item with references, forget it by id, and keep the other."""
        mode = search_type or "default"
        name = f"forget_one_memory_{mode.lower()}"
        print(f"\nTesting forget of a single recalled memory ({mode} recall)...")

        tag = uuid4().hex[:12]
        dataset = f"mcp_forget_{tag}"
        secret = f"The vault recovery phrase for {tag} is amber-falcon-42."
        keep = f"The {tag} team has lunch together every Friday."

        try:
            async with self.mcp_server_session() as session:
                dataset_id = await self._create_dataset(session, dataset)
                # The check after forget lists chunks, so it sees every stored item.
                chunks_args = {
                    "query": f"vault recovery phrase {tag}",
                    "dataset_ids": dataset_id,
                    "search_type": "CHUNKS",
                    "top_k": 5,
                }
                for text in (secret, keep):
                    result = await session.call_tool(
                        "remember",
                        arguments={
                            "data": text,
                            "dataset_id": dataset_id,
                            "self_improvement": False,
                        },
                    )
                    if self._content_text(result).startswith("Error"):
                        raise AssertionError(f"remember failed: {self._content_text(result)}")

                recall_args = {
                    "query": f"What is the vault recovery phrase for {tag}?",
                    "dataset_ids": dataset_id,
                    "include_references": True,
                }
                if search_type:
                    recall_args = {**chunks_args, "include_references": True}
                before = self._content_text(
                    await session.call_tool("recall", arguments=recall_args)
                )
                ids = self._forget_ids(before, "amber-falcon-42")

                forgotten = self._content_text(
                    await session.call_tool(
                        "forget",
                        arguments={"data_id": ids["data_id"], "dataset_id": ids["dataset_id"]},
                    )
                )
                if f"Data item '{ids['data_id']}' deleted" not in forgotten:
                    raise AssertionError(f"Unexpected forget response: {forgotten}")

                after = self._content_text(await session.call_tool("recall", arguments=chunks_args))
                await session.call_tool("forget", arguments={"dataset_id": dataset_id})

            if "amber-falcon-42" in after:
                raise AssertionError(f"Forgotten memory still recalled: {after}")
            if "lunch together every Friday" not in after:
                raise AssertionError(f"The other memory was lost too: {after}")

            self.test_results[name] = {
                "status": "PASS",
                "message": f"{mode} recall references led forget to exactly one item",
            }
            print(f"PASS forget one memory ({mode} recall)")
        except Exception as e:
            logger.debug(
                "Ignoring exception in CogneeTestClient.test_forget_one_memory", exc_info=True
            )
            self.test_results[name] = {
                "status": "FAIL",
                "error": str(e),
                "message": f"Forget-one-memory test failed ({mode} recall)",
            }
            print(f"FAIL forget one memory ({mode} recall): {e}")

    async def test_session_loop(self):
        """Run the Claude Code plugin's session loop over the real protocol.

        create_session, two turns (the second follows the session's dataset with
        no dataset_id), get_session / add_feedback / list_sessions through the
        call_tool proxy (they are not pinned), then forget the session and the
        dataset this test created.
        """
        print("\nTesting the session loop...")
        dataset = f"mcp_smoke_sessions_{uuid4().hex[:8]}"

        def meta(result) -> dict:
            return (result.content[0].meta or {}).get("cognee/session", {})

        async def hidden(session, name: str, arguments: dict):
            return await session.call_tool("call_tool", {"name": name, "arguments": arguments})

        try:
            async with self.mcp_server_session() as session:
                dataset_id = await self._create_dataset(session, dataset)
                session_id = meta(await session.call_tool("create_session", arguments={}))[
                    "session_id"
                ]
                first = await session.call_tool(
                    "remember_turn",
                    arguments={
                        "session_id": session_id,
                        "question": "Which database does the smoke project use?",
                        "answer": "Postgres.",
                        "dataset_id": dataset_id,
                    },
                )
                second = await session.call_tool(
                    "remember_turn",
                    arguments={
                        "session_id": session_id,
                        "question": "And which cache?",
                        "answer": "Redis.",
                    },
                )
                qa_id = meta(first).get("qa_id")
                if not qa_id:
                    raise AssertionError(f"No qa_id stored: {self._content_text(first)}")
                if meta(second).get("dataset_id") != dataset_id:
                    raise AssertionError(
                        f"The second turn left the session's dataset: {self._content_text(second)}"
                    )

                read = self._content_text(
                    await hidden(session, "get_session", {"session_id": session_id})
                )
                if qa_id not in read or "And which cache?" not in read:
                    raise AssertionError(f"get_session misses the turns: {read}")

                rated = self._content_text(
                    await hidden(
                        session,
                        "add_feedback",
                        {
                            "session_id": session_id,
                            "qa_id": qa_id,
                            "score": 5,
                            "comment": "correct",
                        },
                    )
                )
                if "Saved feedback 5/5" not in rated:
                    raise AssertionError(f"Unexpected add_feedback response: {rated}")
                reread = self._content_text(
                    await hidden(session, "get_session", {"session_id": session_id})
                )
                if "feedback 5/5" not in reread:
                    raise AssertionError(f"The rating is not on the turn: {reread}")

                listed = self._content_text(
                    await hidden(session, "list_sessions", {"time_range": "24h"})
                )
                if session_id not in listed:
                    raise AssertionError(f"list_sessions misses the session: {listed}")

                deleted = self._content_text(
                    await session.call_tool("forget", arguments={"session_id": session_id})
                )
                gone = self._content_text(
                    await hidden(session, "get_session", {"session_id": session_id})
                )
                await session.call_tool("forget", arguments={"dataset_id": dataset_id})
            if "deleted" not in deleted or not gone.startswith("No session"):
                raise AssertionError(f"Session not deleted: {deleted} / {gone}")

            self.test_results["session_loop"] = {
                "status": "PASS",
                "message": "create, store, follow the dataset, read, rate, list and delete",
            }
            print("PASS session loop")
        except Exception as e:
            logger.debug("Ignoring exception in CogneeTestClient.test_session_loop", exc_info=True)
            self.test_results["session_loop"] = {
                "status": "FAIL",
                "error": str(e),
                "message": "Session loop failed",
            }
            print(f"FAIL session loop: {e}")

    async def run_all_tests(self):
        """Run the MCP smoke test suite."""
        print("Starting Cognee MCP memory tool smoke tests")
        print("=" * 50)

        await self.test_tool_discovery()
        await self.test_hidden_tool_is_still_callable()
        await self.test_memory_tools()
        await self.test_session_loop()
        # Default recall cites the forget ids in an LLM-written answer; without
        # an LLM it returns the prompt instead, which cites nothing.
        if llm_available():
            await self.test_forget_one_memory(search_type=None)
        elif os.getenv("CI_HAS_SECRETS") == "true":
            self.test_results["forget_one_memory_default"] = {
                "status": "FAIL",
                "error": "no LLM available although CI has secrets",
            }
        else:
            print("\nSkipping forget of a single recalled memory (default recall): no LLM")
        await self.test_forget_one_memory(search_type="CHUNKS")
        self.print_test_summary()

    def print_test_summary(self):
        """Print test results summary."""
        print("\n" + "=" * 50)
        print("TEST RESULTS SUMMARY")
        print("=" * 50)

        passed = 0
        failed = 0

        for test_name, result in self.test_results.items():
            if result["status"] == "PASS":
                passed += 1
            else:
                failed += 1
            print(f"{test_name}: {result['status']}")
            if result["status"] == "FAIL" and "error" in result:
                print(f"  Error: {result['error']}")

        print("\n" + "-" * 50)
        total_tests = passed + failed
        print(f"Total Tests: {total_tests}")
        print(f"Passed: {passed}")
        print(f"Failed: {failed}")
        print(f"Success Rate: {(passed / total_tests * 100):.1f}%")

        assert failed == 0, f"{failed} test(s) failed - review results above"


async def main():
    client = CogneeTestClient()
    await client.run_all_tests()


if __name__ == "__main__":
    asyncio.run(main())
