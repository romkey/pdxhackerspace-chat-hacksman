"""Several tools offered to the model as one llm.ToolRunner."""

from dataclasses import dataclass

# Any: tool definitions are JSON.
from typing import Any

from chat_hacksman.llm import ToolOutcome, ToolRunner
from chat_hacksman.models import ContextChunk


def _names(runner: ToolRunner) -> list[str]:
    return [definition["function"]["name"] for definition in runner.definitions]


@dataclass(slots=True, frozen=True)
class ToolSet:
    """Each call goes to the runner that defines the tool."""

    runners: tuple[ToolRunner, ...]

    def _runner(self, name: str) -> ToolRunner | None:
        return next((runner for runner in self.runners if name in _names(runner)), None)

    @property
    def definitions(self) -> list[dict[str, Any]]:
        return [definition for runner in self.runners for definition in runner.definitions]

    @property
    def prompt_rules(self) -> str:
        return "\n\n".join(runner.prompt_rules for runner in self.runners if runner.prompt_rules)

    def status_text(self, name: str) -> str:
        runner = self._runner(name)
        return runner.status_text(name) if runner else "Looking that up…"

    async def run(self, name: str, arguments: str, first_id: int) -> ToolOutcome:
        runner = self._runner(name)
        if runner is None:
            known = ", ".join(tool for each in self.runners for tool in _names(each))
            return ToolOutcome(f"There is no tool named {name!r}; the tools are {known}.")
        return await runner.run(name, arguments, first_id)

    async def prefetch(self, question: str = "") -> list[ContextChunk]:
        return [chunk for runner in self.runners for chunk in await runner.prefetch(question)]
