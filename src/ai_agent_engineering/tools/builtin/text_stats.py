"""Basic text statistics."""

from pydantic import Field

from ai_agent_engineering.domain import ToolSideEffect
from ai_agent_engineering.tools.base import Tool, ToolModel

MAX_TEXT_CHARACTERS = 10_000


class TextStatsInput(ToolModel):
    text: str = Field(min_length=1, max_length=MAX_TEXT_CHARACTERS)


class TextStatsOutput(ToolModel):
    characters: int
    words: int
    lines: int
    unique_words: int


class TextStatsTool(Tool[TextStatsInput, TextStatsOutput]):
    name = "text_stats"
    description = "Count characters, whitespace-separated words, lines and unique words."
    input_model = TextStatsInput
    output_model = TextStatsOutput
    side_effect = ToolSideEffect.READ_ONLY
    tags = ("demo", "text")

    async def execute(self, arguments: TextStatsInput) -> TextStatsOutput:
        words = arguments.text.split()
        return TextStatsOutput(
            characters=len(arguments.text),
            words=len(words),
            lines=len(arguments.text.splitlines()),
            unique_words=len({word.lower() for word in words}),
        )
