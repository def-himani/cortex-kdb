"""Check the assembled conversation before each call, including tool and retry turns."""
from dataclasses import dataclass
import json
import logging

from kdb_tools import guard
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import ModelMessagesTypeAdapter


@dataclass
class RequestBudget(AbstractCapability):
    context: int

    def request_text(self, request):
        params = request.model_request_parameters
        parts = [ModelMessagesTypeAdapter.dump_json(request.messages).decode()]
        parts.extend(p.content for p in params.instruction_parts or [])
        for tool in [*params.function_tools, *params.output_tools]:
            parts.extend((tool.name, tool.description or "", json.dumps(tool.parameters_json_schema)))
        if params.output_object:
            parts.append(json.dumps(params.output_object.json_schema))
        return "\n".join(parts)

    async def before_model_request(self, ctx, request_context):
        guard.check(self.request_text(request_context), self.context)
        return request_context

    async def after_model_request(self, ctx, *, request_context, response):
        estimated = guard.estimate(self.request_text(request_context))
        observed = response.usage.input_tokens
        if 0 < observed < estimated * 0.6:
            logging.getLogger(__name__).warning(
                "Possible prompt truncation: estimated %d input tokens, provider reported %d",
                estimated, observed,
            )
        return response
