"""xAI Grok-powered job search agent with tool calling."""

from __future__ import annotations

import json
from typing import Any

from openai import OpenAI

from config import Config
from scraper import SearchParams, format_jobs_for_llm, search_jobs

SYSTEM_PROMPT = """\
You are a LinkedIn job search assistant. You help users find relevant job \
opportunities by searching LinkedIn and analyzing the results.

You have access to the following tool:

- **search_linkedin_jobs**: Search LinkedIn for job postings. Use this whenever \
the user asks to find jobs, look for roles, or search for positions.

When you get search results, analyze them and provide:
1. A summary of the most relevant positions
2. Key highlights (salary if available, remote options, notable companies)
3. Your recommendation on which listings look most promising based on what \
the user is looking for

Be concise but thorough. If the user hasn't specified preferences, ask \
clarifying questions about their desired role, location, experience level, \
and whether they want remote work.

If a search returns no results, suggest broadening the search terms or location.\
"""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_linkedin_jobs",
            "description": "Search LinkedIn for job postings matching keywords and filters.",
            "parameters": {
                "type": "object",
                "properties": {
                    "keywords": {
                        "type": "string",
                        "description": "Job search keywords, e.g. 'senior python developer' or 'product manager fintech'",
                    },
                    "location": {
                        "type": "string",
                        "description": "Job location, e.g. 'San Francisco, CA' or 'United States' or 'Remote'",
                        "default": "United States",
                    },
                    "results_wanted": {
                        "type": "integer",
                        "description": "Number of results to fetch (max 50)",
                        "default": 20,
                    },
                    "hours_old": {
                        "type": "integer",
                        "description": "Only show jobs posted within this many hours. Use 24 for last day, 72 for last 3 days, 168 for last week.",
                        "default": 72,
                    },
                    "remote_only": {
                        "type": "boolean",
                        "description": "Only show remote positions",
                        "default": False,
                    },
                    "job_type": {
                        "type": "string",
                        "description": "Filter by employment type",
                        "enum": ["fulltime", "parttime", "contract", "internship"],
                    },
                },
                "required": ["keywords"],
            },
        },
    }
]


def _execute_tool(name: str, args: dict[str, Any], config: Config) -> str:
    """Execute a tool call and return the result as a string."""
    if name == "search_linkedin_jobs":
        params = SearchParams(
            keywords=args["keywords"],
            location=args.get("location", "United States"),
            results_wanted=min(args.get("results_wanted", 20), 50),
            hours_old=args.get("hours_old", 72),
            remote_only=args.get("remote_only", False),
            job_type=args.get("job_type"),
        )
        df = search_jobs(params, li_at_cookie=config.li_at_cookie)
        summary = f"Found {len(df)} jobs for '{params.keywords}' in {params.location}.\n\n"
        return summary + format_jobs_for_llm(df)
    return f"Unknown tool: {name}"


class JobSearchAgent:
    def __init__(self, config: Config) -> None:
        self.config = config
        self.client = OpenAI(
            api_key=config.xai_api_key,
            base_url=config.xai_base_url,
        )
        self.messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
        ]

    def chat(self, user_message: str) -> str:
        """Send a message and get a response, handling any tool calls."""
        self.messages.append({"role": "user", "content": user_message})

        # Allow up to 3 tool-call rounds per user message
        for _ in range(3):
            response = self.client.chat.completions.create(
                model=self.config.xai_model,
                messages=self.messages,
                tools=TOOLS,
                tool_choice="auto",
                temperature=0.3,
            )

            choice = response.choices[0]
            message = choice.message

            # If no tool calls, return the text response
            if not message.tool_calls:
                self.messages.append({"role": "assistant", "content": message.content or ""})
                return message.content or ""

            # Process tool calls
            self.messages.append(message.model_dump())

            for tool_call in message.tool_calls:
                fn_name = tool_call.function.name
                fn_args = json.loads(tool_call.function.arguments)
                result = _execute_tool(fn_name, fn_args, self.config)
                self.messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": result,
                    }
                )

        # Fallback if we exhausted tool-call rounds
        return "I ran into an issue processing your request. Please try again."

    def reset(self) -> None:
        """Clear conversation history."""
        self.messages = [{"role": "system", "content": SYSTEM_PROMPT}]
