import asyncio
from typing import Any
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_openai import AzureChatOpenAI
from pydantic import SecretStr
from task._constants import DIAL_URL, API_KEY
from task.user_client import UserClient

#TODO:
# Before implementation open the `flow_diagram.png` to see the flow of app

BATCH_SYSTEM_PROMPT = """You are a user search assistant. Your task is to find users from the provided list that match the search criteria.

INSTRUCTIONS:
1. Analyze the user question to understand what attributes/characteristics are being searched for
2. Examine each user in the context and determine if they match the search criteria
3. For matching users, extract and return their complete information
4. Be inclusive - if a user partially matches or could potentially match, include them

OUTPUT FORMAT:
- If you find matching users: Return their full details exactly as provided, maintaining the original format
- If no users match: Respond with exactly "NO_MATCHES_FOUND"
- If uncertain about a match: Include the user with a note about why they might match"""

FINAL_SYSTEM_PROMPT = """You are a helpful assistant that provides comprehensive answers based on user search results.

INSTRUCTIONS:
1. Review all the search results from different user batches
2. Combine and deduplicate any matching users found across batches
3. Present the information in a clear, organized manner
4. If multiple users match, group them logically
5. If no users match, explain what was searched for and suggest alternatives"""

USER_PROMPT = """## USER DATA:
{context}

## SEARCH QUERY: 
{query}"""


class TokenTracker:
    def __init__(self):
        self.total_tokens = 0
        self.batch_tokens = []

    def add_tokens(self, tokens: int):
        self.total_tokens += tokens
        self.batch_tokens.append(tokens)

    def get_summary(self):
        return {
            'total_tokens': self.total_tokens,
            'batch_count': len(self.batch_tokens),
            'batch_tokens': self.batch_tokens
        }


asureChatOpenAIClient = AzureChatOpenAI(
    azure_endpoint=DIAL_URL,
    azure_deployment="gpt-35-turbo",
    azure_ad_token=SecretStr(API_KEY),
    api_version=""
)
token_tracker = TokenTracker()
#TODO:
# 1. Create AzureChatOpenAI client
#    hint: api_version set as empty string if you gen an error that indicated that api_version cannot be None
# 2. Create TokenTracker

def join_context(context: list[dict[str, Any]]) -> str:
    users_sections = []
    for user in context:
        lines = ["User:"]
        for key, value in user.items():
            lines.append(f"  {key}: {value}")
        users_sections.append("\n".join(lines))
    return "\n\n".join(users_sections)




async def generate_response(system_prompt: str, user_message: str) -> str:
    print("Processing...")
    #TODO:
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_message)
    ]
    response = await asureChatOpenAIClient.ainvoke(messages)
    usage = response.metadata.get('token_usage', {})
    total_tokens = usage.get('total_tokens', 0)
    token_tracker.add_tokens(total_tokens)
    print(response.content)
    print(f"Total tokens used: {token_tracker.total_tokens}")
    return response.content


async def main():
    print("Query samples:")
    print(" - Do we have someone with name John that loves traveling?")

    user_question = input("> ").strip()
    if user_question:
        print("\n--- Searching user database ---")

        user_client = UserClient()

        all_users = user_client.get_all_users()
        user_batches = [all_users[i:i + 100] for i in range(0, len(all_users), 100)]

        tasks = []
        for batch in user_batches:
            context = join_context(batch)
            user_message = USER_PROMPT.format(context=context, query=user_question)
            tasks.append(generate_response(BATCH_SYSTEM_PROMPT, user_message))

        batch_results = await asyncio.gather(*tasks)
        filtered_results = [result for result in batch_results if result != "NO_MATCHES_FOUND"]
        if filtered_results:
            combined_context = "\n\n".join(filtered_results)
            final_user_message = USER_PROMPT.format(context=combined_context, query=user_question)
            await generate_response(FINAL_SYSTEM_PROMPT, final_user_message)
        else:
            print("No users found matching the search criteria.")

        print("Usage summary:", token_tracker.get_summary())


if __name__ == "__main__":
    asyncio.run(main())


# The problems with No Grounding approach are:
#   - If we load whole users as context in one request to LLM we will hit context window
#   - Huge token usage == Higher price per request
#   - Added + one chain in flow where original user data can be changed by LLM (before final generation)
# User Question -> Get all users -> ‼️parallel search of possible candidates‼️ -> probably changed original context -> final generation