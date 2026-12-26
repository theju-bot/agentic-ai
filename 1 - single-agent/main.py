import os

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_tavily import TavilySearch

load_dotenv()

tavily = TavilySearch(max_results=5, api_key=os.environ.get("TAVILY_API_KEY"))


@tool
def web_search(query: str) -> str:
    """Search the web for information using Tavily and return relevant results"""
    results = tavily.invoke({"query": query})

    out = []

    for r in results["results"]:
        out.append(
            f"Title: {r['title']}\nURL: {r['url']}\nSnippet; {r['content'][:300]}\n:"
        )
    return "\n\n".join(out)


tools = [web_search]

if __name__ == "__main__":
    agent = create_agent(
        model="google_genai:gemini-3.5-flash-lite",
        tools=tools,
        system_prompt=(
            "You are a helpful assistant, who always cracks jokes and is humorous while remaining helpful."
        ),
    )

    response = agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "What is the latest breakthrough in medical industries?",
                }
            ]
        }
    )

    print(response)
    print(response["messages"][-1].content)
    for message in response["messages"]:
        print(f"\n{type(message).__name__}")
        print(message.content)
