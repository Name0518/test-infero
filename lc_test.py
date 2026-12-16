from langchain_core.tools import tool
import os
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    base_url="https://api.infero.xyz/v1",
    api_key=os.environ["API_KEY"],
    model="deepseek-v4-flash",
)
print(llm.invoke("Hello!").content)


@tool
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


r = llm.bind_tools([add]).invoke("What is 17 plus 25?")
print(r.tool_calls)
