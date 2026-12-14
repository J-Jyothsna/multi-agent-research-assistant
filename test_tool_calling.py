import os

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from tool_executor import execute_with_tools


def main():
    load_dotenv()
    llm = ChatGoogleGenerativeAI(
        model=os.getenv("GEMINI_MODEL"),
        api_key=os.getenv("GEMINI_API_KEY"),
        vertexai=False,
        max_retries=1,
        timeout=30.0,
    )
    messages = [
        HumanMessage(
            content="Multiply 245 by 37, then divide the result by 5. Use the calculator for both operations."
        )
    ]
    print("Final answer:", execute_with_tools(llm, messages))


if __name__ == "__main__":
    main()
