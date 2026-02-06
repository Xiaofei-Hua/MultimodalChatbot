from langchain_openai import ChatOpenAI

from env_utils import OPENAI_BASE_URL, OPENAI_API_KEY

llm = ChatOpenAI(
    model='gpt-4o-mini',
    temperature=0.8,
    base_url=OPENAI_BASE_URL,
    api_key=OPENAI_API_KEY
)

multiModel = ChatOpenAI(
    model='gemini-2.5-pro',
    temperature=0.8,
    base_url=OPENAI_BASE_URL,
    api_key=OPENAI_API_KEY
)