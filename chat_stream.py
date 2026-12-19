from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
load_dotenv()
import os

api_key = os.getenv("OPENAI_API_KEY")


model = ChatOpenAI(
    model = "gpt-4o-mini",
    max_tokens = 500, # upper limit of tokens to generate # unlimited : None
    openai_api_key = api_key,
    streaming = True
)

for result in model.stream("Can you tell me something about NVIDIA GPUs ?"):
    print(result.content, end="", flush=True)