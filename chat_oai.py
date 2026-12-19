'''
chat model : 
connect python to open ai client to access the gpt models
using langchain

'''
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
load_dotenv()
import os

api_key = os.getenv("OPENAI_API_KEY")


model = ChatOpenAI(
    model = "gpt-4o-mini",
    max_tokens = 500, # upper limit of tokens to generate # unlimited : None
    openai_api_key = api_key
)

prompt = "Can you tell me something about NVIDIA GPUs ? "

# apply = invoke
response = model.invoke(prompt)

# generate response
# print(response) : content + metadata
print(response.content)