'''
messages : AI Message, Human Message , System Message , Tool Message
'''

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage , HumanMessage, AIMessage
from dotenv import load_dotenv
load_dotenv()
import os

api_key = os.getenv("OPENAI_API_KEY")


model = ChatOpenAI(
    model = "gpt-4o-mini",
    max_tokens = None, # upper limit of tokens to generate # unlimited : None
    openai_api_key = api_key)

conversation_history = [
    SystemMessage(
        content = "You are a helpful assistant . You answer questions on the context provided.\
            You do not make up any information."
    )
]

while True:
    user_input = input("Enter the input: ")
    conversation_history.append(HumanMessage(content =user_input ))
    if user_input=="exit":
        break
    response = model.invoke(conversation_history)
    conversation_history.append(AIMessage(content = response.content))
    print(f"AI : {response.content}")
    
print("Ending the chat session.....\n")
print("Conversation history : " , conversation_history)