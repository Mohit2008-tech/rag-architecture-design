from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate

model = OllamaLLM(model ="deepseek-r1:14b")

template = """

you're a DSA expert in answering questions on Data Structure and Algorithm

here are some relevant DSA context : {dsa}

here is the question to answer : {question}
"""

prompt = ChatPromptTemplate.from_template(template)
chain = prompt | model 

result = chain.invoke({ "dsa" : [], "question": "What is the first index no in an Array?"})

print(result)