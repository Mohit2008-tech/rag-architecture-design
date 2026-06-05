# from ollama import chat

# # stream = chat(
# #     model='qwen2.5-coder:7b',
# #     messages=[{'role': 'user', 'content': 'Why is the sky blue?'}],
# #     stream=True,
# # )

# # for chunk in stream:
# #   print(chunk['message']['content'], end='', flush=True)

# ollama.embed(model='gemma3', input='The sky is blue because of rayleigh scattering')


from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from vector import retriever

model = OllamaLLM(model ="qwen2.5-coder:7b")

template = """

you're a DSA expert in C++ language for answering questions on Data Structure and Algorithm

here are some relevant DSA context : {dsa}

here is the question to answer : {question}
"""

prompt = ChatPromptTemplate.from_template(template)
chain = prompt | model 

while True:
    print("\n\n --------------------------")
    question = input("Ask your question (q to quit):")
    print("\n \n")
    if question == 'q':
         break
    
    retrieve_document = retriever.invoke(question)
    result = chain.invoke({ "dsa" : retrieve_document, "question": question})
    print(result)