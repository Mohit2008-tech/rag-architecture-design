import streamlit as st
from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from vector import retriever, get_docs_with_scores
from cost_calculator import (
    estimate_tokens, 
    get_full_cost_report, 
    format_cost
)

# Page configuration
st.set_page_config(
    page_title="DSA Expert Chatbot",
    page_icon="🧠",
    layout="centered"
)

# Model configuration
MODEL_NAME = "llama3.2:latest"

# System prompt template
TEMPLATE = """
You're a DSA expert in C++ language for answering questions on Data Structure and Algorithm.

Here are some relevant DSA context: {dsa}

Here is the question to answer: {question}
"""

# Calculate system prompt tokens (template without placeholders)
SYSTEM_PROMPT_TOKENS = estimate_tokens(
    TEMPLATE.replace("{dsa}", "").replace("{question}", "")
)

# Initialize the model and chain
@st.cache_resource
def load_model():
    model = OllamaLLM(model=MODEL_NAME)
    prompt = ChatPromptTemplate.from_template(TEMPLATE)
    chain = prompt | model
    return chain

chain = load_model()

# App title and description
st.title("🧠 DSA Expert Chatbot")
st.markdown("Ask me anything about **Data Structures and Algorithms**!")

# Initialize chat history and retrieved docs storage
if "messages" not in st.session_state:
    st.session_state.messages = []
if "current_docs_info" not in st.session_state:
    st.session_state.current_docs_info = []
if "current_query" not in st.session_state:
    st.session_state.current_query = ""
if "current_costs" not in st.session_state:
    st.session_state.current_costs = {}
if "current_response" not in st.session_state:
    st.session_state.current_response = ""

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
if prompt := st.chat_input("Ask your DSA question..."):
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.session_state.current_query = prompt
    
    # Display user message
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Retrieve documents with scores
    docs_with_scores = get_docs_with_scores(prompt, k=5)
    
    # Store retrieved docs info for current query
    docs_info = []
    retrieved_docs = []
    for doc, score in docs_with_scores:
        # Convert distance to similarity (Chroma uses L2 distance, lower = better)
        similarity = 1 / (1 + score)  # Convert to 0-1 range
        docs_info.append({
            "page": doc.metadata.get("page_number", "N/A"),
            "source": doc.metadata.get("source", "Unknown"),
            "score": score,
            "similarity": similarity,
            "content_preview": doc.page_content[:300] + "..." if len(doc.page_content) > 300 else doc.page_content,
            "full_content": doc.page_content
        })
        retrieved_docs.append(doc)
    
    # Store current docs info in session state
    st.session_state.current_docs_info = docs_info
    
    # Build the full input text for cost estimation
    context_text = "\n".join([doc.page_content for doc in retrieved_docs])
    full_input = f"Context: {context_text}\nQuestion: {prompt}"
    
    # Generate streaming response
    with st.chat_message("assistant"):
        # Stream response from chain
        response = st.write_stream(
            chain.stream({
                "dsa": retrieved_docs,
                "question": prompt
            })
        )
    
    # Store response and calculate costs with proper token breakdown
    st.session_state.current_response = response
    
    # Calculate actual tokens
    context_tokens = estimate_tokens(context_text)
    user_message_tokens = estimate_tokens(prompt)
    response_tokens = estimate_tokens(response)
    
    st.session_state.current_costs = get_full_cost_report(
        system_prompt_tokens=SYSTEM_PROMPT_TOKENS,
        context_tokens=context_tokens,
        user_message_tokens=user_message_tokens,
        response_tokens=response_tokens,
        requests_per_day=100
    )
    
    # Add assistant response to chat history
    st.session_state.messages.append({"role": "assistant", "content": response})

# Sidebar with info and retrieved documents
with st.sidebar:
    st.header("About")
    st.markdown(f"""
    This chatbot uses:
    - **RAG** (Retrieval Augmented Generation)
    - **Ollama** with `{MODEL_NAME}`
    - **ChromaDB** for vector storage
    """)
    
    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.session_state.current_docs_info = []
        st.session_state.current_query = ""
        st.session_state.current_costs = {}
        st.session_state.current_response = ""
        st.rerun()
    
    st.markdown("---")
    
    # Show retrieved documents for current query
    if st.session_state.current_docs_info:
        st.header("📚 Retrieved Documents")
        st.markdown(f"**Query:** *{st.session_state.current_query[:50]}...*" if len(st.session_state.current_query) > 50 else f"**Query:** *{st.session_state.current_query}*")
        
        # Summary metrics
        docs_info = st.session_state.current_docs_info
        col1, col2 = st.columns(2)
        with col1:
            avg_sim = sum(d["similarity"] for d in docs_info) / len(docs_info)
            st.metric("Avg Similarity", f"{avg_sim:.2%}")
        with col2:
            best_sim = max(d["similarity"] for d in docs_info)
            st.metric("Best Match", f"{best_sim:.2%}")
        
        st.markdown("---")
        
        for i, doc_info in enumerate(docs_info, 1):
            # Color code by similarity
            if doc_info["similarity"] > 0.5:
                color = "🟢"
            elif doc_info["similarity"] > 0.3:
                color = "🟡"
            else:
                color = "🔴"
            
            with st.expander(f"{color} Doc {i} | Page {doc_info['page']} | {doc_info['similarity']:.1%}"):
                st.markdown(f"**Distance Score:** {doc_info['score']:.4f}")
                st.markdown("**Content Preview:**")
                st.text(doc_info["content_preview"])
    else:
        st.info("Ask a question to see retrieved documents")
    
    st.markdown("---")
    
    # Show cost estimates for current query
    if st.session_state.current_costs:
        st.header("💰 Cost Estimates")
        
        report = st.session_state.current_costs
        breakdown = report["token_breakdown"]
        
        # Token breakdown
        st.subheader("📊 Token Breakdown")
        st.markdown(f"""
        | Component | Tokens |
        |-----------|--------|
        | System Prompt | {breakdown['breakdown']['system_prompt']:,} |
        | Retrieved Context | {breakdown['breakdown']['context']:,} |
        | User Message | {breakdown['breakdown']['user_message']:,} |
        | **Input Total** | **{breakdown['input_tokens']:,}** |
        | Response (Output) | {breakdown['breakdown']['response']:,} |
        """)
        
        st.markdown("---")
        
        # Per-request costs
        st.subheader("💵 Per Request Cost")
        for model, data in report["models"].items():
            cost = data["per_request"]
            if cost < 0.005:
                icon = "🟢"
            elif cost < 0.02:
                icon = "🟡"
            else:
                icon = "🔴"
            st.markdown(f"{icon} **{model}**: {format_cost(cost)}")
        
        st.markdown("---")
        
        # Volume projections
        st.subheader(f"📈 At {report['requests_per_day']:,} requests/day")
        
        # Find cheapest and most expensive
        cheapest = min(report["models"].items(), key=lambda x: x[1]["per_request"])
        
        for model, data in report["models"].items():
            with st.expander(f"{model}"):
                st.markdown(f"""
                - **Per Request:** {format_cost(data['per_request'])}
                - **Daily:** {format_cost(data['daily'])}
                - **Monthly:** {format_cost(data['monthly'])}
                - **Yearly:** {format_cost(data['yearly'])}
                """)
        
        st.success(f"💡 Cheapest: **{cheapest[0]}**\n\nMonthly: {format_cost(cheapest[1]['monthly'])}")
    else:
        st.info("Ask a question to see cost estimates")
