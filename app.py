import streamlit as st

from langchain_groq import ChatGroq
from langchain_classic.chains import LLMMathChain, LLMChain

from langchain_core.prompts import PromptTemplate
from langchain_community.utilities import WikipediaAPIWrapper

from langchain_classic.agents import initialize_agent,AgentType 
from langchain_classic.agents import Tool

from langchain_community.callbacks.streamlit import StreamlitCallbackHandler

## Set upi the Stramlit app
st.set_page_config(page_title="Math Problem Solver And Data Serach Assistant",page_icon="🧮")
st.title("Text To Math Problem Solver")

groq_api_key=st.sidebar.text_input(label="Groq API Key",type="password")


if not groq_api_key:
    st.info("Please add your Groq APPI key to continue")
    st.stop()

llm=ChatGroq(model="llama-3.1-8b-instant",groq_api_key=groq_api_key)


## Initializing the tools
wikipedia_wrapper=WikipediaAPIWrapper()
wikipedia_tool=Tool(
    name="Wikipedia",
    func=wikipedia_wrapper.run,
    description="A tool for searching the Internet to find the vatious information on the topics mentioned"

)

## Initializa the Math tool

math_chain=LLMMathChain.from_llm(llm=llm)  #inbuilt method for MathCalculation
calculator=Tool(
    name="Calculator",
    func=math_chain.run,
    description="A tools for answering math related questions"
)

prompt="""
You are an agent tasked with solving the user's mathematical question.

Solve the problem step by step.
Give the final answer clearly.
After giving the final answer, STOP.
Do not search again.
Do not call tools again.
Do not repeat reasoning.

Question: {question}
Answer:
"""

prompt_template=PromptTemplate(
    input_variables=["question"],
    template=prompt
)

## Combine all the tools into chain
chain=LLMChain(llm=llm,prompt=prompt_template)

reasoning_tool=Tool(
    name="Reasoning tool",
    func=chain.run,
    description="A tool for answering logic-based and reasoning questions."
)

## initialize the agents

assistant_agent=initialize_agent(
    tools=[wikipedia_tool,calculator,reasoning_tool],
    llm=llm,
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,  #ZERO_SHOT_REACT_DESCRIPTION--->decide which tool to use
    verbose=False,
    handle_parsing_errors=True
)

if "messages" not in st.session_state:
    st.session_state["messages"]=[
        {"role":"assistant","content":"Hi, I'm a Math chatbot who can answer all your maths questions"}
    ]

for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg['content'])

## LEts start the interaction
question=st.text_area("Enter youe question:","I have 5 bananas and 7 grapes. I eat 2 bananas and give away 3 grapes. Then I buy a dozen apples and 2 packs of blueberries. Each pack of blueberries contains 25 berries. How many total pieces of fruit do I have at the end?")

if st.button("find my answer"):
    if question:
        with st.spinner("Generate response.."):
            st.session_state.messages.append({"role":"user","content":question})
            st.chat_message("user").write(question)

            st_cb=StreamlitCallbackHandler(st.container(),expand_new_thoughts=False)
            response=chain.run({"question": question})
            st.session_state.messages.append({'role':'assistant',"content":response})
            st.write('### Response:')
            st.success(response)

    else:
        st.warning("Please enter the question")









