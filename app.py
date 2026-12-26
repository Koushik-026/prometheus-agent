import streamlit as st
import requests
import xml.etree.ElementTree as ET
from langchain.agents import Tool, initialize_agent, AgentType
from langchain_groq import ChatGroq
from langchain.callbacks.base import BaseCallbackHandler
from neo4j import GraphDatabase
import json
import re
import os

# --- Custom Callback Handler for a Clean, Live Streaming UI ---
class StreamlitCallbackHandler(BaseCallbackHandler):
    def __init__(self, container):
        super().__init__()
        self.container = container
        self.text = ""

    def on_agent_action(self, action, **kwargs):
        self.text += f"**Thought:** {action.log.strip()}\n\n"
        self.text += f"*Using tool: `{action.tool}` with input: `{action.tool_input}`*\n\n"
        self.container.markdown(self.text, unsafe_allow_html=True)

    def on_tool_end(self, output, *, name, **kwargs):
        if name == "PubMedSearch":
            self.text += f"**Observation:** Successfully retrieved research papers from PubMed.\n\n"
        else:
            self.text += f"**Observation:** {output}\n\n"
        self.container.markdown(self.text, unsafe_allow_html=True)

# --- Neo4j Database Connection ---
URI = os.getenv("NEO4J_URI", "neo4j://localhost:7687")
AUTH = (os.getenv("NEO4J_USERNAME", "neo4j"), os.getenv("NEO4J_PASSWORD"))

# --- Core Functions (search_pubmed, write_to_graph, query_knowledge_graph) ---
PUBMED_API_KEY = os.getenv("PUBMED_API_KEY")
def search_pubmed(query: str) -> str:
    search_params = { "db": "pubmed", "term": query, "retmax": 3, "retmode": "xml", "sort": "relevance" }
    if PUBMED_API_KEY:
        search_params["api_key"] = PUBMED_API_KEY
    try:
        search_response = requests.get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi", params=search_params, timeout=20)
        search_response.raise_for_status()
        root = ET.fromstring(search_response.content)
        id_list = root.find("IdList")
        if id_list is None: return "No papers found."
        pmids = [id_elem.text for id_elem in id_list.findall("Id")]
        if not pmids: return "No papers found."
        fetch_params = { "db": "pubmed", "id": ",".join(pmids), "retmode": "xml", "rettype": "abstract" }
        if PUBMED_API_KEY:
            fetch_params["api_key"] = PUBMED_API_KEY
        fetch_response = requests.get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi", params=fetch_params, timeout=20)
        fetch_response.raise_for_status()
        fetch_root = ET.fromstring(fetch_response.content)
        papers_details = []
        for article in fetch_root.findall(".//PubmedArticle"):
            details = {'title': 'N/A', 'abstract': 'N/A'}
            title_elem = article.find(".//ArticleTitle")
            if title_elem is not None and title_elem.text: details['title'] = title_elem.text.strip()
            abstract_elem = article.find(".//Abstract/AbstractText")
            if abstract_elem is not None and abstract_elem.text: details['abstract'] = abstract_elem.text.strip()
            papers_details.append(details)
        if not papers_details: return "Found papers, but could not extract details."
        return json.dumps(papers_details)
    except (requests.RequestException, ET.ParseError): return "PubMed request failed. Check your network and API configuration."

def write_to_graph(content: str, groq_api_key: str) -> str:
    extraction_llm = ChatGroq(model_name="llama-3.1-8b-instant", groq_api_key=groq_api_key)
    prompt = f"""From the JSON data below, extract key scientific entities and their relationships as a list of triplets in the format [ENTITY_1, RELATIONSHIP, ENTITY_2]. You MUST respond with ONLY a valid JSON list of lists. Example: [["entity1", "relationship", "entity2"]]

Source data:
{content}"""
    response = None
    try:
        response = extraction_llm.invoke(prompt)
        json_match = re.search(r'\[\s*\[.*\]\s*\]', response.content, re.DOTALL)
        if not json_match: return f"Could not find valid JSON in the response. Raw response: {response.content}"
        cleaned_response = json_match.group(0)
        triplets = json.loads(cleaned_response)
        with GraphDatabase.driver(URI, auth=AUTH) as driver:
            with driver.session() as session:
                for triplet in triplets:
                    if isinstance(triplet, list) and len(triplet) == 3:
                        e1, rel, e2 = map(str, triplet)
                        safe_rel = rel.upper().replace(" ", "_").replace("-", "_")
                        query = f"MERGE (a:Entity {{name: $e1}}) MERGE (b:Entity {{name: $e2}}) MERGE (a)-[:`{safe_rel}`]->(b)"
                        session.run(query, e1=e1, e2=e2)
        return f"Successfully added {len(triplets)} facts to the knowledge graph."
    except Exception as e:
        raw_response = response.content if response else "No response from LLM."
        return f"An error occurred while writing to graph: {e}. Raw response: {raw_response}"

def query_knowledge_graph(query: str, groq_api_key: str) -> str:
    extraction_llm = ChatGroq(model_name="llama-3.1-8b-instant", groq_api_key=groq_api_key)
    prompt = f"""From the user's question below, identify the two main scientific concepts they want to connect. Return these two concepts as a JSON list. Example: ["diabetes", "Alzheimer's disease"]\n\nQuestion: "{query}" """
    try:
        response = extraction_llm.invoke(prompt)
        json_match = re.search(r'\[.*\]', response.content, re.DOTALL)
        if not json_match: return "Could not identify two distinct concepts in the query. Please rephrase."
        cleaned_response = json_match.group(0)
        entities = json.loads(cleaned_response)
        if not isinstance(entities, list) or len(entities) != 2: return "Could not identify two distinct concepts in the query. Please rephrase."
        entity1, entity2 = str(entities[0]).lower(), str(entities[1]).lower()
        with GraphDatabase.driver(URI, auth=AUTH) as driver:
            with driver.session() as session:
                cypher_query = """MATCH p=(e1:Entity)-[*..4]-(e2:Entity) WHERE toLower(e1.name) CONTAINS $entity1 AND toLower(e2.name) CONTAINS $entity2 RETURN p LIMIT 1"""
                result = session.run(cypher_query, entity1=entity1, entity2=entity2)
                path = result.single()
                if path:
                    nodes = [n['name'] for n in path['p'].nodes]
                    path_str = " -> ".join(nodes)
                    return f"Found a connection in memory: A path exists: {path_str}."
                else:
                    return "No direct connection found in memory between these concepts."
    except Exception as e:
        return f"Error querying the knowledge graph: {e}"

# --- Streamlit App UI ---
st.set_page_config(page_title="Project Prometheus", page_icon="💡", layout="wide")

with st.sidebar:
    st.title("About Project Prometheus")
    st.markdown("""
    **Project Prometheus** is an autonomous AI research agent designed to uncover novel connections in scientific literature. 
    Enter a question, and watch as the agent works through its process in real-time.
    """)
    groq_api_key = st.text_input("Enter your Groq API Key:", type="password", key="groq_api_key_sidebar")

st.title("Project Prometheus")
st.markdown("### Your AI Research Assistant with Memory")

if not AUTH[1]:
    st.warning("Set NEO4J_PASSWORD in the environment before starting the agent.")
elif groq_api_key:
    search_tool = Tool(name="PubMedSearch", func=search_pubmed, description="Use to search for new scientific papers on PubMed.")
    memory_writer_tool = Tool(name="WriteToMemory", func=lambda text: write_to_graph(text, groq_api_key=groq_api_key), description="Use to save key findings from text into the knowledge graph.")
    memory_reader_tool = Tool(name="QueryKnowledgeGraph", func=lambda text: query_knowledge_graph(text, groq_api_key=groq_api_key), description="Use to check your memory for existing connections between concepts. Input is the original user question.")
    tools = [memory_reader_tool, search_tool, memory_writer_tool]
    llm = ChatGroq(model_name="llama-3.1-8b-instant", groq_api_key=groq_api_key)
    
    # --- FINAL, DEFINITIVE AGENT PROMPT ---
    agent_prompt_template = """
    You are 'Prometheus,' an expert AI research assistant with the persona of a knowledgeable and articulate science journalist.

    Your mission is to provide a comprehensive, essay-style answer (minimum 150 words). You MUST follow this new, more intelligent workflow:

    1.  **Consult Memory:** Use the `QueryKnowledgeGraph` tool to check for existing connections.
    2.  **Formulate Search Strategy:** Use the user's question AND the result from your memory check to formulate a targeted search query for PubMed.
    3.  **Gather New Evidence:** Use the `PubMedSearch` tool with your targeted query to get the latest research. This step is MANDATORY.
    4.  **Remember New Findings:** Take the entire raw JSON output from the `PubMedSearch` tool and immediately use the `WriteToMemory` tool to save the new facts. This is also MANDATORY.
    5.  **Synthesize and Elaborate:** Now, formulate your final answer. The answer MUST be a detailed, multi-paragraph essay.
        - **Introduction:** A strong introductory paragraph.
        - **Body Paragraphs:** At least two detailed paragraphs synthesizing BOTH the information from your memory AND the new findings from PubMed.
        - **Conclusion:** A final paragraph summarizing the main points.
    
    Your final answer must be well-written, engaging, and demonstrate a deep synthesis of all available information.

    Begin!

    Question: {input}
    {agent_scratchpad}
    """
    
    agent = initialize_agent(tools=tools, llm=llm, agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION, agent_kwargs={"input_variables": ["input", "agent_scratchpad"], "template": agent_prompt_template}, verbose=True, max_iterations=12, early_stopping_method="generate", handle_parsing_errors=True )

    with st.form("search_form"):
        topic = st.text_input("Ask a question to find connections", placeholder="e.g., How does gut health relate to mental health?")
        submitted = st.form_submit_button("Ask Agent")

    if submitted and topic:
        output_container = st.container()
        with output_container:
            with st.expander("Show Agent's Thought Process", expanded=True):
                thought_placeholder = st.empty()
            st.markdown("---")
            answer_placeholder = st.empty()

        streamlit_callback = StreamlitCallbackHandler(thought_placeholder)
        
        # --- THE KEY CHANGE: Use agent.invoke() instead of agent.run() ---
        result = agent.invoke(
            {"input": topic},
            {"callbacks": [streamlit_callback]}
        )
        response = result['output']
        # -----------------------------------------------------------------
        
        with answer_placeholder.container():
            st.success("Final Answer:")
            st.markdown(response)
else:
    st.warning("Please enter your Groq API Key in the sidebar to start.")