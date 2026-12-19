
# ===================================================================================
# PURPOSE
#   A Streamlit web page where a user types a question about the GPT-1 paper.
#   The app searches the Chroma vector store (built earlier by the ingestion script)
#   and shows the top matching chunks, each with its score, page number and text.
#
# WHAT PROBLEM IT SOLVES
#   The ingestion script only STORES chunks. This file shows the RETRIEVAL side:
#   "I ask a question -> which chunks come back, and how close is each one?"
#   No LLM answer is generated here. We only look at what the retriever returns.
#
# HOW TO RUN
#   1. Run the ingestion script first, so the folder ./first_chroma_db exists.
#   2. Keep OPENAI_API_KEY in your .env file (same folder).
#   3. In the terminal, from the same folder as first_chroma_db:
#        streamlit run app_retrieval_streamlit.py
#   4. The browser opens at http://localhost:8501
#
# EXPECTED OUTPUT
#   A page with a question box, a "Top K" slider and a "Search" button.
#   After searching you see K cards like:
#     Rank 1 | Relevance: 0.62 | Distance: 0.53 | Page 3 | chunk_41
#     "...we use a 12-layer decoder-only transformer with masked self-attention..."
#
# WHERE IT FITS
#
#   gpt-1paper.pdf
#        |
#        v
#   [ingestion script]  load PDF -> split into chunks -> embed -> save
#        |
#        v
#   ./first_chroma_db  (collection "gpt-1-paper")
#        |
#        v
#   [THIS FILE]  user question -> embed question -> compare with stored vectors
#        |
#        v
#   top K chunks + scores shown on the Streamlit page
# ===================================================================================

import os
# os lets us read environment variables (OPENAI_API_KEY) and check if a folder exists.

import streamlit as st
# streamlit builds the web page using plain Python. Every st.xxx call draws something.

from langchain_openai import OpenAIEmbeddings
# OpenAIEmbeddings turns text into a list of numbers (a vector).
# We MUST use the same model used during ingestion, or the comparison is meaningless.

from langchain_chroma import Chroma
# Chroma is the vector store class. Here we only OPEN the existing store, we do not add to it.

from dotenv import load_dotenv
# load_dotenv reads the .env file and puts its keys into environment variables.

load_dotenv(override=True)
# Load .env now. override=True means values in .env win over old values in the terminal.


# ---------------------------------------------------------------------------
# SETTINGS - these three must match the ingestion script exactly
# ---------------------------------------------------------------------------
DB_DIR = "./first_chroma_db"
# Folder where the ingestion script saved the vectors.

COLLECTION = "gpt-1-paper"
# Name of the collection inside that folder.

EMBEDDING_MODEL = "text-embedding-3-small"
# Embedding model used during ingestion.

# Here, we can notice:
#   If any one of these three differs from the ingestion script, the search
#   either finds an empty collection or compares vectors from different models.


# ---------------------------------------------------------------------------
# PAGE SETUP
# ---------------------------------------------------------------------------
st.set_page_config(page_title="GPT-1 Paper Retriever", layout="wide")
# Sets the browser tab title and uses the full width of the screen.
# This must be the first Streamlit command on the page.

st.title("GPT-1 Paper — Chunk Retriever")
# Big heading at the top of the page.

st.caption("Ask a question. See which chunks come back from Chroma, with their scores.")
# Small grey line under the heading explaining what the page does.


# ---------------------------------------------------------------------------
# LOAD THE VECTOR STORE (only once)
# ---------------------------------------------------------------------------
@st.cache_resource
# Streamlit re-runs the whole file on every click.
# cache_resource keeps the returned object in memory, so we open Chroma only once.
def load_vector_store():
    # This function opens the existing Chroma store and returns it.

    embedding = OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        # Same model as ingestion, so the question vector lives in the same space as chunk vectors.
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        # Read the key from the environment (loaded from .env above).
    )

    vector_store = Chroma(
        collection_name=COLLECTION,
        # Which collection to open.
        embedding_function=embedding,
        # Used to embed the user's question at search time.
        persist_directory=DB_DIR,
        # Folder on disk where the vectors already live.
    )
    return vector_store
    # Hand the opened store back to the caller.


if not os.path.isdir(DB_DIR):
    # If the folder does not exist, the ingestion script was never run here.
    st.error(f"Vector store folder '{DB_DIR}' not found. Run the ingestion script first.")
    # Show a red error box on the page.
    st.stop()
    # Stop running the rest of the file, nothing below makes sense without the store.

vector_store = load_vector_store()
# Open the store (from cache after the first run).

total_chunks = len(vector_store.get()["ids"])
# .get() with no filter returns everything stored; we only count the ids.

if total_chunks == 0:
    # Folder exists but the collection is empty (wrong name, or ingestion failed).
    st.error(f"Collection '{COLLECTION}' is empty. Check the collection name or re-run ingestion.")
    # Explain the problem on the page.
    st.stop()
    # Stop here.


# ---------------------------------------------------------------------------
# SIDEBAR - settings the user can change
# ---------------------------------------------------------------------------
with st.sidebar:
    # Everything inside this block is drawn in the left sidebar.

    st.header("Settings")
    # Sidebar heading.

    top_k = st.slider("Top K chunks to return", min_value=1, max_value=10, value=4)
    # Slider: how many chunks to fetch. Default is 4.

    st.markdown("---")
    # A horizontal line to separate sections.

    st.metric("Chunks in vector store", total_chunks)
    # Shows the total count as a large number, so users see the store is loaded.

    st.markdown(
        "**How to read the scores**\n\n"
        "- **Distance**: how far the question vector is from the chunk vector. "
        "**Lower = closer match.**\n"
        "- **Relevance**: the same distance turned into a 0-to-1 style number. "
        "**Higher = better match.**"
    )
    # Short explanation so a fresher knows which direction is "good".


# ---------------------------------------------------------------------------
# QUESTION INPUT
# ---------------------------------------------------------------------------
query = st.text_input(
    "Your question",
    placeholder="e.g. What dataset was used for pre-training GPT-1?",
)
# A text box. Whatever the user types is stored in `query` as a string.

search_clicked = st.button("Search", type="primary")
# A blue button. Returns True only in the run right after it is clicked.


# ---------------------------------------------------------------------------
# RETRIEVAL + DISPLAY
# ---------------------------------------------------------------------------
if search_clicked:
    # Only do work when the user presses Search.

    if not query.strip():
        # strip() removes spaces; an empty result means the user typed nothing.
        st.warning("Please type a question first.")
        # Yellow warning box.
        st.stop()
        # Do not search with an empty question.

    with st.spinner("Embedding your question and searching Chroma..."):
        # Shows a loading spinner while the code inside runs.

        results_distance = vector_store.similarity_search_with_score(query, k=top_k)
        # Embeds the question, finds the top_k nearest chunks.
        # Returns a list of (Document, distance) pairs. Lower distance = closer.

        results_relevance = vector_store.similarity_search_with_relevance_scores(query, k=top_k)
        # Same search, but LangChain converts each distance into a relevance score.
        # Returns a list of (Document, relevance) pairs. Higher = closer.

    # Here, we can notice:
    #   Both calls return the SAME chunks in the SAME order.
    #   Only the number attached to each chunk is expressed differently.

    relevance_by_id = {doc.id: score for doc, score in results_relevance}
    # Build a lookup: chunk id -> relevance score, so we can pair it with the distance result.

    st.subheader(f"Top {len(results_distance)} chunks for: “{query}”")
    # Heading above the results.

    for rank, (doc, distance) in enumerate(results_distance, start=1):
        # Loop over each returned chunk. rank startas at 1 for the best match.

        relevance = relevance_by_id.get(doc.id)
        # Look up this chunk's relevance score using its id.

        page = doc.metadata.get("page")
        # PyPDFLoader stores the page index (starting at 0) in metadata["page"].

        page_label = page + 1 if isinstance(page, int) else "?"
        # Convert to a human page number (starting at 1). "?" if missing.

        with st.container(border=True):
            # Draws a bordered card for this chunk.

            c1, c2, c3, c4 = st.columns(4)
            # Four side-by-side columns for the key numbers.

            c1.metric("Rank", rank)
            # Position in the result list.

            c2.metric("Relevance (higher = better)", f"{relevance:.3f}" if relevance is not None else "-")
            # Relevance score with 3 decimals. Higher is better.

            c3.metric("Distance (lower = better)", f"{distance:.3f}")
            # Raw distance with 3 decimals. Lower is better.

            c4.metric("Page", page_label)
            # Page in the PDF where this chunk came from.

            st.markdown(f"**Chunk ID:** `{doc.id}`")
            # The id we assigned during ingestion, e.g. chunk_41.

            st.write(doc.page_content)
            # The actual text of the chunk.

            with st.expander("Show full metadata"):
                # A collapsible section, closed by default.
                st.json(doc.metadata)
                # Prints the metadata dictionary (source, page, etc.) in a readable format.

    # Here, we can notice:
    #   Rank 1 always has the lowest distance and the highest relevance.
    #   If even Rank 1 has low relevance, the paper probably does not cover the question.