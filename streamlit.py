"""
Streamlit UI for searching PetSmart product SKUs in Pinecone.
"""

import os
import streamlit as st
from dotenv import load_dotenv
from pinecone import Pinecone
from openai import OpenAI

# Load environment variables
load_dotenv()

# Custom CSS with Overdrive colors
CUSTOM_CSS = """
<style>
    /* Overdrive Colors */
    :root {
        --white: #FFFFFF;
        --primary-blue: #0A1744;
        --green: #2ECC71;
        --secondary-blue: #1C3893;
        --primary-grey: #576775;
        --secondary-grey: #F8F8F9;
    }
    
    /* Main background */
    .stApp {
        background-color: var(--secondary-grey);
    }
    
    /* Headers */
    h1, h2, h3 {
        color: var(--primary-blue) !important;
    }
    
    /* White text in green background containers */
    div[style*="background-color: #2ECC71"] h2,
    div[style*="background-color: #2ECC71"] h1,
    div[style*="background-color: #2ECC71"] h3 {
        color: #FFFFFF !important;
    }
    
    /* Allow white text in specific containers with dark blue background */
    div[style*="background-color: #0A1744"] h2,
    div[style*="background-color: #0A1744"] h1,
    div[style*="background-color: #0A1744"] h3 {
        color: #FFFFFF !important;
    }
    
    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: var(--white);
    }
    
    /* Buttons */
    .stButton > button {
        background-color: var(--primary-blue);
        color: var(--white);
        border: none;
        border-radius: 5px;
        font-weight: 600;
    }
    
    .stButton > button:hover {
        background-color: var(--secondary-blue);
    }
    
    /* Primary button */
    .stButton > button[kind="primary"] {
        background-color: var(--green);
        color: var(--white);
    }
    
    .stButton > button[kind="primary"]:hover {
        background-color: #27AE60;
    }
    
    /* Text input */
    .stTextInput > div > div > input {
        background-color: var(--white);
        color: var(--primary-grey);
        border: 2px solid var(--primary-blue);
        border-radius: 5px;
    }
    
    /* Selectbox and slider */
    .stSelectbox > div > div > select,
    .stSlider > div > div {
        background-color: var(--white);
    }
    
    /* Sidebar labels - make white for selectbox, but NOT slider */
    [data-testid="stSidebar"] .stSelectbox label {
        color: #FFFFFF !important;
    }
    
    /* Number of Results slider - make black */
    [data-testid="stSidebar"] .stSlider label {
        color: #000000 !important;
    }
    
    /* Sidebar slider value - make black */
    [data-testid="stSidebar"] .stSlider > div > div > div {
        color: #000000 !important;
    }
    
    /* Settings h3 in green container - make white */
    [data-testid="stSidebar"] div[style*="background-color: #2ECC71"] h3 {
        color: #FFFFFF !important;
    }
    
    /* Metrics */
    [data-testid="stMetric"] {
        background-color: var(--white);
        padding: 1rem;
        border-radius: 5px;
        border-left: 4px solid var(--green);
    }
    
    /* Containers */
    .stContainer {
        background-color: var(--white);
        padding: 1rem;
        border-radius: 5px;
        margin: 0.5rem 0;
    }
    
    /* Dividers */
    hr {
        border-color: var(--primary-blue);
        opacity: 0.3;
    }
    
    /* Links */
    a {
        color: var(--secondary-blue) !important;
    }
    
    a:hover {
        color: var(--primary-blue) !important;
    }
    
    /* Warning boxes */
    .stAlert {
        background-color: var(--white);
        border-left: 4px solid var(--green);
    }
    
    /* Error boxes */
    .stAlert[data-base="error"] {
        border-left-color: #E74C3C;
    }
    
    /* Info boxes */
    .stAlert[data-base="info"] {
        border-left-color: var(--secondary-blue);
    }
    
    /* Success boxes */
    .stAlert[data-base="success"] {
        border-left-color: var(--green);
    }
    
    /* Expander */
    .streamlit-expanderHeader {
        color: var(--primary-blue);
        font-weight: 600;
    }
    
    /* Spinner */
    .stSpinner > div {
        border-color: var(--primary-blue);
        border-top-color: var(--green);
    }
</style>
"""

# Page configuration
st.set_page_config(
    page_title="PetSmart SKU Recommender",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded"
)

# Inject custom CSS
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# Initialize session state
if 'pc' not in st.session_state:
    st.session_state.pc = None
if 'index' not in st.session_state:
    st.session_state.index = None
if 'openai_client' not in st.session_state:
    st.session_state.openai_client = None


@st.cache_resource
def initialize_pinecone():
    """Initialize Pinecone connection."""
    api_key = os.getenv('PINECONE_API_KEY')
    if not api_key:
        return None, None
    
    try:
        pc = Pinecone(api_key=api_key)
        index_name = os.getenv('PINECONE_INDEX_NAME', 'petsmart-skus')
        index = pc.Index(index_name)
        return pc, index
    except Exception as e:
        st.error(f"Error connecting to Pinecone: {str(e)}")
        return None, None


@st.cache_resource
def initialize_openai():
    """Initialize OpenAI client."""
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key:
        return None
    
    try:
        return OpenAI(api_key=api_key)
    except Exception as e:
        st.error(f"Error connecting to OpenAI: {str(e)}")
        return None


def get_embedding(text: str, model: str = "text-embedding-3-small") -> list:
    """Get embedding for text using OpenAI."""
    if not st.session_state.openai_client:
        return None
    
    try:
        response = st.session_state.openai_client.embeddings.create(
            model=model,
            input=text
        )
        return response.data[0].embedding
    except Exception as e:
        st.error(f"Error getting embedding: {str(e)}")
        return None


def search_pinecone(query_embedding: list, top_k: int = 15):
    """Search Pinecone for similar vectors."""
    if not st.session_state.index:
        return None
    
    try:
        results = st.session_state.index.query(
            vector=query_embedding,
            top_k=top_k,
            include_metadata=True
        )
        return results
    except Exception as e:
        st.error(f"Error searching Pinecone: {str(e)}")
        return None


def main():
    """Main Streamlit app."""
    # Header with logo and title using Streamlit components
    col_logo, col_title = st.columns([1, 4])
    
    with col_logo:
        # Display logo from file
        try:
            st.image("overdrive-logo.svg", width=200)
        except:
            # Fallback: embed SVG directly if file doesn't exist
            logo_svg = """
            <svg width="200" height="30" viewBox="0 0 200 30" fill="none" xmlns="http://www.w3.org/2000/svg">
            <path d="M22.838 25.7617H0.315751C0.141366 25.7617 0 25.9031 0 26.0775V29.6845C0 29.8588 0.141366 30.0002 0.315751 30.0002H22.838C23.0124 30.0002 23.1538 29.8588 23.1538 29.6845V26.0775C23.1538 25.9031 23.0124 25.7617 22.838 25.7617Z" fill="#2ECC71"/>
            <path d="M13.4949 4.23828H9.65763C9.54684 4.23828 9.45703 4.32809 9.45703 4.43888V21.3185C9.45703 21.4293 9.54684 21.5191 9.65763 21.5191H13.4949C13.6057 21.5191 13.6955 21.4293 13.6955 21.3185V4.43888C13.6955 4.32809 13.6057 4.23828 13.4949 4.23828Z" fill="#2ECC71"/>
            <path d="M5.01445 8.47656H1.17716C1.06637 8.47656 0.976562 8.56637 0.976562 8.67716V21.3183C0.976562 21.4291 1.06637 21.5189 1.17716 21.5189H5.01445C5.12524 21.5189 5.21505 21.4291 5.21505 21.3183V8.67716C5.21505 8.56637 5.12524 8.47656 5.01445 8.47656Z" fill="#2ECC71"/>
            <path d="M21.9641 0H18.1416C18.0267 0 17.9336 0.0931354 17.9336 0.208024V21.315C17.9336 21.4299 18.0267 21.523 18.1416 21.523H21.9641C22.0789 21.523 22.1721 21.4299 22.1721 21.315V0.208024C22.1721 0.0931354 22.0789 0 21.9641 0Z" fill="#2ECC71"/>
            <path d="M39.9562 6.13281H39.9525C34.6293 6.13281 30.6174 9.95896 30.6211 15.0295C30.6211 17.4664 31.5832 19.7249 33.3217 21.3891C35.0602 23.0496 37.4153 23.9634 39.9562 23.9634H39.9636C42.5045 23.9634 44.8633 23.0459 46.6018 21.3817C48.3403 19.7138 49.2987 17.4552 49.2987 15.0184C49.2987 10.0333 45.1939 6.13281 39.9636 6.13281H39.9562ZM44.2392 19.2977C43.1025 20.427 41.5906 21.0511 39.9822 21.0511C38.37 21.0511 36.8432 20.4307 35.688 19.3015C34.5215 18.161 33.8789 16.6454 33.8789 15.0295C33.8789 11.7346 36.6129 9.05257 39.9747 9.04886C43.3514 9.04886 46 11.6714 46 15.0221C46 16.6454 45.3722 18.161 44.2318 19.2977H44.2392Z" fill="#0A1744"/>
            <path d="M69.1091 6.19141H66.624C66.4568 6.19141 66.3082 6.29542 66.2488 6.45144L61.0519 20.0361L55.8996 6.48487C55.8364 6.31399 55.6693 6.19884 55.4873 6.19884H52.9835C52.8387 6.19884 52.7012 6.27313 52.6195 6.392C52.5378 6.51459 52.5192 6.66689 52.5749 6.80433L59.3357 23.7397L59.3728 23.8288H62.5898L69.4843 6.7449C69.5326 6.62231 69.5177 6.48115 69.4434 6.36971C69.3691 6.25827 69.2428 6.19141 69.1091 6.19141Z" fill="#0A1744"/>
            <path d="M86.967 20.9015H77.6505V16.4104H85.7783C85.9715 16.4067 86.1238 16.2506 86.1238 16.0575V13.8398C86.1238 13.6466 85.9678 13.4943 85.7746 13.4943H77.6468V9.10355H86.7664C86.9596 9.09983 87.1119 8.94381 87.1119 8.75065V6.53297C87.1119 6.3398 86.9559 6.1875 86.7627 6.1875L74.8534 6.19493C74.623 6.19493 74.4336 6.38438 74.4336 6.61469L74.4447 23.4089C74.4447 23.5203 74.4893 23.6281 74.5673 23.7061C74.6453 23.7841 74.7531 23.8287 74.8645 23.8287L86.9745 23.8212C87.2196 23.8212 87.4202 23.6206 87.4202 23.3755V21.3547C87.4202 21.1095 87.2196 20.9089 86.9745 20.9089L86.967 20.9015Z" fill="#0A1744"/>
            <path d="M104.309 18.074C104.287 18.0406 104.279 17.996 104.291 17.9588C104.302 17.9143 104.335 17.8808 104.376 17.8623C106.538 16.889 107.73 14.8905 107.727 12.2382C107.727 10.3474 107.073 8.79837 105.843 7.75453C104.603 6.70698 102.838 6.17578 100.598 6.17578H93.8411C93.6033 6.1795 93.4102 6.37266 93.4102 6.6104L93.4213 23.3786C93.4213 23.4938 93.4659 23.6015 93.5476 23.6832C93.6293 23.7649 93.737 23.8095 93.8522 23.8095H96.1999C96.4376 23.8095 96.6308 23.6163 96.6308 23.3749V18.7241C96.6308 18.6461 96.694 18.5792 96.772 18.5792H100.598C100.81 18.5792 101.025 18.5792 101.226 18.5643C101.274 18.5643 101.33 18.5866 101.36 18.6312L104.361 23.5941C104.439 23.7241 104.58 23.8021 104.729 23.8021H107.348C107.507 23.8021 107.652 23.7129 107.727 23.5718C107.801 23.4306 107.794 23.2597 107.704 23.1297L104.305 18.0703L104.309 18.074ZM104.666 12.3125C104.666 15.0799 102.455 15.6631 100.598 15.6669H96.772C96.7348 15.6669 96.6977 15.652 96.6717 15.626C96.6457 15.6 96.6308 15.5629 96.6308 15.522V9.23299C96.6271 9.15498 96.694 9.08811 96.772 9.08811H100.598C100.598 9.08811 100.602 9.08811 100.606 9.08811C101.924 9.08811 102.938 9.35557 103.622 9.88678C104.317 10.4254 104.669 11.2426 104.669 12.3125H104.666Z" fill="#0A1744"/>
            <path d="M121.317 6.16797H114.672C114.508 6.17168 114.352 6.23483 114.237 6.3537C114.122 6.46886 114.055 6.62488 114.059 6.78833L114.066 23.1925C114.066 23.5305 114.341 23.8091 114.683 23.8091H121.25C126.574 23.8017 130.437 20.0944 130.433 14.983C130.433 9.87525 126.6 6.17168 121.321 6.17168L121.317 6.16797ZM121.392 20.8856H117.272L117.265 9.08402H121.258C124.635 9.08402 127.183 11.6323 127.187 15.009C127.187 18.4154 124.75 20.8894 121.384 20.8894L121.392 20.8856Z" fill="#0A1744"/>
            <path d="M146.791 17.9094C149.06 16.9584 150.308 14.9451 150.305 12.2147C150.305 10.324 149.651 8.77493 148.421 7.7311C147.181 6.68355 145.416 6.15234 143.176 6.15234H135.988L135.999 23.3254C135.999 23.4517 136.048 23.5669 136.137 23.6561C136.226 23.7452 136.341 23.7935 136.464 23.7935H138.745C139.001 23.7935 139.209 23.5855 139.209 23.3254V18.5632H143.176C143.414 18.5632 143.659 18.5632 143.893 18.5446L146.928 23.5632C147.014 23.7006 147.166 23.7861 147.326 23.7861H149.863C150.034 23.7861 150.193 23.6895 150.271 23.5372C150.349 23.3849 150.342 23.2029 150.245 23.058L146.787 17.9094H146.791ZM147.244 12.2928C147.244 15.0602 145.034 15.6434 143.176 15.6471H139.205L139.202 9.07211H143.173C143.173 9.07211 143.176 9.07211 143.18 9.07211C144.499 9.07211 145.513 9.33956 146.196 9.87077C146.891 10.4094 147.244 11.2266 147.244 12.2965V12.2928Z" fill="#0A1744"/>
            <path d="M159.37 6.14453H157.101C156.841 6.14453 156.629 6.35627 156.629 6.6163L156.64 23.3065C156.64 23.4328 156.688 23.5517 156.777 23.6408C156.867 23.73 156.986 23.7783 157.108 23.7783H159.378C159.638 23.7783 159.85 23.5665 159.85 23.3065L159.838 6.6163C159.838 6.35627 159.627 6.14453 159.367 6.14453H159.37Z" fill="#0A1744"/>
            <path d="M180.912 12.6238L165.44 6.07106C165.299 6.01162 165.143 6.02648 165.017 6.11192C164.891 6.19736 164.816 6.3348 164.816 6.48711V9.02054C164.816 9.20627 164.928 9.36972 165.099 9.4403L178.669 14.8861L165.102 20.2984C164.932 20.369 164.82 20.5324 164.82 20.7182V23.3593C164.82 23.5116 164.898 23.6491 165.021 23.7345C165.095 23.7828 165.184 23.8088 165.27 23.8088C165.329 23.8088 165.388 23.7976 165.444 23.7754L180.897 17.3043C181.845 16.9069 182.454 15.9893 182.454 14.9641C182.454 13.9425 181.845 13.0287 180.909 12.6312L180.912 12.6238Z" fill="#0A1744"/>
            <path d="M199.651 21.2138C199.651 21.0095 199.484 20.8386 199.276 20.8386H189.885V16.3475H197.987C198.191 16.3438 198.362 16.1766 198.362 15.9686V13.8029C198.362 13.5986 198.191 13.4277 197.987 13.4277H189.885V9.03695H198.979C199.183 9.03323 199.354 8.86236 199.354 8.65805V6.49237C199.354 6.28806 199.183 6.11719 198.979 6.11719L187.051 6.12462C186.847 6.12462 186.676 6.29178 186.676 6.4998L186.687 23.3869C186.687 23.4872 186.724 23.58 186.798 23.6506C186.869 23.7212 186.962 23.7583 187.062 23.7583L199.287 23.7509C199.492 23.7509 199.662 23.5837 199.662 23.3757V21.2101L199.651 21.2138Z" fill="#0A1744"/>
            </svg>
            """
            st.markdown(logo_svg, unsafe_allow_html=True)
    
    with col_title:
        # Use Streamlit functions for title
        st.title("PetSmart SKU Recommender")
        st.caption("Search for similar products using natural language queries")
    
    # Initialize connections
    if st.session_state.pc is None or st.session_state.index is None:
        with st.spinner("Connecting to Pinecone..."):
            st.session_state.pc, st.session_state.index = initialize_pinecone()
    
    if st.session_state.openai_client is None:
        with st.spinner("Connecting to OpenAI..."):
            st.session_state.openai_client = initialize_openai()
    
    # Check if connections are successful
    if not st.session_state.index:
        st.error("Could not connect to Pinecone. Please check your PINECONE_API_KEY in .env file.")
        st.stop()
    
    if not st.session_state.openai_client:
        st.error("Could not connect to OpenAI. Please check your OPENAI_API_KEY in .env file.")
        st.stop()
    
    # Sidebar for configuration
    with st.sidebar:
        st.markdown(
            """
            <div style='background-color: #2ECC71; padding: 1rem; border-radius: 5px; margin-bottom: 1rem;'>
                <h3 style='color: #FFFFFF; margin: 0;'>Settings</h3>
            </div>
            """,
            unsafe_allow_html=True
        )
        
        # Get index stats
        try:
            stats = st.session_state.index.describe_index_stats()
            st.markdown(
                f"""
                <div style='background-color: #F8F8F9; padding: 1rem; border-radius: 5px; border-left: 4px solid #2ECC71; margin-bottom: 1rem;'>
                    <p style='color: #576775; margin: 0; font-size: 0.9rem;'>Total Products</p>
                    <h2 style='color: #0A1744; margin: 0.5rem 0 0 0;'>{stats.get('total_vector_count', 0):,}</h2>
                </div>
                """,
                unsafe_allow_html=True
            )
        except:
            pass
        
        st.markdown("<br>", unsafe_allow_html=True)
        top_k = st.slider("Number of Results", min_value=5, max_value=50, value=15, step=5)
        
        embedding_model = st.selectbox(
            "Embedding Model",
            options=["text-embedding-3-small", "text-embedding-3-large"],
            index=0
        )
    
    # Main search interface
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Search input with custom styling
    st.markdown(
        """
        <div style='background-color: #FFFFFF; padding: 1.5rem; border-radius: 10px; border: 2px solid #0A1744; margin-bottom: 1rem;'>
            <h3 style='color: #0A1744; margin-top: 0;'>Search Query</h3>
        </div>
        """,
        unsafe_allow_html=True
    )
    
    query = st.text_input(
        "",
        placeholder="e.g., 'dog food for large breeds', 'cat litter low dust', 'reptile habitat'",
        help="Enter a natural language description of the product you're looking for",
        label_visibility="collapsed"
    )
    
    # Search button - make buttons longer
    col1, col2, col3 = st.columns([2, 2, 8])
    with col1:
        search_button = st.button("Search", type="primary", use_container_width=True)
    with col2:
        clear_button = st.button("Clear", use_container_width=True)
    
    if clear_button:
        st.rerun()
    
    # Perform search
    if search_button and query:
        with st.spinner("Searching for similar products..."):
            # Get embedding for query
            query_embedding = get_embedding(query, model=embedding_model)
            
            if query_embedding:
                # Search Pinecone
                results = search_pinecone(query_embedding, top_k=top_k)
                
                if results and results.matches:
                    st.markdown("<br>", unsafe_allow_html=True)
                    st.markdown(
                        f"""
                        <div style='background-color: #2ECC71; padding: 1rem; border-radius: 10px; margin-bottom: 1rem;'>
                            <h2 style='color: #FFFFFF; margin: 0;'>Top {len(results.matches)} Results</h2>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
                    
                    # Display results
                    for i, match in enumerate(results.matches, 1):
                        # Get metadata
                        metadata = match.metadata or {}
                        url = metadata.get('url', 'N/A')
                        sku = metadata.get('sku', 'N/A')
                        score = match.score
                        
                        # Result card with custom styling
                        st.markdown(
                            f"""
                            <div style='background-color: #FFFFFF; padding: 1.5rem; border-radius: 8px; border-left: 5px solid #2ECC71; margin-bottom: 1rem; box-shadow: 0 2px 4px rgba(0,0,0,0.1);'>
                                <div style='display: flex; justify-content: space-between; align-items: start;'>
                                    <div style='flex: 1;'>
                                        <div style='background-color: #1C3893; color: #FFFFFF; padding: 0.5rem 1rem; border-radius: 5px; display: inline-block; margin-bottom: 0.5rem;'>
                                            <strong>Rank #{i}</strong>
                                        </div>
                                        <p style='color: #576775; margin: 0.5rem 0;'><strong style='color: #0A1744;'>SKU:</strong> {sku}</p>
                                        <p style='color: #576775; margin: 0.5rem 0;'><strong style='color: #0A1744;'>URL:</strong> <a href='{url}' target='_blank' style='color: #1C3893;'>{url}</a></p>
                                    </div>
                                    <div style='text-align: right;'>
                                        <div style='background-color: #F8F8F9; padding: 0.75rem 1rem; border-radius: 5px; border: 2px solid #2ECC71;'>
                                            <p style='color: #576775; margin: 0; font-size: 0.85rem;'>Similarity</p>
                                            <p style='color: #0A1744; margin: 0.25rem 0 0 0; font-size: 1.2rem; font-weight: bold;'>{score:.4f}</p>
                                        </div>
                                    </div>
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True
                        )
                    
                    # Show summary
                    st.markdown("<br>", unsafe_allow_html=True)
                    with st.expander("Search Summary"):
                        st.markdown(
                            f"""
                            <div style='background-color: #F8F8F9; padding: 1rem; border-radius: 5px;'>
                                <p style='color: #576775; margin: 0.5rem 0;'><strong style='color: #0A1744;'>Query:</strong> {query}</p>
                                <p style='color: #576775; margin: 0.5rem 0;'><strong style='color: #0A1744;'>Results Found:</strong> {len(results.matches)}</p>
                                <p style='color: #576775; margin: 0.5rem 0;'><strong style='color: #0A1744;'>Embedding Model:</strong> {embedding_model}</p>
                                <p style='color: #576775; margin: 0.5rem 0;'><strong style='color: #0A1744;'>Top Similarity Score:</strong> {results.matches[0].score:.4f}</p>
                            </div>
                            """,
                            unsafe_allow_html=True
                        )
                else:
                    st.warning("No results found. Try a different search query.")
            else:
                st.error("Failed to generate embedding for the query.")
    
    elif search_button and not query:
        st.warning("Please enter a search query.")
    
    # Footer
    st.markdown("<br><br>", unsafe_allow_html=True)
    st.markdown(
        """
        <div style='text-align: center; color: #576775; padding: 1rem; background-color: #F8F8F9; border-radius: 5px;'>
            <p style='margin: 0;'>Powered by OpenAI Embeddings & Pinecone Vector Database</p>
        </div>
        """,
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()

