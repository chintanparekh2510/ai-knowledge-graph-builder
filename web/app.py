"""Streamlit web interface for AI Knowledge Graph Builder."""

import streamlit as st
import tempfile
from pathlib import Path
import json
import pandas as pd
from PIL import Image
import base64

# Add parent directory to path
import sys
sys.path.append(str(Path(__file__).parent.parent))

from src.knowledge_graph import KnowledgeGraphBuilder


# Page configuration
st.set_page_config(
    page_title="AI Knowledge Graph Builder",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main {
        padding: 0rem 1rem;
    }
    .stTabs [data-baseweb="tab-list"] button [data-testid="stMarkdownContainer"] p {
        font-size: 18px;
    }
    .knowledge-card {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'kg_builder' not in st.session_state:
    st.session_state.kg_builder = KnowledgeGraphBuilder()
if 'graph_built' not in st.session_state:
    st.session_state.graph_built = False


def main():
    """Main application function."""
    
    # Header
    st.title("🧠 AI Knowledge Graph Builder")
    st.markdown("Transform your documents into interactive knowledge graphs using AI")
    
    # Sidebar
    with st.sidebar:
        st.header("Navigation")
        page = st.radio(
            "Select Page",
            ["Build Graph", "Visualize", "Query", "Insights", "About"]
        )
    
    # Page routing
    if page == "Build Graph":
        build_graph_page()
    elif page == "Visualize":
        visualize_page()
    elif page == "Query":
        query_page()
    elif page == "Insights":
        insights_page()
    elif page == "About":
        about_page()


def build_graph_page():
    """Build knowledge graph page."""
    st.header("📊 Build Knowledge Graph")
    
    # Input method selection
    input_method = st.radio(
        "Choose input method:",
        ["Upload Files", "Enter Text", "URL", "Use Sample Data"]
    )
    
    if input_method == "Upload Files":
        uploaded_files = st.file_uploader(
            "Choose files",
            type=['txt', 'pdf', 'docx', 'md'],
            accept_multiple_files=True
        )
        
        if uploaded_files:
            if st.button("Process Files", type="primary"):
                with st.spinner("Processing documents..."):
                    # Save uploaded files temporarily
                    temp_paths = []
                    for uploaded_file in uploaded_files:
                        with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_file.name).suffix) as tmp_file:
                            tmp_file.write(uploaded_file.getbuffer())
                            temp_paths.append(tmp_file.name)
                    
                    # Process documents
                    results = st.session_state.kg_builder.process_documents(temp_paths)
                    st.session_state.graph_built = True
                    
                    # Display results
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Documents Processed", results['documents_processed'])
                    with col2:
                        st.metric("Total Entities", results['total_entities'])
                    with col3:
                        st.metric("Total Relationships", results['total_relationships'])
                    
                    st.success("Knowledge graph built successfully!")
    
    elif input_method == "Enter Text":
        text_input = st.text_area(
            "Enter your text:",
            height=300,
            placeholder="Paste or type your text here..."
        )
        
        if text_input and st.button("Process Text", type="primary"):
            with st.spinner("Processing text..."):
                result = st.session_state.kg_builder.process_text(text_input)
                st.session_state.graph_built = True
                
                # Display results
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Entities Extracted", len(result['entities']))
                with col2:
                    st.metric("Relationships Found", len(result['relationships']))
                
                st.success("Knowledge graph built successfully!")
    
    elif input_method == "URL":
        url_input = st.text_input("Enter URL:", placeholder="https://example.com")
        
        if url_input and st.button("Process URL", type="primary"):
            with st.spinner("Fetching and processing URL..."):
                try:
                    from src.utils.document_processor import DocumentProcessor
                    processor = DocumentProcessor()
                    text = processor.extract_text_from_url(url_input)
                    result = st.session_state.kg_builder.process_text(text, source=url_input)
                    st.session_state.graph_built = True
                    
                    st.success("Knowledge graph built successfully!")
                except Exception as e:
                    st.error(f"Error processing URL: {str(e)}")
    
    elif input_method == "Use Sample Data":
        st.info("Using pre-loaded sample data about technology companies")
        
        sample_text = """
        Apple Inc. is an American multinational technology company headquartered in Cupertino, California. 
        Tim Cook has been serving as the CEO of Apple since 2011. The company was founded by Steve Jobs, 
        Steve Wozniak, and Ronald Wayne in April 1976. Apple's flagship products include the iPhone, 
        iPad, Mac computers, Apple Watch, and Apple TV.
        
        Microsoft Corporation, founded by Bill Gates and Paul Allen in 1975, is another major technology 
        company based in Redmond, Washington. Satya Nadella became Microsoft's CEO in 2014. Microsoft 
        is known for its Windows operating system, Office productivity suite, and Azure cloud platform.
        
        Both Apple and Microsoft are among the world's most valuable companies and are key players in 
        the technology industry. They compete in various markets including operating systems, productivity 
        software, and cloud services.
        """
        
        if st.button("Use Sample Data", type="primary"):
            with st.spinner("Processing sample data..."):
                result = st.session_state.kg_builder.process_text(sample_text, source="sample_data")
                st.session_state.graph_built = True
                st.success("Sample knowledge graph built successfully!")


def visualize_page():
    """Visualization page."""
    st.header("🎨 Visualize Knowledge Graph")
    
    if not st.session_state.graph_built:
        st.warning("Please build a knowledge graph first!")
        return
    
    # Visualization options
    col1, col2, col3 = st.columns(3)
    
    with col1:
        layout = st.selectbox(
            "Layout",
            ["force", "hierarchical", "circular"]
        )
    
    with col2:
        node_filter = st.multiselect(
            "Filter by entity type",
            ["Person", "Organization", "Location", "Date", "Concept"],
            default=[]
        )
    
    with col3:
        physics = st.checkbox("Enable Physics", value=True)
    
    # Generate visualization
    if st.button("Generate Visualization", type="primary"):
        with st.spinner("Creating visualization..."):
            # Create temporary file for visualization
            with tempfile.NamedTemporaryFile(delete=False, suffix='.html') as tmp_file:
                st.session_state.kg_builder.visualize(
                    tmp_file.name,
                    layout=layout,
                    physics=physics,
                    filter_nodes=node_filter if node_filter else None
                )
                
                # Read and display HTML
                with open(tmp_file.name, 'r') as f:
                    html_content = f.read()
                
                # Display in iframe
                st.components.v1.html(html_content, height=600, scrolling=True)
    
    # Export options
    st.subheader("Export Options")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("Export as JSON"):
            with tempfile.NamedTemporaryFile(delete=False, suffix='.json') as tmp_file:
                st.session_state.kg_builder.export_graph(tmp_file.name, format='json')
                with open(tmp_file.name, 'r') as f:
                    st.download_button(
                        "Download JSON",
                        f.read(),
                        file_name="knowledge_graph.json",
                        mime="application/json"
                    )
    
    with col2:
        if st.button("Export as GraphML"):
            with tempfile.NamedTemporaryFile(delete=False, suffix='.graphml') as tmp_file:
                st.session_state.kg_builder.export_graph(tmp_file.name, format='graphml')
                with open(tmp_file.name, 'r') as f:
                    st.download_button(
                        "Download GraphML",
                        f.read(),
                        file_name="knowledge_graph.graphml",
                        mime="application/xml"
                    )


def query_page():
    """Query page."""
    st.header("🔍 Query Knowledge Graph")
    
    if not st.session_state.graph_built:
        st.warning("Please build a knowledge graph first!")
        return
    
    # Query input
    question = st.text_input(
        "Ask a question about your knowledge graph:",
        placeholder="e.g., Who is the CEO of Apple?"
    )
    
    # Example questions
    st.subheader("Example Questions")
    example_questions = [
        "What entities are in the graph?",
        "Who are the people mentioned?",
        "What organizations are present?",
        "How many relationships exist?",
        "What is the most connected entity?"
    ]
    
    col1, col2, col3 = st.columns(3)
    for i, example in enumerate(example_questions):
        if i % 3 == 0:
            if col1.button(example, key=f"ex_{i}"):
                question = example
        elif i % 3 == 1:
            if col2.button(example, key=f"ex_{i}"):
                question = example
        else:
            if col3.button(example, key=f"ex_{i}"):
                question = example
    
    # Process query
    if question and st.button("Ask Question", type="primary"):
        with st.spinner("Searching knowledge graph..."):
            answer = st.session_state.kg_builder.query(question)
            
            # Display answer
            st.markdown("### Answer")
            st.markdown(f'<div class="knowledge-card">{answer}</div>', unsafe_allow_html=True)


def insights_page():
    """Insights page."""
    st.header("📈 Knowledge Graph Insights")
    
    if not st.session_state.graph_built:
        st.warning("Please build a knowledge graph first!")
        return
    
    # Get insights
    insights = st.session_state.kg_builder.get_insights()
    
    # Overview metrics
    st.subheader("Overview")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Nodes", insights['total_nodes'])
    with col2:
        st.metric("Total Edges", insights['total_edges'])
    with col3:
        st.metric("Graph Density", f"{insights['density']:.4f}")
    with col4:
        st.metric("Components", insights['connected_components'])
    
    # Entity distribution
    st.subheader("Entity Distribution")
    if insights.get('entity_distribution'):
        df_entities = pd.DataFrame(
            list(insights['entity_distribution'].items()),
            columns=['Entity Type', 'Count']
        )
        st.bar_chart(df_entities.set_index('Entity Type'))
    
    # Most connected entities
    st.subheader("Most Connected Entities")
    if insights.get('most_connected_entities'):
        df_connected = pd.DataFrame(insights['most_connected_entities'])
        df_connected['entity'] = df_connected['entity'].apply(lambda x: x.split('_')[0])
        st.dataframe(df_connected, use_container_width=True)
    
    # Relationship distribution
    st.subheader("Relationship Types")
    if insights.get('relationship_distribution'):
        df_relationships = pd.DataFrame(
            list(insights['relationship_distribution'].items()),
            columns=['Relationship Type', 'Count']
        )
        st.bar_chart(df_relationships.set_index('Relationship Type'))


def about_page():
    """About page."""
    st.header("About AI Knowledge Graph Builder")
    
    st.markdown("""
    ## 🧠 What is a Knowledge Graph?
    
    A knowledge graph is a visual representation of information that shows:
    - **Entities**: People, places, organizations, concepts, etc.
    - **Relationships**: How entities are connected to each other
    - **Properties**: Attributes and characteristics of entities
    
    ## 🚀 Features
    
    - **Multi-format Support**: Process PDFs, Word documents, text files, and web pages
    - **AI-Powered Extraction**: Uses advanced NLP to identify entities and relationships
    - **Interactive Visualization**: Explore your knowledge graph with zoom, pan, and filtering
    - **Natural Language Queries**: Ask questions about your data in plain English
    - **Export Options**: Save your graph in various formats for further analysis
    
    ## 🛠️ How It Works
    
    1. **Document Processing**: Upload files or enter text
    2. **Entity Extraction**: AI identifies important entities using Named Entity Recognition
    3. **Relationship Mapping**: Discovers connections between entities using multiple techniques
    4. **Graph Construction**: Builds a network representation of your knowledge
    5. **Visualization**: Creates interactive visualizations for exploration
    
    ## 📚 Use Cases
    
    - **Research**: Analyze academic papers and discover connections
    - **Business Intelligence**: Map organizational knowledge and relationships
    - **Learning**: Visualize complex topics and their interconnections
    - **Content Analysis**: Understand themes and patterns in large text collections
    
    ## 🤝 Built By
    
    Created as part of the weekly AI project challenge by [@ChintanParekhAI](https://twitter.com/ChintanParekhAI)
    
    **Week 5 Project**: AI Knowledge Graph Builder
    
    [GitHub Repository](https://github.com/yourusername/ai-knowledge-graph-builder) | 
    [Report Issues](https://github.com/yourusername/ai-knowledge-graph-builder/issues)
    """)


if __name__ == "__main__":
    main()
