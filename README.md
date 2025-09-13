# AI Knowledge Graph Builder 🧠

An intelligent system that automatically extracts entities and relationships from any text or document to create interactive, explorable knowledge graphs. Perfect for understanding complex topics, analyzing research papers, or building company knowledge bases.

## 🚀 Features

- **Entity Recognition**: Automatically identifies people, organizations, concepts, and more
- **Relationship Mapping**: Discovers and visualizes connections between entities
- **Multi-Format Support**: Process PDFs, text files, web pages, and more
- **Interactive Visualization**: Explore knowledge graphs with zoom, pan, and filtering
- **Question Answering**: Query your knowledge graph using natural language
- **Export Options**: Save as JSON, GraphML, or interactive HTML

## 📸 Demo

![Knowledge Graph Demo](assets/demo.gif)

## 🛠️ Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/ai-knowledge-graph-builder.git
cd ai-knowledge-graph-builder

# Install dependencies
pip install -r requirements.txt

# Download spaCy language model
python -m spacy download en_core_web_lg
```

## 🎯 Quick Start

```python
from src.knowledge_graph import KnowledgeGraphBuilder

# Initialize the builder
kg_builder = KnowledgeGraphBuilder()

# Process a document
kg_builder.process_document("path/to/document.pdf")

# Visualize the graph
kg_builder.visualize("output/my_knowledge_graph.html")

# Query the graph
answer = kg_builder.query("What are the main concepts discussed?")
print(answer)
```

## 💻 Command Line Usage

```bash
# Process a single document
python main.py --input "document.pdf" --output "knowledge_graph.html"

# Process multiple documents
python main.py --input "docs/*.pdf" --output "combined_graph.html"

# Extract from a website
python main.py --url "https://example.com" --output "website_graph.html"

# Query existing graph
python main.py --query "What is the relationship between AI and ML?" --graph "graph.json"
```

## 📊 Example Use Cases

### Research Paper Analysis
```python
# Analyze research papers to understand connections
kg_builder.process_documents("papers/*.pdf")
kg_builder.visualize("research_landscape.html")
```

### Company Knowledge Base
```python
# Build organizational knowledge graph
kg_builder.process_directory("company_docs/")
insights = kg_builder.get_insights()
```

### Learning Complex Topics
```python
# Create study guide from textbook
kg_builder.process_document("textbook.pdf")
kg_builder.export_study_guide("chapter_summary.md")
```

## 🏗️ Architecture

```
ai-knowledge-graph-builder/
├── src/
│   ├── __init__.py
│   ├── knowledge_graph.py      # Main KG builder class
│   ├── entity_extractor.py     # NER and entity extraction
│   ├── relationship_mapper.py  # Relationship detection
│   ├── graph_visualizer.py     # Interactive visualization
│   ├── query_engine.py         # Natural language queries
│   └── utils/
│       ├── document_processor.py
│       ├── text_cleaner.py
│       └── graph_algorithms.py
├── config/
│   └── config.yaml            # Configuration settings
├── models/                    # Pre-trained models
├── web/                      # Web interface
│   ├── app.py
│   ├── templates/
│   └── static/
├── examples/                 # Example notebooks
├── tests/                   # Unit tests
├── requirements.txt
└── README.md
```

## 🔧 Configuration

Edit `config/config.yaml` to customize:

```yaml
entity_extraction:
  model: "en_core_web_lg"
  confidence_threshold: 0.7
  
relationship_detection:
  max_distance: 50  # tokens
  methods: ["dependency", "cooccurrence", "semantic"]
  
visualization:
  layout: "force"
  node_size_by: "centrality"
  edge_weight_by: "frequency"
```

## 🎨 Visualization Options

- **Force-Directed Layout**: Best for general exploration
- **Hierarchical Layout**: Great for organizational structures
- **Circular Layout**: Ideal for comparing entity relationships
- **3D Visualization**: For complex, large-scale graphs

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- Built with spaCy, NetworkX, and Pyvis
- Inspired by research in knowledge extraction and graph neural networks

---

**Built with ❤️ as part of the weekly AI project challenge**

Follow me on Twitter [@ChintanParekhAI](https://twitter.com/ChintanParekhAI) for more AI projects!
