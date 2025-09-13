# Quick Start Guide - AI Knowledge Graph Builder 🚀

Get up and running with the AI Knowledge Graph Builder in under 5 minutes!

## 📋 Prerequisites

- Python 3.8 or higher
- pip (Python package manager)

## 🛠️ Installation

1. **Clone the repository:**
```bash
git clone https://github.com/yourusername/ai-knowledge-graph-builder.git
cd ai-knowledge-graph-builder
```

2. **Install dependencies:**
```bash
pip install -r requirements.txt
```

3. **Download spaCy language model:**
```bash
python -m spacy download en_core_web_lg
```

## 🎯 Quick Demo

Run the built-in demo to see the Knowledge Graph Builder in action:

```bash
python main.py demo
```

This will:
- Process sample text about tech companies
- Extract entities and relationships
- Generate interactive visualizations
- Save output files: `demo_knowledge_graph.html` and `demo_knowledge_graph_3d.html`

## 📝 Basic Usage

### 1. Process a Single Document

```bash
python main.py build --input "document.pdf" --output "my_graph.html"
```

### 2. Process Multiple Documents

```bash
python main.py build --input "documents/" --output "combined_graph.html"
```

### 3. Process a Website

```bash
python main.py scrape --url "https://example.com" --output "web_graph.html"
```

### 4. Quick Text Processing

```bash
python main.py quick --text "Apple Inc. was founded by Steve Jobs in Cupertino." --output "quick.html"
```

## 🔍 Querying Your Knowledge Graph

After building a graph, you can query it using natural language:

```bash
# First, save your graph in JSON format
python main.py build --input "docs/" --output "graph.json" --format json

# Then query it
python main.py query --graph "graph.json" --question "Who founded Apple?"
```

## 📊 Analyzing Your Graph

Get insights about your knowledge graph:

```bash
python main.py analyze --graph "graph.json"
```

## 🐍 Python API Usage

```python
from src.knowledge_graph import KnowledgeGraphBuilder

# Initialize
kg_builder = KnowledgeGraphBuilder()

# Process text
text = "Microsoft was founded by Bill Gates and Paul Allen in 1975."
result = kg_builder.process_text(text)

# Process documents
kg_builder.process_document("research_paper.pdf")

# Visualize
kg_builder.visualize("output.html")

# Query
answer = kg_builder.query("When was Microsoft founded?")
print(answer)
```

## 🎨 Visualization Options

### Interactive HTML Graph
```bash
python main.py build --input "docs/" --output "graph.html" --format html
```

### 3D Visualization
```bash
python main.py build --input "docs/" --output "graph_3d.html" --format 3d
```

### Export for External Tools
```bash
# For Gephi
python main.py build --input "docs/" --output "graph.graphml" --format graphml

# For further processing
python main.py build --input "docs/" --output "graph.json" --format json
```

## 💡 Tips

1. **Start Small**: Begin with a single document to understand the output
2. **Use Filters**: For large graphs, filter by entity types in the visualization
3. **Adjust Physics**: Toggle physics in the visualization for better layouts
4. **Save JSON**: Always save a JSON version for querying and further analysis

## 🐛 Troubleshooting

### "Model not found" Error
```bash
python -m spacy download en_core_web_lg
```

### Memory Issues with Large Documents
- Process documents in batches
- Use `--max-files` option to limit processing

### Visualization Not Loading
- Check if JavaScript is enabled in your browser
- Try opening the HTML file in Chrome or Firefox

## 📚 Next Steps

- Read the full [README](README.md) for advanced features
- Check out the [examples](examples/) directory
- Explore the [API documentation](docs/api.md)
- Join our [discussions](https://github.com/yourusername/ai-knowledge-graph-builder/discussions)

Happy Knowledge Graphing! 🎉
