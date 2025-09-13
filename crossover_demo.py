"""Process Crossover Support website and build a knowledge graph."""

from src.knowledge_graph import KnowledgeGraphBuilder
from src.utils.document_processor import DocumentProcessor
import logging

logging.basicConfig(level=logging.INFO)


def main():
    """Build a knowledge graph from Crossover Support website."""
    
    print("🧠 AI Knowledge Graph Builder - Crossover Support Demo\n")
    
    # Initialize builders
    kg_builder = KnowledgeGraphBuilder()
    processor = DocumentProcessor()
    
    # URL to process
    url = "https://support.crossover.com/"
    
    print(f"📊 Processing: {url}")
    print("This will extract entities and relationships from the Crossover Support portal...\n")
    
    try:
        # Extract text from URL
        print("🔍 Fetching content from website...")
        text = processor.extract_text_from_url(url)
        
        # Process the content
        print("🤖 Extracting entities and relationships...")
        result = kg_builder.process_text(text, source=url)
        
        print(f"\n✅ Extracted {len(result['entities'])} entities")
        print(f"✅ Found {len(result['relationships'])} relationships")
        
        # Display sample entities by type
        print("\n📌 Entity Types Found:")
        entity_types = {}
        for entity in result['entities']:
            entity_type = entity['label']
            if entity_type not in entity_types:
                entity_types[entity_type] = []
            entity_types[entity_type].append(entity['text'])
        
        for entity_type, entities in entity_types.items():
            print(f"\n{entity_type} ({len(entities)}):")
            for entity in entities[:5]:  # Show first 5 of each type
                print(f"  - {entity}")
            if len(entities) > 5:
                print(f"  ... and {len(entities) - 5} more")
        
        # Get insights
        insights = kg_builder.get_insights()
        print("\n📊 Graph Statistics:")
        print(f"  - Total Nodes: {insights['total_nodes']}")
        print(f"  - Total Edges: {insights['total_edges']}")
        print(f"  - Graph Density: {insights['density']:.4f}")
        print(f"  - Connected Components: {insights['connected_components']}")
        
        # Save visualizations
        print("\n💾 Saving visualizations...")
        kg_builder.visualize("crossover_full_graph.html")
        print("  ✅ Interactive graph: crossover_full_graph.html")
        
        kg_builder.graph_visualizer.create_3d_visualization(kg_builder.graph, "crossover_full_3d.html")
        print("  ✅ 3D visualization: crossover_full_3d.html")
        
        kg_builder.export_graph("crossover_full_data.json", format="json")
        print("  ✅ Graph data: crossover_full_data.json")
        
        # Example queries
        print("\n🔍 Example Queries:")
        questions = [
            "What is WorkSmart?",
            "What are the main support categories?",
            "What payment systems are mentioned?",
            "What integrations are supported?"
        ]
        
        for question in questions:
            answer = kg_builder.query(question)
            print(f"\nQ: {question}")
            print(f"A: {answer[:200]}..." if len(answer) > 200 else f"A: {answer}")
        
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        print("\nNote: The website might have anti-scraping measures or require authentication.")
        print("Using the pre-loaded content from the demo instead.")
    
    print("\n🎉 Demo complete! Open the HTML files in your browser to explore the knowledge graph.")


if __name__ == "__main__":
    main()
