"""Example usage of the AI Knowledge Graph Builder."""

from src.knowledge_graph import KnowledgeGraphBuilder
import json


def main():
    """Demonstrate the Knowledge Graph Builder capabilities."""
    
    print("🧠 AI Knowledge Graph Builder - Example Usage\n")
    
    # Initialize the builder
    kg_builder = KnowledgeGraphBuilder()
    
    # Sample text about a fictional company
    sample_text = """
    TechCorp International is a leading technology company founded in 2010 by Sarah Johnson and 
    Michael Chen in San Francisco, California. The company specializes in artificial intelligence 
    and machine learning solutions for healthcare and finance industries.
    
    In 2015, TechCorp acquired DataMinds Inc., a data analytics startup based in New York. 
    This acquisition strengthened TechCorp's position in the big data market. The CEO of DataMinds, 
    Robert Williams, joined TechCorp's executive team as Chief Data Officer.
    
    TechCorp's flagship product, AIHealth Pro, was launched in 2018 and has been adopted by over 
    500 hospitals across the United States. The product uses deep learning algorithms to assist 
    doctors in diagnosing diseases and predicting patient outcomes.
    
    In 2020, TechCorp partnered with Global Finance Solutions to develop AIFinance, an intelligent 
    system for fraud detection and risk assessment. This partnership was announced at the annual 
    Tech Innovation Summit in Las Vegas.
    
    The company went public in 2021 with an initial valuation of $5 billion. Sarah Johnson remains 
    the CEO, while Michael Chen serves as the Chief Technology Officer. TechCorp currently employs 
    over 2,000 people across offices in San Francisco, New York, London, and Singapore.
    """
    
    # Process the text
    print("1️⃣ Processing sample text...")
    result = kg_builder.process_text(sample_text, source="example_text")
    
    print(f"\n✅ Extracted {len(result['entities'])} entities")
    print(f"✅ Found {len(result['relationships'])} relationships")
    
    # Display some entities
    print("\n2️⃣ Sample Entities:")
    print("-" * 50)
    for entity in result['entities'][:10]:
        print(f"- {entity['text']} ({entity['label']})")
    
    # Display some relationships
    print("\n3️⃣ Sample Relationships:")
    print("-" * 50)
    for rel in result['relationships'][:10]:
        print(f"- {rel['source']} --[{rel['type']}]--> {rel['target']}")
    
    # Get insights
    print("\n4️⃣ Knowledge Graph Insights:")
    print("-" * 50)
    insights = kg_builder.get_insights()
    print(f"Total Nodes: {insights['total_nodes']}")
    print(f"Total Edges: {insights['total_edges']}")
    print(f"Graph Density: {insights['density']:.4f}")
    
    print("\nEntity Distribution:")
    for entity_type, count in insights['entity_distribution'].items():
        print(f"  - {entity_type}: {count}")
    
    # Query the graph
    print("\n5️⃣ Querying the Knowledge Graph:")
    print("-" * 50)
    
    questions = [
        "Who founded TechCorp?",
        "What companies did TechCorp acquire?",
        "What are TechCorp's products?",
        "Where is TechCorp located?"
    ]
    
    for question in questions:
        answer = kg_builder.query(question)
        print(f"\nQ: {question}")
        print(f"A: {answer}")
    
    # Save visualizations
    print("\n6️⃣ Generating Visualizations...")
    print("-" * 50)
    
    # Interactive HTML visualization
    kg_builder.visualize("example_graph.html")
    print("✅ Saved interactive visualization to: example_graph.html")
    
    # 3D visualization
    kg_builder.graph_visualizer.create_3d_visualization(kg_builder.graph, "example_graph_3d.html")
    print("✅ Saved 3D visualization to: example_graph_3d.html")
    
    # Export graph data
    kg_builder.export_graph("example_graph.json", format="json")
    print("✅ Saved graph data to: example_graph.json")
    
    print("\n🎉 Example complete! Check the generated files to explore the knowledge graph.")


if __name__ == "__main__":
    main()
