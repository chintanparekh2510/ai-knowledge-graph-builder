"""Main Knowledge Graph Builder class that orchestrates the entire pipeline."""

import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional, Union
import networkx as nx
from tqdm import tqdm

from .entity_extractor import EntityExtractor
from .relationship_mapper import RelationshipMapper
from .graph_visualizer import GraphVisualizer
from .query_engine import QueryEngine
from .utils.document_processor import DocumentProcessor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class KnowledgeGraphBuilder:
    """Build knowledge graphs from documents using NLP and graph algorithms."""
    
    def __init__(self, config_path: Optional[str] = None):
        """Initialize the Knowledge Graph Builder.
        
        Args:
            config_path: Path to configuration file
        """
        self.entity_extractor = EntityExtractor()
        self.relationship_mapper = RelationshipMapper()
        self.graph_visualizer = GraphVisualizer()
        self.query_engine = QueryEngine()
        self.document_processor = DocumentProcessor()
        
        self.graph = nx.Graph()
        self.documents_processed = []
        
    def process_document(self, file_path: str) -> Dict[str, Any]:
        """Process a single document and extract knowledge.
        
        Args:
            file_path: Path to the document
            
        Returns:
            Dictionary containing extracted entities and relationships
        """
        logger.info(f"Processing document: {file_path}")
        
        # Extract text from document
        text = self.document_processor.extract_text(file_path)
        
        # Extract entities
        entities = self.entity_extractor.extract_entities(text)
        logger.info(f"Extracted {len(entities)} entities")
        
        # Map relationships
        relationships = self.relationship_mapper.find_relationships(text, entities)
        logger.info(f"Found {len(relationships)} relationships")
        
        # Add to graph
        self._add_to_graph(entities, relationships, source=file_path)
        
        # Store document info
        self.documents_processed.append({
            'path': file_path,
            'entities': len(entities),
            'relationships': len(relationships)
        })
        
        return {
            'entities': entities,
            'relationships': relationships,
            'graph_stats': self.get_graph_stats()
        }
    
    def process_documents(self, file_paths: List[str]) -> Dict[str, Any]:
        """Process multiple documents.
        
        Args:
            file_paths: List of document paths
            
        Returns:
            Combined results from all documents
        """
        results = []
        
        for file_path in tqdm(file_paths, desc="Processing documents"):
            try:
                result = self.process_document(file_path)
                results.append(result)
            except Exception as e:
                logger.error(f"Error processing {file_path}: {str(e)}")
                
        return {
            'documents_processed': len(results),
            'total_entities': len(self.graph.nodes()),
            'total_relationships': len(self.graph.edges()),
            'results': results
        }
    
    def process_text(self, text: str, source: str = "direct_input") -> Dict[str, Any]:
        """Process raw text directly.
        
        Args:
            text: Text to process
            source: Source identifier
            
        Returns:
            Extracted knowledge
        """
        # Extract entities
        entities = self.entity_extractor.extract_entities(text)
        
        # Map relationships
        relationships = self.relationship_mapper.find_relationships(text, entities)
        
        # Add to graph
        self._add_to_graph(entities, relationships, source=source)
        
        return {
            'entities': entities,
            'relationships': relationships,
            'graph_stats': self.get_graph_stats()
        }
    
    def _add_to_graph(self, entities: List[Dict], relationships: List[Dict], source: str):
        """Add entities and relationships to the graph.
        
        Args:
            entities: List of entity dictionaries
            relationships: List of relationship dictionaries
            source: Source document/text
        """
        # Add entities as nodes
        for entity in entities:
            node_id = f"{entity['text']}_{entity['label']}"
            self.graph.add_node(
                node_id,
                text=entity['text'],
                label=entity['label'],
                confidence=entity.get('confidence', 1.0),
                sources=[source] if source not in self.graph.nodes.get(node_id, {}).get('sources', []) else self.graph.nodes[node_id]['sources'] + [source]
            )
        
        # Add relationships as edges
        for rel in relationships:
            source_id = f"{rel['source']}_{rel['source_type']}"
            target_id = f"{rel['target']}_{rel['target_type']}"
            
            if self.graph.has_edge(source_id, target_id):
                # Update existing edge
                self.graph[source_id][target_id]['weight'] += 1
                self.graph[source_id][target_id]['types'].append(rel['type'])
            else:
                # Create new edge
                self.graph.add_edge(
                    source_id,
                    target_id,
                    type=rel['type'],
                    types=[rel['type']],
                    weight=1,
                    confidence=rel.get('confidence', 1.0)
                )
    
    def visualize(self, output_path: str = "knowledge_graph.html", **kwargs):
        """Create an interactive visualization of the knowledge graph.
        
        Args:
            output_path: Path to save the visualization
            **kwargs: Additional visualization parameters
        """
        self.graph_visualizer.visualize(self.graph, output_path, **kwargs)
        logger.info(f"Visualization saved to {output_path}")
    
    def query(self, question: str) -> str:
        """Query the knowledge graph using natural language.
        
        Args:
            question: Natural language question
            
        Returns:
            Answer based on the knowledge graph
        """
        return self.query_engine.query(self.graph, question)
    
    def get_insights(self) -> Dict[str, Any]:
        """Get insights about the knowledge graph.
        
        Returns:
            Dictionary containing various graph metrics and insights
        """
        if len(self.graph.nodes()) == 0:
            return {"message": "Graph is empty"}
        
        # Basic stats
        insights = {
            'total_nodes': len(self.graph.nodes()),
            'total_edges': len(self.graph.edges()),
            'density': nx.density(self.graph),
            'connected_components': nx.number_connected_components(self.graph)
        }
        
        # Most connected entities
        degree_centrality = nx.degree_centrality(self.graph)
        top_entities = sorted(degree_centrality.items(), key=lambda x: x[1], reverse=True)[:10]
        insights['most_connected_entities'] = [
            {'entity': node, 'centrality': score} 
            for node, score in top_entities
        ]
        
        # Entity type distribution
        entity_types = {}
        for node, data in self.graph.nodes(data=True):
            label = data.get('label', 'Unknown')
            entity_types[label] = entity_types.get(label, 0) + 1
        insights['entity_distribution'] = entity_types
        
        # Relationship type distribution
        rel_types = {}
        for _, _, data in self.graph.edges(data=True):
            rel_type = data.get('type', 'Unknown')
            rel_types[rel_type] = rel_types.get(rel_type, 0) + 1
        insights['relationship_distribution'] = rel_types
        
        return insights
    
    def get_graph_stats(self) -> Dict[str, int]:
        """Get basic graph statistics.
        
        Returns:
            Dictionary with node and edge counts
        """
        return {
            'nodes': len(self.graph.nodes()),
            'edges': len(self.graph.edges())
        }
    
    def export_graph(self, output_path: str, format: str = "json"):
        """Export the knowledge graph in various formats.
        
        Args:
            output_path: Path to save the export
            format: Export format (json, graphml, gexf)
        """
        output_path = Path(output_path)
        
        if format == "json":
            data = nx.node_link_data(self.graph)
            with open(output_path, 'w') as f:
                json.dump(data, f, indent=2)
        elif format == "graphml":
            nx.write_graphml(self.graph, output_path)
        elif format == "gexf":
            nx.write_gexf(self.graph, output_path)
        else:
            raise ValueError(f"Unsupported format: {format}")
            
        logger.info(f"Graph exported to {output_path}")
    
    def load_graph(self, input_path: str, format: str = "json"):
        """Load a previously saved knowledge graph.
        
        Args:
            input_path: Path to the saved graph
            format: Graph format (json, graphml, gexf)
        """
        input_path = Path(input_path)
        
        if format == "json":
            with open(input_path, 'r') as f:
                data = json.load(f)
            self.graph = nx.node_link_graph(data)
        elif format == "graphml":
            self.graph = nx.read_graphml(input_path)
        elif format == "gexf":
            self.graph = nx.read_gexf(input_path)
        else:
            raise ValueError(f"Unsupported format: {format}")
            
        logger.info(f"Graph loaded from {input_path}")
    
    def merge_graphs(self, other_graph: nx.Graph):
        """Merge another graph into the current one.
        
        Args:
            other_graph: NetworkX graph to merge
        """
        self.graph = nx.compose(self.graph, other_graph)
        logger.info(f"Merged graph. New size: {len(self.graph.nodes())} nodes, {len(self.graph.edges())} edges")
