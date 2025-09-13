"""Natural language query engine for knowledge graphs."""

import networkx as nx
from typing import List, Dict, Any, Tuple, Optional
import logging
from sentence_transformers import SentenceTransformer
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import spacy

logger = logging.getLogger(__name__)


class QueryEngine:
    """Query knowledge graphs using natural language."""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """Initialize the query engine.
        
        Args:
            model_name: Name of the sentence transformer model
        """
        self.sentence_model = SentenceTransformer(model_name)
        
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except:
            import subprocess
            subprocess.run(["python", "-m", "spacy", "download", "en_core_web_sm"])
            self.nlp = spacy.load("en_core_web_sm")
        
        # Query patterns
        self.query_patterns = {
            'what': self._handle_what_query,
            'who': self._handle_who_query,
            'where': self._handle_where_query,
            'when': self._handle_when_query,
            'how': self._handle_how_query,
            'relationship': self._handle_relationship_query,
            'connected': self._handle_connection_query
        }
    
    def query(self, graph: nx.Graph, question: str) -> str:
        """Answer a question about the knowledge graph.
        
        Args:
            graph: NetworkX graph
            question: Natural language question
            
        Returns:
            Answer string
        """
        if len(graph.nodes()) == 0:
            return "The knowledge graph is empty. Please process some documents first."
        
        # Parse the question
        doc = self.nlp(question.lower())
        
        # Identify query type
        query_type = self._identify_query_type(question.lower())
        
        # Handle the query
        if query_type in self.query_patterns:
            return self.query_patterns[query_type](graph, question, doc)
        else:
            # Default: semantic search
            return self._semantic_search(graph, question)
    
    def _identify_query_type(self, question: str) -> str:
        """Identify the type of query.
        
        Args:
            question: Question text
            
        Returns:
            Query type string
        """
        question_lower = question.lower()
        
        if question_lower.startswith('what'):
            return 'what'
        elif question_lower.startswith('who'):
            return 'who'
        elif question_lower.startswith('where'):
            return 'where'
        elif question_lower.startswith('when'):
            return 'when'
        elif question_lower.startswith('how'):
            return 'how'
        elif 'relationship' in question_lower or 'related' in question_lower:
            return 'relationship'
        elif 'connected' in question_lower or 'connection' in question_lower:
            return 'connected'
        else:
            return 'general'
    
    def _handle_what_query(self, graph: nx.Graph, question: str, doc) -> str:
        """Handle 'what' queries.
        
        Args:
            graph: NetworkX graph
            question: Question text
            doc: spaCy document
            
        Returns:
            Answer string
        """
        # Extract entities from question
        entities = [ent.text for ent in doc.ents]
        
        if not entities:
            # Look for noun phrases
            entities = [chunk.text for chunk in doc.noun_chunks if len(chunk.text) > 2]
        
        if entities:
            # Find information about the entities
            results = []
            for entity in entities:
                node_info = self._find_node_info(graph, entity)
                if node_info:
                    results.append(node_info)
            
            if results:
                return "\n\n".join(results)
        
        return self._semantic_search(graph, question)
    
    def _handle_who_query(self, graph: nx.Graph, question: str, doc) -> str:
        """Handle 'who' queries.
        
        Args:
            graph: NetworkX graph
            question: Question text
            doc: spaCy document
            
        Returns:
            Answer string
        """
        # Find Person entities
        person_nodes = [n for n, d in graph.nodes(data=True) if d.get('label') == 'Person']
        
        if 'most' in question and 'connected' in question:
            # Find most connected person
            centrality = nx.degree_centrality(graph)
            person_centrality = {n: centrality[n] for n in person_nodes if n in centrality}
            
            if person_centrality:
                most_connected = max(person_centrality.items(), key=lambda x: x[1])
                return f"The most connected person is {graph.nodes[most_connected[0]].get('text', most_connected[0])} with {graph.degree(most_connected[0])} connections."
        
        # List all people
        if person_nodes:
            people = [graph.nodes[n].get('text', n) for n in person_nodes[:10]]
            return f"People in the knowledge graph include: {', '.join(people)}"
        
        return "No people were found in the knowledge graph."
    
    def _handle_where_query(self, graph: nx.Graph, question: str, doc) -> str:
        """Handle 'where' queries.
        
        Args:
            graph: NetworkX graph
            question: Question text
            doc: spaCy document
            
        Returns:
            Answer string
        """
        # Find Location entities
        location_nodes = [n for n, d in graph.nodes(data=True) if d.get('label') == 'Location']
        
        # Extract entity from question
        entities = [ent.text for ent in doc.ents]
        
        if entities:
            # Find locations related to the entity
            for entity in entities:
                related_locations = self._find_related_nodes_by_type(graph, entity, 'Location')
                if related_locations:
                    locations = [graph.nodes[n].get('text', n) for n in related_locations]
                    return f"{entity} is associated with these locations: {', '.join(locations)}"
        
        # List all locations
        if location_nodes:
            locations = [graph.nodes[n].get('text', n) for n in location_nodes[:10]]
            return f"Locations in the knowledge graph include: {', '.join(locations)}"
        
        return "No locations were found in the knowledge graph."
    
    def _handle_when_query(self, graph: nx.Graph, question: str, doc) -> str:
        """Handle 'when' queries.
        
        Args:
            graph: NetworkX graph
            question: Question text
            doc: spaCy document
            
        Returns:
            Answer string
        """
        # Find Date/Time entities
        temporal_nodes = [n for n, d in graph.nodes(data=True) 
                         if d.get('label') in ['Date', 'Time']]
        
        # Extract entity from question
        entities = [ent.text for ent in doc.ents]
        
        if entities:
            # Find temporal information related to the entity
            for entity in entities:
                related_times = self._find_related_nodes_by_type(graph, entity, ['Date', 'Time'])
                if related_times:
                    times = [graph.nodes[n].get('text', n) for n in related_times]
                    return f"{entity} is associated with these dates/times: {', '.join(times)}"
        
        # List all temporal information
        if temporal_nodes:
            times = [graph.nodes[n].get('text', n) for n in temporal_nodes[:10]]
            return f"Dates/times in the knowledge graph include: {', '.join(times)}"
        
        return "No temporal information was found in the knowledge graph."
    
    def _handle_how_query(self, graph: nx.Graph, question: str, doc) -> str:
        """Handle 'how' queries.
        
        Args:
            graph: NetworkX graph
            question: Question text
            doc: spaCy document
            
        Returns:
            Answer string
        """
        if 'many' in question:
            # Handle counting queries
            if 'entities' in question or 'nodes' in question:
                return f"The knowledge graph contains {len(graph.nodes())} entities."
            elif 'relationships' in question or 'edges' in question:
                return f"The knowledge graph contains {len(graph.edges())} relationships."
            elif 'people' in question:
                count = len([n for n, d in graph.nodes(data=True) if d.get('label') == 'Person'])
                return f"There are {count} people in the knowledge graph."
            elif 'organizations' in question:
                count = len([n for n, d in graph.nodes(data=True) if d.get('label') == 'Organization'])
                return f"There are {count} organizations in the knowledge graph."
        
        return self._semantic_search(graph, question)
    
    def _handle_relationship_query(self, graph: nx.Graph, question: str, doc) -> str:
        """Handle relationship queries.
        
        Args:
            graph: NetworkX graph
            question: Question text
            doc: spaCy document
            
        Returns:
            Answer string
        """
        # Extract entities from question
        entities = [ent.text for ent in doc.ents]
        if not entities:
            entities = [chunk.text for chunk in doc.noun_chunks if len(chunk.text) > 2]
        
        if len(entities) >= 2:
            # Find relationship between two entities
            entity1, entity2 = entities[0], entities[1]
            relationships = self._find_relationships_between(graph, entity1, entity2)
            
            if relationships:
                rel_descriptions = []
                for rel in relationships:
                    rel_descriptions.append(f"- {rel['source']} {rel['type']} {rel['target']}")
                return f"Relationships between {entity1} and {entity2}:\n" + "\n".join(rel_descriptions)
            else:
                return f"No direct relationships found between {entity1} and {entity2}."
        
        elif len(entities) == 1:
            # Find all relationships for one entity
            entity = entities[0]
            relationships = self._find_entity_relationships(graph, entity)
            
            if relationships:
                rel_descriptions = []
                for rel in relationships[:10]:  # Limit to 10
                    rel_descriptions.append(f"- {rel['description']}")
                return f"Relationships involving {entity}:\n" + "\n".join(rel_descriptions)
        
        return "Please specify which entities you want to know about."
    
    def _handle_connection_query(self, graph: nx.Graph, question: str, doc) -> str:
        """Handle connection queries.
        
        Args:
            graph: NetworkX graph
            question: Question text
            doc: spaCy document
            
        Returns:
            Answer string
        """
        # Extract entities
        entities = [ent.text for ent in doc.ents]
        if not entities:
            entities = [chunk.text for chunk in doc.noun_chunks if len(chunk.text) > 2]
        
        if len(entities) >= 2:
            # Find path between entities
            entity1, entity2 = entities[0], entities[1]
            path = self._find_path_between(graph, entity1, entity2)
            
            if path:
                path_description = " -> ".join([graph.nodes[n].get('text', n) for n in path])
                return f"Connection path from {entity1} to {entity2}:\n{path_description}"
            else:
                return f"No connection path found between {entity1} and {entity2}."
        
        return "Please specify which entities you want to connect."
    
    def _semantic_search(self, graph: nx.Graph, question: str) -> str:
        """Perform semantic search on the graph.
        
        Args:
            graph: NetworkX graph
            question: Question text
            
        Returns:
            Answer string
        """
        # Encode question
        question_embedding = self.sentence_model.encode([question])
        
        # Create embeddings for all node texts
        node_texts = []
        node_ids = []
        for node_id, data in graph.nodes(data=True):
            text = data.get('text', node_id)
            node_texts.append(text)
            node_ids.append(node_id)
        
        if not node_texts:
            return "No entities found in the knowledge graph."
        
        # Encode all node texts
        node_embeddings = self.sentence_model.encode(node_texts)
        
        # Find most similar nodes
        similarities = cosine_similarity(question_embedding, node_embeddings)[0]
        top_indices = np.argsort(similarities)[-5:][::-1]  # Top 5
        
        # Build response
        results = []
        for idx in top_indices:
            if similarities[idx] > 0.3:  # Threshold
                node_id = node_ids[idx]
                node_info = self._get_node_details(graph, node_id)
                results.append(node_info)
        
        if results:
            return "Based on your question, here's what I found:\n\n" + "\n\n".join(results)
        else:
            return "I couldn't find relevant information for your question in the knowledge graph."
    
    def _find_node_info(self, graph: nx.Graph, entity_text: str) -> Optional[str]:
        """Find information about a specific entity.
        
        Args:
            graph: NetworkX graph
            entity_text: Entity text to search for
            
        Returns:
            Information string or None
        """
        # Find matching nodes
        matching_nodes = []
        for node_id, data in graph.nodes(data=True):
            if entity_text.lower() in data.get('text', '').lower():
                matching_nodes.append(node_id)
        
        if not matching_nodes:
            return None
        
        # Get details for the first match
        node_id = matching_nodes[0]
        return self._get_node_details(graph, node_id)
    
    def _get_node_details(self, graph: nx.Graph, node_id: str) -> str:
        """Get detailed information about a node.
        
        Args:
            graph: NetworkX graph
            node_id: Node identifier
            
        Returns:
            Detailed information string
        """
        node_data = graph.nodes[node_id]
        details = [f"**{node_data.get('text', node_id)}** ({node_data.get('label', 'Unknown')})"]
        
        # Add basic info
        details.append(f"- Connections: {graph.degree(node_id)}")
        
        # Add relationships
        relationships = []
        for neighbor in graph.neighbors(node_id):
            edge_data = graph[node_id][neighbor]
            rel_type = edge_data.get('type', 'related to')
            neighbor_text = graph.nodes[neighbor].get('text', neighbor)
            relationships.append(f"  - {rel_type} {neighbor_text}")
        
        if relationships:
            details.append("- Relationships:")
            details.extend(relationships[:5])  # Limit to 5
            if len(relationships) > 5:
                details.append(f"  - ... and {len(relationships) - 5} more")
        
        return "\n".join(details)
    
    def _find_related_nodes_by_type(self, graph: nx.Graph, entity_text: str, 
                                   node_types: Any) -> List[str]:
        """Find nodes of specific types related to an entity.
        
        Args:
            graph: NetworkX graph
            entity_text: Entity to search for
            node_types: Single type or list of types
            
        Returns:
            List of related node IDs
        """
        if isinstance(node_types, str):
            node_types = [node_types]
        
        # Find the entity node
        entity_nodes = [n for n, d in graph.nodes(data=True) 
                       if entity_text.lower() in d.get('text', '').lower()]
        
        if not entity_nodes:
            return []
        
        # Find related nodes of the specified types
        related_nodes = []
        for entity_node in entity_nodes:
            for neighbor in graph.neighbors(entity_node):
                if graph.nodes[neighbor].get('label') in node_types:
                    related_nodes.append(neighbor)
        
        return list(set(related_nodes))
    
    def _find_relationships_between(self, graph: nx.Graph, entity1: str, entity2: str) -> List[Dict]:
        """Find relationships between two entities.
        
        Args:
            graph: NetworkX graph
            entity1: First entity
            entity2: Second entity
            
        Returns:
            List of relationship dictionaries
        """
        # Find nodes for both entities
        nodes1 = [n for n, d in graph.nodes(data=True) 
                 if entity1.lower() in d.get('text', '').lower()]
        nodes2 = [n for n, d in graph.nodes(data=True) 
                 if entity2.lower() in d.get('text', '').lower()]
        
        relationships = []
        for n1 in nodes1:
            for n2 in nodes2:
                if graph.has_edge(n1, n2):
                    edge_data = graph[n1][n2]
                    relationships.append({
                        'source': graph.nodes[n1].get('text', n1),
                        'target': graph.nodes[n2].get('text', n2),
                        'type': edge_data.get('type', 'related to')
                    })
        
        return relationships
    
    def _find_entity_relationships(self, graph: nx.Graph, entity: str) -> List[Dict]:
        """Find all relationships for an entity.
        
        Args:
            graph: NetworkX graph
            entity: Entity text
            
        Returns:
            List of relationship descriptions
        """
        # Find entity nodes
        entity_nodes = [n for n, d in graph.nodes(data=True) 
                       if entity.lower() in d.get('text', '').lower()]
        
        relationships = []
        for node in entity_nodes:
            for neighbor in graph.neighbors(node):
                edge_data = graph[node][neighbor]
                relationships.append({
                    'description': f"{graph.nodes[node].get('text', node)} {edge_data.get('type', 'is related to')} {graph.nodes[neighbor].get('text', neighbor)}"
                })
        
        return relationships
    
    def _find_path_between(self, graph: nx.Graph, entity1: str, entity2: str) -> Optional[List[str]]:
        """Find shortest path between two entities.
        
        Args:
            graph: NetworkX graph
            entity1: First entity
            entity2: Second entity
            
        Returns:
            List of node IDs in the path, or None
        """
        # Find nodes for both entities
        nodes1 = [n for n, d in graph.nodes(data=True) 
                 if entity1.lower() in d.get('text', '').lower()]
        nodes2 = [n for n, d in graph.nodes(data=True) 
                 if entity2.lower() in d.get('text', '').lower()]
        
        if not nodes1 or not nodes2:
            return None
        
        # Find shortest path
        try:
            path = nx.shortest_path(graph, nodes1[0], nodes2[0])
            return path
        except nx.NetworkXNoPath:
            return None
