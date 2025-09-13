"""Map relationships between entities using various NLP techniques."""

import spacy
from typing import List, Dict, Tuple, Set
import logging
from itertools import combinations
import networkx as nx

logger = logging.getLogger(__name__)


class RelationshipMapper:
    """Extract and map relationships between entities."""
    
    def __init__(self, model_name: str = "en_core_web_lg"):
        """Initialize the relationship mapper.
        
        Args:
            model_name: Name of the spaCy model to use
        """
        try:
            self.nlp = spacy.load(model_name)
        except OSError:
            logger.warning(f"Model {model_name} not found. Loading...")
            import subprocess
            subprocess.run(["python", "-m", "spacy", "download", model_name])
            self.nlp = spacy.load(model_name)
        
        # Common relationship patterns
        self.relationship_patterns = {
            'is_a': ['is a', 'is an', 'are', 'was a', 'were'],
            'part_of': ['part of', 'member of', 'belongs to', 'in'],
            'located_in': ['located in', 'based in', 'found in', 'situated in'],
            'works_for': ['works for', 'employed by', 'works at', 'CEO of', 'founder of'],
            'owns': ['owns', 'has', 'possesses', 'acquired'],
            'created_by': ['created by', 'developed by', 'built by', 'designed by'],
            'related_to': ['related to', 'associated with', 'connected to', 'linked to']
        }
        
    def find_relationships(self, text: str, entities: List[Dict]) -> List[Dict]:
        """Find relationships between entities in text.
        
        Args:
            text: Input text
            entities: List of extracted entities
            
        Returns:
            List of relationship dictionaries
        """
        doc = self.nlp(text)
        relationships = []
        
        # Convert entities to a more accessible format
        entity_map = {ent['text']: ent for ent in entities}
        entity_texts = set(entity_map.keys())
        
        # Method 1: Dependency parsing
        dep_relationships = self._extract_dependency_relationships(doc, entity_texts)
        relationships.extend(dep_relationships)
        
        # Method 2: Pattern matching
        pattern_relationships = self._extract_pattern_relationships(doc, entity_texts)
        relationships.extend(pattern_relationships)
        
        # Method 3: Co-occurrence based relationships
        cooc_relationships = self._extract_cooccurrence_relationships(doc, entity_texts)
        relationships.extend(cooc_relationships)
        
        # Remove duplicates
        unique_relationships = self._deduplicate_relationships(relationships)
        
        # Add entity types to relationships
        for rel in unique_relationships:
            if rel['source'] in entity_map:
                rel['source_type'] = entity_map[rel['source']]['label']
            if rel['target'] in entity_map:
                rel['target_type'] = entity_map[rel['target']]['label']
        
        return unique_relationships
    
    def _extract_dependency_relationships(self, doc, entity_texts: Set[str]) -> List[Dict]:
        """Extract relationships using dependency parsing.
        
        Args:
            doc: spaCy document
            entity_texts: Set of entity texts
            
        Returns:
            List of relationships
        """
        relationships = []
        
        for sent in doc.sents:
            # Find entities in sentence
            sent_entities = [ent for ent in entity_texts if ent in sent.text]
            
            if len(sent_entities) >= 2:
                # Look for verb-mediated relationships
                for token in sent:
                    if token.pos_ == "VERB":
                        # Find subject and object
                        subj = None
                        obj = None
                        
                        for child in token.children:
                            if child.dep_ in ["nsubj", "nsubjpass"] and child.text in entity_texts:
                                subj = child.text
                            elif child.dep_ in ["dobj", "pobj", "attr"] and child.text in entity_texts:
                                obj = child.text
                        
                        if subj and obj and subj != obj:
                            relationships.append({
                                'source': subj,
                                'target': obj,
                                'type': token.lemma_,
                                'confidence': 0.8
                            })
        
        return relationships
    
    def _extract_pattern_relationships(self, doc, entity_texts: Set[str]) -> List[Dict]:
        """Extract relationships using predefined patterns.
        
        Args:
            doc: spaCy document
            entity_texts: Set of entity texts
            
        Returns:
            List of relationships
        """
        relationships = []
        text = doc.text.lower()
        
        for sent in doc.sents:
            sent_entities = [ent for ent in entity_texts if ent.lower() in sent.text.lower()]
            
            if len(sent_entities) >= 2:
                # Check each pair of entities
                for ent1, ent2 in combinations(sent_entities, 2):
                    # Find text between entities
                    start_idx = sent.text.lower().find(ent1.lower())
                    end_idx = sent.text.lower().find(ent2.lower())
                    
                    if start_idx < end_idx:
                        between_text = sent.text[start_idx + len(ent1):end_idx].lower().strip()
                    else:
                        between_text = sent.text[end_idx + len(ent2):start_idx].lower().strip()
                        ent1, ent2 = ent2, ent1
                    
                    # Check patterns
                    for rel_type, patterns in self.relationship_patterns.items():
                        for pattern in patterns:
                            if pattern in between_text:
                                relationships.append({
                                    'source': ent1,
                                    'target': ent2,
                                    'type': rel_type,
                                    'confidence': 0.9
                                })
                                break
        
        return relationships
    
    def _extract_cooccurrence_relationships(self, doc, entity_texts: Set[str]) -> List[Dict]:
        """Extract relationships based on entity co-occurrence.
        
        Args:
            doc: spaCy document
            entity_texts: Set of entity texts
            
        Returns:
            List of relationships
        """
        relationships = []
        
        # Group entities by sentence
        sentence_entities = []
        for sent in doc.sents:
            sent_ents = [ent for ent in entity_texts if ent in sent.text]
            if len(sent_ents) >= 2:
                sentence_entities.append(sent_ents)
        
        # Create relationships for entities that frequently co-occur
        cooccurrence_counts = {}
        for sent_ents in sentence_entities:
            for ent1, ent2 in combinations(sent_ents, 2):
                key = tuple(sorted([ent1, ent2]))
                cooccurrence_counts[key] = cooccurrence_counts.get(key, 0) + 1
        
        # Add relationships for entities that co-occur multiple times
        for (ent1, ent2), count in cooccurrence_counts.items():
            if count >= 2:  # Threshold for co-occurrence
                relationships.append({
                    'source': ent1,
                    'target': ent2,
                    'type': 'associated_with',
                    'confidence': min(0.5 + (count * 0.1), 0.9)
                })
        
        return relationships
    
    def _deduplicate_relationships(self, relationships: List[Dict]) -> List[Dict]:
        """Remove duplicate relationships.
        
        Args:
            relationships: List of relationships
            
        Returns:
            Deduplicated list
        """
        seen = set()
        unique = []
        
        for rel in relationships:
            # Create a unique key for the relationship
            key = (rel['source'], rel['target'], rel['type'])
            if key not in seen:
                seen.add(key)
                unique.append(rel)
        
        return unique
    
    def extract_temporal_relationships(self, text: str, entities: List[Dict]) -> List[Dict]:
        """Extract temporal relationships between entities.
        
        Args:
            text: Input text
            entities: List of entities
            
        Returns:
            List of temporal relationships
        """
        doc = self.nlp(text)
        temporal_relationships = []
        
        # Find temporal expressions
        temporal_markers = ['before', 'after', 'during', 'while', 'since', 'until']
        
        for sent in doc.sents:
            for marker in temporal_markers:
                if marker in sent.text.lower():
                    # Find entities in the sentence
                    sent_entities = [ent for ent in entities if ent['text'] in sent.text]
                    
                    if len(sent_entities) >= 2:
                        # Simple heuristic: entities before and after the marker
                        marker_idx = sent.text.lower().find(marker)
                        before_entities = [e for e in sent_entities if sent.text.find(e['text']) < marker_idx]
                        after_entities = [e for e in sent_entities if sent.text.find(e['text']) > marker_idx]
                        
                        for e1 in before_entities:
                            for e2 in after_entities:
                                temporal_relationships.append({
                                    'source': e1['text'],
                                    'target': e2['text'],
                                    'type': f'temporal_{marker}',
                                    'source_type': e1['label'],
                                    'target_type': e2['label'],
                                    'confidence': 0.7
                                })
        
        return temporal_relationships
    
    def extract_hierarchical_relationships(self, entities: List[Dict]) -> List[Dict]:
        """Extract hierarchical relationships based on entity types.
        
        Args:
            entities: List of entities
            
        Returns:
            List of hierarchical relationships
        """
        hierarchical_relationships = []
        
        # Define hierarchy rules
        hierarchy_rules = {
            ('Organization', 'Person'): 'employs',
            ('Location', 'Organization'): 'contains',
            ('Location', 'Person'): 'resident_of',
            ('Concept', 'Concept'): 'subconcept_of'
        }
        
        # Apply rules
        for i, ent1 in enumerate(entities):
            for ent2 in entities[i+1:]:
                type_pair = (ent1['label'], ent2['label'])
                if type_pair in hierarchy_rules:
                    hierarchical_relationships.append({
                        'source': ent1['text'],
                        'target': ent2['text'],
                        'type': hierarchy_rules[type_pair],
                        'source_type': ent1['label'],
                        'target_type': ent2['label'],
                        'confidence': 0.6
                    })
        
        return hierarchical_relationships
