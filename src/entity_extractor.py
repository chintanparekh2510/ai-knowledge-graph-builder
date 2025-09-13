"""Entity extraction using spaCy and custom NER models."""

import spacy
from typing import List, Dict, Set, Tuple
import logging
from collections import defaultdict

logger = logging.getLogger(__name__)


class EntityExtractor:
    """Extract named entities from text using various NLP techniques."""
    
    def __init__(self, model_name: str = "en_core_web_lg"):
        """Initialize the entity extractor.
        
        Args:
            model_name: Name of the spaCy model to use
        """
        try:
            self.nlp = spacy.load(model_name)
        except OSError:
            logger.warning(f"Model {model_name} not found. Downloading...")
            import subprocess
            subprocess.run(["python", "-m", "spacy", "download", model_name])
            self.nlp = spacy.load(model_name)
            
        # Entity type mapping for better categorization
        self.entity_type_map = {
            'PERSON': 'Person',
            'ORG': 'Organization',
            'GPE': 'Location',
            'LOC': 'Location',
            'DATE': 'Date',
            'TIME': 'Time',
            'MONEY': 'Money',
            'PERCENT': 'Percentage',
            'PRODUCT': 'Product',
            'EVENT': 'Event',
            'FAC': 'Facility',
            'LAW': 'Law',
            'LANGUAGE': 'Language',
            'WORK_OF_ART': 'Work of Art',
            'NORP': 'Nationality/Group',
            'QUANTITY': 'Quantity',
            'ORDINAL': 'Ordinal',
            'CARDINAL': 'Cardinal'
        }
        
    def extract_entities(self, text: str, min_confidence: float = 0.7) -> List[Dict]:
        """Extract entities from text.
        
        Args:
            text: Input text
            min_confidence: Minimum confidence threshold
            
        Returns:
            List of entity dictionaries
        """
        doc = self.nlp(text)
        entities = []
        seen_entities = set()
        
        # Extract named entities
        for ent in doc.ents:
            entity_key = (ent.text, ent.label_)
            if entity_key not in seen_entities:
                seen_entities.add(entity_key)
                entities.append({
                    'text': ent.text,
                    'label': self.entity_type_map.get(ent.label_, ent.label_),
                    'start': ent.start_char,
                    'end': ent.end_char,
                    'confidence': 1.0  # spaCy doesn't provide confidence scores
                })
        
        # Extract noun phrases as potential entities
        noun_phrases = self._extract_noun_phrases(doc)
        for np in noun_phrases:
            entity_key = (np['text'], 'Concept')
            if entity_key not in seen_entities and len(np['text'].split()) <= 3:
                seen_entities.add(entity_key)
                entities.append(np)
        
        # Extract custom patterns (emails, URLs, etc.)
        custom_entities = self._extract_custom_patterns(text)
        entities.extend(custom_entities)
        
        return entities
    
    def _extract_noun_phrases(self, doc) -> List[Dict]:
        """Extract noun phrases as potential concept entities.
        
        Args:
            doc: spaCy document
            
        Returns:
            List of noun phrase entities
        """
        noun_phrases = []
        
        for chunk in doc.noun_chunks:
            # Filter out common/unimportant phrases
            if len(chunk.text) > 2 and not chunk.root.is_stop:
                noun_phrases.append({
                    'text': chunk.text,
                    'label': 'Concept',
                    'start': chunk.start_char,
                    'end': chunk.end_char,
                    'confidence': 0.8
                })
                
        return noun_phrases
    
    def _extract_custom_patterns(self, text: str) -> List[Dict]:
        """Extract custom patterns like emails, URLs, etc.
        
        Args:
            text: Input text
            
        Returns:
            List of custom entities
        """
        import re
        custom_entities = []
        
        # Email pattern
        email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
        for match in re.finditer(email_pattern, text):
            custom_entities.append({
                'text': match.group(),
                'label': 'Email',
                'start': match.start(),
                'end': match.end(),
                'confidence': 1.0
            })
        
        # URL pattern
        url_pattern = r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'
        for match in re.finditer(url_pattern, text):
            custom_entities.append({
                'text': match.group(),
                'label': 'URL',
                'start': match.start(),
                'end': match.end(),
                'confidence': 1.0
            })
        
        # Phone pattern (basic US format)
        phone_pattern = r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b'
        for match in re.finditer(phone_pattern, text):
            custom_entities.append({
                'text': match.group(),
                'label': 'Phone',
                'start': match.start(),
                'end': match.end(),
                'confidence': 0.9
            })
        
        return custom_entities
    
    def extract_key_concepts(self, text: str, top_k: int = 10) -> List[Tuple[str, float]]:
        """Extract key concepts using TF-IDF or similar techniques.
        
        Args:
            text: Input text
            top_k: Number of top concepts to return
            
        Returns:
            List of (concept, score) tuples
        """
        doc = self.nlp(text)
        
        # Count term frequencies
        term_freq = defaultdict(int)
        for token in doc:
            if not token.is_stop and not token.is_punct and len(token.text) > 2:
                term_freq[token.lemma_.lower()] += 1
        
        # Sort by frequency
        sorted_terms = sorted(term_freq.items(), key=lambda x: x[1], reverse=True)
        
        # Return top k
        return sorted_terms[:top_k]
    
    def extract_entity_mentions(self, text: str, entity: str) -> List[Dict]:
        """Find all mentions of a specific entity in text.
        
        Args:
            text: Input text
            entity: Entity to search for
            
        Returns:
            List of mention dictionaries with context
        """
        doc = self.nlp(text)
        mentions = []
        
        # Search for exact and similar matches
        entity_lower = entity.lower()
        for sent in doc.sents:
            sent_text_lower = sent.text.lower()
            if entity_lower in sent_text_lower:
                mentions.append({
                    'text': sent.text,
                    'start': sent.start_char,
                    'end': sent.end_char,
                    'context': 'sentence'
                })
        
        return mentions
    
    def coreference_resolution(self, text: str) -> Dict[str, List[str]]:
        """Resolve coreferences (pronouns to entities).
        
        Args:
            text: Input text
            
        Returns:
            Dictionary mapping entities to their references
        """
        # Note: Full coreference resolution requires additional models
        # This is a simplified version
        doc = self.nlp(text)
        coref_chains = defaultdict(list)
        
        # Simple heuristic: Link pronouns to nearest named entity
        entities = [(ent.text, ent.start) for ent in doc.ents if ent.label_ == "PERSON"]
        
        for token in doc:
            if token.pos_ == "PRON" and token.text.lower() in ["he", "she", "they"]:
                # Find nearest person entity
                nearest_entity = None
                min_distance = float('inf')
                
                for entity_text, entity_pos in entities:
                    distance = abs(token.i - entity_pos)
                    if distance < min_distance:
                        min_distance = distance
                        nearest_entity = entity_text
                
                if nearest_entity and min_distance < 10:  # Within 10 tokens
                    coref_chains[nearest_entity].append(token.text)
        
        return dict(coref_chains)
