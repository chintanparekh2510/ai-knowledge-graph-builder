"""Process various document formats and extract text."""

import logging
from pathlib import Path
from typing import Optional, List, Dict
import PyPDF2
import pdfplumber
from docx import Document
from bs4 import BeautifulSoup
import requests
import re

logger = logging.getLogger(__name__)


class DocumentProcessor:
    """Process documents in various formats and extract clean text."""
    
    def __init__(self):
        """Initialize the document processor."""
        self.supported_formats = {
            '.pdf': self._process_pdf,
            '.txt': self._process_text,
            '.docx': self._process_docx,
            '.html': self._process_html,
            '.htm': self._process_html,
            '.md': self._process_markdown
        }
    
    def extract_text(self, file_path: str) -> str:
        """Extract text from a file.
        
        Args:
            file_path: Path to the file
            
        Returns:
            Extracted text
        """
        path = Path(file_path)
        
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        suffix = path.suffix.lower()
        
        if suffix in self.supported_formats:
            try:
                return self.supported_formats[suffix](file_path)
            except Exception as e:
                logger.error(f"Error processing {file_path}: {str(e)}")
                raise
        else:
            raise ValueError(f"Unsupported file format: {suffix}")
    
    def extract_text_from_url(self, url: str) -> str:
        """Extract text from a web page.
        
        Args:
            url: URL to process
            
        Returns:
            Extracted text
        """
        try:
            response = requests.get(url, timeout=10)
            response.raise_for_status()
            return self._process_html_content(response.text)
        except Exception as e:
            logger.error(f"Error fetching URL {url}: {str(e)}")
            raise
    
    def _process_pdf(self, file_path: str) -> str:
        """Process PDF file.
        
        Args:
            file_path: Path to PDF file
            
        Returns:
            Extracted text
        """
        text_parts = []
        
        # Try pdfplumber first (better for complex layouts)
        try:
            with pdfplumber.open(file_path) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text_parts.append(page_text)
        except Exception as e:
            logger.warning(f"pdfplumber failed, trying PyPDF2: {str(e)}")
            
            # Fallback to PyPDF2
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                for page_num in range(len(pdf_reader.pages)):
                    page = pdf_reader.pages[page_num]
                    text_parts.append(page.extract_text())
        
        # Clean and combine text
        full_text = '\n\n'.join(text_parts)
        return self._clean_text(full_text)
    
    def _process_text(self, file_path: str) -> str:
        """Process text file.
        
        Args:
            file_path: Path to text file
            
        Returns:
            File contents
        """
        encodings = ['utf-8', 'latin-1', 'cp1252']
        
        for encoding in encodings:
            try:
                with open(file_path, 'r', encoding=encoding) as file:
                    return self._clean_text(file.read())
            except UnicodeDecodeError:
                continue
        
        raise ValueError(f"Could not decode file {file_path} with any supported encoding")
    
    def _process_docx(self, file_path: str) -> str:
        """Process DOCX file.
        
        Args:
            file_path: Path to DOCX file
            
        Returns:
            Extracted text
        """
        doc = Document(file_path)
        text_parts = []
        
        # Extract paragraphs
        for paragraph in doc.paragraphs:
            if paragraph.text.strip():
                text_parts.append(paragraph.text)
        
        # Extract tables
        for table in doc.tables:
            for row in table.rows:
                row_text = ' | '.join(cell.text.strip() for cell in row.cells)
                if row_text.strip():
                    text_parts.append(row_text)
        
        return self._clean_text('\n\n'.join(text_parts))
    
    def _process_html(self, file_path: str) -> str:
        """Process HTML file.
        
        Args:
            file_path: Path to HTML file
            
        Returns:
            Extracted text
        """
        with open(file_path, 'r', encoding='utf-8') as file:
            html_content = file.read()
        
        return self._process_html_content(html_content)
    
    def _process_html_content(self, html_content: str) -> str:
        """Process HTML content.
        
        Args:
            html_content: HTML string
            
        Returns:
            Extracted text
        """
        soup = BeautifulSoup(html_content, 'html.parser')
        
        # Remove script and style elements
        for script in soup(['script', 'style']):
            script.decompose()
        
        # Get text
        text = soup.get_text(separator='\n')
        
        # Clean up
        lines = (line.strip() for line in text.splitlines())
        chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
        text = '\n'.join(chunk for chunk in chunks if chunk)
        
        return self._clean_text(text)
    
    def _process_markdown(self, file_path: str) -> str:
        """Process Markdown file.
        
        Args:
            file_path: Path to Markdown file
            
        Returns:
            Extracted text
        """
        with open(file_path, 'r', encoding='utf-8') as file:
            content = file.read()
        
        # Remove markdown syntax (basic)
        # Remove headers
        content = re.sub(r'^#+\s+', '', content, flags=re.MULTILINE)
        # Remove bold/italic
        content = re.sub(r'\*{1,2}([^\*]+)\*{1,2}', r'\1', content)
        # Remove links
        content = re.sub(r'\[([^\]]+)\]\([^\)]+\)', r'\1', content)
        # Remove code blocks
        content = re.sub(r'```[^`]*```', '', content, flags=re.DOTALL)
        content = re.sub(r'`([^`]+)`', r'\1', content)
        
        return self._clean_text(content)
    
    def _clean_text(self, text: str) -> str:
        """Clean extracted text.
        
        Args:
            text: Raw text
            
        Returns:
            Cleaned text
        """
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'\n{3,}', '\n\n', text)
        
        # Remove special characters but keep punctuation
        text = re.sub(r'[^\w\s\.\,\;\:\!\?\-\(\)\[\]\{\}\"\'\/\@\#\$\%\&\*\+\=]', ' ', text)
        
        # Fix spacing around punctuation
        text = re.sub(r'\s+([,.!?;:])', r'\1', text)
        
        return text.strip()
    
    def split_into_chunks(self, text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
        """Split text into overlapping chunks.
        
        Args:
            text: Input text
            chunk_size: Size of each chunk in characters
            overlap: Overlap between chunks
            
        Returns:
            List of text chunks
        """
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + chunk_size
            
            # Try to break at sentence boundary
            if end < len(text):
                # Look for sentence end
                sentence_end = text.rfind('.', start + overlap, end)
                if sentence_end > start:
                    end = sentence_end + 1
            
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            
            start = end - overlap if end < len(text) else end
        
        return chunks
    
    def extract_metadata(self, file_path: str) -> Dict[str, any]:
        """Extract metadata from a document.
        
        Args:
            file_path: Path to the file
            
        Returns:
            Dictionary of metadata
        """
        path = Path(file_path)
        metadata = {
            'filename': path.name,
            'size': path.stat().st_size,
            'modified': path.stat().st_mtime,
            'extension': path.suffix
        }
        
        if path.suffix.lower() == '.pdf':
            try:
                with open(file_path, 'rb') as file:
                    pdf_reader = PyPDF2.PdfReader(file)
                    if pdf_reader.metadata:
                        metadata['title'] = pdf_reader.metadata.get('/Title', '')
                        metadata['author'] = pdf_reader.metadata.get('/Author', '')
                        metadata['pages'] = len(pdf_reader.pages)
            except:
                pass
        
        return metadata
