import os
from typing import List, Dict
from pathlib import Path
from pypdf import PdfReader
from pdfminer.high_level import extract_text as pdfminer_extract
import docx


class DocumentLoader:
    
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
    
    def load_document(self, file_path: str) -> Dict[str, any]:
        file_extension = Path(file_path).suffix.lower()
        
        if file_extension == '.pdf':
            return self._load_pdf(file_path)
        elif file_extension == '.txt':
            return self._load_txt(file_path)
        elif file_extension in ['.docx', '.doc']:
            return self._load_docx(file_path)
        else:
            raise ValueError(f"Unsupported file format: {file_extension}")
    
    def _load_pdf(self, file_path: str) -> Dict[str, any]:
        try:
            reader = PdfReader(file_path)
            text = ""
            metadata = {
                'source': file_path,
                'num_pages': len(reader.pages),
                'file_type': 'pdf'
            }
            
            for page in reader.pages:
                text += page.extract_text()
            
            if not text.strip():
                text = pdfminer_extract(file_path)
            
            return {'text': text, 'metadata': metadata}
        except Exception as e:
            raise Exception(f"Error loading PDF {file_path}: {str(e)}")
    
    def _load_txt(self, file_path: str) -> Dict[str, any]:
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                text = f.read()
            
            metadata = {
                'source': file_path,
                'file_type': 'txt'
            }
            
            return {'text': text, 'metadata': metadata}
        except Exception as e:
            raise Exception(f"Error loading TXT {file_path}: {str(e)}")
    
    def _load_docx(self, file_path: str) -> Dict[str, any]:
        try:
            doc = docx.Document(file_path)
            text = "\n".join([para.text for para in doc.paragraphs])
            
            metadata = {
                'source': file_path,
                'num_paragraphs': len(doc.paragraphs),
                'file_type': 'docx'
            }
            
            return {'text': text, 'metadata': metadata}
        except Exception as e:
            raise Exception(f"Error loading DOCX {file_path}: {str(e)}")
    
    def chunk_text(self, text: str, metadata: Dict = None) -> List[Dict]:
        chunks = []
        start = 0
        text_length = len(text)
        
        while start < text_length:
            end = start + self.chunk_size
            chunk = text[start:end]
            
            chunk_metadata = metadata.copy() if metadata else {}
            chunk_metadata['chunk_index'] = len(chunks)
            chunk_metadata['start_char'] = start
            chunk_metadata['end_char'] = end
            
            chunks.append({
                'text': chunk,
                'metadata': chunk_metadata
            })
            
            start += self.chunk_size - self.chunk_overlap
        
        return chunks
    
    def process_document(self, file_path: str) -> List[Dict]:
        doc_data = self.load_document(file_path)
        chunks = self.chunk_text(doc_data['text'], doc_data['metadata'])
        return chunks
