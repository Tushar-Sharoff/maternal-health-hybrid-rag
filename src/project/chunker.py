# src/project/chunker_optimized.py
"""
chunker.py

- ChunkingService: Use for file-type-driven chunking (for most practical workflows)
- OptimizedChunkingService: Use for legacy/research or domain-driven chunking
"""

import logging
import json
from typing import List, Dict, Any
import tiktoken

from .pydantic_models import Chunk, ChunkingMethod, ProcessingConfig, Document, DocumentType
from langchain.text_splitter import (
    RecursiveCharacterTextSplitter,
    RecursiveJsonSplitter,
    NLTKTextSplitter,
    SpacyTextSplitter,
    MarkdownHeaderTextSplitter,
    SentenceTransformersTokenTextSplitter,
    HTMLHeaderTextSplitter,
    TokenTextSplitter,
    CharacterTextSplitter
)


import pandas as pd
import io
import json

logger = logging.getLogger(__name__)

try:
    TOKENIZER = tiktoken.get_encoding("cl100k_base")
except:
    TOKENIZER = None


#filetype based chunking 

class ChunkingService:
    """LangChain-based chunking service with method toggle"""
    
    @staticmethod
    def chunk_document(document: Document, config: ProcessingConfig) -> List[Chunk]:
        print(f"Chunking with method: {config.chunking_method.value}")
        
        if document.document_type in (DocumentType.CSV, DocumentType.TSV):
            chunks = ChunkingService._csv_tsv_chunking(document, config)
        elif document.document_type == DocumentType.JSON:
            chunks = ChunkingService._json_chunking(document, config)
        elif config.chunking_method == ChunkingMethod.RECURSIVE:
            chunks = ChunkingService._recursive_chunking(document, config)
        elif config.chunking_method == ChunkingMethod.CHARACTER:
            chunks = ChunkingService._character_chunking(document, config)
        elif config.chunking_method == ChunkingMethod.TOKEN:
            chunks = ChunkingService._token_chunking(document, config)
        elif config.chunking_method == ChunkingMethod.SENTENCE:
            chunks = ChunkingService._sentence_chunking(document, config)
        else:
            raise ValueError(f"Unknown chunking method: {config.chunking_method}")
        
        print(f"Created {len(chunks)} chunks")
        return chunks
    
    @staticmethod
    def _csv_tsv_chunking(document: Document, config: ProcessingConfig) -> List[Chunk]:
        sep = "," if document.document_type == DocumentType.CSV else "\t"
        
        try:
            df = pd.read_csv(io.StringIO(document.content), sep=sep, header=None)
            df.columns = [f"Column{i+1}" for i in range(df.shape[1])]
        except Exception as e:
            logger.error(f"Error parsing CSV/TSV file: {e}")
            return []
        
        max_kb = 2
        max_bytes = (max_kb * 1024) if max_kb else 4096
        chunks = []
        current_rows = []
        running_len = 0
        start_idx = 0
        
        for i, row in df.iterrows():
            row_dict = {str(col): str(row[col]) for col in df.columns}
            row_text = json.dumps(row_dict, ensure_ascii=False)
            row_byte_len = len(row_text.encode("utf-8"))
            
            if running_len + row_byte_len > max_bytes and current_rows:
                chunk_text = json.dumps(current_rows, ensure_ascii=False)
                chunk = Chunk(
                    doc_name=document.title,
                    source_id=document.title,
                    id=f"{document.id}_chunk_{start_idx}",
                    doc_id=document.id,
                    #doc_name=document.title,
                    chunk_text=chunk_text,
                    chunk_index=start_idx,
                    chunk_method=ChunkingMethod.RECURSIVE,
                    chunk_overlap=config.chunk_overlap,
                    content_type=document.document_type.value,
                    chunk_size=len(chunk_text),
                    chunk_tokens=0,
                )
                chunks.append(chunk)
                current_rows = []
                running_len = 0
                start_idx = i
            
            current_rows.append(row_dict)
            running_len += row_byte_len
        
        if current_rows:
            chunk_text = json.dumps(current_rows, ensure_ascii=False)
            chunk = Chunk(
                doc_name=document.title,
                source_id=document.title,
                id=f"{document.id}_chunk_{start_idx}",
                doc_id=document.id,
                #doc_name=document.title,
                chunk_text=chunk_text,
                chunk_index=start_idx,
                chunk_method=ChunkingMethod.RECURSIVE,
                chunk_overlap=config.chunk_overlap,
                content_type=document.document_type.value,
                chunk_size=len(chunk_text),
                chunk_tokens=0,
            )
            chunks.append(chunk)
        
        return chunks
    
    @staticmethod
    def _json_chunking(document: Document, config: ProcessingConfig) -> List[Chunk]:
        try:
            splitter = RecursiveJsonSplitter(max_chunk_size=config.chunk_size)
            json_content = json.loads(document.content)
            splits = splitter.split_json(json_content)
            texts = [json.dumps(s) for s in splits]
            metas = [s.get('metadata', {}) for s in splits]
            chunks = ChunkingService._create_chunks_json(texts, metas, document, config)
            return chunks
        except Exception as e:
            print(f"JSON splitter failed: {e}, using fallback.")
            return ChunkingService._recursive_chunking(document, config)
    
    @staticmethod
    def _recursive_chunking(document: Document, config: ProcessingConfig) -> List[Chunk]:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        texts = splitter.split_text(document.content)
        chunks = ChunkingService._create_chunks_with_positions(texts, document, config)
        return chunks
    
    @staticmethod
    def _character_chunking(document: Document, config: ProcessingConfig) -> List[Chunk]:
        splitter = CharacterTextSplitter(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            separator="\n\n"
        )
        texts = splitter.split_text(document.content)
        chunks = ChunkingService._create_chunks_with_positions(texts, document, config)
        return chunks
    
    @staticmethod
    def _token_chunking(document: Document, config: ProcessingConfig) -> List[Chunk]:
        splitter = TokenTextSplitter(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap
        )
        texts = splitter.split_text(document.content)
        chunks = ChunkingService._create_chunks_with_positions(texts, document, config)
        return chunks
    
    @staticmethod
    def _sentence_chunking(document: Document, config: ProcessingConfig) -> List[Chunk]:
        splitter = SentenceTransformersTokenTextSplitter(
            chunk_overlap=config.chunk_overlap,
            tokens_per_chunk=config.chunk_size
        )
        texts = splitter.split_text(document.content)
        chunks = ChunkingService._create_chunks_with_positions(texts, document, config)
        return chunks
    
    @staticmethod
    def _create_chunks_with_positions(texts: List[str], document: Document, config: ProcessingConfig) -> List[Chunk]:
        chunks = []
        current_position = 0
        
        for i, text in enumerate(texts):
            if len(text.strip()) >= 20:
                # Calculate actual positions
                start_pos = document.content.find(text.strip(), current_position)
                if start_pos == -1:  # Fallback if exact match not found
                    start_pos = current_position
                end_pos = start_pos + len(text.strip())
                
                chunk = Chunk(
                    doc_name=document.title,
                    source_id=document.title,
                    id=f"{document.id}_chunk_{i}",
                    doc_id=document.id,
                    #doc_name=document.title,
                    chunk_text=text.strip(),
                    chunk_index=i,
                    chunk_method=config.chunking_method,
                    chunk_overlap=config.chunk_overlap,
                    content_type=document.document_type.value,
                    chunk_size=len(text.strip()),
                    chunk_tokens=len(text.strip().split()),
                )
                chunks.append(chunk)
                current_position = end_pos
        
        return chunks
    
    @staticmethod
    def _create_chunks_json(texts: List[str], metas: List[dict], document: Document, config: ProcessingConfig) -> List[Chunk]:
        chunks = []
        current_position = 0
        
        for i, (text, meta) in enumerate(zip(texts, metas)):
            if len(text.strip()) >= 20:
                start_pos = current_position
                end_pos = start_pos + len(text.strip())

                chunk = Chunk(
                    doc_name=document.title,
                    source_id=document.title,
                    id=f"{document.id}_chunk_{i}",
                    doc_id=document.id,
                    #doc_name=document.title,
                    chunk_text=text.strip(),
                    chunk_index=i,
                    chunk_method=config.chunking_method,
                    chunk_overlap=config.chunk_overlap,
                    content_type=document.document_type.value,
                    chunk_size=len(text.strip()),
                    chunk_tokens=len(text.strip().split()),
                )
                chunks.append(chunk)
                current_position = end_pos
        
        return chunks
