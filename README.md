# Automated Report Generation with Charts

## Overview
Agent-driven platform that combines RAG (Retrieval-Augmented Generation) with real-time web search and document analysis to generate accurate, up-to-date reports with visual charts.

## Architecture Components

### Data Processing
- **Document Loader**: Supports PDF, TXT, DOCX, HTML with OCR fallback
- **Text Chunking**: Semantic splitting of documents
- **Embeddings**: "all-MiniLM-L6-v2" model for vectorization
- **Vector DB**: Qdrant for fast semantic search

### Memory & Knowledge
- **Short-term**: Session context
- **Long-term**: Qdrant document storage

### Retrieval System
- **Local Search**: Semantic search in Qdrant
- **Web Search**: Real-time internet data via n8n

### LLM Processing (Groq's LLAMA)
- Knowledge fusion from multiple sources
- Evidence-grounded responses
- Extensible feedback mechanisms

## Workflow
1. **Ingest** documents → chunk → embed → store in Qdrant
2. **Process** user query through Gradio UI
3. **Retrieve** relevant data from Qdrant + web search
4. **Generate** answer using LLM synthesis
5. **Present** results with source attribution
6. **Optional** user feedback for improvement

## Key Features
- **Modular Design**: Swap components easily
- **Explainable Results**: Source tracking for all data
- **Scalable**: Cloud-ready architecture
- **Secure**: Protected API access

## Output
- Generated reports with relevance scoring
<img width="1090" height="1133" alt="image" src="https://github.com/user-attachments/assets/a5119bde-a889-4a76-a941-48502c10de31" />

- Downloadable reports with charts
<img width="1090" height="676" alt="image" src="https://github.com/user-attachments/assets/c0fc7558-3614-43a7-8a59-cd3e05bc8df5" />

- Clear source attribution
<img width="1090" height="524" alt="image" src="https://github.com/user-attachments/assets/64135fe1-7aa3-4302-8c80-262b810745a4" />

## Future Enhancements
- Auto-feedback loops for continuous improvement
- User rating systems
- Groq hardware acceleration for faster processing
- Personalized response adaptation

*Built for research, enterprise, and personal use cases*
