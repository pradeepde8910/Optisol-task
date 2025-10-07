import os
import json
import uuid
import pdfplumber
import pytesseract
from PIL import Image
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, VectorParams
from langchain_community.document_loaders import (
    TextLoader, UnstructuredWordDocumentLoader, UnstructuredHTMLLoader
)
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.docstore.document import Document
from langchain_huggingface import HuggingFaceEmbeddings
from concurrent.futures import ThreadPoolExecutor, as_completed


class TextDataIngestion:
    def __init__(self,
                 collection_name="text_collection",
                 batch_size=128,
                 reset_collection=True):
        self.collection_name = collection_name
        self.batch_size = batch_size
        self.reset_collection = reset_collection

        self.qdrant_client = QdrantClient(
            url=os.getenv("QDRANT_URL", "https://13d222e5-2e5f-4866-aa63-c2143b7c38e7.europe-west3-0.gcp.cloud.qdrant.io:6333"),
            api_key=os.getenv("QDRANT_API_KEY")
        )

        self.text_embedder = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        self.text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        self.ensure_collection()

    def ensure_collection(self):
        try:
            existing_collections = self.qdrant_client.get_collections().collections
            collection_names = [c.name for c in existing_collections]

            if self.collection_name in collection_names:
                if self.reset_collection:
                    self.qdrant_client.delete_collection(collection_name=self.collection_name)
                    print(f"Deleted existing collection: {self.collection_name}")
                    self.create_collection()
                else:
                    print(f"Collection '{self.collection_name}' exists. Using it.")
            else:
                self.create_collection()
        except Exception as e:
            print(f"Error checking/creating collection: {e}")

    def create_collection(self):
        try:
            test_embedding = self.text_embedder.embed_query("test")
            vector_size = len(test_embedding)
            self.qdrant_client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=vector_size,
                    distance="Cosine"
                )
            )
            print(f"Created collection: {self.collection_name} with vector size: {vector_size}")
        except Exception as e:
            print(f"Error creating collection: {e}")

    def load_pdf(self, file_path):
        docs = []
        try:
            with pdfplumber.open(file_path) as pdf:
                for i, page in enumerate(pdf.pages):
                    # Try direct text extraction first
                    text = page.extract_text()
                    
                    if text and text.strip():
                        docs.append(Document(
                            page_content=text, 
                            metadata={
                                "source": file_path, 
                                "page": i + 1,
                                "extraction_method": "direct"
                            }
                        ))
                    else:
                        # OCR fallback with better error handling
                        try:
                            # Convert page to image with better resolution
                            image = page.to_image(resolution=300).original
                            
                            # Optional: Preprocess image for better OCR
                            # image = image.convert('L')  # Convert to grayscale
                            
                            ocr_text = pytesseract.image_to_string(image)
                            
                            if ocr_text.strip():
                                docs.append(Document(
                                    page_content=ocr_text, 
                                    metadata={
                                        "source": file_path, 
                                        "page": i + 1,
                                        "extraction_method": "ocr"
                                    }
                                ))
                            else:
                                print(f"No text found via OCR on page {i+1} of {file_path}")
                                
                        except Exception as ocr_error:
                            print(f"OCR failed on page {i+1} of {file_path}: {ocr_error}")
                            
        except Exception as e:
            print(f"Error loading PDF {file_path}: {e}")
        return docs

    
    def load_document_file(self, file_path):
        ext = os.path.splitext(file_path)[1].lower()
        docs = []
        try:
            if ext == ".pdf":
                docs = self.load_pdf(file_path)
            elif ext == ".txt":
                docs = TextLoader(file_path).load()
            elif ext == ".docx":
                docs = UnstructuredWordDocumentLoader(file_path).load()
            elif ext == ".html":
                docs = UnstructuredHTMLLoader(file_path).load()
            else:
                raise ValueError(f"Unsupported file type: {ext}")
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
        return docs

    def process_single_file(self, file_path):
        """Loads and chunks documents from a single file."""
        docs = self.load_document_file(file_path)
        chunks = self.text_splitter.split_documents(docs)
        print(f"Processed {file_path}: {len(docs)} docs split into {len(chunks)} chunks")
        return chunks

    def generate_and_store_embeddings(self, docs):
        points = []
        for doc in docs:
            vec = self.text_embedder.embed_query(doc.page_content)
            point = PointStruct(
                id=str(uuid.uuid4()),
                vector=vec,
                payload={
                    "text": doc.page_content,
                    "source": doc.metadata.get("source"),
                    "page": doc.metadata.get("page")
                }
            )
            points.append(point)

            if len(points) >= self.batch_size:
                self.qdrant_client.upsert(collection_name=self.collection_name, points=points)
                print(f"Upserted batch of {self.batch_size} points")
                points = []

        if points:
            self.qdrant_client.upsert(collection_name=self.collection_name, points=points)
            print(f"Upserted final batch of {len(points)} points")

    def ingest(self, file_paths):
        # Support empty, single, or multiple files with parallel loading and chunking
        all_chunks = []

        with ThreadPoolExecutor(max_workers=min(4, len(file_paths))) as executor:
            future_to_file = {executor.submit(self.process_single_file, fpath): fpath for fpath in file_paths}
            for future in as_completed(future_to_file):
                fpath = future_to_file[future]
                try:
                    chunks = future.result()
                    all_chunks.extend(chunks)
                except Exception as e:
                    print(f"Error processing {fpath}: {e}")

        if all_chunks:
            print(f"Total chunks to embed and store: {len(all_chunks)}")
            self.generate_and_store_embeddings(all_chunks)
            print("Ingestion completed successfully!")
            return True
        else:
            print("No documents to process!")
            return False


if __name__ == "__main__":
    ingestor = TextDataIngestion(
        collection_name="research_texts",
        reset_collection=True
    )

    files_to_ingest = [
        "D:/optisol Task/NIPS-2017-attention-is-all-you-need-Paper.pdf"
    ]
    existing_files = [f for f in files_to_ingest if os.path.exists(f)]

    if existing_files:
        ingestor.ingest(existing_files)
    else:
        print("No existing files found to ingest!")
