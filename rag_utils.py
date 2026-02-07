import os
import logging
from typing import List, Optional
from langchain_community.document_loaders import PDFPlumberLoader
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)
if True:# set log
    # 先创建日志目录
    log_dir = "./logs"
    os.makedirs(log_dir, exist_ok=True)
    logging.basicConfig(
        filename="./logs/KG_v1.3_audit.log",
        filemode="a",
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s"
    )

    logger = logging.getLogger(__name__)
    logger.info("\n")
    logging.getLogger("google_genai.models").disabled = True
    for noisy in [
        "httpx",
        "pdfminer",
    ]:
        logging.getLogger(noisy).disabled = True

class RAGSystem:
    def __init__(self, kb_dir: str = "./KnowledgeBase"):
        self.kb_dir = kb_dir
        self.index_path = os.path.join(kb_dir, "faiss_index")
        self.embeddings = GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-001",
            project="elaborate-baton-480304-r8",
            location="us-central1"
        )
        self.vector_store = self._initialize_vector_store()

    def _initialize_vector_store(self):
        """Load existing index or build a new one."""
        if os.path.exists(self.index_path):
            try:
                logger.info(f"Loading existing FAISS index from {self.index_path}")
                return FAISS.load_local(
                    self.index_path, 
                    self.embeddings,
                    allow_dangerous_deserialization=True
                )
            except Exception as e:
                logger.warning(f"Failed to load existing index: {e}. Rebuilding...")
        
        return self._build_index()

    def _build_index(self):
        """Builds the vector store from PDFs in the KnowledgeBase directory."""
        logger.info("Building RAG index from PDFs...")
        documents = []
        
        if not os.path.exists(self.kb_dir):
            logger.warning(f"KnowledgeBase directory not found: {self.kb_dir}")
            return None

        # Load all PDFs
        pdf_files = [f for f in os.listdir(self.kb_dir) if f.lower().endswith('.pdf')]
        if not pdf_files:
            logger.warning("No PDF files found in KnowledgeBase.")
            return None

        for pdf_file in pdf_files:
            file_path = os.path.join(self.kb_dir, pdf_file)
            try:
                loader = PDFPlumberLoader(file_path)
                docs = loader.load()
                documents.extend(docs)
                logger.info(f"Loaded {pdf_file} ({len(docs)} pages)")
            except Exception as e:
                logger.error(f"Failed to load {pdf_file}: {e}")

        if not documents:
            return None

        # Split text
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=100,
            chunk_overlap=5,
            separators=["\n\n", "\n", " ", ""]
        )
        splits = text_splitter.split_documents(documents)
        logger.info(f"Created {len(splits)} text chunks.")
        # # 打印 前ji个chunk
        # for i in range(min(5, len(splits))):
        #     print(f"Chunk {i}: {splits[i].page_content[:100].replace('\n', ' ')}...\n")
        # a = input("Press Enter to continue...")
        # Create Vector Store
        try:
            # Check embedding of first chunk
            # vec0 = self.embeddings.embed_query(splits[0].page_content)
            # logger.info(f"First chunk embedding sample: {vec0[:5]}")
            
            vector_store = FAISS.from_documents(splits, self.embeddings)
            # Save for future use
            vector_store.save_local(self.index_path)
            logger.info("Index built and saved.")
            return vector_store
        except Exception as e:
            logger.error(f"Failed to create vector store: {e}")
            return None

    def query(self, query_text: str, k: int = 3) -> str:
        """Retrieve relevant context for the query."""
        if not self.vector_store:
            return ""
            
        try:
            # Search for relevant documents
            docs = self.vector_store.similarity_search(query_text, k=k)
            if not docs:
                return ""
            
            # Combine content
            context_parts = [doc.page_content for doc in docs]
            return "\n\n".join(context_parts)
        except Exception as e:
            logger.error(f"RAG query failed: {e}")
            return ""

if __name__ == "__main__":
    rag = RAGSystem()
    print(rag.query("关于猫的一些常识", 10))
