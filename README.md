# Specialized Visual Search & Captioning Engine

A high-performance, domain-specific search engine designed for technical imagery (Patent Drawings). This project leverages state-of-the-art Vision-Language Models (CLIP, ViT, BLIP) to enable semantic search and automated technical captioning.

## 🚀 Key Features
- **Semantic Search**: Search for technical diagrams using natural language (e.g., "mechanical gear assembly") using **OpenAI CLIP**.
- **Vector Indexing**: Efficient storage and retrieval of high-dimensional embeddings using **ChromaDB**.
- **Technical Captioning**: Prompt-engineered **BLIP** model to generate precise engineering descriptions.
- **Evaluation Metrics**: Built-in calculation of **Precision@10** and **BLEU** scores to quantify performance.

## 📂 Project Structure
```
├── data/               # Image datasets (Patents, etc.)
├── notebooks/          # Jupyter Notebooks for demonstration
│   └── demo.ipynb      # Main entry point
├── src/                # Core source code
│   ├── embeddings.py   # CLIP wrapper
│   ├── database.py     # ChromaDB manager
│   ├── captioning.py   # BLIP captioning engine
│   ├── metrics.py      # Evaluation metrics
│   └── download_patents.py # Data fetcher
└── requirements.txt    # Dependencies
```

## 🛠️ Setup & Usage

1. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Download Data**
   Fetches specialized patent drawings from the Voxel51/DeepPatent dataset.
   ```bash
   python3 src/download_patents.py
   ```

3. **Run the Demo**
   Open `notebooks/demo.ipynb` in Jupyter Lab or VS Code. Run all cells to:
   - Index the patent drawings.
   - Generate technical captions.
   - Perform visual searches.

## 📊 Tech Stack
- **Models**: CLIP (ViT-B/32), BLIP
- **Database**: ChromaDB
- **Frameworks**: PyTorch, Transformers, Hugging Face Datasets
