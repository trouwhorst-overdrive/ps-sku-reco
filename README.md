# PetSmart SKU Recommender

A Streamlit web application for searching PetSmart product SKUs using natural language queries and vector similarity search powered by OpenAI embeddings and Pinecone.

## Features

- 🔍 Natural language product search
- 📊 Vector similarity search using Pinecone
- 🤖 OpenAI embeddings for semantic search
- 🎨 Beautiful, branded UI with Overdrive colors
- ⚙️ Configurable search parameters
- 📈 Real-time similarity scores

## Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Environment Variables

Create a `.env` file in the project root (this file should NOT be committed to version control):

```env
PINECONE_API_KEY=your-pinecone-api-key
OPENAI_API_KEY=your-openai-api-key
PINECONE_INDEX_NAME=petsmart-skus
```

**Note:** The `.env` file is already in `.gitignore` to prevent accidental commits of sensitive data.

### 3. Run the Application

```bash
streamlit run streamlit.py
```

The application will open in your default web browser at `http://localhost:8501`.

## Deployment

### Streamlit Cloud

1. Push this repository to GitHub
2. Go to [Streamlit Cloud](https://streamlit.io/cloud)
3. Click "New app" and connect your repository
4. Set the main file path to `streamlit.py`
5. Add your environment variables in the Streamlit Cloud settings:
   - `PINECONE_API_KEY`
   - `OPENAI_API_KEY`
   - `PINECONE_INDEX_NAME` (optional, defaults to `petsmart-skus`)
6. Deploy!

### Other Platforms

For other deployment platforms (Heroku, AWS, etc.), ensure:
- All dependencies from `requirements.txt` are installed
- Environment variables are set appropriately
- The `overdrive-logo.svg` file is accessible

## Usage

1. **Enter a search query** in natural language (e.g., "dog food for large breeds", "cat litter low dust")
2. **Adjust settings** in the sidebar:
   - Number of results to return (5-50)
   - Embedding model (text-embedding-3-small or text-embedding-3-large)
3. **Click Search** to find similar products
4. **View results** with SKU, URL, and similarity scores

## Requirements

- Python 3.8+
- See `requirements.txt` for full list of dependencies

## Project Structure

```
github/
├── streamlit.py          # Main Streamlit application
├── requirements.txt      # Python dependencies
├── overdrive-logo.svg    # Company logo
├── README.md            # This file
└── .gitignore           # Git ignore rules
```

## Notes

- The application requires a pre-populated Pinecone index with product embeddings
- The index should contain vectors with metadata including `url` and `sku`
- Embeddings are generated using OpenAI's embedding models
- The UI is styled with Overdrive brand colors

## Support

For issues or questions, please refer to the main project repository.

