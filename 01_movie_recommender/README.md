# Movie Recommendation System

A hybrid movie recommender with:
- TF-IDF content similarity using movie genres/tags
- User-user collaborative filtering using cosine similarity
- Hybrid ranking that combines both scores
- Fuzzy title matching with RapidFuzz

## Run

```bash
pip install -r requirements.txt
python download_data.py
python recommend.py --movie "Toy Story (1995)" --top 10
```

The downloader fetches the MovieLens `ml-latest-small` dataset from GroupLens. Use it according to the dataset's terms and citation guidance: https://grouplens.org/datasets/movielens/

## Try another movie

```bash
python recommend.py --movie "Jumanji (1995)" --top 5 --method hybrid
python recommend.py --movie "Toy Story" --top 5 --method content
```
