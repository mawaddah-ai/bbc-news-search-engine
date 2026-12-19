# BBC News search engine

Search 200 BBC articles by keyword and rank them using TF–IDF and cosine similarity. We reviewed the first five results for each of five queries. **19 of 25 results were relevant**, giving a **mean Precision@5 of 0.76**.

[Explore the notebook](bbc_search.ipynb) · [View individual rankings](retrieval_evaluation_details.csv) · [Read the query summaries](precision_at_5_results.csv)

## My contribution

I implemented **term-at-a-time scoring**, connected the index and TF–IDF vectors to the search function, and verified the rankings against direct cosine calculations. I also calculated Precision@5 and analyzed retrieval errors. Our three-person team selected the queries and judged relevance together.

## Which results were useful?

![Each row shows five ranked document IDs. The two relevant football results appear at ranks four and five. Mean Precision at five is 0.76.](precision-at-5.png)

- **football league matches** returned stories about public policy, rugby, and national team management in the first three positions. The two league stories appeared at ranks four and five.
- **government elections** returned five relevant articles. One of them, D028, was filed under business. Filtering by category would have excluded it.

Precision@5 is the fraction of the first five results judged relevant. It gives equal credit to each rank. These five queries tell us little about other searches or overall recall.

## Try a search

1. Download [bbc-text.csv from SetFit](https://huggingface.co/datasets/SetFit/bbc-news/blob/main/bbc-text.csv). Use the original two-column CSV with 2,225 rows. The repository omits article text.
2. In Google Colab, open [bbc_search.ipynb](bbc_search.ipynb), run the cells, and upload the CSV when prompted. For a local run, put the CSV beside the notebook and use the commands below in a fresh Python 3.12 environment.
3. Change the query in section 4 and rerun the search cell. Set `show_previews=True` to see short excerpts locally.

```bash
python -m pip install -r requirements.txt
python -m jupyter lab bbc_search.ipynb
```

```python
search_system("government elections", k=5)
```

## How the ranking works

1. Remove duplicates and short articles, then sample **40 articles per category** using seed 42.
2. Tokenize, remove stopwords, and apply Porter stemming. The **inverted index** holds 6,823 terms and 27,790 term–document pairs.
3. Compute **TF–IDF** weights, accumulate scores from matching postings, normalize by vector length, and break ties by document ID.
4. Reuse **manual judgments** only when both the sample and rankings match the original run. Section 7 supports a fresh review.

## Credits

Team project for **AI463 · Information Retrieval** at Taibah University. This portfolio edition retains the original ranking method and judgments and adds a reproducible evaluation and a rank-by-rank visual summary.

Data and methods · [BBC News dataset](https://huggingface.co/datasets/SetFit/bbc-news) · [Greene and Cunningham, ICML 2006](https://doi.org/10.1145/1143844.1143892) · [Introduction to Information Retrieval](https://nlp.stanford.edu/IR-book/)
