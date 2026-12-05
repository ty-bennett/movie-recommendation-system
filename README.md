# Predicting Movie Ratings with Low-Rank Matrices

![Test error of every model we built](figures/hero.png)

**Our best model predicts hidden ratings to within 0.93 stars (RMSE), 2.7% better than the best simple average, and without being told any genres it discovered a "wholesome family classics vs. nerdy action sci-fi" taste factor.**

## The question

Can you predict what someone will like from what everyone else
likes? We use 100,000 MovieLens ratings that 943 users gave to 1,682 movies to see how close linear algebra can get.

## The idea

Put the ratings in a matrix: one row per user, one column per
movie. 94% of it is empty. If tastes depend on a few hidden
factors, the full matrix should be close to low rank. We predict
the baseline (average + user effect + movie effect), then let the
SVD fill in the personal part with its best rank-k approximation.
We hid 10% of the ratings as a test set and never used them to
build any model.

## Results

1. **Low rank beats averages, but only with the baseline
subtracted.** Filling the gaps with movie averages never beats the baseline on validation (best 0.9934 vs. 0.9731), but the SVD of the deviations from the baseline beats it at every rank (best 0.9492 at k = 15).

![Test error against k](figures/rmse_vs_k.png)

2. **What it learned.** Without being told any genres, the SVD successfully discovered a "wholesome family classics vs. nerdy action sci-fi" factor. Using 10 of my ratings, where I highly rated movies like *Se7en* and *Silence of the Lambs* but gave *Schindler's List* 1 star, the model moved action-packed favorites like *The Terminator* up by +0.13 and penalized historical dramas like The English Patient down by -0.16, even though 9 of the top 10 recommended picks remained the same audience favorites that the baseline average predicts without SVD.

## Limitations

- With only 10 ratings, a new user mostly gets the same crowd favorites as everyone else: 9 of our top 10 recommendations were also in the baseline's top 10.
- A user with no ratings gets no predictions at all, because their user effect is undefined.

## How to run it

Open any notebook in `notebooks/`, click "Open in Colab", then
Runtime -> Run all. Each notebook downloads the data itself.
Our functions are in `src/evaluate.py` and `src/models.py`.

## Data and references

- MovieLens 100K, GroupLens Research
(https://grouplens.org/datasets/movielens/100k/). Not included
here, as required by its license.
- F. M. Harper and J. A. Konstan (2015), The MovieLens Datasets:
History and Context, ACM TiiS 5(4).
- C. Eckart and G. Young (1936), The approximation of one matrix
by another of lower rank, Psychometrika 1, 211-218.

## Use of AI tools

We used Claude (Anthropic) for Milestone 5 to tidy the repository, add the title and "What we found" cells to the notebooks, and fill in this README from the course template.

## About

Ty Bennett, Ethan Blackwood, Dhruv Patel and Brendon Mustachio, MATH 344L, University of South Carolina, Fall 2026.
