# Predicting Movie Ratings with Low-Rank Matrices

![Test error of every model we built](figures/hero.png)

**Our best model (iterative SVD with k = 2) gets a test RMSE of 0.93 stars, which is 2.7% better than the best average-based baseline, and without being told any genres it picked up a "family classics vs. sci-fi action" factor on its own.**

## The question

Can you predict what someone will like from what everyone else
likes? We wanted to see how well you can guess a rating for a movie someone hasn't rated yet, using only the ratings that 943 users gave to 1,682 movies in MovieLens 100K.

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
subtracted.** When we filled the gaps with movie averages and took the SVD, it never beat the baseline on validation (0.9934 vs. 0.9731), but taking the SVD of what the baseline missed beat it at every k we tried, with the best at k = 15 (0.9492).

![Test error against k](figures/rmse_vs_k.png)

2. **What it learned.** Without being told any genres, the SVD successfully discovered a "wholesome family classics vs. nerdy action sci-fi" factor. Using 10 of my ratings, where I highly rated movies like *Se7en* and *Silence of the Lambs* but gave *Schindler's List* 1 star, the model moved action-packed favorites like *The Terminator* up by +0.13 and penalized historical dramas like The English Patient down by -0.16, even though 9 of the top 10 recommended picks remained the same audience favorites that the baseline average predicts without SVD.

## Limitations

- We only rated 10 movies ourselves, and 9 of our top 10 picks were the same as the baseline's, so a new user doesn't get much personalization at first.
- If a user hasn't rated anything yet, the model can't predict anything for them, since their user effect comes out as NaN.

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

We used Claude (Anthropic) to help with Milestone 5: cleaning up the repo, adding the title and "What we found" cells to each notebook, and filling in this README. We checked the numbers in it against our notebook output.

## About

Ty Bennett, Ethan Blackwood, Dhruv Patel and Brendon Mustachio, MATH 344L, University of South Carolina, Fall 2026.
