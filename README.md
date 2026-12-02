# Predicting Movie Ratings with Low-Rank Matrices

![Test error of every model we built](figures/hero.png)

**Subtracting user and movie effects before applying SVD reduced
test RMSE from 0.9545 to 0.9250 stars—about a 3.1% improvement.
With only ten personal ratings, however, nine of the model's top
ten recommendations still matched the baseline.**

## The question

Can we predict someone's movie ratings from other people's ratings?
We tested whether a few hidden patterns in people's preferences
could improve on simple averages and produce personal recommendations.

## The idea

We arranged MovieLens ratings in a matrix with 943 users and 1,682
movies. About 94% of the entries are missing.

Our baseline combines an overall average with user and movie effects.
We subtract this baseline, use a low-rank singular value decomposition
(SVD) to model the remaining differences, and add the baseline back.

For the main comparison, we used 90,032 training ratings and 9,968
hidden test ratings. The split preserves at least one training rating
for every user and movie.

Model fitting used training ratings only. We inspected test scores
while exploring ranks and iteration counts, so those comparisons are
exploratory. We also selected Model 2's rank using a separate validation
split within the training data.

## Results

### Low rank helps when the baseline is subtracted

The user + movie effects baseline achieved test RMSE 0.9545.
SVD with movie-average filling achieved 0.9726 at rank 10, which
was worse than the baseline.

Subtracting the baseline first reduced RMSE to 0.9250 at rank 15.
Validation also selected rank 15. Iterative SVD achieved 0.9206 at
rank 5 after 15 rounds, about 3.6% below the baseline, although that
rank was selected by inspecting test results.

![Test error against rank](figures/rmse_vs_k.png)

Keeping more factors did not always improve predictions. More
iterations could also increase test error after an initial improvement.

RMSE is measured in stars, with larger errors receiving more weight.
An RMSE near 0.93 does not mean every prediction is within 0.93 stars.

### What the model learned

Without receiving genre labels, the model learned rating patterns
that roughly contrasted science fiction and action movies with
musicals and family movies. These are tentative interpretations,
with exceptions, rather than explicit genre categories.

For personal recommendations, we fitted Model 2 at rank 15 using
all original ratings plus ten ratings from Kirtan. We did not report
test accuracy from this fit.

The model raised Twelve Monkeys by about 0.08 stars and lowered
The Godfather by about 0.12 stars relative to the baseline.
Nine of its top ten recommendations were still the same as the
baseline's. As Good As It Gets replaced Star Wars.

## Limitations

- Ten personal ratings provided limited information, so recommendations
  remained strongly influenced by general movie preferences.
- Test scores influenced some exploratory model choices. A completely
  fresh final evaluation would require an untouched holdout set.
- Comparing two random splits provided a stability check, not proof
  of statistical significance.
- Hidden factors do not always correspond to clear genres.
- This ratings-only model has little information about a new user
  or a movie with no ratings.
- MovieLens 100K contains older movies and may not represent current
  audiences or preferences.

## How to run it

Open a notebook below and click its **Open in Colab** button.
Choose **Runtime → Run all**. No local Python installation is required.

1. [Ratings matrix](notebooks/01_ratings_matrix.ipynb)
2. [Baselines and honest evaluation](notebooks/02_baselines.ipynb)
3. [Low-rank prediction](notebooks/03_low_rank.ipynb)
4. [Hidden factors and personal recommendations](notebooks/04_what_it_learned.ipynb)
5. [Model comparison figure](notebooks/05_hero_figure.ipynb)

Notebooks that use MovieLens download the data automatically.
Notebook 05 plots the recorded results from notebooks 02 and 03
and does not need the dataset.

Shared evaluation functions are in `src/evaluate.py`.
Shared prediction functions are in `src/models.py`.
The Python package versions recorded during our final work are
listed in `requirements.txt`.

## Data and references

- [MovieLens 100K, GroupLens Research](https://grouplens.org/datasets/movielens/100k/).
  The dataset is downloaded separately and is not included in this repository.
- F. M. Harper and J. A. Konstan (2015).
  *The MovieLens Datasets: History and Context.*
  ACM Transactions on Interactive Intelligent Systems, 5(4).
- C. Eckart and G. Young (1936).
  *The approximation of one matrix by another of lower rank.*
  Psychometrika, 1, 211–218.

## Use of AI tools

We used ChatGPT/Codex to help draft and revise Python code,
debug notebook errors, organize shared functions, interpret outputs,
and draft explanations and this README. It also suggested wording
for the personal recommendation reflection based on Kirtan's ratings.

We ran the notebooks and checked the reported numerical results
against their outputs. Kirtan supplied the personal movie ratings.

## About

Kirtan Patel and Rudra Patel  
MATH 344L, University of South Carolina  
Fall 2026
