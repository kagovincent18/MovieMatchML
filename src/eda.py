
import pandas as pd
from pathlib import Path

# Locate the project directory
BASE_DIR = Path(__file__).resolve().parents[1]

# Dataset directory
DATA_DIR = BASE_DIR / "data" / "raw"

# Load datasets
movies = pd.read_csv(DATA_DIR / "movies.csv")
ratings = pd.read_csv(DATA_DIR / "ratings.csv")
tags = pd.read_csv(DATA_DIR / "tags.csv")
links = pd.read_csv(DATA_DIR / "links.csv")

# Display dataset information
print("MOVIES DATASET")
print(movies.head())

print("\nRATINGS DATASET")
print(ratings.head())

print("\nTAGS DATASET")
print(tags.head())

print("\nLINKS DATASET")
print(links.head())



# Check dataset dimensions
print("\nMOVIES SHAPE:")
print(movies.shape)

print("\nRATINGS SHAPE:")
print(ratings.shape)

print("\nTAGS SHAPE:")
print(tags.shape)

# Check column names
print("\nMOVIE COLUMNS:")
print(movies.columns)

# Check data types and non-null values
print("\nMOVIE INFORMATION:")
movies.info()

# Check missing values
print("\nMISSING VALUES:")
print(movies.isnull().sum())

# Check duplicates
print("\nDUPLICATE MOVIES:")
print(movies.duplicated().sum())


# Separate movie genres
genres = movies["genres"].str.split("|")

# Convert genre lists into individual rows
genres = genres.explode()

# Count each genre
genre_counts = genres.value_counts()

print("\nMOVIE GENRE COUNTS:")
print(genre_counts)


import matplotlib.pyplot as plt

# Count genres
genre_counts = (
    movies["genres"]
    .str.split("|")
    .explode()
    .value_counts()
)

# Create bar chart
plt.figure(figsize=(12, 6))

genre_counts.plot(kind="bar")

plt.title("Distribution of Movie Genres")
plt.xlabel("Movie Genre")
plt.ylabel("Number of Movies")

plt.xticks(rotation=45)
plt.tight_layout()

# Display chart
plt.show()


# Basic rating statistics
print("\nRATING STATISTICS:")

print(ratings["rating"].describe())

# Count each rating value
rating_counts = ratings["rating"].value_counts().sort_index()

print("\nRATING FREQUENCY:")
print(rating_counts)


plt.figure(figsize=(9, 5))

ratings["rating"].hist(
    bins=10,
    edgecolor="black"
)

plt.title("Distribution of Movie Ratings")
plt.xlabel("Rating")
plt.ylabel("Frequency")

plt.tight_layout()
plt.show()


# Count ratings for each movie
movie_rating_counts = (
    ratings.groupby("movieId")
    .size()
    .reset_index(name="rating_count")
)

# Merge movie titles with rating counts
popular_movies = movies.merge(
    movie_rating_counts,
    on="movieId",
    how="inner"
)

# Sort by number of ratings
popular_movies = popular_movies.sort_values(
    by="rating_count",
    ascending=False
)

print("\nTOP 10 MOST RATED MOVIES:")

print(
    popular_movies[
        ["title", "rating_count"]
    ].head(10)
)

ratings.groupby("movieId").size()

movie_statistics = ratings.groupby("movieId").agg(
    average_rating=("rating", "mean"),
    rating_count=("rating", "count")
).reset_index()

movie_statistics = movie_statistics.merge(
    movies[["movieId", "title"]],
    on="movieId"
)

# Only consider movies with at least 50 ratings
qualified_movies = movie_statistics[
    movie_statistics["rating_count"] >= 50
]

print(
    qualified_movies.sort_values(
        "average_rating",
        ascending=False
    ).head(10)
)

# Most frequently used tags
tag_counts = tags["tag"].value_counts()

print("\nTOP 20 MOVIE TAGS:")
print(tag_counts.head(20))