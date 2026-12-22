"""
Define the expected book data schema with Pandera.
Validate the data before building the search index so invalid records
can be caught before they affect search results.
"""
try:
    import pandera.pandas as pa
except ImportError:  # Support older versions of Pandera.
    import pandera as pa

from book_ranker.features.emotion import EMOTION_LABELS

BOOKS_SCHEMA = pa.DataFrameSchema(
    {
        "book_id": pa.Column(str, unique=True),
        "work_id": pa.Column(str, unique=True),
        "title_and_subtitle": pa.Column(str, pa.Check.str_length(min_value=1)),
        "authors": pa.Column(str),
        "description": pa.Column(str, pa.Check.str_length(min_value=1)),
        "thumbnail": pa.Column(str),
        "average_rating": pa.Column(float, pa.Check.in_range(0, 5)),
        "ratings_count": pa.Column(float, pa.Check.ge(0)),
        "simple_categories": pa.Column(str),
        **{label: pa.Column(float, pa.Check.in_range(0, 1)) for label in EMOTION_LABELS},
    },
    coerce=True,
    strict=False,  # Allow extra columns.
)


def validate_books(df):
    # Collect and report all validation errors together.
    return BOOKS_SCHEMA.validate(df, lazy=True)