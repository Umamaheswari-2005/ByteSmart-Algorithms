# Exploratory Cold-Start Recommender Engine

## 1. Overview

The Exploratory Cold-Start Recommender Engine is a content-based recommendation system designed to recommend existing courses that are similar to a newly introduced course.

Traditional recommendation systems may depend on user ratings, reviews, or historical interactions. However, a new course may not have this information. This system addresses that challenge by analyzing course titles, subjects, and descriptions to identify similar courses from an existing course catalog.

The system uses **TF-IDF (Term Frequency–Inverse Document Frequency)** to convert textual information into numerical vectors and **Cosine Similarity** to measure the similarity between courses.

## 2. Objectives

- Develop a content-based course recommendation system.
- Handle the cold-start problem for newly introduced courses.
- Identify similar courses using course titles, subjects, and descriptions.
- Rank existing courses according to their textual similarity to a new course.
- Provide recommendations without requiring user ratings or interaction history.

## 3. Algorithm and Techniques Used

### 3.1 TF-IDF

TF-IDF is a text vectorization technique that converts textual information into numerical representations.

In this system, it processes course titles, subjects, and descriptions. Course titles are repeated three times and subjects twice during text preparation to give them greater influence on the resulting representations.

The TF-IDF configuration includes:
- Lowercase text processing.
- English stop-word removal.
- Unigrams and bigrams.
- A maximum vocabulary size of 50,000 features.
- Sublinear term-frequency scaling.

### 3.2 Cosine Similarity

Cosine Similarity measures the similarity between two numerical vectors by calculating the cosine of the angle between them.

The formula is:

Cosine Similarity(A, B) = (A · B) / (||A|| × ||B||)

Where:
- A represents the TF-IDF vector of the new course.
- B represents the TF-IDF vector of an existing course.
- A · B represents the dot product.
- ||A|| and ||B|| represent the magnitudes of the vectors.

The system uses these similarity scores to rank existing courses and return the most similar results. Similarity scores represent textual similarity, not probabilities.

## 4. Dataset Information

The system uses a course catalog dataset from the University of Illinois course catalog resource.

**Dataset documentation:** https://dsdiscovery.web.illinois.edu/dataset/course-catalog/

**Dataset CSV:** https://waf.cs.illinois.edu/discovery/course-catalog.csv

The documented dataset contains course-related information such as:

- `Year` — year the course section was offered.
- `Term` — academic term.
- `YearTerm` — combined year and term.
- `Subject` — course subject code.
- `Number` — course number.
- `Description` — course catalog description.
- `Credit Hours` — course credit hours.
- `Section Info` — section-specific information, when available.
- `Degree Attributes` — degree or general education attributes, when available.

The recommendation implementation expects a course title, subject, and description. The source dataset's exact title-column name and available fields should be checked before running the system. The implementation supports several common title-column names.

## 5. System Workflow

1. Load the course catalog CSV file.
2. Read and prepare the available course information.
3. Combine course titles, subjects, and descriptions into text representations.
4. Transform the prepared text using TF-IDF.
5. Convert the new course information using the fitted vectorizer.
6. Calculate Cosine Similarity between the new course and existing courses.
7. Rank courses by similarity score.
8. Exclude an exact title match and return up to the requested number of recommendations with positive similarity scores.

## 6. Technologies Used

- Python
- Pandas
- Scikit-learn
- TF-IDF Vectorizer
- Cosine Similarity
- FastAPI
- Uvicorn
- Pickle for model serialization

## 7. Project Structure

```text
Exploratory_Cold-Star_Recommender_Engine/
│
├── app.py
├── pyproject.toml
├── README.md
│
├── data/
│   └── exploratory-cold-star-recommender-engine-dataset.csv
│
└── recommender-system/
    ├── exploratory-cold-star-recommender_Engine-recommender-system.py
    ├── Exploratory_Cold-Star_Recommender_Engine-test.py
    └── Exploratory_Cold-Star_Recommender_Engine-recommender-system-model.pkl
```

The CSV dataset must be placed at the path expected by the implementation. The model pickle is generated when the model is trained or initialized, depending on the implementation's execution flow.

## 8. Installation and Setup

### Step 1: Navigate to the project directory

```bash
cd ~/algorithms/Exploratory_Cold-Star_Recommender_Engine
```

### Step 2: Install dependencies

If the project is configured with `pyproject.toml` and `uv` is installed:

```bash
uv sync --active
```

Alternatively, install the required packages in the active Python environment:

```bash
python3 -m pip install pandas scikit-learn fastapi uvicorn
```

### Step 3: Verify the dataset

Ensure that the course catalog CSV exists at the location configured in the recommender implementation and contains the required course information.

### Step 4: Start the API

```bash
python3 app.py
```

The application is configured to use port `9110` when the Uvicorn entry point is configured as described in the project setup.

## 9. API Endpoints

### GET `/`

Returns basic information about the API.

### GET `/health`

Reports the API and model loading status.

### POST `/recommend`

Accepts new course information and returns similar courses from the catalog.

Example request:

```json
{
  "course_title": "Introduction to Machine Learning",
  "subject": "Computer Science",
  "description": "Introduction to machine learning algorithms, data analysis, and predictive modeling.",
  "top_n": 5
}
```

Example cURL command:

```bash
curl -X POST "http://127.0.0.1:9110/recommend" \
  -H "Content-Type: application/json" \
  -d '{
    "course_title": "Introduction to Machine Learning",
    "subject": "Computer Science",
    "description": "Introduction to machine learning algorithms, data analysis, and predictive modeling.",
    "top_n": 5
  }' | python3 -m json.tool
```

The API returns a list of recommended courses with their similarity scores. The exact response fields depend on the current implementation.

API documentation is available at:

`http://127.0.0.1:9110/docs`

## 10. Testing

Run the test script from the project root:

```bash
python3 recommender-system/Exploratory_Cold-Star_Recommender_Engine-test.py
```

The existing test script checks model loading and recommendation behavior across several example topics, including Generative AI, Climate Change, Cybersecurity, Data Science, and Machine Learning.

The reported functional test pass rate indicates whether the tested scenarios executed successfully. It does not represent model accuracy.

Ranking metrics such as Precision@5, Recall@5, and NDCG@5 require human-labelled relevance judgments. Classification metrics such as accuracy, precision, recall, and F1-score are not applicable to the current ranking-only implementation unless a separate classification task is defined.

## 11. Advantages

- Supports recommendations for newly introduced courses without interaction history.
- Uses course content rather than user ratings.
- Provides ranked recommendations based on textual similarity.
- Uses established text-processing and similarity techniques.
- Can be exposed through a FastAPI endpoint for integration with other applications.

## 12. Limitations

- Recommendations depend on the quality and completeness of course titles and descriptions.
- The system does not personalize recommendations for individual students.
- Courses with similar wording may receive high similarity scores even when their actual learning objectives differ.
- Similarity scores do not guarantee that a course is relevant or suitable.
- Ranking quality has not been established without human-labelled relevance data.
- The system is limited to the information available in the existing course catalog.

## 13. Future Enhancements

- Evaluate recommendation quality using human-labelled relevance data.
- Calculate Precision@5, Recall@5, and NDCG@5 after obtaining relevance judgments.
- Improve text preprocessing and course metadata handling.
- Investigate semantic embedding techniques to capture meaning beyond word overlap.
- Add optional filters for subject, credit hours, and other available course attributes.
- Introduce personalization as a separate enhancement if student preference data becomes available.

## 14. Conclusion

The Exploratory Cold-Start Recommender Engine uses TF-IDF and Cosine Similarity to recommend courses based on their textual content. By comparing a new course with an existing course catalog, it provides ranked recommendations without requiring historical user interactions.

The system offers a straightforward baseline for content-based course recommendation. Further evaluation using human-labelled relevance data is necessary to establish its recommendation quality.
