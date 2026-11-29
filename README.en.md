# OpenLens

[한국어](README.md) | **English**

**Discover what your content habits reveal about you.**

OpenLens is a personal machine learning project for exploring interests and how they change through content consumption records. Its long-term goal is to help people recognize biases they may not have noticed and encounter perspectives they rarely see.

## Why I started

At some point, I noticed that the content I watched was becoming increasingly similar. Returning to things I enjoy feels natural, but was I also losing opportunities to encounter different opinions?

I wanted to understand not only what interested me, but also whether I was repeatedly exposed to one side of a topic. I wanted to face biases I had not recognized and explore opinions that challenged them.

OpenLens grew out of these questions. It is also a way to learn and experiment with embeddings, clustering, and classification while building a tool I can use myself.

## What it does today

OpenLens groups watch history into interest categories and provides a dashboard showing **what you consume, how often, and how much you revisit it**.

![OpenLens dashboard showing consumption shares and monthly changes in interests](docs/images/consumption-dashboard.png)

Select an interest gauge to explore its subcategories, or use the monthly chart to compare changes in consumption patterns.

- View all available history or a specific month
- Switch between watch counts and unique video counts
- Explore category and subcategory shares
- Browse monthly changes and individual videos
- Check source (channel) concentration and repeat viewing by period and category

### How consumption shares are calculated

Personal watch events are matched to classification results by video ID.

| Metric | Calculation |
|---|---|
| Watch-count share | Watch events in a category ÷ all watch events |
| Unique-video share | Unique videos in a category ÷ all unique videos |

Repeat watches contribute to watch counts, while each video is counted only once within the selected period for unique-video counts. Subcategories show **both their share within the parent category and their share of overall consumption**.

External training examples are excluded from these statistics. Current classifications are based on video titles and may contain errors. These figures do not measure actual time spent watching or establish a user's beliefs.

### Source concentration and repeat viewing

Channel information from the Takeout watch history is matched by video ID to show whether viewing within the selected period and category is concentrated in a few channels.

| Metric | Calculation |
|---|---|
| Top-5 channel share | Watches of the 5 most-watched channels ÷ watches with a known channel |
| Channels for half | Number of channels, most-watched first, needed to reach 50% of watches |
| Effective channels | 1 ÷ Σ(channel share²): the number of equally watched channels with the same concentration |
| Repeat-watch share | (watches − unique videos) ÷ watches |

Watches without channel information are excluded from concentration and the coverage rate is shown alongside.

### Classifier comparison

On 757 manually reviewed personal labels, a baseline and the current model were compared on identical folds (5-fold × 3 repeats). The classifier is the same; only the text representation differs.

| Model | Macro-F1 | Accuracy |
|---|---|---|
| Majority class | 0.08 | 0.60 |
| TF-IDF (char 2-4gram) + Logistic Regression | 0.42 | 0.74 |
| **EmbeddingGemma + Logistic Regression** | **0.73** | **0.88** |

The embedding model scored higher on all 15 folds, with the largest gains in categories with few examples. Details are in the [experiment notes (Korean)](docs/experiments/baseline-comparison.md).

## What's next

The immediate goal is a usable personal MVP focused on:

- Category-level consumption shares and repeat viewing
- Changes in interests over time
- Access to the videos and classification statuses behind the analysis

Beyond that, I want to explore frequently encountered arguments and less-explored perspectives within the same topic, then connect users with content expressing different views. **Bias analysis and opposing-perspective recommendations are not implemented yet.** Watching a video does not establish agreement with its message.

## Technology

Python · Sentence Transformers · EmbeddingGemma · scikit-learn · Plotly · HTML

## Data and privacy

Personal watch and browsing records, trained models, and full analysis reports stay local and are not uploaded to GitHub. External content is kept separate as training material and is excluded from personal consumption statistics.

See the [project plan](docs/project-plan.md) and [data policy](docs/data-policy.md) for more details (currently in Korean).
